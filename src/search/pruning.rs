use super::engine::MATE_SCORE;
use super::tt::NodeType;
use crate::board::Position;
use crate::types::{Color, Move, PieceType};

/// 既存の固定 cp マージン定数（ADR-0010: Stage B では新規追加・多段拡張しない）
pub const REVERSE_FUTILITY_MARGIN: i32 = 120;
pub const FUTILITY_MARGIN: i32 = 180;
/// 詰みスコア域と通常評価域の境界（既存の `MATE_SCORE - 200` と統一）
pub const NON_MATE_SCORE_BOUND: i32 = MATE_SCORE - 200;

/// 構造化 NMP（Null-Move Pruning）の適用最小深さ（ADR-0010 第 2 層: cp 定数ゼロ）
pub const NMP_MIN_DEPTH: u8 = 3;

/// 単純 LMP（Late Move Pruning）を適用する最大深さ（cp 定数ゼロ・`improving` なし）
pub const LMP_MAX_DEPTH: u8 = 3;
/// 単純 LMP しきい値式 `LMP_BASE + depth * depth` の基底手数（d1: 4, d2: 7, d3: 12）
pub const LMP_BASE: usize = 3;

/// 通常評価値域（詰みスコア域外）か判定する（`i32::MIN` でもオーバーフローしない比較形式）
#[inline(always)]
pub const fn is_non_mate_score(score: i32) -> bool {
    score > -NON_MATE_SCORE_BOUND && score < NON_MATE_SCORE_BOUND
}

/// 構造化 NMP の深さのみ依存リダクション `R = 3 + depth / 6`（ADR-0010 第 2 層: cp 評価差項なし）
#[inline(always)]
pub const fn nmp_reduction(depth: u8) -> u8 {
    3 + depth / 6
}

/// 構造化 NMP 子探索の残深さ `depth.saturating_sub(1 + R)`
#[inline(always)]
pub const fn nmp_child_depth(depth: u8) -> u8 {
    depth.saturating_sub(1 + nmp_reduction(depth))
}

/// TT 境界による静的評価値の精緻化（cp 定数ゼロ: Exact / 厳格な LowerBound / 厳格な UpperBound のみ適用）
#[inline(always)]
pub const fn refine_eval_with_tt(static_eval: i32, tt_bound: Option<(NodeType, i32)>) -> i32 {
    match tt_bound {
        Some((NodeType::Exact, tt_score)) => tt_score,
        Some((NodeType::LowerBound, tt_score)) if tt_score > static_eval => tt_score,
        Some((NodeType::UpperBound, tt_score)) if tt_score < static_eval => tt_score,
        _ => static_eval,
    }
}

/// 構造化 NMP の発火判定入力（普遍構造ガードのみ・cp 定数ゼロ）
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NmpInput {
    pub allow_null: bool,
    pub is_pv: bool,
    pub in_check: bool,
    pub opp_entering_king_threat: bool,
    pub depth: u8,
    pub ply: usize,
    pub beta: i32,
    pub refined_eval: Option<i32>,
}

/// 構造化 NMP の発火条件判定（普遍構造ガードのみ・cp 定数ゼロ）
/// 相手玉が敵陣 3 段目以内または直前段にいるときは、浅い null 探索の qsearch が
/// 相手の 1 手入玉宣言（静手・非王手捕獲）を見落とすのを防ぐため抑止する。
#[inline(always)]
pub const fn can_null_move_prune(input: NmpInput) -> bool {
    if !input.allow_null
        || input.is_pv
        || input.in_check
        || input.opp_entering_king_threat
        || input.depth < NMP_MIN_DEPTH
        || input.ply == 0
        || !is_non_mate_score(input.beta)
    {
        return false;
    }
    match input.refined_eval {
        Some(eval) => eval >= input.beta,
        None => false,
    }
}

/// 構造化 NMP のカットオフスコア返却（`null_score >= beta` なら偽詰みスコアを含め fail-hard の `beta` へクランプ）
#[inline(always)]
pub const fn nmp_cutoff_score(null_score: i32, beta: i32) -> Option<i32> {
    if null_score >= beta { Some(beta) } else { None }
}

/// 単純 LMP の許可合法手数上限（`depth in 1..=LMP_MAX_DEPTH` のみ `Some(3 + d * d)`）
#[inline(always)]
pub const fn lmp_move_limit(depth: u8) -> Option<usize> {
    if depth >= 1 && depth <= LMP_MAX_DEPTH {
        let d = depth as usize;
        Some(LMP_BASE + d * d)
    } else {
        None
    }
}

/// Reverse Futility Pruning のノード単位発火判定
/// 相手玉が敵陣 3 段目以内のときは次手での入玉宣言勝ち見落としを防ぐため抑止する
#[inline(always)]
pub const fn can_reverse_futility_prune(
    depth: u8,
    is_pv: bool,
    in_check: bool,
    opp_king_in_enemy_zone: bool,
    beta: i32,
    static_eval: Option<i32>,
) -> bool {
    if is_pv
        || in_check
        || opp_king_in_enemy_zone
        || depth == 0
        || depth > 2
        || !is_non_mate_score(beta)
    {
        return false;
    }
    match static_eval {
        Some(eval) => eval - (depth as i32) * REVERSE_FUTILITY_MARGIN >= beta,
        None => false,
    }
}

/// Futility Pruning のノード単位前提判定（`depth == 1`・非 PV・非王手・自玉非入玉・非詰み域・マージン不足）
#[inline(always)]
pub const fn can_futility_prune_node(
    depth: u8,
    is_pv: bool,
    in_check: bool,
    us_king_in_enemy_zone: bool,
    alpha: i32,
    static_eval: Option<i32>,
) -> bool {
    if is_pv || in_check || us_king_in_enemy_zone || depth != 1 || !is_non_mate_score(alpha) {
        return false;
    }
    match static_eval {
        Some(eval) => eval + FUTILITY_MARGIN <= alpha,
        None => false,
    }
}

/// 1 手あたりの前方枝刈り候補判定入力（SEE / Futility / 単純 LMP 共通）
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MovePruningInput {
    pub legal_move_count: usize,
    pub best_score: i32,
    pub is_capture: bool,
    pub is_quiet: bool,
    pub is_tactical: bool,
    pub see: i32,
}

/// 指し手ループ内で不変なノード側前方枝刈りコンテキスト
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MovePruningNode {
    pub depth: u8,
    pub is_pv: bool,
    pub in_check: bool,
    pub us_king_in_enemy_zone: bool,
    pub alpha: i32,
    pub futility_prunable: bool,
    pub lmp_limit: Option<usize>,
}

impl MovePruningNode {
    #[inline(always)]
    pub const fn new(
        depth: u8,
        is_pv: bool,
        in_check: bool,
        us_king_in_enemy_zone: bool,
        alpha: i32,
        static_eval: Option<i32>,
    ) -> Self {
        Self {
            depth,
            is_pv,
            in_check,
            us_king_in_enemy_zone,
            alpha,
            futility_prunable: can_futility_prune_node(
                depth,
                is_pv,
                in_check,
                us_king_in_enemy_zone,
                alpha,
                static_eval,
            ),
            lmp_limit: lmp_move_limit(depth),
        }
    }

    /// 王手手保護 (`!gives_check`) および自玉入玉移動保護を除く、1 手あたりの前方枝刈り候補判定（SEE / Futility / LMP）
    #[inline(always)]
    pub const fn is_non_check_prune_candidate(&self, input: MovePruningInput) -> bool {
        if self.is_pv
            || self.in_check
            || self.us_king_in_enemy_zone
            || input.legal_move_count == 0
            || !is_non_mate_score(self.alpha)
            || input.best_score <= -NON_MATE_SCORE_BOUND
        {
            return false;
        }

        // SEE Pruning (深さ 1〜2 の大損駒取り)
        if self.depth >= 1
            && self.depth <= 2
            && input.is_capture
            && input.see < -(self.depth as i32 * REVERSE_FUTILITY_MARGIN)
        {
            return true;
        }

        // Futility Pruning (深さ 1 の非戦術静手)
        if self.futility_prunable && !input.is_tactical {
            return true;
        }

        // 単純 LMP (浅深さの遅い静手・敵陣駒打ち静手も含む)
        if input.is_quiet
            && let Some(limit) = self.lmp_limit
            && input.legal_move_count >= limit
        {
            return true;
        }

        false
    }
}

/// 疑似合法手 `mv` が手番側の玉を敵陣 3 段目以内へ入玉させる手か判定する
#[inline(always)]
pub fn is_king_entering_enemy_zone(pos: &Position, mv: Move) -> bool {
    let us = pos.side_to_move;
    pos.king_sq[us.index()].is_some_and(|ksq| mv.from() == Some(ksq))
        && mv.to().is_promoted_zone(us)
}

/// 指定手番の玉が敵陣 3 段目以内の直前段（先手 4 段目 / 後手 6 段目）にいるか判定する
#[inline(always)]
pub fn is_king_at_enemy_zone_border(pos: &Position, color: Color) -> bool {
    pos.king_sq[color.index()].is_some_and(|ksq| match color {
        Color::Black => ksq.rank() == 3,
        Color::White => ksq.rank() == 5,
    })
}

/// 指定手番の玉が敵陣 3 段目以内または直前段（先手 1–4 段 / 後手 6–9 段）にいるか判定する
#[inline(always)]
pub fn is_king_in_or_entering_enemy_zone(pos: &Position, color: Color) -> bool {
    pos.king_sq[color.index()].is_some_and(|ksq| match color {
        Color::Black => ksq.rank() <= 3,
        Color::White => ksq.rank() >= 5,
    })
}

/// 81 マス盤面上で `has_mate_1ply` の速度税を抑えるための軽量近傍ガード（`pos.board` 配列参照のみ・`attacks_to` なし）。
///
/// 戻り値 `Some(check_distant)` のときのみ静止探索入口（`qply == 0`）で 1 手詰め検査を行い、
/// `check_distant` は包囲形（`free_adj <= 2`）で `true` とする（`5x5` 外から紐づく稀な駒打ちや
/// 自由マス 3 以上での遠隔飛び道具詰みを省く意図的な Mailbox 速度トレードオフ）。
#[inline(never)]
pub fn mate_1ply_mode(pos: &Position) -> Option<bool> {
    let us = pos.side_to_move;
    let opp = us.opposite();
    let opp_ksq = pos.king_sq[opp.index()]?;
    let kf = opp_ksq.file() as i8;
    let kr = opp_ksq.rank() as i8;
    let hand = pos.hand[us.index()];
    let has_non_pawn_hand = (hand[1] | hand[2] | hand[3] | hand[4] | hand[5] | hand[6]) != 0;
    let mut free_adj = 0u8;
    let mut has_near_us = false;

    let f_min = (kf - 2).max(0);
    let f_max = (kf + 2).min(8);
    let r_min = (kr - 2).max(0);
    let r_max = (kr + 2).min(8);
    for f in f_min..=f_max {
        let base = (f * 9) as usize;
        let adj_f = (f - kf).abs() <= 1;
        for r in r_min..=r_max {
            let is_adj = adj_f && (r - kr).abs() <= 1;
            let cell = pos.board[base + r as usize];
            if let Some(p) = cell {
                if p.color == us && (is_adj || has_non_pawn_hand || p.piece_type != PieceType::Pawn)
                {
                    has_near_us = true;
                }
            } else if is_adj {
                free_adj += 1;
            }
        }
    }
    if free_adj <= 2 {
        Some(true)
    } else if has_near_us {
        Some(false)
    } else {
        None
    }
}

/// 疑似合法手 `mv` が相手玉に王手（直接王手または開き王手）を与え得るかの高速保守フィルタ。
///
/// - **偽陰性ゼロ（健全性）**: 実際に王手となる手では必ず `true` を返す。
/// - `false` なら幾何学的に王手不可能なため、`do_move` + `is_in_check` + `undo_move` を省略して即枝刈りできる。
/// - `true` の場合は呼び出し側で `do_move` 後の正確な `is_in_check` にフォールバックする。
#[inline(always)]
pub fn may_give_check(pos: &Position, mv: Move) -> bool {
    let us = pos.side_to_move;
    let Some(ksq) = pos.king_sq[us.opposite().index()] else {
        return false;
    };
    let kf = ksq.file() as i8;
    let kr = ksq.rank() as i8;
    let fwd = us.forward_dir();

    let to = mv.to();
    let df = (to.file() as i8 - kf).abs();
    let dr_to_king = kr - to.rank() as i8;
    let dr = dr_to_king.abs();

    let placed_pt = if let Some(from_sq) = mv.from() {
        // 開き王手は移動元が相手玉と縦・横・斜めの同一直線上にある場合のみ成立し得る
        let fdf = (from_sq.file() as i8 - kf).abs();
        let fdr = (from_sq.rank() as i8 - kr).abs();
        if fdf == 0 || fdr == 0 || fdf == fdr {
            return true;
        }
        let Some(piece) = pos.board[from_sq.index()] else {
            return true;
        };
        if mv.is_promote() {
            piece.piece_type.promote().unwrap_or(piece.piece_type)
        } else {
            piece.piece_type
        }
    } else {
        let Some(drop_pt) = mv.drop_piece() else {
            return true;
        };
        drop_pt
    };

    match placed_pt {
        PieceType::Pawn => df == 0 && dr_to_king == fwd,
        PieceType::Knight => df == 1 && dr_to_king == 2 * fwd,
        PieceType::Lance => df == 0 && dr_to_king * fwd > 0,
        PieceType::Silver
        | PieceType::Gold
        | PieceType::ProPawn
        | PieceType::ProLance
        | PieceType::ProKnight
        | PieceType::ProSilver
        | PieceType::King => df <= 1 && dr <= 1,
        PieceType::Rook => df == 0 || dr == 0,
        PieceType::Bishop => df == dr,
        PieceType::Dragon => df == 0 || dr == 0 || (df <= 1 && dr <= 1),
        PieceType::Horse => df == dr || (df <= 1 && dr <= 1),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const QUIET_NON_TACTICAL: MovePruningInput = MovePruningInput {
        legal_move_count: 1,
        best_score: -50,
        is_capture: false,
        is_quiet: true,
        is_tactical: false,
        see: 0,
    };

    #[test]
    fn mate_1ply_mode_distinguishes_boxed_near_and_safe_kings() {
        // 1. startpos: free_adj == 3 (4b/5b/6b) and no attacker in 5x5 -> None
        let startpos =
            Position::from_sfen("lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1")
                .unwrap();
        assert_eq!(mate_1ply_mode(&startpos), None);

        // 2. boxed king (free_adj <= 2) -> Some(true) (checks distant slider mates too)
        let boxed = Position::from_sfen("3lkl3/3ppp3/9/9/9/9/9/9/4K4 b R 1").unwrap();
        assert_eq!(mate_1ply_mode(&boxed), Some(true));

        // 3. open king (free_adj == 5) with Black Gold adjacent -> Some(false)
        let near_adj = Position::from_sfen("4k4/4G4/9/9/9/9/9/9/4K4 b - 1").unwrap();
        assert_eq!(mate_1ply_mode(&near_adj), Some(false));

        // 4. open king (free_adj == 5) with only passive Pawn at dist 2 and no hand -> None
        let far_pawn_no_hand = Position::from_sfen("4k4/9/4P4/9/9/9/9/9/4K4 b - 1").unwrap();
        assert_eq!(mate_1ply_mode(&far_pawn_no_hand), None);

        // 5. open king (free_adj == 5) with Pawn at dist 2 AND non-pawn piece in hand -> Some(false)
        let far_pawn_with_hand = Position::from_sfen("4k4/9/4P4/9/9/9/9/9/4K4 b G 1").unwrap();
        assert_eq!(mate_1ply_mode(&far_pawn_with_hand), Some(false));

        // 6. open king (free_adj == 5) with mobile non-pawn piece at dist 2 and no hand -> Some(false)
        let far_gold_no_hand = Position::from_sfen("4k4/9/4G4/9/9/9/9/9/4K4 b - 1").unwrap();
        assert_eq!(mate_1ply_mode(&far_gold_no_hand), Some(false));
    }

    #[test]
    fn lmp_move_limit_follows_simple_depth_quadratic_formula_within_bounds() {
        assert_eq!(lmp_move_limit(0), None);
        assert_eq!(lmp_move_limit(1), Some(4));
        assert_eq!(lmp_move_limit(2), Some(7));
        assert_eq!(lmp_move_limit(3), Some(12));
        for d in 4u8..=64 {
            assert_eq!(lmp_move_limit(d), None, "LMP must not apply at depth={d}");
        }
        assert!(lmp_move_limit(1).unwrap() < lmp_move_limit(2).unwrap());
        assert!(lmp_move_limit(2).unwrap() < lmp_move_limit(3).unwrap());
    }

    #[test]
    fn reverse_futility_pruning_enforces_non_pv_non_check_non_mate_and_margin() {
        // 正常発火（非PV・非王手・相手玉非入玉・非詰み域・depth=1,2）
        assert!(can_reverse_futility_prune(
            1,
            false,
            false,
            false,
            100,
            Some(220)
        ));
        assert!(!can_reverse_futility_prune(
            1,
            false,
            false,
            false,
            100,
            Some(219)
        ));
        assert!(can_reverse_futility_prune(
            2,
            false,
            false,
            false,
            100,
            Some(340)
        ));
        assert!(!can_reverse_futility_prune(
            2,
            false,
            false,
            false,
            100,
            Some(339)
        ));

        // PV ノード・王手・相手玉入玉済み・深さ外・static_eval なしでは発火しない
        assert!(!can_reverse_futility_prune(
            1,
            true,
            false,
            false,
            100,
            Some(500)
        ));
        assert!(!can_reverse_futility_prune(
            1,
            false,
            true,
            false,
            100,
            Some(500)
        ));
        assert!(!can_reverse_futility_prune(
            1,
            false,
            false,
            true,
            100,
            Some(500)
        ));
        assert!(!can_reverse_futility_prune(
            2,
            false,
            false,
            true,
            100,
            Some(800)
        ));
        assert!(!can_reverse_futility_prune(
            0,
            false,
            false,
            false,
            100,
            Some(500)
        ));
        assert!(!can_reverse_futility_prune(
            3,
            false,
            false,
            false,
            100,
            Some(500)
        ));
        assert!(!can_reverse_futility_prune(
            1, false, false, false, 100, None
        ));

        // 正負双方の詰みスコア域では発火しない（|beta| >= MATE_SCORE - 200）
        assert!(!can_reverse_futility_prune(
            1,
            false,
            false,
            false,
            NON_MATE_SCORE_BOUND,
            Some(MATE_SCORE)
        ));
        assert!(!can_reverse_futility_prune(
            1,
            false,
            false,
            false,
            -NON_MATE_SCORE_BOUND,
            Some(0)
        ));
        assert!(can_reverse_futility_prune(
            1,
            false,
            false,
            false,
            -(NON_MATE_SCORE_BOUND - 1),
            Some(0)
        ));
    }

    #[test]
    fn futility_pruning_node_enforces_non_pv_non_check_non_mate_and_depth_one() {
        assert!(can_futility_prune_node(
            1,
            false,
            false,
            false,
            100,
            Some(-80)
        ));
        assert!(!can_futility_prune_node(
            1,
            false,
            false,
            false,
            100,
            Some(-79)
        ));

        // PV・王手・自玉入玉済み・depth != 1・static_eval なし・正負詰み域では発火しない
        assert!(!can_futility_prune_node(
            1,
            true,
            false,
            false,
            100,
            Some(-500)
        ));
        assert!(!can_futility_prune_node(
            1,
            false,
            true,
            false,
            100,
            Some(-500)
        ));
        assert!(!can_futility_prune_node(
            1,
            false,
            false,
            true,
            100,
            Some(-500)
        ));
        assert!(!can_futility_prune_node(
            2,
            false,
            false,
            false,
            100,
            Some(-500)
        ));
        assert!(!can_futility_prune_node(1, false, false, false, 100, None));
        assert!(!can_futility_prune_node(
            1,
            false,
            false,
            false,
            NON_MATE_SCORE_BOUND,
            Some(0)
        ));
        assert!(!can_futility_prune_node(
            1,
            false,
            false,
            false,
            -NON_MATE_SCORE_BOUND,
            Some(-MATE_SCORE)
        ));
    }

    #[test]
    fn move_pruning_candidate_covers_see_futility_lmp_and_all_safety_guards() {
        // 1. Futility candidate at depth 1 (non-tactical, legal_move_count >= 1)
        let d1_futile = MovePruningNode::new(1, false, false, false, 100, Some(-100));
        assert!(d1_futile.is_non_check_prune_candidate(QUIET_NON_TACTICAL));
        // 自玉入玉済みなら Futility / LMP / SEE すべて抑止する
        let d1_entering = MovePruningNode::new(1, false, false, true, 100, Some(-100));
        assert!(!d1_entering.is_non_check_prune_candidate(QUIET_NON_TACTICAL));
        // legal_move_count == 0 は絶対に枝刈りしない（ステイルメイト誤判定防止）
        assert!(!d1_futile.is_non_check_prune_candidate(MovePruningInput {
            legal_move_count: 0,
            ..QUIET_NON_TACTICAL
        }));
        // 既探索手が全て詰まされ (best_score <= -NON_MATE_SCORE_BOUND) なら枝刈りしない
        assert!(!d1_futile.is_non_check_prune_candidate(MovePruningInput {
            best_score: -NON_MATE_SCORE_BOUND,
            ..QUIET_NON_TACTICAL
        }));
        // 戦術手（敵陣駒打ち等 is_tactical=true）は LMP しきい値未満では Futility 対象外
        assert!(!d1_futile.is_non_check_prune_candidate(MovePruningInput {
            is_tactical: true,
            ..QUIET_NON_TACTICAL
        }));

        // 2. LMP candidate at depths 1..=3 (is_quiet only, legal_move_count >= limit)
        for (depth, limit) in [(1u8, 4usize), (2, 7), (3, 12)] {
            // static_eval は Futility 非発火側（+500）にして LMP 単体を検証
            let node = MovePruningNode::new(depth, false, false, false, 0, Some(500));
            let at_limit = MovePruningInput {
                legal_move_count: limit,
                best_score: -10,
                ..QUIET_NON_TACTICAL
            };
            assert!(
                !node.is_non_check_prune_candidate(MovePruningInput {
                    legal_move_count: limit - 1,
                    ..at_limit
                }),
                "depth={depth}: move before LMP limit ({limit}) must not prune"
            );
            assert!(
                node.is_non_check_prune_candidate(at_limit),
                "depth={depth}: quiet move at LMP limit ({limit}) must prune"
            );
            // 敵陣駒打ち静手 (is_quiet=true, is_tactical=true) も LMP 対象
            assert!(
                node.is_non_check_prune_candidate(MovePruningInput {
                    is_tactical: true,
                    ..at_limit
                }),
                "depth={depth}: enemy-zone quiet drop must be LMP-eligible"
            );
            // 非静手（駒取り・成り）は LMP 対象外（SEE >= 0）
            assert!(!node.is_non_check_prune_candidate(MovePruningInput {
                is_capture: true,
                is_quiet: false,
                is_tactical: true,
                ..at_limit
            }));
            assert!(!node.is_non_check_prune_candidate(MovePruningInput {
                is_quiet: false,
                is_tactical: true,
                ..at_limit
            }));
            // PV ノード・王手中・自玉入玉済み・詰み窓では LMP 非発火
            let far_late = MovePruningInput {
                legal_move_count: limit + 10,
                ..at_limit
            };
            let pv_node = MovePruningNode::new(depth, true, false, false, 0, Some(500));
            assert!(!pv_node.is_non_check_prune_candidate(far_late));
            let chk_node = MovePruningNode::new(depth, false, true, false, 0, Some(500));
            assert!(!chk_node.is_non_check_prune_candidate(far_late));
            let entering_node = MovePruningNode::new(depth, false, false, true, 0, Some(500));
            assert!(!entering_node.is_non_check_prune_candidate(far_late));
            let mate_node =
                MovePruningNode::new(depth, false, false, false, NON_MATE_SCORE_BOUND, Some(500));
            assert!(!mate_node.is_non_check_prune_candidate(far_late));
        }

        // depth 4 以上では LMP 発火しない
        let d4_node = MovePruningNode::new(4, false, false, false, 0, Some(500));
        assert!(!d4_node.is_non_check_prune_candidate(MovePruningInput {
            legal_move_count: 50,
            ..QUIET_NON_TACTICAL
        }));

        // 3. SEE Pruning candidate at depth 1..=2 (is_capture, see < -(depth * 120), non-PV/non-check/non-entering/non-mate)
        let bad_capture = MovePruningInput {
            legal_move_count: 1,
            best_score: -10,
            is_capture: true,
            is_quiet: false,
            is_tactical: true,
            see: -500,
        };
        let d2_node = MovePruningNode::new(2, false, false, false, 0, Some(500));
        assert!(d2_node.is_non_check_prune_candidate(MovePruningInput {
            see: -241,
            ..bad_capture
        }));
        assert!(!d2_node.is_non_check_prune_candidate(MovePruningInput {
            see: -240,
            ..bad_capture
        }));
        assert!(!d2_node.is_non_check_prune_candidate(MovePruningInput {
            legal_move_count: 0,
            ..bad_capture
        }));
        assert!(!d2_node.is_non_check_prune_candidate(MovePruningInput {
            best_score: -NON_MATE_SCORE_BOUND,
            ..bad_capture
        }));
        let d0_node = MovePruningNode::new(0, false, false, false, 0, Some(500));
        assert!(!d0_node.is_non_check_prune_candidate(bad_capture));
        let d2_pv = MovePruningNode::new(2, true, false, false, 0, Some(500));
        assert!(!d2_pv.is_non_check_prune_candidate(bad_capture));
        let d2_entering = MovePruningNode::new(2, false, false, true, 0, Some(500));
        assert!(!d2_entering.is_non_check_prune_candidate(bad_capture));
        let d2_mate =
            MovePruningNode::new(2, false, false, false, -NON_MATE_SCORE_BOUND, Some(500));
        assert!(!d2_mate.is_non_check_prune_candidate(bad_capture));
        let d3_node = MovePruningNode::new(3, false, false, false, 0, Some(500));
        assert!(!d3_node.is_non_check_prune_candidate(bad_capture));
    }

    #[test]
    fn king_entering_zone_and_border_helpers_handle_black_white_drops_and_missing_king() {
        // Black King on 5d (rank 4 = border), White King on 5f (rank 6 = border)
        let pos_b = Position::from_sfen("9/9/9/4K4/9/4k4/9/9/9 b P 1").unwrap();
        assert!(is_king_at_enemy_zone_border(&pos_b, Color::Black));
        assert!(is_king_at_enemy_zone_border(&pos_b, Color::White));
        assert!(is_king_entering_enemy_zone(
            &pos_b,
            Move::from_usi("5d5c").unwrap()
        ));
        assert!(!is_king_entering_enemy_zone(
            &pos_b,
            Move::from_usi("5d4d").unwrap()
        ));
        assert!(!is_king_entering_enemy_zone(
            &pos_b,
            Move::from_usi("P*5c").unwrap()
        ));

        // White side to move: 5f5g enters White enemy zone (rank 7), 5f5e does not
        let pos_w = Position::from_sfen("9/9/9/4K4/9/4k4/9/9/9 w p 1").unwrap();
        assert!(is_king_entering_enemy_zone(
            &pos_w,
            Move::from_usi("5f5g").unwrap()
        ));
        assert!(!is_king_entering_enemy_zone(
            &pos_w,
            Move::from_usi("5f5e").unwrap()
        ));

        // Missing-king malformed SFEN fails closed even on drops into the enemy zone
        let no_king = Position::from_sfen("9/9/9/9/9/9/9/9/4k4 b P 1").unwrap();
        assert!(!is_king_at_enemy_zone_border(&no_king, Color::Black));
        assert!(!is_king_entering_enemy_zone(
            &no_king,
            Move::from_usi("P*5c").unwrap()
        ));
    }

    #[test]
    fn may_give_check_has_zero_false_negatives_across_diverse_positions() {
        use crate::movegen::MoveGenerator;

        let sfens = [
            // 先手番・全 7 駒種の持ち駒あり（全駒枚数・非王手とも合法到達）
            "l2gk2nl/9/p2pppp2/9/9/9/PP2PP2P/9/L2GK2NL b RBGSNLP 1",
            // 後手番・全 7 駒種の持ち駒あり
            "l2gk2nl/9/p2pppp2/9/9/9/PP2PP2P/9/L2GK2NL w rbgsnlp 2",
            // 直接王手＋開き王手（飛車・角・香・桂・馬・竜）混在局面（先手番）
            "4k4/9/4N4/2+B1S4/4R4/9/3+R5/9/4K4 b GSNLP 1",
            // 直接王手＋開き王手混在局面（後手番）
            "4k4/9/3+r5/9/4r4/2+b1s4/4n4/9/4K4 w gsnlp 1",
        ];

        let mut total_non_checks = 0usize;
        let mut rejected_non_checks = 0usize;
        let mut total_checks = 0usize;

        for sfen in sfens {
            let mut pos = Position::from_sfen(sfen).unwrap();
            assert!(
                !pos.is_in_check(crate::types::Color::Black)
                    && !pos.is_in_check(crate::types::Color::White),
                "fixture '{sfen}' must not start with either king in check"
            );
            let moves = MoveGenerator::generate_pseudo_legal_moves(&pos);
            for mv in moves {
                let predicted = may_give_check(&pos, mv);
                pos.do_move(mv);
                let actual = pos.is_in_check(pos.side_to_move);
                pos.undo_move();
                if actual {
                    total_checks += 1;
                    assert!(
                        predicted,
                        "may_give_check FALSE NEGATIVE on sfen='{sfen}' move={}",
                        mv.to_usi()
                    );
                } else {
                    total_non_checks += 1;
                    if !predicted {
                        rejected_non_checks += 1;
                    }
                }
            }
        }

        assert!(total_checks > 50, "fixture must cover many checking moves");
        assert!(
            rejected_non_checks * 100 / total_non_checks >= 70,
            "may_give_check should reject >= 70% of non-checking moves (rejected {rejected_non_checks}/{total_non_checks})"
        );
    }

    #[test]
    fn nmp_reduction_and_child_depth_depend_only_on_depth() {
        assert_eq!(NMP_MIN_DEPTH, 3);
        // R = 3 + depth / 6, child_depth = depth.saturating_sub(1 + R)
        assert_eq!(nmp_reduction(3), 3);
        assert_eq!(nmp_child_depth(3), 0);
        assert_eq!(nmp_reduction(4), 3);
        assert_eq!(nmp_child_depth(4), 0);
        assert_eq!(nmp_reduction(5), 3);
        assert_eq!(nmp_child_depth(5), 1);
        assert_eq!(nmp_reduction(6), 4);
        assert_eq!(nmp_child_depth(6), 1);
        assert_eq!(nmp_reduction(7), 4);
        assert_eq!(nmp_child_depth(7), 2);
        assert_eq!(nmp_reduction(11), 4);
        assert_eq!(nmp_child_depth(11), 6);
        assert_eq!(nmp_reduction(12), 5);
        assert_eq!(nmp_child_depth(12), 6);
        assert_eq!(nmp_reduction(18), 6);
        assert_eq!(nmp_child_depth(18), 11);
        // u8::MAX must not overflow
        assert_eq!(nmp_reduction(u8::MAX), 45);
        assert_eq!(nmp_child_depth(u8::MAX), 209);
    }

    #[test]
    fn refine_eval_with_tt_applies_exact_lower_and_upper_bounds_only_when_tighter() {
        use super::super::tt::NodeType;

        // No TT entry keeps raw static_eval
        assert_eq!(refine_eval_with_tt(120, None), 120);

        // Exact replaces static_eval in either direction
        assert_eq!(refine_eval_with_tt(120, Some((NodeType::Exact, 250))), 250);
        assert_eq!(refine_eval_with_tt(120, Some((NodeType::Exact, -80))), -80);

        // LowerBound raises eval only if tt_score > static_eval
        assert_eq!(
            refine_eval_with_tt(120, Some((NodeType::LowerBound, 200))),
            200
        );
        assert_eq!(
            refine_eval_with_tt(120, Some((NodeType::LowerBound, 120))),
            120
        );
        assert_eq!(
            refine_eval_with_tt(120, Some((NodeType::LowerBound, 50))),
            120
        );

        // UpperBound lowers eval only if tt_score < static_eval
        assert_eq!(
            refine_eval_with_tt(120, Some((NodeType::UpperBound, 50))),
            50
        );
        assert_eq!(
            refine_eval_with_tt(120, Some((NodeType::UpperBound, 120))),
            120
        );
        assert_eq!(
            refine_eval_with_tt(120, Some((NodeType::UpperBound, 300))),
            120
        );
    }

    #[test]
    fn can_null_move_prune_enforces_universal_structural_guards_and_false_mate_clamp() {
        let base = NmpInput {
            allow_null: true,
            is_pv: false,
            in_check: false,
            opp_entering_king_threat: false,
            depth: 3,
            ply: 1,
            beta: 100,
            refined_eval: Some(200),
        };

        // Normal firing: allow_null, !is_pv, !in_check, !opp_entering_king_threat, depth >= 3, ply > 0, non-mate beta, refined_eval >= beta
        assert!(can_null_move_prune(NmpInput {
            refined_eval: Some(100),
            ..base
        }));
        assert!(can_null_move_prune(NmpInput {
            depth: 6,
            ply: 4,
            refined_eval: Some(250),
            ..base
        }));

        // Boundary failures on each individual guard
        assert!(!can_null_move_prune(NmpInput {
            allow_null: false,
            ..base
        }));
        assert!(!can_null_move_prune(NmpInput {
            is_pv: true,
            ..base
        }));
        assert!(!can_null_move_prune(NmpInput {
            in_check: true,
            ..base
        }));
        assert!(!can_null_move_prune(NmpInput {
            opp_entering_king_threat: true,
            ..base
        }));
        assert!(!can_null_move_prune(NmpInput { depth: 2, ..base }));
        assert!(!can_null_move_prune(NmpInput { ply: 0, ..base }));
        assert!(!can_null_move_prune(NmpInput {
            refined_eval: Some(99),
            ..base
        }));
        assert!(!can_null_move_prune(NmpInput {
            refined_eval: None,
            ..base
        }));

        // Positive and negative mate-score beta boundaries
        assert!(!can_null_move_prune(NmpInput {
            beta: NON_MATE_SCORE_BOUND,
            refined_eval: Some(MATE_SCORE),
            ..base
        }));
        assert!(!can_null_move_prune(NmpInput {
            beta: -NON_MATE_SCORE_BOUND,
            refined_eval: Some(0),
            ..base
        }));
        assert!(can_null_move_prune(NmpInput {
            beta: NON_MATE_SCORE_BOUND - 1,
            refined_eval: Some(NON_MATE_SCORE_BOUND - 1),
            ..base
        }));
        assert!(can_null_move_prune(NmpInput {
            beta: -(NON_MATE_SCORE_BOUND - 1),
            refined_eval: Some(-(NON_MATE_SCORE_BOUND - 1)),
            ..base
        }));

        // Fail-hard beta clamp suppresses false mate scores returned by null-move search
        assert_eq!(nmp_cutoff_score(99, 100), None);
        assert_eq!(nmp_cutoff_score(100, 100), Some(100));
        assert_eq!(nmp_cutoff_score(500, 100), Some(100));
        assert_eq!(nmp_cutoff_score(MATE_SCORE - 3, 100), Some(100));
    }
}
