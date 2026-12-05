use crate::board::Position;
use crate::types::Move;

pub const TT_MOVE_BONUS: i32 = 1_000_000;
pub const GOOD_CAPTURE_BONUS: i32 = 100_000;
pub const BAD_CAPTURE_PENALTY: i32 = -50_000;
pub const PROMOTION_BONUS: i32 = 40_000;
pub const KILLER_1_BONUS: i32 = 30_000;
pub const KILLER_2_BONUS: i32 = 25_000;
pub const COUNTER_MOVE_BONUS: i32 = 20_000;
pub const HISTORY_MAX: i32 = 16_384;
pub const HISTORY_MAX_BONUS: i32 = HISTORY_MAX;
pub const ENEMY_ZONE_DROP_BONUS: i32 = 1_000;

/// 盤上移動元 (`0..81`) ＋ 持ち駒打ち 7 駒種 (`81..88`) の統合起点インデックス数
pub const FROM_OR_DROP_COUNT: usize = 88;
/// 先後分離・盤上移動＆駒打ち統合 History テーブル（`[Color][FromOrDrop][To]`）
pub type HistoryTable = [[[i16; 81]; FROM_OR_DROP_COUNT]; 2];
/// 先後分離・盤上移動＆駒打ち統合 Countermove テーブル（`[Color][FromOrDrop][To]`, `Move::as_u16()`, `0` = 未設定）
pub type CounterMoveTable = [[[u16; 81]; FROM_OR_DROP_COUNT]; 2];

const HISTORY_DELTA_MAX: i32 = 2_048;

/// 指し手の起点インデックスを `0..88` へ写像する（盤上移動 `0..81`、持ち駒打ち `81..88`）
#[inline(always)]
pub fn move_from_or_drop_index(mv: Move) -> Option<usize> {
    if let Some(from_sq) = mv.from() {
        Some(from_sq.index())
    } else if let Some(drop_pt) = mv.drop_piece() {
        drop_pt.hand_index().map(|idx| 81 + idx)
    } else {
        None
    }
}

/// 探索深さに応じた History ボーナス（飽和上限付き）
#[inline(always)]
pub fn history_bonus(depth: u8) -> i32 {
    let d = depth as i32;
    (32 * d * d).min(HISTORY_DELTA_MAX)
}

/// Stockfish 式 Gravity 飽和更新（オーバーフローせず `[-HISTORY_MAX, +HISTORY_MAX]` に収束）
#[inline(always)]
pub fn apply_history_gravity(entry: &mut i16, delta: i32) {
    let clamped_delta = delta.clamp(-HISTORY_MAX, HISTORY_MAX);
    let current = i32::from(*entry);
    let next = current + clamped_delta - (current * clamped_delta.abs()) / HISTORY_MAX;
    *entry = next.clamp(-HISTORY_MAX, HISTORY_MAX) as i16;
}

/// オーダリング評価値およびキャッシュ済み SEE 値を持つ指し手エントリ
#[derive(Clone, Copy)]
pub struct ScoredMove {
    pub mv: Move,
    pub score: i32,
    pub see: i32,
}

pub struct MoveOrderer;

impl MoveOrderer {
    /// 通常探索用の指し手を再利用バッファ `out` へスコアリング格納（SEE は 1 回だけ計算してキャッシュ）
    pub fn score_into(
        raw_moves: &[Move],
        out: &mut Vec<ScoredMove>,
        pos: &Position,
        tt_move: Option<Move>,
        killer_moves: &[Option<Move>; 2],
        counter_move: Option<Move>,
        history: Option<&HistoryTable>,
    ) {
        out.clear();
        let color_hist = history.map(|h| &h[pos.side_to_move.index()]);
        for &mv in raw_moves {
            let (score, see) =
                Self::score_move(mv, pos, tt_move, killer_moves, counter_move, color_hist);
            out.push(ScoredMove { mv, score, see });
        }
    }

    /// 静止探索の戦術手（駒取り・成り）専用スコアリング
    /// `score < 0` は常に `SEE < 0` の損な駒取りであることを保証する。
    pub fn score_tactical_into(raw_moves: &[Move], out: &mut Vec<ScoredMove>, pos: &Position) {
        out.clear();
        for &mv in raw_moves {
            let (score, see) = Self::score_tactical_move(mv, pos);
            out.push(ScoredMove { mv, score, see });
        }
    }

    /// `buf[start_idx..]` から最大スコアの手を 1 つ選択して `start_idx` と交換し返却 (`O(remaining)`)
    #[inline]
    pub fn pick_best(buf: &mut [ScoredMove], start_idx: usize) -> ScoredMove {
        let mut best_idx = start_idx;
        let mut best_score = buf[best_idx].score;
        for (j, item) in buf.iter().enumerate().skip(start_idx + 1) {
            if item.score > best_score {
                best_score = item.score;
                best_idx = j;
            }
        }
        if best_idx != start_idx {
            buf.swap(start_idx, best_idx);
        }
        buf[start_idx]
    }

    /// ルート局面などスライス全体をソートする用途向け
    pub fn order_moves(
        moves: &mut [Move],
        pos: &Position,
        tt_move: Option<Move>,
        killer_moves: &[Option<Move>; 2],
        counter_move: Option<Move>,
        history: Option<&HistoryTable>,
    ) {
        let color_hist = history.map(|h| &h[pos.side_to_move.index()]);
        let mut scores: Vec<i32> = moves
            .iter()
            .map(|&mv| Self::score_move(mv, pos, tt_move, killer_moves, counter_move, color_hist).0)
            .collect();

        for i in 0..moves.len() {
            let mut best_idx = i;
            for j in (i + 1)..moves.len() {
                if scores[j] > scores[best_idx] {
                    best_idx = j;
                }
            }
            if best_idx != i {
                moves.swap(i, best_idx);
                scores.swap(i, best_idx);
            }
        }
    }

    /// 駒取り手の SEE + MVV-LVA 共通スコアリング（`(score_delta, see_val)` を返却）
    #[inline]
    fn score_capture(pos: &Position, mv: Move) -> Option<(i32, i32)> {
        let target_p = pos.board[mv.to().index()]?;
        let see_val = super::see::SEE::evaluate(pos, mv);
        let score = if see_val >= 0 {
            let victim_val = target_p.piece_type.base_value();
            let attacker_val = mv
                .from()
                .and_then(|from_sq| pos.board[from_sq.index()])
                .map(|p| p.piece_type.base_value())
                .unwrap_or(100);
            GOOD_CAPTURE_BONUS + see_val + (victim_val * 10 - attacker_val)
        } else {
            BAD_CAPTURE_PENALTY + see_val
        };
        Some((score, see_val))
    }

    /// 戦術手（駒取り・成り）の共通スコアリング（静手なら `None`）
    /// `SEE < 0` の悪い駒取りには `PROMOTION_BONUS` を加算せず常に負スコア（静手帯より下）を維持する。
    #[inline]
    fn score_tactical_only(mv: Move, pos: &Position) -> Option<(i32, i32)> {
        if let Some((cap_score, see_val)) = Self::score_capture(pos, mv) {
            let score = if see_val >= 0 && mv.is_promote() {
                cap_score + PROMOTION_BONUS
            } else {
                cap_score
            };
            Some((score, see_val))
        } else if mv.is_promote() {
            Some((PROMOTION_BONUS, super::see::PROMOTION_SEE_VALUE))
        } else {
            None
        }
    }

    #[inline]
    fn score_tactical_move(mv: Move, pos: &Position) -> (i32, i32) {
        Self::score_tactical_only(mv, pos).unwrap_or((0, 0))
    }

    #[inline]
    fn score_move(
        mv: Move,
        pos: &Position,
        tt_move: Option<Move>,
        killer_moves: &[Option<Move>; 2],
        counter_move: Option<Move>,
        color_hist: Option<&[[i16; 81]; FROM_OR_DROP_COUNT]>,
    ) -> (i32, i32) {
        // 1. 置換表の最善手
        if Some(mv) == tt_move {
            return (TT_MOVE_BONUS, 0);
        }

        // 2-3. 駒取り (SEE + MVV-LVA) および非捕獲の成り手
        if let Some(tactical) = Self::score_tactical_only(mv, pos) {
            return tactical;
        }

        // 4. キラー手（非捕獲・非成りの静手: 駒打ち含む）
        if killer_moves[0] == Some(mv) {
            return (KILLER_1_BONUS, 0);
        }
        if killer_moves[1] == Some(mv) {
            return (KILLER_2_BONUS, 0);
        }

        // 5. 応手 (Countermove Heuristic: 駒打ち含む)
        if counter_move == Some(mv) {
            return (COUNTER_MOVE_BONUS, 0);
        }

        // 6. 静手 History（先後分離・盤上移動 0..81 ＋ 持ち駒打ち 81..88）
        let mut score = 0;
        let to_sq = mv.to();
        if let Some(hist) = color_hist
            && let Some(from_idx) = move_from_or_drop_index(mv)
        {
            let h_val = i32::from(hist[from_idx][to_sq.index()]);
            score += h_val.clamp(-HISTORY_MAX_BONUS, HISTORY_MAX_BONUS);
        }

        // 7. 駒打ちの敵陣ボーナス（Countermove 未満の静手帯を維持）
        if mv.is_drop() && to_sq.is_promoted_zone(pos.side_to_move) {
            score += ENEMY_ZONE_DROP_BONUS;
        }

        (score, 0)
    }
}
