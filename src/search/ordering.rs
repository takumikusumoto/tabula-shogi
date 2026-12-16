use crate::board::Position;
use crate::movegen::MoveGenerator;
use crate::types::{Move, Square};

pub const TT_MOVE_BONUS: i32 = 1_000_000;
pub const GOOD_CAPTURE_BONUS: i32 = 100_000;
pub const BAD_CAPTURE_PENALTY: i32 = -50_000;
pub const PROMOTION_BONUS: i32 = 40_000;
pub const KILLER_1_BONUS: i32 = 30_000;
pub const KILLER_2_BONUS: i32 = 25_000;
pub const COUNTER_MOVE_BONUS: i32 = 20_000;
pub const HISTORY_MAX: i32 = 16_384;
pub const HISTORY_MAX_BONUS: i32 = HISTORY_MAX;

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
            Some((PROMOTION_BONUS, 0))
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
        (Self::score_quiet(mv, color_hist), 0)
    }

    #[inline(always)]
    fn score_quiet(mv: Move, color_hist: Option<&[[i16; 81]; FROM_OR_DROP_COUNT]>) -> i32 {
        if let Some(hist) = color_hist
            && let Some(from_idx) = move_from_or_drop_index(mv)
        {
            let h_val = i32::from(hist[from_idx][mv.to().index()]);
            return h_val.clamp(-HISTORY_MAX_BONUS, HISTORY_MAX_BONUS);
        }
        0
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MovePickerStage {
    TtMove,
    GenerateTacticals,
    GoodTacticals,
    KillersAndCounter,
    GenerateQuiets,
    Quiets,
    BadCaptures,
    Done,
}

/// ply ごとに再利用する指し手生成・スコアリング用ヒープバッファ群
#[derive(Default)]
pub struct PlyMoveScratch {
    pub raw: Vec<Move>,
    pub scored: Vec<ScoredMove>,
    pub bad_captures: Vec<ScoredMove>,
}

impl PlyMoveScratch {
    /// 内部 `Vec` が保持するヒープ確保済みバイト数（メモリ予算監査用）
    pub fn heap_bytes(&self) -> usize {
        self.raw.capacity() * std::mem::size_of::<Move>()
            + (self.scored.capacity() + self.bad_captures.capacity())
                * std::mem::size_of::<ScoredMove>()
    }
}

/// `negamax` 用の 5 段階 Staged Move Generator:
/// (1) 検証済み TT 手 → (2) 戦術手（良い捕獲 `SEE >= 0`・非捕獲成り、悪い捕獲 `SEE < 0` は退避）
/// → (3) 検証済み静手キラー・応手 → (4) History 評価済み静手（重複排除）→ (5) 退避済み悪い捕獲
pub struct MovePicker {
    stage: MovePickerStage,
    tt_move: Option<Move>,
    killers: [Option<Move>; 2],
    counter_move: Option<Move>,
    refutation_idx: u8,
    cur_idx: u16,
    end_idx: u16,
    bad_cap_idx: u16,
    bad_cap_end: u16,
}

const _: () = assert!(
    std::mem::size_of::<MovePicker>() <= 64,
    "MovePicker must remain compact on the recursive negamax stack"
);

impl MovePicker {
    #[inline]
    pub fn new(
        tt_move: Option<Move>,
        killers: [Option<Move>; 2],
        counter_move: Option<Move>,
    ) -> Self {
        Self {
            stage: if tt_move.is_some() {
                MovePickerStage::TtMove
            } else {
                MovePickerStage::GenerateTacticals
            },
            tt_move,
            killers,
            counter_move,
            refutation_idx: 0,
            cur_idx: 0,
            end_idx: 0,
            bad_cap_idx: 0,
            bad_cap_end: 0,
        }
    }

    #[inline]
    pub fn next(
        &mut self,
        pos: &Position,
        history: Option<&HistoryTable>,
        scratch: &mut PlyMoveScratch,
    ) -> Option<ScoredMove> {
        loop {
            match self.stage {
                MovePickerStage::TtMove => {
                    self.stage = MovePickerStage::GenerateTacticals;
                    if let Some(mv) = self.tt_move {
                        if MoveGenerator::is_pseudo_legal(pos, mv) {
                            return Some(ScoredMove {
                                mv,
                                score: TT_MOVE_BONUS,
                                see: 0,
                            });
                        }
                        self.tt_move = None;
                    }
                }
                MovePickerStage::GenerateTacticals => {
                    self.generate_and_score_tacticals(pos, scratch);
                    self.stage = MovePickerStage::GoodTacticals;
                }
                MovePickerStage::GoodTacticals => {
                    let idx = usize::from(self.cur_idx);
                    if idx < usize::from(self.end_idx) {
                        self.cur_idx += 1;
                        return Some(MoveOrderer::pick_best(&mut scratch.scored, idx));
                    }
                    self.stage = MovePickerStage::KillersAndCounter;
                }
                MovePickerStage::KillersAndCounter => {
                    while self.refutation_idx < 3 {
                        let slot = self.refutation_idx;
                        self.refutation_idx += 1;
                        let (candidate, bonus) = match slot {
                            0 => (self.killers[0], KILLER_1_BONUS),
                            1 => (self.killers[1], KILLER_2_BONUS),
                            _ => (self.counter_move, COUNTER_MOVE_BONUS),
                        };

                        let Some(mv) = candidate else {
                            continue;
                        };
                        if Some(mv) == self.tt_move {
                            continue;
                        }
                        if slot >= 1 && Some(mv) == self.killers[0] {
                            continue;
                        }
                        if slot >= 2 && Some(mv) == self.killers[1] {
                            continue;
                        }
                        // 静手帯専用: 捕獲・成りは Stage 2 / Stage 5 で処理されるため除外
                        if mv.is_promote()
                            || mv.to().index() >= Square::NUM_SQUARES
                            || pos.board[mv.to().index()].is_some()
                        {
                            continue;
                        }
                        if MoveGenerator::is_pseudo_legal(pos, mv) {
                            return Some(ScoredMove {
                                mv,
                                score: bonus,
                                see: 0,
                            });
                        }
                    }
                    self.stage = MovePickerStage::GenerateQuiets;
                }
                MovePickerStage::GenerateQuiets => {
                    self.generate_and_score_quiets(pos, history, scratch);
                    self.stage = MovePickerStage::Quiets;
                }
                MovePickerStage::Quiets => {
                    let idx = usize::from(self.cur_idx);
                    if idx < usize::from(self.end_idx) {
                        self.cur_idx += 1;
                        return Some(MoveOrderer::pick_best(&mut scratch.scored, idx));
                    }
                    self.stage = MovePickerStage::BadCaptures;
                }
                MovePickerStage::BadCaptures => {
                    let idx = usize::from(self.bad_cap_idx);
                    if idx < usize::from(self.bad_cap_end) {
                        self.bad_cap_idx += 1;
                        return Some(MoveOrderer::pick_best(&mut scratch.bad_captures, idx));
                    }
                    self.stage = MovePickerStage::Done;
                }
                MovePickerStage::Done => return None,
            }
        }
    }

    #[inline(never)]
    fn generate_and_score_tacticals(&mut self, pos: &Position, scratch: &mut PlyMoveScratch) {
        MoveGenerator::generate_tactical_pseudo_legal_moves_into(pos, &mut scratch.raw);
        scratch.scored.clear();
        scratch.bad_captures.clear();
        for &mv in &scratch.raw {
            if Some(mv) == self.tt_move {
                continue;
            }
            if let Some((score, see)) = MoveOrderer::score_tactical_only(mv, pos) {
                let entry = ScoredMove { mv, score, see };
                if see >= 0 {
                    scratch.scored.push(entry);
                } else {
                    scratch.bad_captures.push(entry);
                }
            } else {
                debug_assert!(false, "tactical generator produced non-tactical move");
            }
        }
        debug_assert!(scratch.scored.len() <= u16::MAX as usize);
        debug_assert!(scratch.bad_captures.len() <= u16::MAX as usize);
        self.cur_idx = 0;
        self.end_idx = scratch.scored.len() as u16;
        self.bad_cap_idx = 0;
        self.bad_cap_end = scratch.bad_captures.len() as u16;
    }

    #[inline(never)]
    fn generate_and_score_quiets(
        &mut self,
        pos: &Position,
        history: Option<&HistoryTable>,
        scratch: &mut PlyMoveScratch,
    ) {
        MoveGenerator::generate_quiet_pseudo_legal_moves_into(pos, &mut scratch.raw);
        scratch.scored.clear();
        let us = pos.side_to_move;
        let color_hist = history.map(|h| &h[us.index()]);
        for &mv in &scratch.raw {
            if Some(mv) == self.tt_move
                || Some(mv) == self.killers[0]
                || Some(mv) == self.killers[1]
                || Some(mv) == self.counter_move
            {
                continue;
            }
            let score = MoveOrderer::score_quiet(mv, color_hist);
            scratch.scored.push(ScoredMove { mv, score, see: 0 });
        }
        debug_assert!(scratch.scored.len() <= u16::MAX as usize);
        self.cur_idx = 0;
        self.end_idx = scratch.scored.len() as u16;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::movegen::MoveGenerator;
    use crate::search::see::SEE;
    use crate::types::Color;

    fn collect_all(
        pos: &Position,
        tt_move: Option<Move>,
        killers: [Option<Move>; 2],
        counter_move: Option<Move>,
        history: Option<&HistoryTable>,
    ) -> Vec<ScoredMove> {
        let mut picker = MovePicker::new(tt_move, killers, counter_move);
        let mut scratch = PlyMoveScratch::default();
        let mut out = Vec::new();
        while let Some(item) = picker.next(pos, history, &mut scratch) {
            out.push(item);
        }
        out
    }

    #[test]
    fn move_picker_preserves_five_stage_priority_bands_and_cached_see() {
        // Legally reachable Black-to-move position with:
        // - Good capture: 2g2c+ (Rook takes undefended pawn 2c, SEE >= 0)
        // - Bad capture: 5e5c (Rook takes pawn 5c defended by Gold 4b & Silver 6b, SEE < 0)
        // - Non-capture promotion: 8d8c+ (Pawn advances into enemy zone on empty square)
        // - Quiet moves & hand drops (including enemy-zone drop G*1c)
        let sfen = "4k4/3g1s3/4p2p1/1P7/4R4/9/7R1/9/4K4 b G 1";
        let pos = Position::from_sfen(sfen).unwrap();
        assert!(!pos.is_in_check(Color::Black) && !pos.is_in_check(Color::White));

        let tt_mv = Move::from_usi("5i4i").unwrap();
        let good_cap = Move::from_usi("2g2c+").unwrap();
        let bad_cap = Move::from_usi("5e5c").unwrap();
        let non_cap_prom = Move::from_usi("8d8c+").unwrap();
        let killer_1 = Move::from_usi("5i6i").unwrap();
        let killer_2 = Move::from_usi("G*9e").unwrap();
        let counter_mv = Move::from_usi("5i4h").unwrap();
        let hi_hist_quiet = Move::from_usi("5i6h").unwrap();
        let enemy_drop = Move::from_usi("G*1c").unwrap();

        assert!(SEE::evaluate(&pos, good_cap) >= 0);
        assert!(SEE::evaluate(&pos, bad_cap) < 0);

        let mut hist: HistoryTable = [[[0; 81]; FROM_OR_DROP_COUNT]; 2];
        let hi_idx = move_from_or_drop_index(hi_hist_quiet).unwrap();
        hist[Color::Black.index()][hi_idx][hi_hist_quiet.to().index()] = 5_000;

        let picked = collect_all(
            &pos,
            Some(tt_mv),
            [Some(killer_1), Some(killer_2)],
            Some(counter_mv),
            Some(&hist),
        );

        let pos_of = |mv: Move| {
            picked
                .iter()
                .position(|s| s.mv == mv)
                .unwrap_or_else(|| panic!("move {} missing from MovePicker output", mv.to_usi()))
        };

        // Stage 1: TT move is strictly first
        assert_eq!(picked[0].mv, tt_mv);
        assert_eq!(picked[0].score, TT_MOVE_BONUS);

        // Stage 2: good capture before non-capture promotion, both before killers
        let idx_good = pos_of(good_cap);
        let idx_prom = pos_of(non_cap_prom);
        let idx_k1 = pos_of(killer_1);
        let idx_k2 = pos_of(killer_2);
        let idx_cm = pos_of(counter_mv);
        let idx_hist = pos_of(hi_hist_quiet);
        let idx_edrop = pos_of(enemy_drop);
        let idx_bad = pos_of(bad_cap);

        assert!(0 < idx_good && idx_good < idx_prom);
        assert!(idx_prom < idx_k1);
        assert_eq!(idx_k1 + 1, idx_k2);
        assert_eq!(idx_k2 + 1, idx_cm);
        assert!(idx_cm < idx_hist);
        assert!(idx_hist < idx_edrop);
        assert!(idx_edrop < idx_bad);
        assert_eq!(
            picked[idx_edrop].score, 0,
            "enemy-zone quiet drop must be ordered purely by History without static drop bonus"
        );

        // Cached SEE matches SEE::evaluate for captures and 0 for non-capture promotions
        assert_eq!(picked[idx_good].see, SEE::evaluate(&pos, good_cap));
        assert_eq!(picked[idx_prom].see, 0);
        assert_eq!(picked[idx_bad].see, SEE::evaluate(&pos, bad_cap));
        assert!(picked[idx_bad].score < BAD_CAPTURE_PENALTY);
    }

    #[test]
    fn move_picker_deduplicates_rejects_invalid_and_matches_full_pseudo_legal_multiset() {
        let sfens = [
            "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1",
            "lnsg3nl/1r2gk1b1/p2pppp2/2p3s1p/1p5P1/2P3P2/PP1SPPN1P/1BG1K2R1/LNS2G2L b Pp 35",
            "4k4/3g1s3/4p2p1/1P7/4R4/9/7R1/9/4K4 b G 1",
            "4k4/4r4/9/2b6/4G4/4K4/9/9/9 b PGS 1",
            "4k4/9/4g4/7B1/4R4/9/2n6/1p5l1/4K4 w nlp 1",
        ];

        let bogus_tt = Move::from_usi("1a9i+").unwrap();
        let bogus_drop = Move::from_usi("R*5e").unwrap();

        for sfen in sfens {
            let pos = Position::from_sfen(sfen).unwrap();
            let mut expected: Vec<String> = MoveGenerator::generate_pseudo_legal_moves(&pos)
                .into_iter()
                .map(|m| m.to_usi())
                .collect();
            expected.sort();

            let all_moves = MoveGenerator::generate_pseudo_legal_moves(&pos);
            let sample_tactical = all_moves
                .iter()
                .copied()
                .find(|m| pos.board[m.to().index()].is_some() || m.is_promote());
            let sample_quiet_1 = all_moves
                .iter()
                .copied()
                .find(|m| pos.board[m.to().index()].is_none() && !m.is_promote());
            let sample_quiet_2 = all_moves
                .iter()
                .copied()
                .filter(|m| pos.board[m.to().index()].is_none() && !m.is_promote())
                .nth(1);

            // Test multiple tricky combinations:
            // (a) bogus TT + capturing killer + duplicate killer/counter
            // (b) quiet TT duplicating killer_1 + bogus counter
            // (c) tactical TT + valid killers + valid counter
            let cases = [
                (
                    Some(bogus_tt),
                    [sample_tactical, sample_quiet_1],
                    sample_quiet_1,
                ),
                (
                    sample_quiet_1,
                    [sample_quiet_1, sample_quiet_1],
                    Some(bogus_drop),
                ),
                (
                    sample_tactical,
                    [sample_quiet_1, sample_quiet_2],
                    sample_quiet_2,
                ),
                (None, [None, None], None),
            ];

            for (tt, killers, counter) in cases {
                let picked = collect_all(&pos, tt, killers, counter, None);
                let mut actual: Vec<String> = picked.iter().map(|s| s.mv.to_usi()).collect();
                actual.sort();
                assert_eq!(
                    actual, expected,
                    "MovePicker exhausted output must match full pseudo-legal multiset (tt={tt:?}, killers={killers:?}, counter={counter:?}) on SFEN: {sfen}"
                );
            }
        }
    }

    #[test]
    fn move_picker_defers_movegen_until_required_stage() {
        let pos = Position::from_sfen("4k4/9/9/9/9/9/9/9/4K4 b G 1").unwrap();
        let tt_mv = Move::from_usi("5i4i").unwrap();
        let k1 = Move::from_usi("5i6i").unwrap();

        let mut picker = MovePicker::new(Some(tt_mv), [Some(k1), None], None);
        let mut scratch = PlyMoveScratch::default();

        // Stage 1: TT move yields without touching movegen buffers
        let first = picker.next(&pos, None, &mut scratch).unwrap();
        assert_eq!(first.mv, tt_mv);
        assert!(
            scratch.raw.is_empty() && scratch.scored.is_empty() && scratch.bad_captures.is_empty()
        );

        // Stage 2 has no tacticals on this board, so next() transitions to Stage 3 (k1)
        // WITHOUT generating quiet moves or drops!
        let second = picker.next(&pos, None, &mut scratch).unwrap();
        assert_eq!(second.mv, k1);
        assert!(
            scratch.raw.is_empty() && scratch.scored.is_empty(),
            "quiet/drop generation must not run before Stage 3 is exhausted"
        );
    }
}
