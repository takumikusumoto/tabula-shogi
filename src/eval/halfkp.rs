use crate::board::Position;
use crate::eval::halfkp_simd;
use crate::eval::sha256::{HashingReader, SHA256_STREAM_CHUNK_BYTES};
use crate::types::{Color, Move, Piece, PieceType, Square};
use std::io::{self, BufReader, Read, Write};
use std::path::Path;

pub const HALFKP_PIECE_SIZE: usize = 81 * 28 + 7 * 2 * 18; // 2,520
pub const HALFKP_INPUT_SIZE: usize = 81 * HALFKP_PIECE_SIZE; // 81 * 2,520 = 204,120
/// Number of virtual piece-type factor buckets derived from `piece_feat` (`0..HALFKP_PIECE_SIZE`):
/// `0..28` = board pieces (`14` own + `14` opponent piece types, square-independent),
/// `28..42` = hand pieces (`7` own + `7` opponent hand piece types, count-independent).
pub const HALFKP_PTYPE_SIZE: usize = 28 + 14;
const HALFKP_BOARD_PIECE_FEATURES: usize = 81 * 28;
const HALFKP_HAND_SIDE_STRIDE: usize = 7 * 18;
pub const HALFKP_HIDDEN_SIZE: usize = 128;

const LCG_MULTIPLIER: u64 = 6_364_136_223_846_793_005;
const LCG_ADDEND: u64 = 1;

/// Q6 feature weights, Q9 output weights, and their product-scale output bias.
///
/// The fixed-point forward pass uses these units:
/// - accumulator/activation: `float * 64`
/// - output weight: `float * 512`
/// - output sum/bias: `float * 64 * 512`
pub const HALFKP_FEATURE_SCALE: i32 = 64;
pub const HALFKP_OUTPUT_SCALE: i32 = 512;
pub const HALFKP_BIAS_SCALE: i32 = HALFKP_FEATURE_SCALE * HALFKP_OUTPUT_SCALE;
pub const HALFKP_ACTIVATION_MAX: i32 = 64 * HALFKP_FEATURE_SCALE;
pub const HALFKP_OUTPUT_DIVISOR: i64 =
    128 * HALFKP_FEATURE_SCALE as i64 * HALFKP_OUTPUT_SCALE as i64;

pub const HALFKP_MAGIC: &[u8; 8] = b"TABU_HK2";
pub const HALFKP_LEGACY_MAGIC: &[u8; 8] = b"TABU_HKP";
/// Exact byte length of a valid `TABU_HK2` quantized HalfKP Evaluation Model file (`52,255,508` bytes).
pub const HALFKP_EXPECTED_FILE_BYTES: u64 = (16
    + HALFKP_INPUT_SIZE * HALFKP_HIDDEN_SIZE * 2
    + HALFKP_HIDDEN_SIZE * 2
    + (HALFKP_HIDDEN_SIZE * 2) * 2
    + 4) as u64;
const _: () = assert!(HALFKP_EXPECTED_FILE_BYTES == 52_255_508);
pub const MAX_EVAL_CP: i32 = 27_000;
pub const RESIDUAL_BOUND_CP: i32 = 25_000;

/// Maximum search ply depth tracked by [`HalfKPAccumulatorStack`].
pub const HALFKP_ACC_STACK_LEN: usize = 128;

const FINNY_DELTA_CAP: usize = 64;

#[inline(always)]
fn encode_board_piece(piece: Option<Piece>, perspective: Color) -> u8 {
    match piece {
        None => 0,
        Some(p) => {
            let color_offset = if p.color == perspective { 0 } else { 14 };
            (color_offset + p.piece_type.index() + 1) as u8
        }
    }
}

/// 32-byte aligned Finny Table entry caching one `(perspective, king_sq)` accumulator alongside
/// the compact perspective-normalized board (`0` = empty, `1..=28` = piece code) and clamped
/// hand counts (`0..=18`, `[self, opp]`) matching that exact accumulator.
#[derive(Clone, Copy, Debug)]
#[repr(C, align(32))]
struct HalfKPFinnyEntry {
    accumulation: [i32; HALFKP_HIDDEN_SIZE], // 512 B
    board: [u8; 81],                         // 81 B
    hand: [[u8; 7]; 2],                      // 14 B
    valid: bool,                             // 1 B
}
const _: () = assert!(
    std::mem::align_of::<HalfKPFinnyEntry>() == 32
        && std::mem::size_of::<HalfKPFinnyEntry>() == 608
);

impl HalfKPFinnyEntry {
    const fn empty() -> Self {
        Self {
            accumulation: [0i32; HALFKP_HIDDEN_SIZE],
            board: [0u8; 81],
            hand: [[0u8; 7]; 2],
            valid: false,
        }
    }

    #[inline]
    fn sync_state_from_pos(&mut self, pos: &Position, color: Color) {
        for sq_idx in 0..81 {
            self.board[sq_idx] = encode_board_piece(pos.board[sq_idx], color);
        }
        let self_idx = color.index();
        let opp_idx = color.opposite().index();
        for h_idx in 0..7 {
            self.hand[0][h_idx] = pos.hand[self_idx][h_idx].min(18);
            self.hand[1][h_idx] = pos.hand[opp_idx][h_idx].min(18);
        }
    }
}

/// Heap-backed, thread-local Finny Table covering `2 perspectives × 81 king squares`.
#[derive(Clone, Debug)]
struct HalfKPFinnyTable {
    entries: Box<[HalfKPFinnyEntry]>,
    owner_ptr: usize,
}

impl HalfKPFinnyTable {
    fn new() -> Self {
        Self {
            // Allocate directly on the heap via `vec!` so debug builds never stage 96 KiB on the stack.
            entries: vec![HalfKPFinnyEntry::empty(); 2 * 81].into_boxed_slice(),
            owner_ptr: 0,
        }
    }

    #[inline]
    fn heap_bytes(&self) -> usize {
        self.entries.len() * std::mem::size_of::<HalfKPFinnyEntry>()
    }

    fn clear(&mut self) {
        for entry in &mut *self.entries {
            entry.valid = false;
        }
        self.owner_ptr = 0;
    }

    /// Rebinds the cache when a direct `HalfKPAccumulatorStack` caller supplies a different
    /// `&HalfKPEvaluator` (`SearchEngine::eval_mode` is private, so all engine switches go through
    /// the ABA-free `SearchEngine::set_eval_mode`).
    #[inline]
    fn bind_evaluator(&mut self, halfkp: &HalfKPEvaluator) {
        let ptr = halfkp as *const HalfKPEvaluator as usize;
        if self.owner_ptr != ptr {
            self.clear();
            self.owner_ptr = ptr;
        }
    }

    /// Computes `color`'s accumulator for `pos` into `dst` by sparsely diffing against the cached
    /// `(color, king_sq)` Finny entry, populating uninitialized entries or falling back to a full
    /// recomputation when the delta count exceeds the active feature count (or buffer capacity).
    #[inline(never)]
    fn refresh_into(
        &mut self,
        halfkp: &HalfKPEvaluator,
        pos: &Position,
        color: Color,
        dst: &mut [i32; HALFKP_HIDDEN_SIZE],
    ) {
        self.bind_evaluator(halfkp);
        let king_sq = HalfKPEvaluator::get_king_sq(pos, color).index();
        let k_offset = king_sq * HALFKP_PIECE_SIZE;
        let entry = &mut self.entries[color.index() * 81 + king_sq];

        if !entry.valid {
            halfkp.compute_accumulator_full_into(pos, color, &mut entry.accumulation);
            entry.sync_state_from_pos(pos, color);
            entry.valid = true;
            *dst = entry.accumulation;
            return;
        }

        let mut add_rows: [&[i16; HALFKP_HIDDEN_SIZE]; FINNY_DELTA_CAP] =
            [&halfkp.feature_biases; FINNY_DELTA_CAP];
        let mut sub_rows: [&[i16; HALFKP_HIDDEN_SIZE]; FINNY_DELTA_CAP] =
            [&halfkp.feature_biases; FINNY_DELTA_CAP];
        let mut add_len = 0usize;
        let mut sub_len = 0usize;
        let mut active_count = 0usize;
        let mut overflow = false;

        fn push_row<'a>(
            buf: &mut [&'a [i16; HALFKP_HIDDEN_SIZE]; FINNY_DELTA_CAP],
            len: &mut usize,
            weights: &'a [HalfKPFeatureRow],
            feat_idx: usize,
            ovf: &mut bool,
        ) {
            if feat_idx < HALFKP_INPUT_SIZE {
                if *len == FINNY_DELTA_CAP {
                    *ovf = true;
                    return;
                }
                buf[*len] = &weights[feat_idx];
                *len += 1;
            }
        }

        for sq_idx in 0..81 {
            let new_code = encode_board_piece(pos.board[sq_idx], color);
            if new_code != 0 {
                active_count += 1;
            }
            let old_code = entry.board[sq_idx];
            if old_code != new_code {
                let mapped_sq = match color {
                    Color::Black => sq_idx,
                    Color::White => 80 - sq_idx,
                };
                let sq_base = k_offset + mapped_sq * 28;
                if old_code != 0 {
                    push_row(
                        &mut sub_rows,
                        &mut sub_len,
                        &halfkp.feature_weights,
                        sq_base + old_code as usize - 1,
                        &mut overflow,
                    );
                }
                if !overflow && new_code != 0 {
                    push_row(
                        &mut add_rows,
                        &mut add_len,
                        &halfkp.feature_weights,
                        sq_base + new_code as usize - 1,
                        &mut overflow,
                    );
                }
                if overflow {
                    break;
                }
                entry.board[sq_idx] = new_code;
            }
        }

        if !overflow {
            for (side_idx, c) in [(0usize, color), (1usize, color.opposite())] {
                let c_idx = c.index();
                for h_idx in 0..7 {
                    let new_count = (pos.hand[c_idx][h_idx] as usize).min(18);
                    let old_count = entry.hand[side_idx][h_idx] as usize;
                    active_count += new_count;
                    if new_count != old_count {
                        let hand_base = k_offset
                            + HALFKP_BOARD_PIECE_FEATURES
                            + side_idx * HALFKP_HAND_SIDE_STRIDE
                            + h_idx * 18;
                        if new_count > old_count {
                            for k in old_count..new_count {
                                push_row(
                                    &mut add_rows,
                                    &mut add_len,
                                    &halfkp.feature_weights,
                                    hand_base + k,
                                    &mut overflow,
                                );
                                if overflow {
                                    break;
                                }
                            }
                        } else {
                            for k in new_count..old_count {
                                push_row(
                                    &mut sub_rows,
                                    &mut sub_len,
                                    &halfkp.feature_weights,
                                    hand_base + k,
                                    &mut overflow,
                                );
                                if overflow {
                                    break;
                                }
                            }
                        }
                        if overflow {
                            break;
                        }
                        entry.hand[side_idx][h_idx] = new_count as u8;
                    }
                }
                if overflow {
                    break;
                }
            }
        }

        if overflow || add_len + sub_len > active_count {
            halfkp.compute_accumulator_full_into(pos, color, &mut entry.accumulation);
            if overflow {
                entry.sync_state_from_pos(pos, color);
            }
        } else if add_len > 0 || sub_len > 0 {
            halfkp_simd::apply_delta_batches(
                &mut entry.accumulation,
                &add_rows[..add_len],
                &sub_rows[..sub_len],
            );
        }

        *dst = entry.accumulation;
    }
}

/// 前活性を i32 で保持する堅牢な差分アキュムレータ
/// - i16 飽和加算の不可逆性を完全に排除し、可逆な線形加減算を保証
/// - Q6 ClippedReLU [0, 4096] は評価値推論時に適用
/// - 32B 境界整列により AVX2 キャッシュライン整合を維持
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C, align(32))]
pub struct HalfKPAccumulator {
    pub accumulation: [[i32; HALFKP_HIDDEN_SIZE]; 2],
    pub computed: [bool; 2],
}
const _: () = assert!(std::mem::align_of::<HalfKPAccumulator>() == 32);

/// 32B 境界に整列した 1 特徴量分の HalfKP 重み行（256 B / 行、パディングゼロ）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C, align(32))]
pub struct HalfKPFeatureRow(pub [i16; HALFKP_HIDDEN_SIZE]);
const _: () = assert!(
    std::mem::size_of::<HalfKPFeatureRow>() == HALFKP_HIDDEN_SIZE * std::mem::size_of::<i16>()
        && std::mem::align_of::<HalfKPFeatureRow>() == 32
);

impl HalfKPFeatureRow {
    pub const ZERO: Self = Self([0i16; HALFKP_HIDDEN_SIZE]);
}

impl Default for HalfKPFeatureRow {
    fn default() -> Self {
        Self::ZERO
    }
}

impl From<[i16; HALFKP_HIDDEN_SIZE]> for HalfKPFeatureRow {
    #[inline(always)]
    fn from(row: [i16; HALFKP_HIDDEN_SIZE]) -> Self {
        Self(row)
    }
}

impl std::ops::Deref for HalfKPFeatureRow {
    type Target = [i16; HALFKP_HIDDEN_SIZE];

    #[inline(always)]
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl std::ops::DerefMut for HalfKPFeatureRow {
    #[inline(always)]
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

impl PartialEq<[i16; HALFKP_HIDDEN_SIZE]> for HalfKPFeatureRow {
    #[inline(always)]
    fn eq(&self, other: &[i16; HALFKP_HIDDEN_SIZE]) -> bool {
        self.0 == *other
    }
}

impl<'a> IntoIterator for &'a HalfKPFeatureRow {
    type Item = &'a i16;
    type IntoIter = std::slice::Iter<'a, i16>;

    #[inline(always)]
    fn into_iter(self) -> Self::IntoIter {
        self.0.iter()
    }
}

impl<'a> IntoIterator for &'a mut HalfKPFeatureRow {
    type Item = &'a mut i16;
    type IntoIter = std::slice::IterMut<'a, i16>;

    #[inline(always)]
    fn into_iter(self) -> Self::IntoIter {
        self.0.iter_mut()
    }
}

impl Default for HalfKPAccumulator {
    fn default() -> Self {
        Self::empty()
    }
}

impl HalfKPAccumulator {
    pub fn empty() -> Self {
        HalfKPAccumulator {
            accumulation: [[0i32; HALFKP_HIDDEN_SIZE]; 2],
            computed: [false, false],
        }
    }

    pub fn new(biases: &[i16; HALFKP_HIDDEN_SIZE]) -> Self {
        let mut acc = [[0i32; HALFKP_HIDDEN_SIZE]; 2];
        for i in 0..HALFKP_HIDDEN_SIZE {
            acc[0][i] = biases[i] as i32;
            acc[1][i] = biases[i] as i32;
        }
        HalfKPAccumulator {
            accumulation: acc,
            computed: [false, false],
        }
    }
}

/// Resolved HalfKP feature-weight indices for a single perspective's move delta.
#[derive(Clone, Copy)]
enum HalfKPFeatureDelta {
    None,
    Sub1Add1 {
        sub0: usize,
        add0: usize,
    },
    Sub2Add2 {
        sub0: usize,
        sub1: usize,
        add0: usize,
        add1: usize,
    },
    Sub2Add1 {
        sub0: usize,
        sub1: usize,
        add0: usize,
    },
}

/// Compact per-ply move delta descriptor recorded right after `pos.do_move(mv)` so
/// HalfKP accumulator updates can be deferred until a node is actually evaluated.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HalfKPDirtyMove {
    /// Null move: board, hands, and kings are unchanged.
    Null,
    /// Drop move: removes one piece from `mover`'s hand at `hand_slot` and places it on `to`.
    Drop {
        mover: Color,
        piece_type: PieceType,
        to: Square,
        hand_slot: u8,
    },
    /// Board move (optional promotion, optional capture).
    /// When `orig_piece_type == PieceType::King`, perspective `mover` requires a full refresh,
    /// while `mover.opposite()` can still update incrementally.
    Board {
        mover: Color,
        from: Square,
        to: Square,
        orig_piece_type: PieceType,
        placed_piece_type: PieceType,
        captured: Option<Piece>,
        hand_slot: u8,
    },
}

impl HalfKPDirtyMove {
    /// Captures the king-independent move delta from `pos_after` immediately after `do_move(mv)`.
    #[inline(always)]
    pub fn from_position_after(pos_after: &Position, mv: Move) -> Self {
        let mover = pos_after.side_to_move.opposite();
        if mv.is_drop() {
            let piece_type = mv.drop_piece().expect("Drop move must have piece type");
            let to = mv.to();
            let h_idx = piece_type.hand_index().expect("Valid hand piece");
            // Before the drop, hand count was `pos_after.hand + 1`; its removed slot is `(prev - 1).min(17)`.
            let hand_slot = (pos_after.hand[mover.index()][h_idx] as usize).min(17) as u8;
            HalfKPDirtyMove::Drop {
                mover,
                piece_type,
                to,
                hand_slot,
            }
        } else {
            let from = mv.from().expect("Non-drop move must have from");
            let to = mv.to();
            let piece_after = pos_after.board[to.index()].expect("Moved piece at to_sq");
            let placed_piece_type = piece_after.piece_type;
            let orig_piece_type = if mv.is_promote() {
                placed_piece_type.unpromote()
            } else {
                placed_piece_type
            };
            let captured = pos_after
                .history
                .last()
                .expect("History must have record")
                .captured;
            let hand_slot = if let Some(cap) = captured {
                let unpromoted_pt = cap.piece_type.unpromote();
                if let Some(h_idx) = unpromoted_pt.hand_index() {
                    (pos_after.hand[mover.index()][h_idx] as usize)
                        .saturating_sub(1)
                        .min(17) as u8
                } else {
                    0
                }
            } else {
                0
            };
            HalfKPDirtyMove::Board {
                mover,
                from,
                to,
                orig_piece_type,
                placed_piece_type,
                captured,
                hand_slot,
            }
        }
    }

    /// Returns `true` iff this move moved `color`'s king (requiring a full refresh for `color`).
    #[inline(always)]
    pub fn moves_king(self, color: Color) -> bool {
        matches!(
            self,
            HalfKPDirtyMove::Board {
                mover,
                orig_piece_type: PieceType::King,
                ..
            } if mover == color
        )
    }

    /// Returns `true` iff this move moved either side's king.
    #[inline(always)]
    pub fn moves_any_king(self) -> bool {
        matches!(
            self,
            HalfKPDirtyMove::Board {
                orig_piece_type: PieceType::King,
                ..
            }
        )
    }
}

/// Ply-indexed lazy HalfKP accumulator stack with zero-copy null-move sharing and
/// single-pass fused delta materialization.
///
/// Invariant: for every active ply `p`, `ply_slot[p] <= p`, with `ply_slot[p] == p` on real moves
/// and `ply_slot[p] == ply_slot[p - 1]` on null moves.
#[derive(Clone, Debug)]
pub struct HalfKPAccumulatorStack {
    slots: Vec<HalfKPAccumulator>,
    dirty: Box<[HalfKPDirtyMove; HALFKP_ACC_STACK_LEN]>,
    ply_slot: Box<[u8; HALFKP_ACC_STACK_LEN]>,
    finny: HalfKPFinnyTable,
}

impl Default for HalfKPAccumulatorStack {
    fn default() -> Self {
        Self::new()
    }
}

impl HalfKPAccumulatorStack {
    pub fn new() -> Self {
        HalfKPAccumulatorStack {
            slots: vec![HalfKPAccumulator::empty(); HALFKP_ACC_STACK_LEN],
            dirty: Box::new([HalfKPDirtyMove::Null; HALFKP_ACC_STACK_LEN]),
            ply_slot: Box::new([0u8; HALFKP_ACC_STACK_LEN]),
            finny: HalfKPFinnyTable::new(),
        }
    }

    /// Exact heap bytes owned by the thread-local Finny Table.
    pub fn finny_heap_bytes(&self) -> usize {
        self.finny.heap_bytes()
    }

    /// Total heap bytes owned by the accumulator stack and Finny Table (for memory-budget accounting).
    pub fn heap_bytes(&self) -> usize {
        self.slots.capacity() * std::mem::size_of::<HalfKPAccumulator>()
            + std::mem::size_of_val(&*self.dirty)
            + std::mem::size_of_val(&*self.ply_slot)
            + self.finny.heap_bytes()
    }

    /// Resets all slots, dirty descriptors, and cached Finny Table entries to an uninitialized state.
    pub fn clear(&mut self) {
        for acc in &mut self.slots {
            *acc = HalfKPAccumulator::empty();
        }
        self.dirty.fill(HalfKPDirtyMove::Null);
        self.ply_slot.fill(0);
        self.finny.clear();
    }

    /// Initializes the root ply (`ply = 0`) for both perspectives, refreshing through the Finny Table.
    pub fn init_root(&mut self, halfkp: &HalfKPEvaluator, pos: &Position) {
        self.finny.bind_evaluator(halfkp);
        for color in [Color::Black, Color::White] {
            let c_idx = color.index();
            self.finny
                .refresh_into(halfkp, pos, color, &mut self.slots[0].accumulation[c_idx]);
        }
        self.slots[0].computed = [true, true];
        self.dirty[0] = HalfKPDirtyMove::Null;
        self.ply_slot[0] = 0;
    }

    /// Returns `true` iff the root ply (`ply = 0`) has been initialized for both perspectives.
    #[inline(always)]
    pub fn is_root_initialized(&self) -> bool {
        self.slots[0].computed[0] && self.slots[0].computed[1]
    }

    /// Records a real move at `next_ply` without copying or updating the accumulator.
    #[inline(always)]
    pub fn push_move(&mut self, pos_after: &Position, mv: Move, next_ply: usize) {
        if next_ply > 0 && next_ply < self.slots.len() {
            self.ply_slot[next_ply] = next_ply as u8;
            self.dirty[next_ply] = HalfKPDirtyMove::from_position_after(pos_after, mv);
            self.slots[next_ply].computed = [false, false];
        }
    }

    /// Records a null move at `next_ply` by sharing the parent ply's accumulator slot zero-copy.
    #[inline(always)]
    pub fn push_null_move(&mut self, next_ply: usize) {
        if next_ply > 0 && next_ply < self.slots.len() {
            self.ply_slot[next_ply] = self.ply_slot[next_ply - 1];
            self.dirty[next_ply] = HalfKPDirtyMove::Null;
        }
    }

    /// Returns the `[Black, White]` materialization flags for `ply`'s active accumulator slot.
    #[inline]
    pub fn is_computed(&self, ply: usize) -> [bool; 2] {
        if ply < self.slots.len() {
            self.slots[self.ply_slot[ply] as usize].computed
        } else {
            [false, false]
        }
    }

    /// Returns the backing accumulator slot index currently assigned to `ply`,
    /// or `None` if `ply` is out of bounds.
    #[inline]
    pub fn slot_index_for_ply(&self, ply: usize) -> Option<usize> {
        self.ply_slot.get(ply).map(|&slot| slot as usize)
    }

    /// Materializes both perspectives for `ply` if needed and returns a reference to the
    /// computed accumulator, or `None` if `ply` is out of bounds or root was never initialized.
    #[inline(always)]
    pub fn ensure_computed(
        &mut self,
        halfkp: &HalfKPEvaluator,
        pos: &Position,
        ply: usize,
    ) -> Option<&HalfKPAccumulator> {
        if ply >= self.slots.len() || !self.is_root_initialized() {
            return None;
        }
        let target_slot = self.ply_slot[ply] as usize;
        let computed = self.slots[target_slot].computed;
        if !(computed[0] && computed[1]) {
            self.materialize_slow(halfkp, pos, ply);
        }
        Some(&self.slots[target_slot])
    }

    /// Outlined slow path for lazy materialization to keep recursive search frames small.
    #[inline(never)]
    fn materialize_slow(&mut self, halfkp: &HalfKPEvaluator, pos: &Position, ply: usize) {
        let target_slot = self.ply_slot[ply] as usize;

        // Fast 1-ply path (most qsearch / leaf negamax evaluations): parent is already computed
        // for both perspectives and `dirty[ply]` is a regular non-king move.
        if ply > 0 && target_slot == ply {
            let dirty = self.dirty[ply];
            let prev_slot = self.ply_slot[ply - 1] as usize;
            let prev_computed = self.slots[prev_slot].computed;
            if prev_computed[0] && prev_computed[1] && !dirty.moves_any_king() {
                debug_assert!(prev_slot < target_slot);
                let (left, right) = self.slots.split_at_mut(target_slot);
                let src = &left[prev_slot];
                let dst = &mut right[0];
                let b_k_offset =
                    HalfKPEvaluator::get_king_sq(pos, Color::Black).index() * HALFKP_PIECE_SIZE;
                let w_k_offset =
                    HalfKPEvaluator::get_king_sq(pos, Color::White).index() * HALFKP_PIECE_SIZE;
                halfkp.apply_dirty_move_perspective(
                    &mut dst.accumulation[0],
                    &src.accumulation[0],
                    dirty,
                    Color::Black,
                    b_k_offset,
                );
                halfkp.apply_dirty_move_perspective(
                    &mut dst.accumulation[1],
                    &src.accumulation[1],
                    dirty,
                    Color::White,
                    w_k_offset,
                );
                dst.computed = [true, true];
                return;
            }
        }

        for color in [Color::Black, Color::White] {
            let c_idx = color.index();
            if self.slots[target_slot].computed[c_idx] {
                continue;
            }

            let mut anc_ply = ply;
            let mut needs_full_refresh = false;
            while anc_ply > 0 {
                let slot = self.ply_slot[anc_ply] as usize;
                if self.slots[slot].computed[c_idx] {
                    break;
                }
                if self.dirty[anc_ply].moves_king(color) {
                    needs_full_refresh = true;
                    break;
                }
                anc_ply -= 1;
            }

            if needs_full_refresh {
                self.refresh_perspective_and_backfill(halfkp, pos, color, anc_ply, ply);
                continue;
            }

            // No king move for `color` occurred in `(anc_ply + 1)..=ply`, so `pos`'s king square
            // for `color` is identical across every intermediate ply in the chain.
            let k_offset = HalfKPEvaluator::get_king_sq(pos, color).index() * HALFKP_PIECE_SIZE;

            for p in (anc_ply + 1)..=ply {
                let dirty = self.dirty[p];
                if matches!(dirty, HalfKPDirtyMove::Null) {
                    continue;
                }
                let src_slot = self.ply_slot[p - 1] as usize;
                let dst_slot = self.ply_slot[p] as usize;
                debug_assert!(src_slot < dst_slot);
                debug_assert!(self.slots[src_slot].computed[c_idx]);

                let (left, right) = self.slots.split_at_mut(dst_slot);
                let src_acc = &left[src_slot].accumulation[c_idx];
                let dst_acc = &mut right[0].accumulation[c_idx];
                halfkp.apply_dirty_move_perspective(dst_acc, src_acc, dirty, color, k_offset);
                right[0].computed[c_idx] = true;
            }
        }
    }

    /// Refreshes `color` directly into `ply`'s slot and back-fills intermediate slots down to
    /// `king_ply` via exact inverse fused deltas so sibling moves never repeat full refreshes.
    #[inline(never)]
    fn refresh_perspective_and_backfill(
        &mut self,
        halfkp: &HalfKPEvaluator,
        pos: &Position,
        color: Color,
        king_ply: usize,
        ply: usize,
    ) {
        let c_idx = color.index();
        let target_slot = self.ply_slot[ply] as usize;
        self.finny.refresh_into(
            halfkp,
            pos,
            color,
            &mut self.slots[target_slot].accumulation[c_idx],
        );
        self.slots[target_slot].computed[c_idx] = true;

        if self.ply_slot[king_ply] as usize != target_slot {
            let k_offset = HalfKPEvaluator::get_king_sq(pos, color).index() * HALFKP_PIECE_SIZE;
            for p in ((king_ply + 1)..=ply).rev() {
                let dirty = self.dirty[p];
                if matches!(dirty, HalfKPDirtyMove::Null) {
                    continue;
                }
                let src_slot = self.ply_slot[p - 1] as usize;
                let dst_slot = self.ply_slot[p] as usize;
                debug_assert!(src_slot < dst_slot);
                debug_assert!(self.slots[dst_slot].computed[c_idx]);

                let (left, right) = self.slots.split_at_mut(dst_slot);
                let src_acc = &mut left[src_slot].accumulation[c_idx];
                let dst_acc = &right[0].accumulation[c_idx];
                halfkp
                    .apply_dirty_move_perspective_inverse(src_acc, dst_acc, dirty, color, k_offset);
                left[src_slot].computed[c_idx] = true;
            }
        }
    }

    #[cfg(test)]
    pub(crate) fn corrupt_slot_for_test(&mut self, ply: usize) {
        let slot = self.ply_slot[ply] as usize;
        self.slots[slot].accumulation[0][0] += 1;
    }
}

/// 本格 HalfKP 評価ネットワーク (自玉81マス × 全駒特徴量 2,520 = 204,120次元)
/// - 駒割り基底の二重加算を完全撤廃し、純粋なスカラー局面評価値を直接推論
/// - 前活性 i32 による完全可逆な差分アキュムレータ更新
/// - 出力重み・バイアス・各特徴量重み行を 32B 境界へ整列
#[derive(Clone, Debug)]
#[repr(C, align(32))]
pub struct HalfKPEvaluator {
    pub output_weights: [i16; HALFKP_HIDDEN_SIZE * 2],
    pub feature_biases: [i16; HALFKP_HIDDEN_SIZE],
    pub feature_weights: Vec<HalfKPFeatureRow>,
    pub output_bias: i32,
}
const _: () = assert!(std::mem::align_of::<HalfKPEvaluator>() == 32);

impl Default for HalfKPEvaluator {
    fn default() -> Self {
        Self::new()
    }
}

impl HalfKPEvaluator {
    /// Deterministic zero-mean symmetric small Q6 initial feature weight (`-8..=+8`,
    /// i.e. `±0.125` in float, std `≈ 0.0765`). Across ~38 active Shogi features with
    /// `feature_biases = 0`, initial pre-activations span `0.0 ± 0.47` so ~50% of neurons
    /// activate positively and ~50% clip at `0` from step 1 (true non-linear specialization
    /// without rank-1 collapse or large unseen-feature noise).
    #[inline(always)]
    pub(crate) fn initial_feature_weight(feat: usize, hidden: usize) -> i16 {
        let h = ((feat as u64)
            .wrapping_mul(LCG_MULTIPLIER)
            .wrapping_add((hidden as u64).wrapping_mul(0x9e3779b97f4a7c15))
            .wrapping_add(LCG_ADDEND)
            >> 33) as i32;
        (h.rem_euclid(17) - 8) as i16
    }

    /// Deterministic zero-sum continuous initial Q9 output weight in `[-4.0, -0.5] U [+0.5, +4.0]`
    /// (`±256..=±2048` Q9) with independent mover (`0..128`) and opponent (`128..256`) magnitudes
    /// and signs.
    ///
    /// - Mover half pairs `(i, i ^ 1)` and opponent half pairs `(j, j ^ 64)` with opposite signs,
    ///   guaranteeing exact zero-sum on both halves (`startpos ≈ 0 cp`) while giving every hidden
    ///   neuron a distinct `(ow_mover[i], ow_opp[i])` tuple (`++`, `+-`, `-+`, `--` ~25% each) to
    ///   break symmetry and prevent neuron collapse.
    #[inline(always)]
    pub(crate) fn initial_output_weight(idx: usize) -> i16 {
        let min_mag = (HALFKP_OUTPUT_SCALE / 2) as u64; // 0.5 in Q9 (256)
        let max_mag = (HALFKP_OUTPUT_SCALE * 4) as u64; // 4.0 in Q9 (2048)
        let span = max_mag - min_mag + 1;
        let (seed, is_second_of_pair) = if idx < HALFKP_HIDDEN_SIZE {
            let pair_id = (idx >> 1) as u64;
            let h = pair_id
                .wrapping_mul(LCG_MULTIPLIER)
                .wrapping_add(0x9e3779b97f4a7c15);
            (h, (idx & 1) != 0)
        } else {
            let j = idx - HALFKP_HIDDEN_SIZE;
            let pair_id = (j & (HALFKP_HIDDEN_SIZE / 2 - 1)) as u64;
            let h = pair_id
                .wrapping_mul(LCG_MULTIPLIER)
                .wrapping_add(0xd1b54a32d192ed03);
            (h, j >= HALFKP_HIDDEN_SIZE / 2)
        };
        let mag = (min_mag + ((seed >> 33) % span)) as i16;
        let base_neg = ((seed >> 62) & 1) != 0;
        if base_neg ^ is_second_of_pair {
            -mag
        } else {
            mag
        }
    }

    #[inline]
    fn quantize_i16(value: f32, scale: i32) -> i16 {
        (value * scale as f32)
            .round()
            .clamp(i16::MIN as f32, i16::MAX as f32) as i16
    }

    #[inline]
    fn quantize_i32(value: f32, scale: i32) -> i32 {
        (value * scale as f32)
            .round()
            .clamp(i32::MIN as f32, i32::MAX as f32) as i32
    }

    /// 決定論的サンプリングによる初期化 (標準 NNUE 準拠: `feature_biases = 0`)
    pub fn new() -> Self {
        let mut feature_weights = vec![HalfKPFeatureRow::ZERO; HALFKP_INPUT_SIZE];
        let feature_biases = [0i16; HALFKP_HIDDEN_SIZE];
        let mut output_weights = [0i16; HALFKP_HIDDEN_SIZE * 2];
        for (i, w) in output_weights.iter_mut().enumerate() {
            *w = Self::initial_output_weight(i);
        }
        let output_bias = 0i32;

        for (feat, weights_slice) in feature_weights.iter_mut().enumerate() {
            for (i, w) in weights_slice.iter_mut().enumerate() {
                *w = Self::initial_feature_weight(feat, i);
            }
        }

        HalfKPEvaluator {
            output_weights,
            feature_biases,
            feature_weights,
            output_bias,
        }
    }

    /// 浮動小数点重みから量子化モデルを構築 (HalfKPTrainer::to_evaluator と完全一致)
    pub fn from_float_weights(
        feature_weights: &[[f32; HALFKP_HIDDEN_SIZE]],
        feature_biases: &[f32; HALFKP_HIDDEN_SIZE],
        output_weights: &[f32; HALFKP_HIDDEN_SIZE * 2],
        output_bias: f32,
    ) -> Self {
        let mut quantized_feats = Vec::with_capacity(HALFKP_INPUT_SIZE);
        for row in feature_weights {
            let mut q_row = [0i16; HALFKP_HIDDEN_SIZE];
            for (w, &f) in q_row.iter_mut().zip(row.iter()) {
                *w = Self::quantize_i16(f, HALFKP_FEATURE_SCALE);
            }
            quantized_feats.push(HalfKPFeatureRow(q_row));
        }

        let mut quantized_biases = [0i16; HALFKP_HIDDEN_SIZE];
        for (b, &f) in quantized_biases.iter_mut().zip(feature_biases.iter()) {
            *b = Self::quantize_i16(f, HALFKP_FEATURE_SCALE);
        }

        let mut quantized_out = [0i16; HALFKP_HIDDEN_SIZE * 2];
        for (w, &f) in quantized_out.iter_mut().zip(output_weights.iter()) {
            *w = Self::quantize_i16(f, HALFKP_OUTPUT_SCALE);
        }

        let quantized_out_bias = Self::quantize_i32(output_bias, HALFKP_BIAS_SCALE);

        HalfKPEvaluator {
            output_weights: quantized_out,
            feature_biases: quantized_biases,
            feature_weights: quantized_feats,
            output_bias: quantized_out_bias,
        }
    }

    /// 視点側の自玉の正規化マスを取得
    #[inline(always)]
    pub fn get_king_sq(pos: &Position, color: Color) -> Square {
        match color {
            Color::Black => pos.king_sq[Color::Black.index()].unwrap_or(Square::from_index(0)),
            Color::White => {
                let raw_sq = pos.king_sq[Color::White.index()].unwrap_or(Square::from_index(80));
                // (8 - file) * 9 + (8 - rank) == 80 - (file * 9 + rank)
                Square::from_index(80 - raw_sq.index())
            }
        }
    }

    /// 盤上の単一駒に対する駒特徴量インデックス (0..2268)
    #[inline(always)]
    pub fn piece_to_feature(sq: Square, piece: Piece, perspective: Color) -> usize {
        let mapped_sq = match perspective {
            Color::Black => sq.index(),
            Color::White => 80 - sq.index(),
        };
        let color_offset = if piece.color == perspective { 0 } else { 14 };
        mapped_sq * 28 + piece.piece_type.index() + color_offset
    }

    /// 持ち駒に対する駒特徴量インデックス (2268..2520)
    #[inline(always)]
    pub fn hand_to_feature(pt: PieceType, count_idx: usize, is_self: bool) -> usize {
        let base = 81 * 28;
        let color_offset = if is_self { 0 } else { 7 * 18 };
        let h_idx = pt.hand_index().unwrap_or(0);
        base + color_offset + h_idx * 18 + count_idx
    }

    /// Maps a king-independent `piece_feat` (`0..HALFKP_PIECE_SIZE`) to its shared piece-type
    /// factor bucket (`0..HALFKP_PTYPE_SIZE`) for training-only Virtual Factorizer coalescing.
    #[inline(always)]
    pub const fn piece_type_factor_index(piece_feat: usize) -> usize {
        if piece_feat < HALFKP_BOARD_PIECE_FEATURES {
            piece_feat % 28
        } else {
            let hand_rel = piece_feat - HALFKP_BOARD_PIECE_FEATURES;
            let is_opp = hand_rel / HALFKP_HAND_SIDE_STRIDE;
            let hand_piece_kind = (hand_rel % HALFKP_HAND_SIDE_STRIDE) / 18;
            28 + is_opp * 7 + hand_piece_kind
        }
    }

    /// 局面から指定視点のアクティブな HalfKP 特徴量インデックス一覧を抽出
    pub fn extract_halfkp_features(pos: &Position, color: Color) -> Vec<usize> {
        let mut features = Vec::with_capacity(40);
        let king_sq = Self::get_king_sq(pos, color);
        let k_offset = king_sq.index() * HALFKP_PIECE_SIZE;

        // 盤上駒
        for sq_idx in 0..81 {
            if let Some(piece) = pos.board[sq_idx] {
                let sq = Square::from_index(sq_idx);
                let p_feat = Self::piece_to_feature(sq, piece, color);
                features.push(k_offset + p_feat);
            }
        }

        // 持ち駒 (自軍および敵軍)
        for (is_self, c) in [(true, color), (false, color.opposite())] {
            for pt in PieceType::HAND_PIECES {
                if let Some(h_idx) = pt.hand_index() {
                    let count = pos.hand[c.index()][h_idx] as usize;
                    for k in 0..count.min(18) {
                        let h_feat = Self::hand_to_feature(pt, k, is_self);
                        features.push(k_offset + h_feat);
                    }
                }
            }
        }

        features
    }

    /// Resolves a non-king-moving `dirty` move into concrete HalfKP feature indices for `color`.
    #[inline(always)]
    fn resolve_dirty_move_features(
        dirty: HalfKPDirtyMove,
        color: Color,
        k_offset: usize,
    ) -> HalfKPFeatureDelta {
        match dirty {
            HalfKPDirtyMove::Null => HalfKPFeatureDelta::None,
            HalfKPDirtyMove::Drop {
                mover,
                piece_type,
                to,
                hand_slot,
            } => HalfKPFeatureDelta::Sub1Add1 {
                sub0: k_offset
                    + Self::hand_to_feature(piece_type, hand_slot as usize, mover == color),
                add0: k_offset + Self::piece_to_feature(to, Piece::new(piece_type, mover), color),
            },
            HalfKPDirtyMove::Board {
                mover,
                from,
                to,
                orig_piece_type,
                placed_piece_type,
                captured,
                hand_slot,
            } => {
                let sub0 = k_offset
                    + Self::piece_to_feature(from, Piece::new(orig_piece_type, mover), color);
                let add0 = k_offset
                    + Self::piece_to_feature(to, Piece::new(placed_piece_type, mover), color);
                if let Some(cap) = captured {
                    let sub1 = k_offset + Self::piece_to_feature(to, cap, color);
                    let unpromoted_pt = cap.piece_type.unpromote();
                    if unpromoted_pt.hand_index().is_some() {
                        let add1 = k_offset
                            + Self::hand_to_feature(
                                unpromoted_pt,
                                hand_slot as usize,
                                mover == color,
                            );
                        HalfKPFeatureDelta::Sub2Add2 {
                            sub0,
                            sub1,
                            add0,
                            add1,
                        }
                    } else {
                        HalfKPFeatureDelta::Sub2Add1 { sub0, sub1, add0 }
                    }
                } else {
                    HalfKPFeatureDelta::Sub1Add1 { sub0, add0 }
                }
            }
        }
    }

    /// Applies a non-king-moving `dirty` move delta for `color` in a single fused pass
    /// reading from `src` and writing directly into `dst`.
    #[inline]
    fn apply_dirty_move_perspective(
        &self,
        dst: &mut [i32; HALFKP_HIDDEN_SIZE],
        src: &[i32; HALFKP_HIDDEN_SIZE],
        dirty: HalfKPDirtyMove,
        color: Color,
        k_offset: usize,
    ) {
        match Self::resolve_dirty_move_features(dirty, color, k_offset) {
            HalfKPFeatureDelta::None => *dst = *src,
            HalfKPFeatureDelta::Sub1Add1 { sub0, add0 } => halfkp_simd::fused_sub1_add1(
                dst,
                src,
                &self.feature_weights[sub0],
                &self.feature_weights[add0],
            ),
            HalfKPFeatureDelta::Sub2Add2 {
                sub0,
                sub1,
                add0,
                add1,
            } => halfkp_simd::fused_sub2_add2(
                dst,
                src,
                &self.feature_weights[sub0],
                &self.feature_weights[sub1],
                &self.feature_weights[add0],
                &self.feature_weights[add1],
            ),
            HalfKPFeatureDelta::Sub2Add1 { sub0, sub1, add0 } => halfkp_simd::fused_sub2_add1(
                dst,
                src,
                &self.feature_weights[sub0],
                &self.feature_weights[sub1],
                &self.feature_weights[add0],
            ),
        }
    }

    /// Exact inverse of [`Self::apply_dirty_move_perspective`]: computes `dst_before` from
    /// `src_after` in one fused pass (valid because `i32` accumulation is strictly linear/reversible).
    #[inline]
    fn apply_dirty_move_perspective_inverse(
        &self,
        dst_before: &mut [i32; HALFKP_HIDDEN_SIZE],
        src_after: &[i32; HALFKP_HIDDEN_SIZE],
        dirty: HalfKPDirtyMove,
        color: Color,
        k_offset: usize,
    ) {
        match Self::resolve_dirty_move_features(dirty, color, k_offset) {
            HalfKPFeatureDelta::None => *dst_before = *src_after,
            HalfKPFeatureDelta::Sub1Add1 { sub0, add0 } => halfkp_simd::fused_sub1_add1(
                dst_before,
                src_after,
                &self.feature_weights[add0],
                &self.feature_weights[sub0],
            ),
            HalfKPFeatureDelta::Sub2Add2 {
                sub0,
                sub1,
                add0,
                add1,
            } => halfkp_simd::fused_sub2_add2(
                dst_before,
                src_after,
                &self.feature_weights[add0],
                &self.feature_weights[add1],
                &self.feature_weights[sub0],
                &self.feature_weights[sub1],
            ),
            HalfKPFeatureDelta::Sub2Add1 { sub0, sub1, add0 } => halfkp_simd::fused_sub1_add2(
                dst_before,
                src_after,
                &self.feature_weights[add0],
                &self.feature_weights[sub0],
                &self.feature_weights[sub1],
            ),
        }
    }

    #[inline]
    fn apply_dirty_move_perspective_in_place(
        &self,
        acc: &mut [i32; HALFKP_HIDDEN_SIZE],
        dirty: HalfKPDirtyMove,
        color: Color,
        k_offset: usize,
    ) {
        match Self::resolve_dirty_move_features(dirty, color, k_offset) {
            HalfKPFeatureDelta::None => {}
            HalfKPFeatureDelta::Sub1Add1 { sub0, add0 } => halfkp_simd::fused_sub1_add1_in_place(
                acc,
                &self.feature_weights[sub0],
                &self.feature_weights[add0],
            ),
            HalfKPFeatureDelta::Sub2Add2 {
                sub0,
                sub1,
                add0,
                add1,
            } => halfkp_simd::fused_sub2_add2_in_place(
                acc,
                &self.feature_weights[sub0],
                &self.feature_weights[sub1],
                &self.feature_weights[add0],
                &self.feature_weights[add1],
            ),
            HalfKPFeatureDelta::Sub2Add1 { sub0, sub1, add0 } => {
                halfkp_simd::fused_sub2_add1_in_place(
                    acc,
                    &self.feature_weights[sub0],
                    &self.feature_weights[sub1],
                    &self.feature_weights[add0],
                )
            }
        }
    }

    /// 指定視点のアキュムレータをゼロから全加算計算して `dst` へ直接書き込む (512B スタックコピーゼロ)
    pub fn compute_accumulator_full_into(
        &self,
        pos: &Position,
        color: Color,
        dst: &mut [i32; HALFKP_HIDDEN_SIZE],
    ) {
        halfkp_simd::init_from_biases(dst, &self.feature_biases);

        let king_sq = Self::get_king_sq(pos, color);
        let k_offset = king_sq.index() * HALFKP_PIECE_SIZE;

        // Batch active feature rows (standard Shogi has <= 40 pieces, so one register-blocked
        // SIMD pass handles every legal position; malformed >64-feature inputs flush cleanly).
        let mut batch: [&[i16; HALFKP_HIDDEN_SIZE]; 64] = [&self.feature_biases; 64];
        let mut batch_len = 0usize;
        let mut push_feature = |feat_idx: usize| {
            if feat_idx < HALFKP_INPUT_SIZE {
                batch[batch_len] = &self.feature_weights[feat_idx];
                batch_len += 1;
                if batch_len == batch.len() {
                    halfkp_simd::add_weights_batch(dst, &batch);
                    batch_len = 0;
                }
            }
        };

        // 盤上駒
        for sq_idx in 0..81 {
            if let Some(piece) = pos.board[sq_idx] {
                let sq = Square::from_index(sq_idx);
                let p_feat = Self::piece_to_feature(sq, piece, color);
                push_feature(k_offset + p_feat);
            }
        }

        // 持ち駒
        for (is_self, c) in [(true, color), (false, color.opposite())] {
            for pt in PieceType::HAND_PIECES {
                if let Some(h_idx) = pt.hand_index() {
                    let count = pos.hand[c.index()][h_idx] as usize;
                    for k in 0..count.min(18) {
                        let h_feat = Self::hand_to_feature(pt, k, is_self);
                        push_feature(k_offset + h_feat);
                    }
                }
            }
        }

        if batch_len > 0 {
            halfkp_simd::add_weights_batch(dst, &batch[..batch_len]);
        }
    }

    /// 指定視点のアキュムレータをゼロから全加算計算 (前活性 i32)
    pub fn compute_accumulator_full(
        &self,
        pos: &Position,
        color: Color,
    ) -> [i32; HALFKP_HIDDEN_SIZE] {
        let mut acc = [0i32; HALFKP_HIDDEN_SIZE];
        self.compute_accumulator_full_into(pos, color, &mut acc);
        acc
    }

    /// 盤面から先手・後手両視点のアキュムレータを全再計算
    pub fn compute_accumulators_full(&self, pos: &Position) -> HalfKPAccumulator {
        let mut acc = HalfKPAccumulator {
            accumulation: [[0i32; HALFKP_HIDDEN_SIZE]; 2],
            computed: [true, true],
        };
        self.compute_accumulator_full_into(pos, Color::Black, &mut acc.accumulation[0]);
        self.compute_accumulator_full_into(pos, Color::White, &mut acc.accumulation[1]);
        acc
    }

    /// do_move 後におけるアキュムレータの高速差分更新 (Position クローン完全ゼロ・1パス融合更新)
    pub fn update_accumulator_after_move(
        &self,
        acc: &mut HalfKPAccumulator,
        pos_after: &Position,
        mv: Move,
    ) {
        let dirty = HalfKPDirtyMove::from_position_after(pos_after, mv);
        for color in [Color::Black, Color::White] {
            let c_idx = color.index();
            if dirty.moves_king(color) {
                self.compute_accumulator_full_into(pos_after, color, &mut acc.accumulation[c_idx]);
                acc.computed[c_idx] = true;
                continue;
            }
            let k_offset = Self::get_king_sq(pos_after, color).index() * HALFKP_PIECE_SIZE;
            self.apply_dirty_move_perspective_in_place(
                &mut acc.accumulation[c_idx],
                dirty,
                color,
                k_offset,
            );
            acc.computed[c_idx] = true;
        }
    }

    /// アキュムレータを用いた高速局面評価 (Q6 ClippedReLU 0..=4096)
    pub fn evaluate_with_accumulator(&self, pos: &Position, acc: &HalfKPAccumulator) -> i32 {
        let (mover_acc, opp_acc) = match pos.side_to_move {
            Color::Black => (&acc.accumulation[0], &acc.accumulation[1]),
            Color::White => (&acc.accumulation[1], &acc.accumulation[0]),
        };
        halfkp_simd::evaluate_output_layer(
            mover_acc,
            opp_acc,
            &self.output_weights,
            self.output_bias,
        )
    }

    /// 局面からの即時評価 (全再計算経由)
    pub fn evaluate(&self, pos: &Position) -> i32 {
        let acc = self.compute_accumulators_full(pos);
        self.evaluate_with_accumulator(pos, &acc)
    }

    /// バイナリファイルへ安全にアトミック保存 (TABU_HK2)
    /// 52MBのメモリ一括確保を完全排除し、一時ファイルへのBufWriter逐次書き出しとアトミックリネームで既存ファイルを保護
    pub fn save_to_file(&self, path: &str) -> io::Result<()> {
        super::atomic_io::write_atomic_with_backup(path, |writer| {
            writer.write_all(HALFKP_MAGIC)?;
            writer.write_all(&(HALFKP_INPUT_SIZE as u32).to_le_bytes())?;
            writer.write_all(&(HALFKP_HIDDEN_SIZE as u32).to_le_bytes())?;

            for row in &self.feature_weights {
                for &w in row {
                    writer.write_all(&w.to_le_bytes())?;
                }
            }
            for &b in &self.feature_biases {
                writer.write_all(&b.to_le_bytes())?;
            }
            for &w in &self.output_weights {
                writer.write_all(&w.to_le_bytes())?;
            }
            writer.write_all(&self.output_bias.to_le_bytes())?;
            Ok(())
        })
    }

    /// バイナリファイルから 64 KiB ストリーミング読み込み（ピークメモリ ~50 MiB）
    pub fn load_from_file(path: &str) -> Result<Self, String> {
        Self::load_from_file_with_sha256(path).map(|(eval, _)| eval)
    }

    /// バイナリファイルから 64 KiB チャンクの 1 パスストリーミングで読み込みつつ、
    /// マジック（`TABU_HK2`）・次元・厳密バイトサイズ（`52,255,508` B）・SHA-256 を同時検証する（`fs::canonicalize()` 不使用）。
    pub fn load_from_file_with_sha256(path: impl AsRef<Path>) -> Result<(Self, [u8; 32]), String> {
        let path = path.as_ref();
        let display = path.display();
        let file = std::fs::File::open(path)
            .map_err(|e| format!("Failed to read HalfKP file '{display}': {e}"))?;
        let metadata = file
            .metadata()
            .map_err(|e| format!("Failed to read HalfKP file metadata '{display}': {e}"))?;
        if !metadata.is_file() {
            return Err(format!(
                "HalfKP path '{display}' is not a regular file (fail-closed)"
            ));
        }
        let file_len = metadata.len();

        let mut reader =
            BufReader::with_capacity(SHA256_STREAM_CHUNK_BYTES, HashingReader::new(file));
        let mut magic = [0u8; 8];
        if file_len >= HALFKP_LEGACY_MAGIC.len() as u64 {
            reader
                .read_exact(&mut magic)
                .map_err(|e| format!("Failed to read HalfKP magic header from '{display}': {e}"))?;
            if &magic == HALFKP_LEGACY_MAGIC {
                return Err(
                    "Legacy HalfKP format TABU_HKP is not supported by the scaled evaluator; re-export the original float checkpoint with `tabula-shogi export-halfkp`"
                        .to_string(),
                );
            }
        }

        if file_len != HALFKP_EXPECTED_FILE_BYTES {
            return Err(format!(
                "HalfKP file size mismatch: got {file_len} bytes, expected {HALFKP_EXPECTED_FILE_BYTES} bytes"
            ));
        }
        if &magic != HALFKP_MAGIC {
            return Err(format!(
                "Invalid HalfKP magic header: expected {}",
                String::from_utf8_lossy(HALFKP_MAGIC)
            ));
        }

        type StreamReader = BufReader<HashingReader<std::fs::File>>;
        let read_u32 = |r: &mut StreamReader| -> Result<u32, String> {
            let mut buf = [0u8; 4];
            r.read_exact(&mut buf)
                .map_err(|e| format!("Failed to read HalfKP u32 from '{display}': {e}"))?;
            Ok(u32::from_le_bytes(buf))
        };
        let read_i32 = |r: &mut StreamReader| -> Result<i32, String> {
            let mut buf = [0u8; 4];
            r.read_exact(&mut buf)
                .map_err(|e| format!("Failed to read HalfKP i32 from '{display}': {e}"))?;
            Ok(i32::from_le_bytes(buf))
        };

        let in_size = read_u32(&mut reader)? as usize;
        let hid_size = read_u32(&mut reader)? as usize;
        if in_size != HALFKP_INPUT_SIZE || hid_size != HALFKP_HIDDEN_SIZE {
            return Err(format!(
                "HalfKP size mismatch: got {in_size}x{hid_size}, expected {HALFKP_INPUT_SIZE}x{HALFKP_HIDDEN_SIZE}"
            ));
        }

        let mut row_bytes = [0u8; HALFKP_HIDDEN_SIZE * 2];
        let mut feature_weights = Vec::with_capacity(HALFKP_INPUT_SIZE);
        for _ in 0..HALFKP_INPUT_SIZE {
            reader.read_exact(&mut row_bytes).map_err(|e| {
                format!("Failed to read HalfKP feature weights from '{display}': {e}")
            })?;
            let mut row = [0i16; HALFKP_HIDDEN_SIZE];
            let (chunks, _) = row_bytes.as_chunks::<2>();
            for (dst, &chunk) in row.iter_mut().zip(chunks) {
                *dst = i16::from_le_bytes(chunk);
            }
            feature_weights.push(HalfKPFeatureRow(row));
        }

        reader
            .read_exact(&mut row_bytes)
            .map_err(|e| format!("Failed to read HalfKP feature biases from '{display}': {e}"))?;
        let mut feature_biases = [0i16; HALFKP_HIDDEN_SIZE];
        let (bias_chunks, _) = row_bytes.as_chunks::<2>();
        for (dst, &chunk) in feature_biases.iter_mut().zip(bias_chunks) {
            *dst = i16::from_le_bytes(chunk);
        }

        let mut out_bytes = [0u8; HALFKP_HIDDEN_SIZE * 4];
        reader
            .read_exact(&mut out_bytes)
            .map_err(|e| format!("Failed to read HalfKP output weights from '{display}': {e}"))?;
        let mut output_weights = [0i16; HALFKP_HIDDEN_SIZE * 2];
        let (out_chunks, _) = out_bytes.as_chunks::<2>();
        for (dst, &chunk) in output_weights.iter_mut().zip(out_chunks) {
            *dst = i16::from_le_bytes(chunk);
        }

        let output_bias = read_i32(&mut reader)?;

        let mut trailing = [0u8; 1];
        let extra = reader
            .read(&mut trailing)
            .map_err(|e| format!("Failed to verify EOF on HalfKP file '{display}': {e}"))?;
        if extra != 0 {
            return Err(format!(
                "HalfKP file size mismatch: unexpected trailing bytes beyond {HALFKP_EXPECTED_FILE_BYTES} bytes in '{display}'"
            ));
        }

        let (sha256, bytes_read) = reader.into_inner().into_digest();
        if bytes_read != HALFKP_EXPECTED_FILE_BYTES {
            return Err(format!(
                "HalfKP file size mismatch: read {bytes_read} bytes, expected {HALFKP_EXPECTED_FILE_BYTES} bytes"
            ));
        }

        Ok((
            HalfKPEvaluator {
                feature_weights,
                feature_biases,
                output_weights,
                output_bias,
            },
            sha256,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finny_table_populates_caches_falls_back_and_clears_cleanly() {
        let eval = HalfKPEvaluator::new();
        let mut finny = HalfKPFinnyTable::new();
        assert_eq!(finny.heap_bytes(), 2 * 81 * 608);
        assert!(finny.entries.iter().all(|e| !e.valid));
        assert_eq!(finny.owner_ptr, 0);

        let pos_a = Position::from_sfen("4k4/9/4P4/9/4r4/9/4G4/4K4/9 b Gp 1").unwrap();
        let k_b = HalfKPEvaluator::get_king_sq(&pos_a, Color::Black).index();
        let mut acc = [0i32; HALFKP_HIDDEN_SIZE];

        // 1. Uninitialized entry populates and matches full recomputation
        finny.refresh_into(&eval, &pos_a, Color::Black, &mut acc);
        assert!(finny.entries[k_b].valid);
        assert_eq!(acc, eval.compute_accumulator_full(&pos_a, Color::Black));
        let ptr_align = finny.entries[k_b].accumulation.as_ptr() as usize;
        assert_eq!(ptr_align % 32, 0);

        // 2. Identical position produces exact zero-delta cache hit
        let mut acc2 = [0i32; HALFKP_HIDDEN_SIZE];
        finny.refresh_into(&eval, &pos_a, Color::Black, &mut acc2);
        assert_eq!(acc2, acc);

        // 3. Drastically different position with same king square (delta > active) refreshes cleanly
        let sparse = Position::from_sfen("4k4/9/9/9/9/9/9/9/4K4 b - 1").unwrap();
        let k_b_sparse = HalfKPEvaluator::get_king_sq(&sparse, Color::Black).index();
        let crowded = Position::from_sfen("4k4/9/9/9/9/9/9/9/4K4 b 18P4L4N4S4G2B2R 1").unwrap();
        let mut acc_s = [0i32; HALFKP_HIDDEN_SIZE];
        finny.refresh_into(&eval, &crowded, Color::Black, &mut acc_s);
        assert_eq!(acc_s, eval.compute_accumulator_full(&crowded, Color::Black));
        // Moving from 40 features -> 2 features: delta (38 subs) > active (2) triggers full fallback
        finny.refresh_into(&eval, &sparse, Color::Black, &mut acc_s);
        assert_eq!(acc_s, eval.compute_accumulator_full(&sparse, Color::Black));
        assert!(finny.entries[k_b_sparse].valid);

        // 4. clear() invalidates all entries and resets owner pointer
        finny.clear();
        assert!(finny.entries.iter().all(|e| !e.valid));
        assert_eq!(finny.owner_ptr, 0);
    }
}
