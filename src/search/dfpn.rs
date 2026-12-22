use crate::board::Position;
use crate::movegen::MoveGenerator;
use crate::types::Move;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

pub const DFPN_INFINITY: u32 = 100_000_000;
pub const DFPN_DEFAULT_MAX_NODES: u32 = 300_000;
/// Default fixed-capacity flat transposition table size: 16 MiB (strictly within 8–16 MiB).
pub const DFPN_DEFAULT_TABLE_BYTES: usize = 16 * 1024 * 1024;
/// Maximum recursion ply depth for root df-pn (keeps stack usage well below Windows 1 MiB limit).
pub const DFPN_MAX_PLY: usize = 80;

const DFPN_BUCKET_SIZE: usize = 4;
const DFPN_TIME_CHECK_MASK: u32 = 63;
const DFPN_MATE_PLY_UNKNOWN: u16 = u16::MAX;
const DFPN_MOVE_POOL_CAP: usize = 8192;
const DFPN_VERIFY_BUDGET: u32 = 4096;
const FLAG_IS_OR: u8 = 1;

/// Complete outcome of a root df-pn mate search, including cycle-safe PV and exact mate ply count.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DfpnResult {
    pub is_mate: bool,
    pub best_move: Option<Move>,
    pub mate_plies: u32,
    pub pv: Vec<Move>,
    pub nodes: u32,
    pub aborted: bool,
}

impl DfpnResult {
    fn no_mate(nodes: u32, aborted: bool) -> Self {
        Self {
            is_mate: false,
            best_move: None,
            mate_plies: 0,
            pv: Vec::new(),
            nodes,
            aborted,
        }
    }
}

/// Fixed-size 32-byte slot inside the pre-allocated flat df-pn transposition table.
#[derive(Clone, Copy, Debug)]
#[repr(C)]
struct DfpnSlot {
    hash: u64,
    pn: u32,
    dn: u32,
    work: u32,
    best_move: u16,
    generation: u16,
    mate_plies: u16,
    flags: u8,
    _reserved: [u8; 5],
}

const _: () = assert!(
    std::mem::size_of::<DfpnSlot>() == 32,
    "DfpnSlot must be strictly 32 bytes"
);

impl DfpnSlot {
    const EMPTY: Self = Self {
        hash: 0,
        pn: 0,
        dn: 0,
        work: 0,
        best_move: 0,
        generation: 0,
        mate_plies: DFPN_MATE_PLY_UNKNOWN,
        flags: 0,
        _reserved: [0; 5],
    };

    #[inline(always)]
    fn make_slot(
        hash: u64,
        is_or: bool,
        pn: u32,
        dn: u32,
        work: u32,
        best_move: Option<Move>,
        mate_plies: u16,
    ) -> Self {
        Self {
            hash,
            pn,
            dn,
            work,
            best_move: best_move.map_or(0, Move::as_u16),
            generation: 0,
            mate_plies,
            flags: if is_or { FLAG_IS_OR } else { 0 },
            _reserved: [0; 5],
        }
    }

    #[inline(always)]
    fn is_or(&self) -> bool {
        (self.flags & FLAG_IS_OR) != 0
    }

    #[inline(always)]
    fn retention_class(&self) -> u8 {
        if self.pn == 0 || self.dn == 0 {
            // Preserve proven and disproven terminal/interior results over unresolved frontier nodes.
            1
        } else {
            0
        }
    }

    #[inline(always)]
    fn best_move_opt(&self) -> Option<Move> {
        Move::from_u16(self.best_move)
    }
}

/// Bounded, generation-tagged 4-way set-associative flat hash table for root df-pn.
/// Zero heap allocations occur after construction.
struct DfpnFlatTable {
    slots: Box<[DfpnSlot]>,
    bucket_mask: usize,
    generation: u16,
}

impl DfpnFlatTable {
    fn new(table_bytes: usize) -> Self {
        let slot_size = std::mem::size_of::<DfpnSlot>();
        let min_slots = DFPN_BUCKET_SIZE;
        let requested_slots = (table_bytes / slot_size).max(min_slots);
        // Round down to a power of two >= DFPN_BUCKET_SIZE so memory never exceeds table_bytes
        // (unless table_bytes < 1 bucket, in which case we clamp to 1 bucket = 128 B).
        let mut slot_count = min_slots;
        while slot_count.saturating_mul(2) <= requested_slots {
            slot_count *= 2;
        }
        let bucket_count = slot_count / DFPN_BUCKET_SIZE;
        Self {
            slots: vec![DfpnSlot::EMPTY; slot_count].into_boxed_slice(),
            bucket_mask: bucket_count - 1,
            generation: 1,
        }
    }

    #[inline(always)]
    fn byte_size(&self) -> usize {
        self.slots.len() * std::mem::size_of::<DfpnSlot>()
    }

    #[inline(always)]
    fn bucket_start(&self, hash: u64) -> usize {
        ((hash as usize) & self.bucket_mask) * DFPN_BUCKET_SIZE
    }

    /// O(1) generation bump for consecutive searches; hard-clears only on u16 wraparound.
    fn next_generation(&mut self) {
        if self.generation == u16::MAX {
            self.slots.fill(DfpnSlot::EMPTY);
            self.generation = 1;
        } else {
            self.generation += 1;
        }
    }

    /// Explicitly zeros all slots and resets generation to 1.
    fn clear_all(&mut self) {
        self.slots.fill(DfpnSlot::EMPTY);
        self.generation = 1;
    }

    #[inline(always)]
    fn get(&self, hash: u64, is_or: bool) -> Option<DfpnSlot> {
        let start = self.bucket_start(hash);
        let generation = self.generation;
        for slot in &self.slots[start..start + DFPN_BUCKET_SIZE] {
            if slot.generation == generation && slot.hash == hash && slot.is_or() == is_or {
                return Some(*slot);
            }
        }
        None
    }

    #[inline]
    fn store(&mut self, slot: DfpnSlot) {
        let start = self.bucket_start(slot.hash);
        let generation = self.generation;
        let is_or = slot.is_or();
        let new_slot = DfpnSlot { generation, ..slot };

        let bucket = &mut self.slots[start..start + DFPN_BUCKET_SIZE];

        // 1. Update matching slot in place.
        for existing in bucket.iter_mut() {
            if existing.generation == generation
                && existing.hash == new_slot.hash
                && existing.is_or() == is_or
            {
                *existing = new_slot;
                return;
            }
        }

        // 2. Claim an empty or stale-generation slot.
        for existing in bucket.iter_mut() {
            if existing.generation != generation {
                *existing = new_slot;
                return;
            }
        }

        // 3. Replace lowest-priority entry (prefer keeping proven/disproven and larger work).
        let mut victim_idx = 0usize;
        let mut victim_class = bucket[0].retention_class();
        let mut victim_work = bucket[0].work;
        for (i, existing) in bucket.iter().enumerate().skip(1) {
            let cls = existing.retention_class();
            if cls < victim_class || (cls == victim_class && existing.work < victim_work) {
                victim_idx = i;
                victim_class = cls;
                victim_work = existing.work;
            }
        }
        bucket[victim_idx] = new_slot;
    }
}

#[derive(Clone, Copy)]
struct MidResult {
    pn: u32,
    dn: u32,
    mate_plies: u16,
    best_move: Option<Move>,
    /// True when the result depends on an ancestor cycle, prior 4-fold repetition, or ply cap
    /// and therefore must NOT be persisted as a permanent disproof in the flat table.
    cycle_dep: bool,
    /// True when search stopped early due to `stop_flag`, deadline, or `max_nodes`.
    stopped: bool,
}

impl MidResult {
    #[inline(always)]
    fn stopped() -> Self {
        Self {
            pn: 1,
            dn: 1,
            mate_plies: DFPN_MATE_PLY_UNKNOWN,
            best_move: None,
            cycle_dep: false,
            stopped: true,
        }
    }

    #[inline(always)]
    fn disproven(cycle_dep: bool) -> Self {
        Self {
            pn: DFPN_INFINITY,
            dn: 0,
            mate_plies: DFPN_MATE_PLY_UNKNOWN,
            best_move: None,
            cycle_dep,
            stopped: false,
        }
    }

    #[inline(always)]
    fn proven(mate_plies: u16, best_move: Option<Move>) -> Self {
        Self {
            pn: 0,
            dn: DFPN_INFINITY,
            mate_plies,
            best_move,
            cycle_dep: false,
            stopped: false,
        }
    }
}

struct DfpnExpandArgs {
    hash: u64,
    pool_start: usize,
    pool_end: usize,
    target_pn: u32,
    target_dn: u32,
    is_or_node: bool,
    ply: usize,
    start_nodes: u32,
}

pub struct DfpnSolver {
    table: DfpnFlatTable,
    move_scratch: Vec<Move>,
    move_pool: Vec<Move>,
    /// Parallel stack aligned with `move_pool`: `true` marks a child disproven in this frame due to
    /// an ancestor cycle / history repetition / ply cap without polluting the flat table.
    move_pool_disproven: Vec<bool>,
    /// Active search-path Zobrist hashes from root to current node (for cycle/GHI detection).
    path_hashes: Vec<u64>,
    root_history_len: usize,
    max_nodes: u32,
    nodes_searched: u32,
    aborted: bool,
}

impl Default for DfpnSolver {
    fn default() -> Self {
        Self::new(DFPN_DEFAULT_MAX_NODES)
    }
}

impl DfpnSolver {
    pub fn new(max_nodes: u32) -> Self {
        Self::with_table_bytes(max_nodes, DFPN_DEFAULT_TABLE_BYTES)
    }

    /// Creates a `DfpnSolver` with an explicit bounded flat table size in bytes
    /// (rounded down to a power-of-two slot count >= 4 slots).
    pub fn with_table_bytes(max_nodes: u32, table_bytes: usize) -> Self {
        DfpnSolver {
            table: DfpnFlatTable::new(table_bytes),
            move_scratch: Vec::with_capacity(128),
            move_pool: Vec::with_capacity(DFPN_MOVE_POOL_CAP),
            move_pool_disproven: Vec::with_capacity(DFPN_MOVE_POOL_CAP),
            path_hashes: Vec::with_capacity(DFPN_MAX_PLY + 2),
            root_history_len: 0,
            max_nodes,
            nodes_searched: 0,
            aborted: false,
        }
    }

    /// Returns the fixed byte capacity of the flat transposition table.
    #[inline]
    pub fn table_bytes(&self) -> usize {
        self.table.byte_size()
    }

    /// Updates the per-search node limit without reallocating the flat table.
    #[inline]
    pub fn set_max_nodes(&mut self, max_nodes: u32) {
        self.max_nodes = max_nodes;
    }

    /// Returns the current per-search node limit.
    #[inline]
    pub fn max_nodes(&self) -> u32 {
        self.max_nodes
    }

    /// Explicitly clears the flat transposition table and resets its generation counter.
    pub fn clear(&mut self) {
        self.table.clear_all();
    }

    /// Current generation tag (for tests/diagnostics).
    #[cfg(test)]
    fn generation(&self) -> u16 {
        self.table.generation
    }

    /// Forces the generation tag (for wraparound regression tests).
    #[cfg(test)]
    fn set_generation_for_test(&mut self, generation: u16) {
        self.table.generation = generation;
    }

    /// 詰み探索のエントリポイント
    /// 詰みがあれば (true, Some(初回王手)) を返し、詰みがなければ (false, None) を返す
    pub fn solve(&mut self, pos: &mut Position) -> (bool, Option<Move>) {
        self.solve_with_limit(pos, None, None)
    }

    /// 停止フラグ・時間締切付きの詰み探索
    pub fn solve_with_limit(
        &mut self,
        pos: &mut Position,
        stop_flag: Option<&AtomicBool>,
        deadline: Option<Instant>,
    ) -> (bool, Option<Move>) {
        let res = self.solve_full(pos, stop_flag, deadline);
        (res.is_mate, res.best_move)
    }

    /// 停止フラグ・時間締切付きの詰み探索（詰み手数・サイクル安全なPVを含む詳細結果を返す）
    pub fn solve_full(
        &mut self,
        pos: &mut Position,
        stop_flag: Option<&AtomicBool>,
        deadline: Option<Instant>,
    ) -> DfpnResult {
        self.table.next_generation();
        self.move_scratch.clear();
        self.move_pool.clear();
        self.move_pool_disproven.clear();
        self.path_hashes.clear();
        self.nodes_searched = 0;
        self.aborted = false;

        if self.should_abort(stop_flag, deadline) {
            self.aborted = true;
            return DfpnResult::no_mate(0, true);
        }

        // Fail-closed: if the root position is already at 4-fold repetition, it cannot be a mate.
        if pos.repetition_count() >= 4 {
            return DfpnResult::no_mate(0, false);
        }

        self.root_history_len = pos.hash_history.len();
        self.path_hashes.push(pos.hash);

        let root_res = self.mid(
            pos,
            DFPN_INFINITY,
            DFPN_INFINITY,
            true,
            0,
            stop_flag,
            deadline,
        );

        self.path_hashes.pop();

        if self.aborted {
            return DfpnResult::no_mate(self.nodes_searched, true);
        }
        if root_res.pn != 0 || root_res.stopped {
            return DfpnResult::no_mate(self.nodes_searched, false);
        }

        let Some((pv, pv_complete)) = self.reconstruct_pv(pos, root_res.best_move) else {
            // Fail-closed: if PV verification caught an illegal move, cycle, or repetition escape,
            // reject the proof rather than risking a false checkmate report.
            return DfpnResult::no_mate(self.nodes_searched, false);
        };

        // Bounded off-PV proof-tree cycle check closes the GHI gap on cached `pn == 0` subtrees.
        let mut verify_visited = Vec::with_capacity(DFPN_MAX_PLY + 2);
        verify_visited.push(pos.hash);
        let mut verify_budget = DFPN_VERIFY_BUDGET;
        if !self.verify_proof_no_cycle(pos, true, 0, &mut verify_visited, &mut verify_budget) {
            return DfpnResult::no_mate(self.nodes_searched, false);
        }

        let best_move = pv.first().copied();
        let mate_plies = if pv_complete {
            pv.len() as u32
        } else if root_res.mate_plies != DFPN_MATE_PLY_UNKNOWN && root_res.mate_plies > 0 {
            root_res.mate_plies as u32
        } else {
            pv.len() as u32
        };

        DfpnResult {
            is_mate: best_move.is_some(),
            best_move,
            mate_plies,
            pv,
            nodes: self.nodes_searched,
            aborted: false,
        }
    }

    /// Bounded recursive check that off-PV defense branches inside a proven mate tree do not
    /// conceal an ancestor-cycle or 4-fold repetition escape via cached `pn == 0` reuse (GHI).
    fn verify_proof_no_cycle(
        &self,
        pos: &mut Position,
        is_or: bool,
        ply: usize,
        visited: &mut Vec<u64>,
        budget: &mut u32,
    ) -> bool {
        if *budget == 0 || ply >= DFPN_MAX_PLY {
            return true;
        }
        *budget -= 1;

        if is_or {
            let Some(slot) = self.table.get(pos.hash, true) else {
                return true;
            };
            if slot.pn != 0 {
                return true;
            }
            let Some(mv) = slot.best_move_opt() else {
                return true;
            };
            let checks = MoveGenerator::generate_checks(pos);
            if !checks.contains(&mv) {
                return true;
            }
            pos.do_move(mv);
            let repeats = visited.contains(&pos.hash) || self.has_prior_fourfold(pos);
            let ok = if repeats {
                false
            } else {
                visited.push(pos.hash);
                let inner = self.verify_proof_no_cycle(pos, false, ply + 1, visited, budget);
                visited.pop();
                inner
            };
            pos.undo_move();
            ok
        } else {
            let evasions = MoveGenerator::generate_evasions(pos);
            if evasions.is_empty() {
                return true;
            }
            for mv in evasions {
                if *budget == 0 {
                    break;
                }
                pos.do_move(mv);
                let repeats = visited.contains(&pos.hash) || self.has_prior_fourfold(pos);
                let ok = if repeats {
                    false
                } else {
                    visited.push(pos.hash);
                    let inner = self.verify_proof_no_cycle(pos, true, ply + 1, visited, budget);
                    visited.pop();
                    inner
                };
                pos.undo_move();
                if !ok {
                    return false;
                }
            }
            true
        }
    }

    /// Reconstructs a cycle-safe, legal mating PV starting from `pos`.
    /// Returns `Some((pv, pv_complete))` when the root move is verified legal and non-repeating,
    /// or `None` if verification detects an illegal root move, repetition escape, or PV cycle.
    fn reconstruct_pv(
        &mut self,
        pos: &mut Position,
        root_hint: Option<Move>,
    ) -> Option<(Vec<Move>, bool)> {
        let mut pv: Vec<Move> = Vec::with_capacity(16);
        let mut visited: Vec<u64> = Vec::with_capacity(DFPN_MAX_PLY + 2);
        visited.push(pos.hash);

        let mut is_or = true;
        let mut pv_complete = false;
        let mut pushed = 0usize;
        let mut failed = false;

        for step in 0..DFPN_MAX_PLY {
            if is_or {
                MoveGenerator::generate_checks_into(pos, &mut self.move_scratch);
                if self.move_scratch.is_empty() {
                    if step == 0 {
                        failed = true;
                    }
                    break;
                }

                let mut chosen: Option<Move> = None;
                let mut best_ply = u16::MAX;
                let mut fallback_hint_valid = false;

                let n_checks = self.move_scratch.len();
                for i in 0..n_checks {
                    let mv = self.move_scratch[i];
                    pos.do_move(mv);
                    let child_hash = pos.hash;
                    let repeats = visited.contains(&child_hash) || self.has_prior_fourfold(pos);
                    let entry = if repeats {
                        None
                    } else {
                        self.table.get(child_hash, false)
                    };
                    pos.undo_move();

                    if repeats {
                        continue;
                    }
                    if step == 0 && root_hint == Some(mv) {
                        fallback_hint_valid = true;
                    }
                    if let Some(slot) = entry
                        && slot.pn == 0
                    {
                        let slot_ply = slot.mate_plies;
                        if chosen.is_none() || slot_ply < best_ply {
                            chosen = Some(mv);
                            best_ply = slot_ply;
                        }
                    }
                }

                let next_mv = if let Some(mv) = chosen {
                    mv
                } else if step == 0 && fallback_hint_valid {
                    root_hint.expect("fallback_hint_valid guarantees Some")
                } else {
                    if step == 0 {
                        failed = true;
                    }
                    break;
                };

                pos.do_move(next_mv);
                pushed += 1;
                pv.push(next_mv);
                visited.push(pos.hash);
                is_or = false;
            } else {
                MoveGenerator::generate_evasions_into(pos, &mut self.move_scratch);
                if self.move_scratch.is_empty() {
                    // Genuine checkmate verified: defender has zero legal evasions.
                    pv_complete = true;
                    break;
                }

                let mut chosen: Option<Move> = None;
                let mut worst_known_ply = 0u16;
                let mut any_unknown_ply = false;
                let mut any_missing_or_unproven = false;

                let n_evasions = self.move_scratch.len();
                for i in 0..n_evasions {
                    let mv = self.move_scratch[i];
                    pos.do_move(mv);
                    let child_hash = pos.hash;
                    let repeats = visited.contains(&child_hash) || self.has_prior_fourfold(pos);
                    let entry = if repeats {
                        None
                    } else {
                        self.table.get(child_hash, true)
                    };
                    pos.undo_move();

                    if repeats {
                        // Defender has a repetition escape (perpetual check / 4-fold): reject proof!
                        failed = true;
                        break;
                    }
                    match entry {
                        Some(slot) if slot.pn == 0 => {
                            if slot.mate_plies == DFPN_MATE_PLY_UNKNOWN {
                                any_unknown_ply = true;
                                if chosen.is_none() {
                                    chosen = Some(mv);
                                }
                            } else if !any_unknown_ply
                                && (chosen.is_none() || slot.mate_plies > worst_known_ply)
                            {
                                chosen = Some(mv);
                                worst_known_ply = slot.mate_plies;
                            }
                        }
                        _ => {
                            any_missing_or_unproven = true;
                        }
                    }
                }

                if failed || any_missing_or_unproven {
                    break;
                }

                let Some(next_mv) = chosen else {
                    break;
                };
                pos.do_move(next_mv);
                pushed += 1;
                pv.push(next_mv);
                visited.push(pos.hash);
                is_or = true;
            }
        }

        for _ in 0..pushed {
            pos.undo_move();
        }

        if failed || pv.is_empty() {
            None
        } else {
            Some((pv, pv_complete))
        }
    }

    #[inline(always)]
    fn should_abort(&self, stop_flag: Option<&AtomicBool>, deadline: Option<Instant>) -> bool {
        if stop_flag.is_some_and(|flag| flag.load(Ordering::Relaxed)) {
            return true;
        }
        if deadline.is_some_and(|dl| Instant::now() >= dl) {
            return true;
        }
        false
    }

    #[inline(always)]
    fn has_prior_fourfold(&self, pos: &Position) -> bool {
        self.root_history_len > 1 && pos.repetition_count() >= 4
    }

    /// Multiple Iterative Deepening (MID) による証明数・反証数探索
    /// is_or_node: 王手をかける側（攻め方）が手番のとき true, 王手を外す側（受け方）が手番のとき false
    #[allow(clippy::too_many_arguments)]
    fn mid(
        &mut self,
        pos: &mut Position,
        target_pn: u32,
        target_dn: u32,
        is_or_node: bool,
        ply: usize,
        stop_flag: Option<&AtomicBool>,
        deadline: Option<Instant>,
    ) -> MidResult {
        if self.aborted {
            return MidResult::stopped();
        }
        if self.nodes_searched >= self.max_nodes {
            return MidResult::stopped();
        }
        self.nodes_searched += 1;
        if (self.nodes_searched & DFPN_TIME_CHECK_MASK) == 0
            && self.should_abort(stop_flag, deadline)
        {
            self.aborted = true;
            return MidResult::stopped();
        }

        if ply >= DFPN_MAX_PLY {
            // Do not persist depth-cap disproofs in the flat table; fail-closed against false mates.
            return MidResult::disproven(true);
        }

        let hash = pos.hash;
        let start_nodes = self.nodes_searched;

        // O(1) reuse for already-proven or history-independent disproven entries.
        if let Some(entry) = self.table.get(hash, is_or_node) {
            if entry.pn == 0 {
                return MidResult::proven(entry.mate_plies, entry.best_move_opt());
            }
            if entry.dn == 0 {
                return MidResult::disproven(false);
            }
        }

        // 子節点の生成（再利用バッファで毎ノードのヒープ確保を回避）
        if is_or_node {
            // OR節点: 相手玉に王手をかける合法手のみ（打ち歩詰め除外済み）
            MoveGenerator::generate_checks_into(pos, &mut self.move_scratch);
        } else {
            // AND節点: 自玉の王手を回避する合法手
            MoveGenerator::generate_evasions_into(pos, &mut self.move_scratch);
        }

        // 終端状態の判定
        if self.move_scratch.is_empty() {
            if is_or_node {
                // 王手がない = 攻め失敗 (反証)
                self.table.store(DfpnSlot::make_slot(
                    hash,
                    true,
                    DFPN_INFINITY,
                    0,
                    1,
                    None,
                    DFPN_MATE_PLY_UNKNOWN,
                ));
                return MidResult::disproven(false);
            } else {
                // 王手回避手がない = 詰み成立！ (証明、詰み距離 0)
                self.table.store(DfpnSlot::make_slot(
                    hash,
                    false,
                    0,
                    DFPN_INFINITY,
                    1,
                    None,
                    0,
                ));
                return MidResult::proven(0, None);
            }
        }

        // テーブルに初期エントリがなければ登録
        if self.table.get(hash, is_or_node).is_none() {
            self.table.store(DfpnSlot::make_slot(
                hash,
                is_or_node,
                1,
                1,
                1,
                None,
                DFPN_MATE_PLY_UNKNOWN,
            ));
        }

        let pool_start = self.move_pool.len();
        self.move_pool.extend_from_slice(&self.move_scratch);
        let pool_end = self.move_pool.len();
        self.move_pool_disproven.resize(pool_end, false);

        let res = self.mid_expand(
            pos,
            DfpnExpandArgs {
                hash,
                pool_start,
                pool_end,
                target_pn,
                target_dn,
                is_or_node,
                ply,
                start_nodes,
            },
            stop_flag,
            deadline,
        );

        self.move_pool.truncate(pool_start);
        self.move_pool_disproven.truncate(pool_start);
        res
    }

    #[inline(always)]
    fn store_if_untainted(&mut self, slot: DfpnSlot, any_child_cycle_dep: bool) -> bool {
        let is_tainted_disproof = slot.dn == 0 && any_child_cycle_dep;
        if !is_tainted_disproof {
            self.table.store(slot);
        }
        is_tainted_disproof
    }

    fn mid_expand(
        &mut self,
        pos: &mut Position,
        args: DfpnExpandArgs,
        stop_flag: Option<&AtomicBool>,
        deadline: Option<Instant>,
    ) -> MidResult {
        let DfpnExpandArgs {
            hash,
            pool_start,
            pool_end,
            target_pn,
            target_dn,
            is_or_node,
            ply,
            start_nodes,
        } = args;

        let mut any_child_cycle_dep = false;

        loop {
            if self.aborted || self.nodes_searched >= self.max_nodes {
                return MidResult::stopped();
            }

            let best_m: Option<Move>;
            let best_child_idx: usize;
            let mut current_pn: u32;
            let mut current_dn: u32;
            let mut node_mate_plies = DFPN_MATE_PLY_UNKNOWN;

            if is_or_node {
                // OR節点: pn = min(child.pn), dn = sum(child.dn)
                current_dn = 0;
                let mut chosen_idx = pool_start;
                let mut best_child_move = self.move_pool[pool_start];
                let mut min_child_pn = DFPN_INFINITY;
                let mut second_min_pn = DFPN_INFINITY;
                let mut min_child_pn_dn = 1;
                let mut proven_move: Option<Move> = None;
                let mut best_proven_ply = DFPN_MATE_PLY_UNKNOWN;

                for idx in pool_start..pool_end {
                    let mv = self.move_pool[idx];
                    let (child_pn, child_dn, child_ply) = if self.move_pool_disproven[idx] {
                        any_child_cycle_dep = true;
                        (DFPN_INFINITY, 0, DFPN_MATE_PLY_UNKNOWN)
                    } else {
                        pos.do_move(mv);
                        let child_hash = pos.hash;
                        let is_cycle =
                            self.path_hashes.contains(&child_hash) || self.has_prior_fourfold(pos);
                        let res = if is_cycle {
                            self.move_pool_disproven[idx] = true;
                            any_child_cycle_dep = true;
                            (DFPN_INFINITY, 0, DFPN_MATE_PLY_UNKNOWN)
                        } else if let Some(entry) = self.table.get(child_hash, false) {
                            (entry.pn, entry.dn, entry.mate_plies)
                        } else {
                            (1, 1, DFPN_MATE_PLY_UNKNOWN)
                        };
                        pos.undo_move();
                        res
                    };

                    if child_pn == 0 {
                        let cand_ply = if child_ply == DFPN_MATE_PLY_UNKNOWN {
                            DFPN_MATE_PLY_UNKNOWN
                        } else {
                            child_ply.saturating_add(1)
                        };
                        if proven_move.is_none() || cand_ply < best_proven_ply {
                            proven_move = Some(mv);
                            best_proven_ply = cand_ply;
                        }
                    }

                    if child_pn < min_child_pn {
                        second_min_pn = min_child_pn;
                        min_child_pn = child_pn;
                        best_child_move = mv;
                        chosen_idx = idx;
                        min_child_pn_dn = child_dn;
                    } else if child_pn < second_min_pn {
                        second_min_pn = child_pn;
                    }

                    current_dn = current_dn.saturating_add(child_dn);
                }

                current_pn = min_child_pn;
                if let Some(pm) = proven_move {
                    best_m = Some(pm);
                    node_mate_plies = best_proven_ply;
                    current_pn = 0;
                } else {
                    best_m = Some(best_child_move);
                }
                best_child_idx = chosen_idx;

                // 終了条件チェック
                if current_pn == 0 {
                    let work = self.nodes_searched.saturating_sub(start_nodes).max(1);
                    self.table.store(DfpnSlot::make_slot(
                        hash,
                        true,
                        0,
                        current_dn,
                        work,
                        best_m,
                        node_mate_plies,
                    ));
                    return MidResult::proven(node_mate_plies, best_m);
                }
                if current_pn >= target_pn || current_dn >= target_dn {
                    let work = self.nodes_searched.saturating_sub(start_nodes).max(1);
                    let is_tainted_disproof = self.store_if_untainted(
                        DfpnSlot::make_slot(
                            hash,
                            true,
                            current_pn,
                            current_dn,
                            work,
                            best_m,
                            DFPN_MATE_PLY_UNKNOWN,
                        ),
                        any_child_cycle_dep,
                    );
                    return MidResult {
                        pn: current_pn,
                        dn: current_dn,
                        mate_plies: DFPN_MATE_PLY_UNKNOWN,
                        best_move: best_m,
                        cycle_dep: is_tainted_disproof,
                        stopped: false,
                    };
                }

                // 最善手の子ノードを展開 (目標証明数・反証数を設定)
                let sub_target_pn = target_pn.min(second_min_pn.saturating_add(1));
                let sub_target_dn =
                    target_dn.saturating_sub(current_dn.saturating_sub(min_child_pn_dn));

                pos.do_move(best_child_move);
                self.path_hashes.push(pos.hash);
                let child_res = self.mid(
                    pos,
                    sub_target_pn,
                    sub_target_dn,
                    false,
                    ply + 1,
                    stop_flag,
                    deadline,
                );
                self.path_hashes.pop();
                pos.undo_move();

                if child_res.stopped || self.aborted {
                    return MidResult::stopped();
                }

                if child_res.pn == 0 {
                    let cand_ply = if child_res.mate_plies == DFPN_MATE_PLY_UNKNOWN {
                        DFPN_MATE_PLY_UNKNOWN
                    } else {
                        child_res.mate_plies.saturating_add(1)
                    };
                    let work = self.nodes_searched.saturating_sub(start_nodes).max(1);
                    self.table.store(DfpnSlot::make_slot(
                        hash,
                        true,
                        0,
                        current_dn,
                        work,
                        Some(best_child_move),
                        cand_ply,
                    ));
                    return MidResult::proven(cand_ply, Some(best_child_move));
                }

                if child_res.dn == 0 && child_res.cycle_dep {
                    self.move_pool_disproven[best_child_idx] = true;
                    any_child_cycle_dep = true;
                }
            } else {
                // AND節点: pn = sum(child.pn), dn = min(child.dn)
                current_pn = 0;
                let mut min_child_dn = DFPN_INFINITY;
                let mut second_min_dn = DFPN_INFINITY;
                let mut best_child_move = self.move_pool[pool_start];
                let mut min_child_dn_pn = 1;
                let mut max_proven_ply = 0u16;
                let mut any_unknown_ply = false;
                let mut worst_proven_move: Option<Move> = None;

                for idx in pool_start..pool_end {
                    let mv = self.move_pool[idx];
                    pos.do_move(mv);
                    let child_hash = pos.hash;
                    let is_cycle =
                        self.path_hashes.contains(&child_hash) || self.has_prior_fourfold(pos);
                    let (child_pn, child_dn, child_ply) = if is_cycle {
                        any_child_cycle_dep = true;
                        (DFPN_INFINITY, 0, DFPN_MATE_PLY_UNKNOWN)
                    } else if let Some(entry) = self.table.get(child_hash, true) {
                        (entry.pn, entry.dn, entry.mate_plies)
                    } else {
                        (1, 1, DFPN_MATE_PLY_UNKNOWN)
                    };
                    pos.undo_move();

                    if is_cycle {
                        // Defender can escape via repetition / perpetual check: disproven for attacker.
                        return MidResult::disproven(true);
                    }

                    if child_pn == 0 {
                        if child_ply == DFPN_MATE_PLY_UNKNOWN {
                            any_unknown_ply = true;
                        } else {
                            let cand_ply = child_ply.saturating_add(1);
                            if worst_proven_move.is_none() || cand_ply > max_proven_ply {
                                max_proven_ply = cand_ply;
                                worst_proven_move = Some(mv);
                            }
                        }
                    }

                    if child_dn < min_child_dn {
                        second_min_dn = min_child_dn;
                        min_child_dn = child_dn;
                        best_child_move = mv;
                        min_child_dn_pn = child_pn;
                    } else if child_dn < second_min_dn {
                        second_min_dn = child_dn;
                    }

                    current_pn = current_pn.saturating_add(child_pn);
                }

                current_dn = min_child_dn;
                if current_pn == 0 {
                    node_mate_plies = if any_unknown_ply {
                        DFPN_MATE_PLY_UNKNOWN
                    } else {
                        max_proven_ply
                    };
                    best_m = worst_proven_move.or(Some(best_child_move));
                } else {
                    best_m = Some(best_child_move);
                }

                if current_pn == 0 {
                    let work = self.nodes_searched.saturating_sub(start_nodes).max(1);
                    self.table.store(DfpnSlot::make_slot(
                        hash,
                        false,
                        0,
                        current_dn,
                        work,
                        best_m,
                        node_mate_plies,
                    ));
                    return MidResult::proven(node_mate_plies, best_m);
                }
                if current_pn >= target_pn || current_dn >= target_dn {
                    let work = self.nodes_searched.saturating_sub(start_nodes).max(1);
                    let is_tainted_disproof = self.store_if_untainted(
                        DfpnSlot::make_slot(
                            hash,
                            false,
                            current_pn,
                            current_dn,
                            work,
                            best_m,
                            DFPN_MATE_PLY_UNKNOWN,
                        ),
                        any_child_cycle_dep,
                    );
                    return MidResult {
                        pn: current_pn,
                        dn: current_dn,
                        mate_plies: DFPN_MATE_PLY_UNKNOWN,
                        best_move: best_m,
                        cycle_dep: is_tainted_disproof,
                        stopped: false,
                    };
                }

                let sub_target_dn = target_dn.min(second_min_dn.saturating_add(1));
                let sub_target_pn =
                    target_pn.saturating_sub(current_pn.saturating_sub(min_child_dn_pn));

                pos.do_move(best_child_move);
                self.path_hashes.push(pos.hash);
                let child_res = self.mid(
                    pos,
                    sub_target_pn,
                    sub_target_dn,
                    true,
                    ply + 1,
                    stop_flag,
                    deadline,
                );
                self.path_hashes.pop();
                pos.undo_move();

                if child_res.stopped || self.aborted {
                    return MidResult::stopped();
                }

                if child_res.dn == 0 {
                    if !child_res.cycle_dep {
                        let work = self.nodes_searched.saturating_sub(start_nodes).max(1);
                        self.table.store(DfpnSlot::make_slot(
                            hash,
                            false,
                            DFPN_INFINITY,
                            0,
                            work,
                            Some(best_child_move),
                            DFPN_MATE_PLY_UNKNOWN,
                        ));
                    }
                    return MidResult::disproven(child_res.cycle_dep);
                }
            }

            let work = self.nodes_searched.saturating_sub(start_nodes).max(1);
            self.store_if_untainted(
                DfpnSlot::make_slot(
                    hash,
                    is_or_node,
                    current_pn,
                    current_dn,
                    work,
                    best_m,
                    node_mate_plies,
                ),
                any_child_cycle_dep,
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::board::Position;

    #[test]
    fn flat_table_default_size_within_8_to_16_mib() {
        let solver = DfpnSolver::new(DFPN_DEFAULT_MAX_NODES);
        let bytes = solver.table_bytes();
        assert!(
            (8 * 1024 * 1024..=16 * 1024 * 1024).contains(&bytes),
            "default df-pn flat table must be 8–16 MiB, got {bytes} B"
        );
        assert_eq!(bytes, 16 * 1024 * 1024);
    }

    #[test]
    fn flat_table_generation_wraparound_clears_stale_entries() {
        let mut solver = DfpnSolver::with_table_bytes(1000, 4096);
        let fake_hash = 0xDEAD_BEEF_CAFE_BABEu64;
        solver.set_generation_for_test(u16::MAX);
        solver.table.store(DfpnSlot::make_slot(
            fake_hash,
            true,
            0,
            DFPN_INFINITY,
            10,
            None,
            1,
        ));
        assert!(solver.table.get(fake_hash, true).is_some());

        solver.table.next_generation();
        assert_eq!(solver.generation(), 1);
        assert!(
            solver.table.get(fake_hash, true).is_none(),
            "stale slot must be cleared on u16 generation wraparound"
        );
    }

    #[test]
    fn flat_table_with_tiny_capacity_still_solves_and_does_not_leak() {
        let mut solver = DfpnSolver::with_table_bytes(20_000, 4096);
        assert_eq!(solver.table_bytes(), 4096);
        let mut pos = Position::from_sfen("7sk/9/7PP/9/9/9/9/9/4K4 b 2G 1").unwrap();
        let before = pos.to_sfen();
        let res = solver.solve_full(&mut pos, None, None);
        assert_eq!(pos.to_sfen(), before);
        assert!(
            res.is_mate,
            "tiny 4 KiB flat table must still prove 3-ply mate"
        );
        assert!(res.best_move.is_some());
        assert!(!res.pv.is_empty());

        // Under extreme thrashing (128 B = 1 bucket = 4 slots), solver must still terminate
        // cleanly without panicking, mutating pos, or exceeding its fixed byte bound.
        let mut extreme = DfpnSolver::with_table_bytes(500, 128);
        assert_eq!(extreme.table_bytes(), 128);
        let extreme_res = extreme.solve_full(&mut pos, None, None);
        assert_eq!(pos.to_sfen(), before);
        assert!(extreme_res.nodes <= 500);
    }
}
