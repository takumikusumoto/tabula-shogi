use super::aspiration::AspirationWindow;
use super::lmr::{LMR_MIN_DEPTH, LMR_MIN_MOVE_NUM, LmrInput, lmr_reduction};
use super::ordering::{
    CounterMoveTable, FROM_OR_DROP_COUNT, HistoryTable, MoveOrderer, MovePicker, PlyMoveScratch,
    apply_history_gravity, history_bonus, move_from_or_drop_index,
};
use super::pruning::{
    MovePruningInput, MovePruningNode, NmpInput, can_null_move_prune, can_reverse_futility_prune,
    is_king_entering_enemy_zone, is_king_in_or_entering_enemy_zone, may_give_check,
    nmp_child_depth, nmp_cutoff_score, refine_eval_with_tt,
};
use super::time_mgr::{TimeControl, TimeManager};
use super::tt::{NodeType, TranspositionTable};
use crate::board::Position;
use crate::book::OpeningBook;
use crate::movegen::MoveGenerator;
use crate::types::{Color, Move};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

pub(crate) const INF: i32 = 30_000;
pub(crate) const MATE_SCORE: i32 = 28_000;

// --- 探索パラメータ定数 ---
const TIME_CHECK_INTERVAL: u64 = 1024;
const MATE_SCORE_TT_MARGIN: i32 = 500;
const MAX_TIMED_DEPTH: u8 = 32;
/// Check Extension の安全上限（`depth <= MAX_TIMED_DEPTH` の範囲で `negamax` 側の延長到達 ply を
/// `32 + 19 = 51` 以下に抑え、`qsearch` 含む全体の再帰深さは `check_node_and_time` の `ply >= 64` で打ち切る）
const CHECK_EXT_MAX_DEPTH: u8 = 20;
const CHECK_EXT_MAX_PLY: usize = 32;
/// Stage B メモリ規律: 探索エンジン構造体インラインサイズおよびヒューリスティック配列合計の上限（1 MiB 未満）
const MAX_SEARCH_ENGINE_INLINE_BYTES: usize = 1024 * 1024;
#[cfg(test)]
const MAX_SEARCH_HEURISTIC_BYTES: usize = 1024 * 1024;

/// Check Extension の延長量（王手中かつ `depth < CHECK_EXT_MAX_DEPTH && ply < CHECK_EXT_MAX_PLY` のみ +1）
#[inline(always)]
const fn check_extension(in_check: bool, depth: u8, ply: usize) -> u8 {
    if in_check && depth < CHECK_EXT_MAX_DEPTH && ply < CHECK_EXT_MAX_PLY {
        1
    } else {
        0
    }
}

/// 探索結果の詳細種別（通常完了、探索中断、定跡ヒット、詰み証明、入玉宣言勝ち、合法手なし）
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SearchOutcome {
    /// 反復深化が指定深さまで正常に完了
    Completed {
        depth: u8,
        score: i32,
        best_move: Option<Move>,
    },
    /// ノード数制限または時間切れにより反復深化が途中で中断
    Aborted {
        completed_depth: u8,
        fallback_score: i32,
        best_move: Option<Move>,
    },
    /// 定跡データベースによる着手（探索未実施）
    Book { best_move: Move },
    /// df-pn 詰み探索による証明完了
    MateProven { score: i32, best_move: Option<Move> },
    /// 公式 27 点法による入玉宣言勝ち（ルート局面で即時成立）
    DeclarationWin,
    /// 合法手なし（投了局面）
    NoLegalMoves,
}

impl SearchOutcome {
    #[inline]
    pub fn best_move(&self) -> Option<Move> {
        match *self {
            SearchOutcome::Completed { best_move, .. } => best_move,
            SearchOutcome::Aborted { best_move, .. } => best_move,
            SearchOutcome::Book { best_move } => Some(best_move),
            SearchOutcome::MateProven { best_move, .. } => best_move,
            SearchOutcome::DeclarationWin | SearchOutcome::NoLegalMoves => None,
        }
    }

    #[inline]
    pub fn score(&self) -> i32 {
        match *self {
            SearchOutcome::Completed { score, .. } => score,
            SearchOutcome::Aborted { fallback_score, .. } => fallback_score,
            SearchOutcome::Book { .. } => 0,
            SearchOutcome::MateProven { score, .. } => score,
            SearchOutcome::DeclarationWin => MATE_SCORE,
            SearchOutcome::NoLegalMoves => -MATE_SCORE,
        }
    }

    /// 完了した反復深化の深さを返す（定跡・入玉宣言・合法手なし等の非反復深化ケースは 0、ただし MateProven は 1）
    #[inline]
    pub fn completed_depth(&self) -> u8 {
        match *self {
            SearchOutcome::Completed { depth, .. } => depth,
            SearchOutcome::Aborted {
                completed_depth, ..
            } => completed_depth,
            SearchOutcome::Book { .. }
            | SearchOutcome::DeclarationWin
            | SearchOutcome::NoLegalMoves => 0,
            SearchOutcome::MateProven { .. } => 1,
        }
    }

    /// 深読み再評価（ラベル生成）に安全に採用できる評価値を取得
    /// 定跡（Book）・入玉宣言（DeclarationWin）・探索中断（Aborted）は信頼できる深さの評価値ではないため絶対に採用しない
    #[inline]
    pub fn reliable_score_for_relabel(&self, min_depth: u8) -> Option<i32> {
        match *self {
            SearchOutcome::Completed { depth, score, .. } if depth >= min_depth => Some(score),
            SearchOutcome::MateProven { score, .. } => Some(score),
            _ => None,
        }
    }
}

/// 1 反復深化ステップ完了時の進捗情報（USI info 等の上位アダプタ向け）
#[derive(Debug, Clone)]
pub struct SearchInfo {
    pub depth: u8,
    pub score: i32,
    pub elapsed_ms: u64,
    pub nodes: u64,
    pub nps: u64,
    pub hashfull: u32,
    pub pv: Vec<Move>,
}

impl SearchInfo {
    /// 詰みスコアなら `Some(mate_in_plies_signed)`、通常評価値なら `None` を返す
    pub fn mate_in(&self) -> Option<i32> {
        if self.score.abs() >= MATE_SCORE - 100 {
            let mate_in = if self.score > 0 {
                ((MATE_SCORE - self.score) + 1) / 2
            } else {
                -((MATE_SCORE + self.score) + 1) / 2
            };
            Some(mate_in)
        } else {
            None
        }
    }
}

/// 探索中のイベント通知（SearchEngine から標準出力を分離するためのアダプタ境界）
#[derive(Debug, Clone)]
pub enum SearchEvent {
    DeclarationWin,
    BookMove(Move),
    IllegalBookMove(Move),
    MateFound {
        best_move: Move,
        plies: u32,
        pv: Vec<Move>,
    },
    Iteration(SearchInfo),
}

pub(super) struct SearchContext<'a> {
    pub(super) time_mgr: &'a TimeManager,
    pub(super) stop_flag: &'a Arc<AtomicBool>,
    pub(super) max_nodes: Option<u64>,
}

#[derive(Clone, Copy)]
struct DfpnPrecheck {
    max_nodes: u32,
    require_near_king_guard: bool,
    allow_dynamic_budget: bool,
}

#[derive(Clone, Copy)]
struct KingDanger {
    any_near: bool,
    strong: bool,
}

struct RootSearchSpec {
    start_depth: u8,
    max_depth: u8,
    use_aspiration: bool,
    check_time_budget: bool,
    check_book: bool,
    dfpn_precheck: Option<DfpnPrecheck>,
    stop_on_mate: bool,
    stop_on_single_move: bool,
    emit_pv: bool,
    advance_tt_generation: bool,
    depth_skip_thread_id: usize,
}

/// Deterministic Lazy SMP depth-skip diversification table `(period, phase)`.
/// Helpers skip depths strictly between `start_depth` and `max_depth` when `depth % period == phase`.
const HELPER_SKIP_TABLE: [(u8, u8); 6] = [
    (2, 1), // thread 1: start 2 -> 2, 4, 6, 8, ...
    (2, 0), // thread 2: start 1 -> 1, 3, 5, 7, ...
    (3, 1), // thread 3: start 2 -> 2, 3, 5, 6, 8, 9, ...
    (3, 2), // thread 4: start 1 -> 1, 3, 4, 6, 7, 9, ...
    (4, 1), // thread 5: start 2 -> 2, 3, 4, 6, 7, 8, ...
    (4, 2), // thread 6: start 1 -> 1, 3, 4, 5, 7, 8, ...
];

/// Returns `true` when helper `thread_id` should skip `depth` to diversify shared TT coverage.
/// Main thread (`thread_id == 0`), `start_depth`, and `max_depth` are never skipped.
#[inline]
pub(crate) fn helper_skips_depth(
    thread_id: usize,
    depth: u8,
    start_depth: u8,
    max_depth: u8,
) -> bool {
    if thread_id == 0 || depth <= start_depth || depth >= max_depth {
        return false;
    }
    let (period, phase) = HELPER_SKIP_TABLE[(thread_id - 1) % HELPER_SKIP_TABLE.len()];
    depth % period == phase
}

/// 失敗静手バッファ用の 2B パックドキー（上位: `from_or_drop` `0..88`、下位 7bit: `to_sq` `0..81`）
#[derive(Clone, Copy)]
#[repr(transparent)]
struct PackedQuietKey(u16);

impl PackedQuietKey {
    const EMPTY: Self = Self(0);

    #[inline(always)]
    fn pack(from_idx: usize, to_idx: usize) -> Self {
        Self(((from_idx as u16) << 7) | (to_idx as u16))
    }

    #[inline(always)]
    fn unpack(self) -> (usize, usize) {
        ((self.0 >> 7) as usize, (self.0 & 0x7F) as usize)
    }
}

pub struct SearchEngine {
    pub tt: Arc<TranspositionTable>,
    nodes: u64,
    killer_moves: [[Option<Move>; 2]; 64],
    counter_moves: CounterMoveTable,
    pub(super) history: HistoryTable,
    eval_mode: crate::eval::EvalMode,
    pub max_nodes: Option<u64>,
    pub use_book: bool,
    halfkp_acc_stack: crate::eval::HalfKPAccumulatorStack,
    pub(super) ply_move_scratch: Vec<PlyMoveScratch>,
    /// ply 別の試行済み静手バッファ（再帰スタック外、2B パックドキー × 64 手 × 64 ply = 8 KiB）
    ply_tried_quiets: Box<[[PackedQuietKey; 64]; 64]>,
    null_move_history_len: Option<usize>,
    /// Lazy-allocated root-only df-pn solver (reused across moves; stays `None` on helper threads).
    dfpn_solver: Option<Box<super::dfpn::DfpnSolver>>,
}

const _: () = assert!(
    std::mem::size_of::<SearchEngine>() < MAX_SEARCH_ENGINE_INLINE_BYTES,
    "SearchEngine inline size (including heuristic arrays) must stay strictly below 1 MiB"
);

impl SearchEngine {
    pub fn new(tt_size_mb: usize) -> Self {
        Self::with_shared_tt(Arc::new(TranspositionTable::new(tt_size_mb)))
    }

    /// 探索ノード数を取得
    pub fn nodes(&self) -> u64 {
        self.nodes
    }

    pub fn with_shared_tt(tt: Arc<TranspositionTable>) -> Self {
        let mut engine = SearchEngine {
            tt,
            nodes: 0,
            killer_moves: [[None; 2]; 64],
            counter_moves: [[[0; 81]; FROM_OR_DROP_COUNT]; 2],
            history: [[[0; 81]; FROM_OR_DROP_COUNT]; 2],
            eval_mode: crate::eval::EvalMode::Hce,
            max_nodes: None,
            use_book: true,
            halfkp_acc_stack: crate::eval::HalfKPAccumulatorStack::new(),
            ply_move_scratch: (0..66).map(|_| PlyMoveScratch::default()).collect(),
            ply_tried_quiets: Box::new([[PackedQuietKey::EMPTY; 64]; 64]),
            null_move_history_len: None,
            dfpn_solver: None,
        };
        engine.reset_heuristics();
        engine
    }

    /// Takes ownership of the lazily allocated root df-pn solver (if present) so `UsiHandler` can
    /// share a single bounded flat table between `go` and `go mate`.
    pub fn take_dfpn_solver(&mut self) -> Option<Box<super::dfpn::DfpnSolver>> {
        self.dfpn_solver.take()
    }

    /// Installs a reusable root df-pn solver on this `SearchEngine`.
    pub fn set_dfpn_solver(&mut self, solver: Box<super::dfpn::DfpnSolver>) {
        self.dfpn_solver = Some(solver);
    }

    pub fn with_eval_mode(mut self, eval_mode: crate::eval::EvalMode) -> Self {
        self.set_eval_mode(eval_mode);
        self
    }

    /// Returns the active evaluation mode.
    #[inline]
    pub fn eval_mode(&self) -> &crate::eval::EvalMode {
        &self.eval_mode
    }

    /// Switches the active evaluation mode, clearing the HalfKP accumulator stack and Finny Table
    /// whenever the evaluator identity changes (preserving them across identical `Arc` instances).
    pub fn set_eval_mode(&mut self, eval_mode: crate::eval::EvalMode) {
        let same_eval = self.eval_mode.same_identity(&eval_mode);
        self.eval_mode = eval_mode;
        if !same_eval {
            self.halfkp_acc_stack.clear();
        }
    }

    pub fn with_use_book(mut self, use_book: bool) -> Self {
        self.use_book = use_book;
        self
    }

    /// ルート局面でのアキュムレータ初期化 (探索開始時に一度だけ全計算)
    fn init_root_accumulator(&mut self, pos: &Position) {
        if let crate::eval::EvalMode::HalfKP(ref halfkp) = self.eval_mode {
            self.halfkp_acc_stack.init_root(halfkp, pos);
        }
    }

    /// 既に `pos.do_move(mv)` された局面上で HalfKP 遅延差分記録・本体クロージャ実行・`undo_move` を行う共通ヘルパー
    #[inline(always)]
    fn run_with_applied_move<R>(
        &mut self,
        pos: &mut Position,
        mv: Move,
        next_ply: usize,
        f: impl FnOnce(&mut Self, &mut Position) -> R,
    ) -> R {
        if matches!(self.eval_mode, crate::eval::EvalMode::HalfKP(_)) {
            self.halfkp_acc_stack.push_move(pos, mv, next_ply);
        }
        let result = f(self, pos);
        pos.undo_move();
        result
    }

    /// 疑似合法手に対して do_move +（枝刈り候補なら王手判定を先に行い非王手は即巻き戻し）+ 遅延合法性チェック + HalfKP 差分更新 + undo_move を組で保証する
    /// 枝刈りまたは非合法手の場合はアキュムレータを更新せず即 undo して `None` を返す。
    /// クロージャ引数 `gives_check_verified` は枝刈り候補を通過した王手手で `true` を渡し、LMR 側の二重王手判定を省く。
    #[inline(always)]
    fn with_pseudo_legal_move_guarded<R>(
        &mut self,
        pos: &mut Position,
        mv: Move,
        next_ply: usize,
        prune_if_non_check: bool,
        f: impl FnOnce(&mut Self, &mut Position, bool) -> R,
    ) -> Option<R> {
        let us = pos.side_to_move;
        pos.do_move(mv);
        let gives_check_verified = if prune_if_non_check {
            if !pos.is_in_check(pos.side_to_move) {
                pos.undo_move();
                return None;
            }
            true
        } else {
            false
        };
        if !MoveGenerator::is_legal_after_do_move(pos, us, mv) {
            pos.undo_move();
            return None;
        }
        Some(
            self.run_with_applied_move(pos, mv, next_ply, |eng, p| f(eng, p, gives_check_verified)),
        )
    }

    /// 疑似合法手に対して do_move + 遅延合法性チェック + HalfKP 差分更新 + undo_move を組で保証する
    /// 非合法手（自殺手・打ち歩詰め）の場合はアキュムレータを更新せず即 undo して `None` を返す。
    #[inline(always)]
    pub(super) fn with_pseudo_legal_move<R>(
        &mut self,
        pos: &mut Position,
        mv: Move,
        next_ply: usize,
        f: impl FnOnce(&mut Self, &mut Position) -> R,
    ) -> Option<R> {
        self.with_pseudo_legal_move_guarded(pos, mv, next_ply, false, |eng, p, _| f(eng, p))
    }

    /// do_move と HalfKP アキュムレータ差分更新・undo_move を組で保証する内部遷移ヘルパー
    #[inline(always)]
    pub(super) fn with_move<R>(
        &mut self,
        pos: &mut Position,
        mv: Move,
        next_ply: usize,
        f: impl FnOnce(&mut Self, &mut Position) -> R,
    ) -> R {
        pos.do_move(mv);
        self.run_with_applied_move(pos, mv, next_ply, f)
    }

    /// do_null_move と HalfKP アキュムレータ継承・undo_null_move を組で保証する内部遷移ヘルパー
    #[inline(always)]
    fn with_null_move<R>(
        &mut self,
        pos: &mut Position,
        next_ply: usize,
        f: impl FnOnce(&mut Self, &mut Position) -> R,
    ) -> R {
        let prev_null_len = self.null_move_history_len;
        if self.null_move_history_len.is_none() {
            self.null_move_history_len = Some(pos.history.len());
        }
        pos.do_null_move();
        if matches!(self.eval_mode, crate::eval::EvalMode::HalfKP(_)) {
            self.halfkp_acc_stack.push_null_move(next_ply);
        }
        let result = f(self, pos);
        pos.undo_null_move();
        self.null_move_history_len = prev_null_len;
        result
    }

    /// ノード数上限・時間切れ・停止フラグ・最大手数ガードの共通チェック (negamax / qsearch 共用)
    #[inline(always)]
    pub(super) fn check_node_and_time(
        &mut self,
        pos: &Position,
        ply: usize,
        ctx: &SearchContext,
    ) -> Option<i32> {
        if ctx.stop_flag.load(Ordering::Relaxed) {
            return Some(0);
        }
        self.nodes += 1;
        if let Some(max_n) = ctx.max_nodes
            && self.nodes >= max_n
        {
            ctx.stop_flag.store(true, Ordering::Relaxed);
            return Some(self.evaluate_at_ply(pos, ply));
        }
        if self.nodes.is_multiple_of(TIME_CHECK_INTERVAL) && ctx.time_mgr.is_time_up() {
            ctx.stop_flag.store(true, Ordering::Relaxed);
            return Some(0);
        }
        if ply >= 64 {
            return Some(self.evaluate_at_ply(pos, ply));
        }
        None
    }

    /// デバッグビルド限定: HalfKP 差分アキュムレータとフル再計算の 100% bit-exact 一致検証
    /// `#[inline(never)]` でアウトライン化し、`negamax`/`quiescence` のスタックフレーム肥大を防ぐ。
    #[cfg(debug_assertions)]
    #[inline(never)]
    fn debug_verify_halfkp_accumulator(
        halfkp: &crate::eval::HalfKPEvaluator,
        acc: &crate::eval::HalfKPAccumulator,
        pos: &Position,
        ply: usize,
        diff_score: i32,
    ) {
        debug_assert!(
            acc.computed[0] && acc.computed[1],
            "HalfKP incremental accumulator must be computed for both perspectives at ply {ply} (sfen={})",
            pos.to_sfen()
        );
        let full_acc = halfkp.compute_accumulators_full(pos);
        debug_assert_eq!(
            acc.accumulation,
            full_acc.accumulation,
            "HalfKP incremental accumulator diverged from full recomputation at ply {ply} (sfen={})",
            pos.to_sfen()
        );
        let full_score = halfkp.evaluate_with_accumulator(pos, &full_acc);
        debug_assert_eq!(
            diff_score,
            full_score,
            "HalfKP incremental evaluation diverged from full recomputation at ply {ply} (sfen={})",
            pos.to_sfen()
        );
    }

    /// デバッグビルド限定: 未初期化アキュムレータ検出（`evaluate_at_ply` ホットパスからアウトライン化）
    #[cfg(debug_assertions)]
    #[inline(never)]
    fn debug_assert_halfkp_initialized(pos: &Position, ply: usize) {
        debug_assert!(
            false,
            "HalfKP incremental accumulator was not initialized at ply {ply} (sfen={})",
            pos.to_sfen()
        );
    }

    /// ply指定による高速局面評価 (HalfKP遅延差分アキュムレータ活用)
    #[inline(always)]
    pub(super) fn evaluate_at_ply(&mut self, pos: &Position, ply: usize) -> i32 {
        match &self.eval_mode {
            crate::eval::EvalMode::Hce => crate::eval::Evaluator::evaluate(pos),
            crate::eval::EvalMode::Nnue(nnue) => nnue.evaluate(pos),
            crate::eval::EvalMode::HalfKP(halfkp) => {
                if let Some(acc) = self.halfkp_acc_stack.ensure_computed(halfkp, pos, ply) {
                    let diff_score = halfkp.evaluate_with_accumulator(pos, acc);
                    #[cfg(debug_assertions)]
                    Self::debug_verify_halfkp_accumulator(halfkp, acc, pos, ply, diff_score);
                    diff_score
                } else {
                    #[cfg(debug_assertions)]
                    Self::debug_assert_halfkp_initialized(pos, ply);
                    halfkp.evaluate(pos)
                }
            }
        }
    }

    #[inline(always)]
    pub fn evaluate(&self, pos: &Position) -> i32 {
        self.eval_mode.evaluate(pos)
    }

    /// ヒューリスティクステーブルを全リセット
    fn reset_heuristics(&mut self) {
        self.nodes = 0;
        self.killer_moves = [[None; 2]; 64];
        self.counter_moves = [[[0; 81]; FROM_OR_DROP_COUNT]; 2];
        self.history = [[[0; 81]; FROM_OR_DROP_COUNT]; 2];
    }

    /// 新しいルート探索開始時のヒューリスティック更新（History 減衰・ply 局所 Killer 消去・Countermove 引き継ぎ）
    fn prepare_heuristics_for_new_search(&mut self) {
        self.killer_moves = [[None; 2]; 64];
        for color_tbl in &mut self.history {
            for row in color_tbl.iter_mut() {
                for cell in row.iter_mut() {
                    *cell /= 2;
                }
            }
        }
    }

    /// 静手（非捕獲・非成り、駒打ち含む）によるベータカット時の Killer / Countermove / History Gravity + Malus 更新
    #[inline]
    fn update_quiet_cutoff_heuristics(
        &mut self,
        us: Color,
        ply: usize,
        depth: u8,
        cutoff_mv: Move,
        counter_prev_mv: Option<Move>,
        tried_quiet_count: usize,
    ) {
        if ply < 64 && self.killer_moves[ply][0] != Some(cutoff_mv) {
            self.killer_moves[ply][1] = self.killer_moves[ply][0];
            self.killer_moves[ply][0] = Some(cutoff_mv);
        }
        if let Some(pm) = counter_prev_mv {
            self.record_counter_move(us, pm, cutoff_mv);
        }
        let bonus = history_bonus(depth);
        let color_hist = &mut self.history[us.index()];
        if let Some(from_idx) = move_from_or_drop_index(cutoff_mv) {
            apply_history_gravity(&mut color_hist[from_idx][cutoff_mv.to().index()], bonus);
        }
        if ply < 64 {
            for &key in &self.ply_tried_quiets[ply][..tried_quiet_count] {
                let (from_idx, to_idx) = key.unpack();
                apply_history_gravity(&mut color_hist[from_idx][to_idx], -bonus);
            }
        }
    }

    #[inline]
    fn probe_counter_move(&self, us: Color, prev_mv: Move) -> Option<Move> {
        let from_idx = move_from_or_drop_index(prev_mv)?;
        Move::from_u16(self.counter_moves[us.index()][from_idx][prev_mv.to().index()])
    }

    #[inline(always)]
    fn probe_history(&self, us: Color, mv: Move) -> i16 {
        match move_from_or_drop_index(mv) {
            Some(from_idx) => self.history[us.index()][from_idx][mv.to().index()],
            None => 0,
        }
    }

    #[inline]
    fn record_counter_move(&mut self, us: Color, prev_mv: Move, reply: Move) {
        if let Some(from_idx) = move_from_or_drop_index(prev_mv) {
            self.counter_moves[us.index()][from_idx][prev_mv.to().index()] = reply.as_u16();
        }
    }

    /// Clears thread-local heuristics, accumulator/Finny caches, and optional df-pn solver
    /// without redundantly zeroing the shared transposition table.
    pub fn clear_local_state(&mut self) {
        self.reset_heuristics();
        self.halfkp_acc_stack.clear();
        if let Some(solver) = self.dfpn_solver.as_mut() {
            solver.clear();
        }
    }

    pub fn clear(&mut self) {
        self.tt.clear();
        self.clear_local_state();
    }

    /// 自己対局・再評価用の固定深さ詳細探索 (結果種別 SearchOutcome を直接返却)
    pub fn search_fixed_depth_outcome(
        &mut self,
        pos: &mut Position,
        target_depth: u8,
    ) -> SearchOutcome {
        let stop_flag = Arc::new(AtomicBool::new(false));
        let tc = TimeControl {
            infinite: true,
            ..Default::default()
        };
        let time_mgr = TimeManager::new(&tc, pos.side_to_move);
        let ctx = SearchContext {
            time_mgr: &time_mgr,
            stop_flag: &stop_flag,
            max_nodes: self.max_nodes,
        };
        let spec = RootSearchSpec {
            start_depth: 1,
            max_depth: target_depth,
            use_aspiration: true,
            check_time_budget: false,
            check_book: self.use_book,
            dfpn_precheck: Some(DfpnPrecheck {
                max_nodes: 5_000,
                require_near_king_guard: true,
                allow_dynamic_budget: false,
            }),
            stop_on_mate: true,
            stop_on_single_move: false,
            emit_pv: false,
            advance_tt_generation: true,
            depth_skip_thread_id: 0,
        };
        self.run_root_search(pos, &spec, &ctx, None, |_| {})
    }

    /// 自己対局用の固定ノード数反復深化探索（結果種別 SearchOutcome を直接返却）
    /// `self.max_nodes` の暴走安全弁を上書きし、指定ノード予算内で反復深化を行う。
    /// 詰み証明・単一合法手・最大深さ到達時は早期終了する。
    pub fn search_fixed_nodes_outcome(
        &mut self,
        pos: &mut Position,
        max_nodes: u64,
    ) -> SearchOutcome {
        let stop_flag = Arc::new(AtomicBool::new(false));
        let tc = TimeControl {
            infinite: true,
            ..Default::default()
        };
        let time_mgr = TimeManager::new(&tc, pos.side_to_move);
        let ctx = SearchContext {
            time_mgr: &time_mgr,
            stop_flag: &stop_flag,
            max_nodes: Some(max_nodes.max(1)),
        };
        let spec = RootSearchSpec {
            start_depth: 1,
            max_depth: MAX_TIMED_DEPTH,
            use_aspiration: true,
            check_time_budget: false,
            check_book: self.use_book,
            dfpn_precheck: None,
            stop_on_mate: true,
            stop_on_single_move: true,
            emit_pv: false,
            advance_tt_generation: true,
            depth_skip_thread_id: 0,
        };
        self.run_root_search(pos, &spec, &ctx, None, |_| {})
    }

    /// 自己対局用の固定深さ探索 (最善手と探索スコアを返却)
    pub fn search_fixed_depth(
        &mut self,
        pos: &mut Position,
        target_depth: u8,
    ) -> (Option<Move>, i32) {
        let outcome = self.search_fixed_depth_outcome(pos, target_depth);
        (outcome.best_move(), outcome.score())
    }

    /// 各合法手の浅い探索評価値に基づき、ソフトマックス温度サンプリングによって着手を選択する
    pub fn search_with_temperature(
        &mut self,
        pos: &mut Position,
        target_depth: u8,
        temperature: f32,
        rng_seed: u64,
    ) -> (Option<Move>, i32) {
        // 1. 詰み探索 (df-pn Solver) の即時判定（玉周辺ガード付きで序盤の無駄探索を防止）
        if let Some(res) = self.probe_dfpn_mate(
            pos,
            DfpnPrecheck {
                max_nodes: 20_000,
                require_near_king_guard: true,
                allow_dynamic_budget: false,
            },
            None,
            None,
        ) {
            return (res.best_move, Self::dfpn_mate_score(res.mate_plies));
        }

        let mut legal_moves = MoveGenerator::generate_legal_moves(pos);
        if legal_moves.is_empty() {
            return (None, -MATE_SCORE);
        }

        if legal_moves.len() == 1 || temperature <= 0.01 {
            return self.search_fixed_depth(pos, target_depth);
        }

        self.nodes = 0;
        self.init_root_accumulator(pos);
        self.tt.new_search();
        self.prepare_heuristics_for_new_search();
        let stop_flag = Arc::new(AtomicBool::new(false));
        let tc = TimeControl {
            infinite: true,
            ..Default::default()
        };
        let time_mgr = TimeManager::new(&tc, pos.side_to_move);
        let ctx = SearchContext {
            time_mgr: &time_mgr,
            stop_flag: &stop_flag,
            max_nodes: self.max_nodes,
        };

        // 良い手から先に探索し、最善手より 350cp 超劣る大悪手を下界カットオフで高速枝刈り
        self.order_root_moves(pos, &mut legal_moves);
        let child_depth = target_depth.saturating_sub(1);
        let mut scored_moves: Vec<(Move, i32)> = Vec::with_capacity(legal_moves.len());
        let mut best_score = -INF;

        for &mv in &legal_moves {
            let lower_bound = if best_score > -INF + 400 {
                best_score - 351
            } else {
                -INF
            };
            let score = self.with_move(pos, mv, 1, |eng, p| {
                -eng.negamax(p, child_depth, -INF, -lower_bound, 1, true, &ctx)
            });
            if score > best_score {
                best_score = score;
            }
            scored_moves.push((mv, score));
        }

        // 詰みスコアがある場合は最善手を即採用
        if best_score >= MATE_SCORE - 200
            && let Some(&(best_mv, score)) = scored_moves.iter().find(|(_, s)| *s == best_score)
        {
            return (Some(best_mv), score);
        }

        // 温度スケーリング (歩1枚 = 100cp を基準とする)
        let t_cp = (temperature * 100.0).max(1.0);

        // ボルツマン重みの計算 (最善手から 350cp 以上劣る大悪手は除外)
        let prune_threshold = best_score - 350;
        let mut weights: Vec<f32> = Vec::with_capacity(scored_moves.len());

        for &(_, score) in &scored_moves {
            if score < prune_threshold {
                weights.push(0.0);
            } else {
                let delta = (score - best_score) as f32 / t_cp;
                weights.push(delta.exp());
            }
        }

        let total_weight: f32 = weights.iter().sum();
        if total_weight <= 0.0 {
            let best_entry = scored_moves.into_iter().max_by_key(|(_, s)| *s);
            return (best_entry.map(|(m, _)| m), best_score);
        }

        // 乱数による確率サンプリング
        let r_val = (rng_seed as f64) / (u64::MAX as f64);
        let mut target = (r_val as f32) * total_weight;

        for (i, &(mv, _score)) in scored_moves.iter().enumerate() {
            target -= weights[i];
            if target <= 0.0 {
                return (Some(mv), best_score);
            }
        }

        let best_entry = scored_moves.into_iter().max_by_key(|(_, s)| *s);
        (best_entry.map(|(m, _)| m), best_score)
    }

    #[inline]
    fn effective_max_nodes(&self, tc: &TimeControl) -> Option<u64> {
        match (self.max_nodes, tc.nodes.map(|n| n.max(1))) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        }
    }

    #[inline]
    fn effective_max_depth(tc: &TimeControl) -> u8 {
        tc.depth
            .map_or(MAX_TIMED_DEPTH, |d| d.clamp(1, MAX_TIMED_DEPTH))
    }

    fn timed_search_spec(&self, tc: &TimeControl, emit_pv: bool) -> RootSearchSpec {
        let dfpn_precheck = if tc.has_search_limit() {
            None
        } else {
            Some(DfpnPrecheck {
                max_nodes: super::time_mgr::DFPN_BASE_MAX_NODES,
                require_near_king_guard: false,
                allow_dynamic_budget: true,
            })
        };
        RootSearchSpec {
            start_depth: 1,
            max_depth: Self::effective_max_depth(tc),
            use_aspiration: true,
            check_time_budget: true,
            check_book: self.use_book,
            dfpn_precheck,
            stop_on_mate: true,
            stop_on_single_move: false,
            emit_pv,
            advance_tt_generation: true,
            depth_skip_thread_id: 0,
        }
    }

    /// 時間制御付きの反復深化探索（進捗イベントをアダプタへ通知）
    pub fn search_with_events(
        &mut self,
        pos: &mut Position,
        tc: &TimeControl,
        stop_flag: Arc<AtomicBool>,
        on_event: impl FnMut(SearchEvent),
    ) -> SearchOutcome {
        self.search_with_events_and_helpers(pos, tc, stop_flag, &mut [], on_event)
    }

    /// Timed iterative-deepening search that spawns persistent Lazy SMP helper engines strictly
    /// after advancing the shared TT generation (and skips helpers on `go nodes`, book moves,
    /// declaration wins, immediate df-pn mates, or positions with no legal moves).
    pub fn search_with_events_and_helpers(
        &mut self,
        pos: &mut Position,
        tc: &TimeControl,
        stop_flag: Arc<AtomicBool>,
        helpers: &mut [SearchEngine],
        on_event: impl FnMut(SearchEvent),
    ) -> SearchOutcome {
        let time_mgr = TimeManager::new(tc, pos.side_to_move);
        let ctx = SearchContext {
            time_mgr: &time_mgr,
            stop_flag: &stop_flag,
            max_nodes: self.effective_max_nodes(tc),
        };
        let spec = self.timed_search_spec(tc, true);
        let helper_launch = if tc.nodes.is_none() && !helpers.is_empty() {
            Some((helpers, tc))
        } else {
            None
        };
        self.run_root_search(pos, &spec, &ctx, helper_launch, on_event)
    }

    /// 時間制御付きの反復深化探索（標準出力や不要な PV 抽出を行わず最善手のみ返却）
    pub fn search(
        &mut self,
        pos: &mut Position,
        tc: &TimeControl,
        stop_flag: Arc<AtomicBool>,
    ) -> Option<Move> {
        let time_mgr = TimeManager::new(tc, pos.side_to_move);
        let ctx = SearchContext {
            time_mgr: &time_mgr,
            stop_flag: &stop_flag,
            max_nodes: self.effective_max_nodes(tc),
        };
        let spec = self.timed_search_spec(tc, false);
        self.run_root_search(pos, &spec, &ctx, None, |_| {})
            .best_move()
    }

    /// Lazy SMP ヘルパースレッド用探索ルーチン
    /// メインスレッドとは異なる初期深さ・深さスキップ周期で共有置換表を更新し、
    /// depth 1 以降は Aspiration Window を有効化する。
    pub fn search_helper(
        &mut self,
        pos: &mut Position,
        tc: &TimeControl,
        stop_flag: Arc<AtomicBool>,
        thread_id: usize,
    ) {
        let time_mgr = TimeManager::new(tc, pos.side_to_move);
        let ctx = SearchContext {
            time_mgr: &time_mgr,
            stop_flag: &stop_flag,
            max_nodes: self.effective_max_nodes(tc),
        };
        let max_depth = Self::effective_max_depth(tc);
        let start_depth = ((thread_id % 2) as u8 + 1).min(max_depth);
        let spec = RootSearchSpec {
            start_depth,
            max_depth,
            use_aspiration: true,
            check_time_budget: true,
            check_book: false,
            dfpn_precheck: None,
            stop_on_mate: false,
            stop_on_single_move: false,
            emit_pv: false,
            advance_tt_generation: false,
            depth_skip_thread_id: thread_id,
        };
        let _ = self.run_root_search(pos, &spec, &ctx, None, |_| {});
    }

    /// Runs `f` alongside scoped helper threads executing `search_helper` with `thread_id = 1..`,
    /// guaranteeing `stop_flag` is raised on exit or panic before joining all helpers.
    fn with_scoped_helpers<R>(
        pos: &mut Position,
        helper_launch: Option<(&mut [SearchEngine], &TimeControl)>,
        stop_flag: &Arc<AtomicBool>,
        f: impl FnOnce(&mut Position) -> R,
    ) -> R {
        struct StopOnDrop<'a>(&'a AtomicBool);
        impl Drop for StopOnDrop<'_> {
            fn drop(&mut self) {
                self.0.store(true, Ordering::Relaxed);
            }
        }

        let Some((helpers, tc)) = helper_launch.filter(|(h, _)| !h.is_empty()) else {
            return f(pos);
        };

        let mut helper_positions: Vec<Position> = (0..helpers.len()).map(|_| pos.clone()).collect();
        std::thread::scope(|scope| {
            let mut helper_handles = Vec::with_capacity(helpers.len());
            for (idx, (helper, helper_pos)) in helpers
                .iter_mut()
                .zip(helper_positions.iter_mut())
                .enumerate()
            {
                let helper_stop = Arc::clone(stop_flag);
                let thread_id = idx + 1;
                helper_handles.push(scope.spawn(move || {
                    helper.search_helper(helper_pos, tc, helper_stop, thread_id);
                }));
            }

            let result = {
                let _stop_guard = StopOnDrop(stop_flag.as_ref());
                f(pos)
            };

            for h in helper_handles {
                let _ = h.join();
            }
            result
        })
    }

    /// 全探索エントリポイントで共有される単一のルート反復深化エンジン
    fn run_root_search(
        &mut self,
        pos: &mut Position,
        spec: &RootSearchSpec,
        ctx: &SearchContext,
        helper_launch: Option<(&mut [SearchEngine], &TimeControl)>,
        mut on_event: impl FnMut(SearchEvent),
    ) -> SearchOutcome {
        // 0. 入玉宣言勝ち（27 点法）を最優先で即時判定（定跡照会・df-pn 事前探索・合法手生成より前）
        if pos.can_declare_win() {
            self.nodes = 0;
            on_event(SearchEvent::DeclarationWin);
            return SearchOutcome::DeclarationWin;
        }

        // 1. 定跡データベースの照会 (use_book が有効な場合のみ)
        if spec.check_book
            && let Some(book_move) = OpeningBook::probe(pos)
        {
            let legal_moves = MoveGenerator::generate_legal_moves(pos);
            if legal_moves.contains(&book_move) {
                on_event(SearchEvent::BookMove(book_move));
                return SearchOutcome::Book {
                    best_move: book_move,
                };
            } else {
                on_event(SearchEvent::IllegalBookMove(book_move));
            }
        }

        // 2. df-pn 詰み探索の事前チェック（時間制限・停止フラグを厳守し単独タイムアウトを防止）
        if let Some(precheck) = spec.dfpn_precheck
            && let Some(res) = self.probe_dfpn_mate(
                pos,
                precheck,
                Some(ctx.time_mgr),
                Some(ctx.stop_flag.as_ref()),
            )
            && let Some(mv) = res.best_move
        {
            let mate_score = Self::dfpn_mate_score(res.mate_plies);
            on_event(SearchEvent::MateFound {
                best_move: mv,
                plies: res.mate_plies,
                pv: res.pv,
            });
            return SearchOutcome::MateProven {
                best_move: Some(mv),
                score: mate_score,
            };
        }

        self.nodes = 0;
        self.init_root_accumulator(pos);

        let mut root_moves = MoveGenerator::generate_legal_moves(pos);
        if root_moves.is_empty() {
            return SearchOutcome::NoLegalMoves;
        }

        if spec.advance_tt_generation {
            self.tt.new_search();
        }
        self.prepare_heuristics_for_new_search();

        let root_eval = self.evaluate_at_ply(pos, 0);
        let root_static_eval = if pos.is_in_check(pos.side_to_move) {
            None
        } else {
            Some(root_eval)
        };
        let (best_move, best_score, completed_depth, aborted_mid_iteration) =
            Self::with_scoped_helpers(pos, helper_launch, ctx.stop_flag, |pos| {
                let mut best_move = root_moves[0];
                let mut best_score = root_eval;
                let mut completed_depth = 0u8;
                let mut aborted_mid_iteration = false;

                'deepening: for depth in spec.start_depth..=spec.max_depth {
                    if helper_skips_depth(
                        spec.depth_skip_thread_id,
                        depth,
                        spec.start_depth,
                        spec.max_depth,
                    ) {
                        continue;
                    }
                    if spec.check_time_budget && depth > 1 {
                        if ctx.stop_flag.load(Ordering::Relaxed) {
                            if completed_depth == 0 {
                                aborted_mid_iteration = true;
                            }
                            break;
                        }
                        if !ctx.time_mgr.should_continue_deepening() {
                            if completed_depth == 0 {
                                aborted_mid_iteration = true;
                            }
                            break;
                        }
                    }

                    let mut window = AspirationWindow::for_iteration(
                        spec.use_aspiration && completed_depth > 0,
                        depth,
                        best_score,
                    );

                    self.order_root_moves(pos, &mut root_moves);

                    let (iter_best_move, iter_score) = loop {
                        let alpha = window.alpha();
                        let beta = window.beta();
                        let mut current_alpha = alpha;
                        let mut loop_best_score = -INF;
                        let mut loop_best_move = None;

                        for (move_idx, &mv) in root_moves.iter().enumerate() {
                            if ctx.stop_flag.load(Ordering::Relaxed) {
                                aborted_mid_iteration = true;
                                break 'deepening;
                            }

                            let score = self.with_move(pos, mv, 1, |eng, p| {
                                if move_idx == 0 {
                                    -eng.negamax(p, depth - 1, -beta, -current_alpha, 1, true, ctx)
                                } else {
                                    let mut s = -eng.negamax(
                                        p,
                                        depth - 1,
                                        -current_alpha - 1,
                                        -current_alpha,
                                        1,
                                        true,
                                        ctx,
                                    );
                                    if ctx.stop_flag.load(Ordering::Relaxed) {
                                        return 0;
                                    }
                                    if s > current_alpha && s < beta {
                                        s = -eng.negamax(
                                            p,
                                            depth - 1,
                                            -beta,
                                            -current_alpha,
                                            1,
                                            true,
                                            ctx,
                                        );
                                    }
                                    s
                                }
                            });

                            // 中断した深さの結果は採用せず、ルートTTにも保存しない。
                            if ctx.stop_flag.load(Ordering::Relaxed) {
                                aborted_mid_iteration = true;
                                break 'deepening;
                            }

                            if score > loop_best_score {
                                loop_best_score = score;
                            }
                            if score > current_alpha {
                                current_alpha = score;
                                loop_best_move = Some(mv);
                            }
                            if current_alpha >= beta {
                                if move_idx > 0 {
                                    root_moves[..=move_idx].rotate_right(1);
                                }
                                break;
                            }
                        }

                        if !window.widen_on_fail(loop_best_score) {
                            break (loop_best_move, loop_best_score);
                        }

                        if ctx.stop_flag.load(Ordering::Relaxed)
                            || (spec.check_time_budget && ctx.time_mgr.is_time_up())
                        {
                            ctx.stop_flag.store(true, Ordering::Relaxed);
                            aborted_mid_iteration = true;
                            break 'deepening;
                        }
                    };

                    if let Some(bm) = iter_best_move {
                        best_move = bm;
                        best_score = iter_score;

                        self.tt.store(
                            pos.hash,
                            depth,
                            Self::score_to_tt(best_score, 0),
                            root_static_eval,
                            NodeType::Exact,
                            Some(best_move),
                        );
                        completed_depth = depth;

                        if spec.emit_pv {
                            let elapsed_ms = ctx.time_mgr.elapsed_ms().max(1);
                            let nps = ((self.nodes as u128 * 1000) / elapsed_ms as u128) as u64;
                            let pv = self.extract_pv(pos, best_move, depth);
                            on_event(SearchEvent::Iteration(SearchInfo {
                                depth,
                                score: best_score,
                                elapsed_ms,
                                nodes: self.nodes,
                                nps,
                                hashfull: self.tt.hashfull(),
                                pv,
                            }));
                        }

                        if spec.stop_on_mate && best_score.abs() >= MATE_SCORE - 100 {
                            break;
                        }
                    } else {
                        best_score = iter_score;
                        completed_depth = depth;
                    }

                    if spec.stop_on_single_move && root_moves.len() == 1 {
                        break;
                    }
                }

                (
                    best_move,
                    best_score,
                    completed_depth,
                    aborted_mid_iteration,
                )
            });

        if aborted_mid_iteration {
            SearchOutcome::Aborted {
                completed_depth,
                fallback_score: best_score,
                best_move: Some(best_move),
            }
        } else {
            SearchOutcome::Completed {
                depth: completed_depth,
                score: best_score,
                best_move: Some(best_move),
            }
        }
    }

    fn order_root_moves(&self, pos: &Position, root_moves: &mut [Move]) {
        let tt_move = self.tt.probe(pos.hash).and_then(|e| e.best_move);
        let prev_mv = pos.history.last().map(|rec| rec.mv);
        let counter_mv = prev_mv.and_then(|pm| self.probe_counter_move(pos.side_to_move, pm));
        MoveOrderer::order_moves(
            root_moves,
            pos,
            tt_move,
            &[None, None],
            counter_mv,
            Some(&self.history),
        );
    }

    #[inline(always)]
    fn dfpn_mate_score(mate_plies: u32) -> i32 {
        MATE_SCORE - (mate_plies.min(1000) as i32)
    }

    /// Inspects the 5×5 box around the opponent king and current check status in O(25) with zero
    /// allocations.
    fn king_danger_info(pos: &Position) -> KingDanger {
        let us = pos.side_to_move;
        let opp = us.opposite();
        let opp_in_check = pos.is_in_check(opp);
        let mut near_total = 0u8;
        let mut near_non_pawn = 0u8;
        if let Some(ks) = pos.king_sq[opp.index()] {
            for df in -2i8..=2 {
                for dr in -2i8..=2 {
                    if let Some(sq) = ks.offset(df, dr)
                        && let Some(p) = pos.board[sq.index()]
                        && p.color == us
                    {
                        near_total = near_total.saturating_add(1);
                        if p.piece_type != crate::types::PieceType::Pawn {
                            near_non_pawn = near_non_pawn.saturating_add(1);
                        }
                    }
                }
            }
        }
        let has_hand_piece = pos.hand[us.index()].iter().any(|&c| c > 0);
        KingDanger {
            any_near: opp_in_check || near_total > 0,
            strong: opp_in_check
                || near_non_pawn >= 1
                || near_total >= 2
                || (near_total >= 1 && has_hand_piece),
        }
    }

    fn probe_dfpn_mate(
        &mut self,
        pos: &mut Position,
        precheck: DfpnPrecheck,
        time_mgr: Option<&TimeManager>,
        stop_flag: Option<&AtomicBool>,
    ) -> Option<super::dfpn::DfpnResult> {
        if stop_flag.is_some_and(|flag| flag.load(Ordering::Relaxed)) {
            return None;
        }

        let danger = Self::king_danger_info(pos);
        let (max_nodes, deadline) = if precheck.allow_dynamic_budget
            && let Some(tm) = time_mgr
        {
            let budget = tm.dfpn_budget(danger.strong);
            (budget.max_nodes, budget.deadline)
        } else {
            (
                precheck.max_nodes,
                time_mgr.and_then(TimeManager::dfpn_deadline),
            )
        };

        if deadline.is_some_and(|dl| std::time::Instant::now() >= dl) {
            return None;
        }

        // Fast zero-alloc check existence gate using idle root scratch buffer.
        MoveGenerator::generate_checks_into(pos, &mut self.ply_move_scratch[0].raw);
        let has_checks = !self.ply_move_scratch[0].raw.is_empty();
        if !has_checks || (precheck.require_near_king_guard && !danger.any_near) {
            return None;
        }

        let solver = self
            .dfpn_solver
            .get_or_insert_with(|| Box::new(super::dfpn::DfpnSolver::new(max_nodes)));
        solver.set_max_nodes(max_nodes);
        let res = solver.solve_full(pos, stop_flag, deadline);
        if res.is_mate && res.best_move.is_some() {
            Some(res)
        } else {
            None
        }
    }

    #[inline]
    fn score_to_tt(score: i32, ply: usize) -> i32 {
        if score >= MATE_SCORE - MATE_SCORE_TT_MARGIN {
            score + (ply as i32)
        } else if score <= -MATE_SCORE + MATE_SCORE_TT_MARGIN {
            score - (ply as i32)
        } else {
            score
        }
    }

    #[inline]
    fn score_from_tt(score: i32, ply: usize) -> i32 {
        if score >= MATE_SCORE - MATE_SCORE_TT_MARGIN {
            score - (ply as i32)
        } else if score <= -MATE_SCORE + MATE_SCORE_TT_MARGIN {
            score + (ply as i32)
        } else {
            score
        }
    }

    /// 4 回千日手の評価（連続王手の千日手は王手側の反則負け、通常千日手は引き分け 0）
    /// 稀な千日手ノードでのみ呼ばれるため `#[inline(never)]` で `negamax` スタックフレーム肥大を防ぐ。
    #[inline(never)]
    pub(super) fn evaluate_repetition(&self, pos: &Position, ply: usize) -> i32 {
        if pos.hash_history.len() != pos.history.len() + 1
            || pos.hash_history.last() != Some(&pos.hash)
        {
            return 0;
        }
        let last_idx = pos.hash_history.len() - 1;
        let Some(first_idx) = pos.hash_history.iter().position(|&h| h == pos.hash) else {
            return 0;
        };
        if first_idx >= last_idx {
            return 0;
        }
        if self
            .null_move_history_len
            .is_some_and(|null_len| first_idx < null_len)
        {
            return 0;
        }

        let mut scratch = pos.clone();
        let mut black_moved = false;
        let mut black_all_checks = true;
        let mut white_moved = false;
        let mut white_all_checks = true;

        for _ in (first_idx + 1)..=last_idx {
            let gave_check = scratch.is_in_check(scratch.side_to_move);
            match scratch.side_to_move.opposite() {
                crate::types::Color::Black => {
                    black_moved = true;
                    if !gave_check {
                        black_all_checks = false;
                    }
                }
                crate::types::Color::White => {
                    white_moved = true;
                    if !gave_check {
                        white_all_checks = false;
                    }
                }
            }
            scratch.undo_move();
        }

        let black_perpetual = black_moved && black_all_checks;
        let white_perpetual = white_moved && white_all_checks;
        let checking_side = match (black_perpetual, white_perpetual) {
            (true, false) => Some(crate::types::Color::Black),
            (false, true) => Some(crate::types::Color::White),
            _ => None,
        };

        match checking_side {
            Some(side) if side == pos.side_to_move => -MATE_SCORE + (ply as i32),
            Some(_) => MATE_SCORE - (ply as i32),
            None => 0,
        }
    }

    /// Negamax + Alpha-Beta探索 (Null Move, LMR, Check Extension)
    #[allow(clippy::too_many_arguments)]
    fn negamax(
        &mut self,
        pos: &mut Position,
        mut depth: u8,
        mut alpha: i32,
        beta: i32,
        ply: usize,
        allow_null: bool,
        ctx: &SearchContext,
    ) -> i32 {
        if let Some(early_score) = self.check_node_and_time(pos, ply, ctx) {
            return early_score;
        }

        // 千日手判定（通常千日手は 0、連続王手の千日手は王手側の反則負け）
        if pos.repetition_count() >= 4 {
            return self.evaluate_repetition(pos, ply);
        }

        let in_check = pos.is_in_check(pos.side_to_move);

        // 入玉宣言勝ち（27 点法）: 非王手時に自玉が敵陣 3 段目以内かを 1 分岐で検査し成立時は勝ちスコア返却
        if !in_check && pos.can_declare_win_not_in_check() {
            return MATE_SCORE - (ply as i32);
        }

        // Check Extension (王手延長: 王手がかかっているときは深さを維持、ただし手数・深さ制限)
        depth += check_extension(in_check, depth, ply);

        // 葉ノード判定: 静止探索へ
        if depth == 0 {
            return super::qsearch::quiescence(self, pos, alpha, beta, ply, ctx);
        }

        let is_pv = beta - alpha > 1;
        let orig_alpha = alpha;

        // 置換表プローブ（PV ノードではカットオフを抑制し、tt_move・static_eval キャッシュ・境界情報のみ参照）
        let mut tt_move = None;
        let mut tt_static_eval = None;
        let mut tt_eval_bound = None;
        if let Some(entry) = self.tt.probe(pos.hash) {
            tt_move = entry.best_move;
            tt_static_eval = entry.static_eval;
            let tt_score = Self::score_from_tt(entry.score, ply);
            tt_eval_bound = Some((entry.node_type, tt_score));
            if !is_pv && entry.depth >= depth {
                match entry.node_type {
                    NodeType::Exact => return tt_score,
                    NodeType::LowerBound => {
                        if tt_score >= beta {
                            return tt_score;
                        }
                    }
                    NodeType::UpperBound => {
                        if tt_score <= alpha {
                            return tt_score;
                        }
                    }
                }
            }
        }

        // 静的評価値の取得（非王手ノードで TT キャッシュが有効なら再評価を省略、未キャッシュ時は計算して TT へ保存・再利用）
        let static_eval = if in_check {
            None
        } else if let Some(cached) = tt_static_eval {
            Some(cached)
        } else {
            Some(self.evaluate_at_ply(pos, ply))
        };

        // TT 境界による評価値精緻化（NMP 判定のみに適用し、TT には元の static_eval をそのまま保存）
        let nmp_eval = static_eval.map(|eval| refine_eval_with_tt(eval, tt_eval_bound));

        // 構造化 Null Move Pruning (ADR-0010 第 2 層: 非PV・非王手・相手入玉脅威なし・refined_eval >= beta・非詰み域・R = 3 + depth / 6)
        if can_null_move_prune(NmpInput {
            allow_null,
            is_pv,
            in_check,
            opp_entering_king_threat: is_king_in_or_entering_enemy_zone(
                pos,
                pos.side_to_move.opposite(),
            ),
            depth,
            ply,
            beta,
            refined_eval: nmp_eval,
        }) {
            let null_depth = nmp_child_depth(depth);
            let null_score = self.with_null_move(pos, ply + 1, |eng, p| {
                -eng.negamax(p, null_depth, -beta, -beta + 1, ply + 1, false, ctx)
            });

            if ctx.stop_flag.load(Ordering::Relaxed) {
                return 0;
            }

            if let Some(cutoff_score) = nmp_cutoff_score(null_score, beta) {
                return cutoff_score;
            }
        }

        // Reverse Futility Pruning (非PV・非王手・相手玉非入玉・非詰み域の深さ1〜2で静的評価値が十分に高い場合はベータカット)
        if can_reverse_futility_prune(
            depth,
            is_pv,
            in_check,
            pos.is_king_in_enemy_zone(pos.side_to_move.opposite()),
            beta,
            static_eval,
        ) {
            return beta;
        }

        let killer = if ply < 64 {
            self.killer_moves[ply]
        } else {
            [None, None]
        };
        let prev_mv = pos.history.last().map(|rec| rec.mv);
        let counter_prev_mv = if allow_null { prev_mv } else { None };
        let counter_mv =
            counter_prev_mv.and_then(|pm| self.probe_counter_move(pos.side_to_move, pm));
        let mut picker = MovePicker::new(tt_move, killer, counter_mv);
        let mut tried_quiet_count = 0usize;

        let mut best_move = None;
        let mut best_score = -INF;
        let mut legal_move_count = 0usize;
        let us = pos.side_to_move;
        let us_king_in_enemy_zone = pos.is_king_in_enemy_zone(us);
        let pruning_node = MovePruningNode::new(
            depth,
            is_pv,
            in_check,
            us_king_in_enemy_zone,
            alpha,
            static_eval,
        );

        while let Some(scored) =
            picker.next(pos, Some(&self.history), &mut self.ply_move_scratch[ply])
        {
            let mv = scored.mv;
            let is_capture = pos.board[mv.to().index()].is_some();
            let is_quiet = !is_capture && !mv.is_promote();
            let is_tactical =
                mv.is_promote() || is_capture || (mv.is_drop() && mv.to().is_promoted_zone(us));

            // 前方枝刈り候補判定（SEE / Futility / 単純 LMP）:
            // 非PV・非王手・自玉非入玉・非詰み域・legal_move_count >= 1 かつ自玉入玉移動でない候補は、
            // 幾何学的に王手不可能なら do_move せず即スキップし、王手候補手のみ do_move 後に正確な
            // is_in_check を確認して非王手なら即巻き戻し（王手手保護）
            let prune_if_non_check = pruning_node.is_non_check_prune_candidate(MovePruningInput {
                legal_move_count,
                best_score,
                is_capture,
                is_quiet,
                is_tactical,
                see: scored.see,
            }) && !is_king_entering_enemy_zone(pos, mv);
            if prune_if_non_check && !may_give_check(pos, mv) {
                continue;
            }

            let next_move_num = legal_move_count + 1;
            let is_pv_move = next_move_num == 1;
            let new_depth = depth - 1;

            let Some(score) = self.with_pseudo_legal_move_guarded(
                pos,
                mv,
                ply + 1,
                prune_if_non_check,
                |eng, p, gives_check_verified| {
                    if is_pv_move {
                        -eng.negamax(p, new_depth, -beta, -alpha, ply + 1, true, ctx)
                    } else {
                        let mut search_depth = new_depth;
                        if depth >= LMR_MIN_DEPTH
                            && next_move_num >= LMR_MIN_MOVE_NUM
                            && is_quiet
                            && !in_check
                        {
                            let gives_check = gives_check_verified || p.is_in_check(p.side_to_move);
                            let is_killer_or_counter = killer[0] == Some(mv)
                                || killer[1] == Some(mv)
                                || counter_mv == Some(mv);
                            let quiet_history = eng.probe_history(us, mv);
                            let reduction = lmr_reduction(LmrInput {
                                depth,
                                move_num: next_move_num,
                                new_depth,
                                is_pv,
                                gives_check,
                                is_killer_or_counter,
                                history_score: quiet_history,
                            });
                            search_depth = new_depth - reduction;
                        }

                        let mut s =
                            -eng.negamax(p, search_depth, -alpha - 1, -alpha, ply + 1, true, ctx);
                        if ctx.stop_flag.load(Ordering::Relaxed) {
                            return 0;
                        }

                        if s > alpha && search_depth < new_depth {
                            s = -eng.negamax(p, new_depth, -alpha - 1, -alpha, ply + 1, true, ctx);
                            if ctx.stop_flag.load(Ordering::Relaxed) {
                                return 0;
                            }
                        }

                        if s > alpha && s < beta {
                            s = -eng.negamax(p, new_depth, -beta, -alpha, ply + 1, true, ctx);
                        }
                        s
                    }
                },
            ) else {
                continue;
            };
            legal_move_count = next_move_num;

            if ctx.stop_flag.load(Ordering::Relaxed) {
                return 0;
            }

            if score > best_score {
                best_score = score;
                best_move = Some(mv);
            }

            if score > alpha {
                alpha = score;
            }

            if alpha >= beta {
                if is_quiet {
                    self.update_quiet_cutoff_heuristics(
                        pos.side_to_move,
                        ply,
                        depth,
                        mv,
                        counter_prev_mv,
                        tried_quiet_count,
                    );
                }
                break;
            }
            if is_quiet
                && ply < 64
                && tried_quiet_count < 64
                && let Some(from_idx) = move_from_or_drop_index(mv)
            {
                self.ply_tried_quiets[ply][tried_quiet_count] =
                    PackedQuietKey::pack(from_idx, mv.to().index());
                tried_quiet_count += 1;
            }
        }

        // 将棋規則: 合法手が 0 の場合は王手の有無を問わず負け（ステイルメイト引き分けなし）
        if legal_move_count == 0 {
            return -MATE_SCORE + (ply as i32);
        }

        // 置換表への保存（UpperBound では best_move を None として渡し、TT 側の既存 best_move 保持を活かす）
        let node_type = if best_score >= beta {
            NodeType::LowerBound
        } else if best_score > orig_alpha {
            NodeType::Exact
        } else {
            NodeType::UpperBound
        };
        let tt_best_move = if node_type == NodeType::UpperBound {
            None
        } else {
            best_move
        };

        self.tt.store(
            pos.hash,
            depth,
            Self::score_to_tt(best_score, ply),
            static_eval,
            node_type,
            tt_best_move,
        );

        best_score
    }

    /// 置換表を辿ってPV（読み筋）を取り出す
    fn extract_pv(&mut self, pos: &mut Position, first_move: Move, max_depth: u8) -> Vec<Move> {
        let mut pv = Vec::new();
        pv.push(first_move);

        let mut moves_done = Vec::new();
        pos.do_move(first_move);
        moves_done.push(first_move);

        // サイクル検出: 訪問済みハッシュを追跡して無限ループを防止 (#38)
        let mut visited = std::collections::HashSet::new();
        visited.insert(pos.hash);

        for _ in 1..max_depth {
            if let Some(entry) = self.tt.probe(pos.hash) {
                if let Some(mv) = entry.best_move {
                    pos.do_move(mv);
                    if !visited.insert(pos.hash) {
                        pos.undo_move();
                        break;
                    }
                    pv.push(mv);
                    moves_done.push(mv);
                } else {
                    break;
                }
            } else {
                break;
            }
        }

        for _ in 0..moves_done.len() {
            pos.undo_move();
        }

        pv
    }

    #[cfg(test)]
    pub(crate) fn has_nonzero_history(&self) -> bool {
        self.history
            .iter()
            .any(|c| c.iter().any(|r| r.iter().any(|&v| v != 0)))
    }

    #[cfg(test)]
    pub(crate) fn has_nonzero_counter_moves(&self) -> bool {
        self.counter_moves
            .iter()
            .any(|c| c.iter().any(|r| r.iter().any(|&v| v != 0)))
    }

    #[cfg(test)]
    pub(crate) fn history_entry(&self, color: Color, mv: Move) -> i16 {
        let from_idx = move_from_or_drop_index(mv).expect("move must have valid origin index");
        self.history[color.index()][from_idx][mv.to().index()]
    }

    #[cfg(test)]
    pub(crate) fn set_history_entry(&mut self, color: Color, mv: Move, val: i16) {
        let from_idx = move_from_or_drop_index(mv).expect("move must have valid origin index");
        self.history[color.index()][from_idx][mv.to().index()] = val;
    }

    #[cfg(test)]
    pub(crate) fn counter_move_entry(&self, color: Color, prev_mv: Move) -> Option<Move> {
        self.probe_counter_move(color, prev_mv)
    }

    #[cfg(test)]
    pub(crate) fn set_counter_move_entry(&mut self, color: Color, prev_mv: Move, reply: Move) {
        self.record_counter_move(color, prev_mv, reply);
    }

    #[cfg(test)]
    pub(crate) fn has_computed_halfkp_root(&self) -> bool {
        self.halfkp_acc_stack.is_computed(0) != [false, false]
    }

    #[cfg(test)]
    pub(crate) fn has_dfpn_solver(&self) -> bool {
        self.dfpn_solver.is_some()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::eval::{EvalMode, HalfKPEvaluator};
    use crate::selfplay::game::SimpleRng;

    #[test]
    fn with_move_and_with_null_move_keep_halfkp_accumulator_exact_across_plies() {
        let mut eval_inst = HalfKPEvaluator::new();
        for row in eval_inst.feature_weights.iter_mut().take(500) {
            row[0] = 25;
            row[63] = -18;
        }
        eval_inst.output_weights[0] = 40;
        eval_inst.output_weights[128] = -35;
        eval_inst.output_bias = 100;

        let eval = Arc::new(eval_inst);
        let mut engine = SearchEngine::new(4).with_eval_mode(EvalMode::HalfKP(Arc::clone(&eval)));
        let mut pos = Position::startpos();
        let mut rng = SimpleRng::new(0xABCDEF1234567890);

        engine.init_root_accumulator(&pos);
        assert_eq!(engine.evaluate_at_ply(&pos, 0), eval.evaluate(&pos));

        // Walk 4 nested plies plus a null-move + post-null child move and verify exact match at every ply.
        let moves1 = MoveGenerator::generate_legal_moves(&mut pos);
        let m1 = moves1[rng.gen_range(moves1.len())];
        engine.with_move(&mut pos, m1, 1, |eng1, p1| {
            assert_eq!(eng1.evaluate_at_ply(p1, 1), eval.evaluate(p1));
            eng1.with_null_move(p1, 2, |eng_n, pn| {
                assert_eq!(eng_n.evaluate_at_ply(pn, 2), eval.evaluate(pn));
                let moves_n = MoveGenerator::generate_legal_moves(pn);
                if !moves_n.is_empty() {
                    let mn = moves_n[rng.gen_range(moves_n.len())];
                    eng_n.with_move(pn, mn, 3, |eng_n3, pn3| {
                        assert_eq!(eng_n3.evaluate_at_ply(pn3, 3), eval.evaluate(pn3));
                    });
                }
            });
            let moves2 = MoveGenerator::generate_legal_moves(p1);
            let m2 = moves2[rng.gen_range(moves2.len())];
            eng1.with_move(p1, m2, 2, |eng2, p2| {
                assert_eq!(eng2.evaluate_at_ply(p2, 2), eval.evaluate(p2));
                let moves3 = MoveGenerator::generate_legal_moves(p2);
                let m3 = moves3[rng.gen_range(moves3.len())];
                eng2.with_move(p2, m3, 3, |eng3, p3| {
                    assert_eq!(eng3.evaluate_at_ply(p3, 3), eval.evaluate(p3));
                    let moves4 = MoveGenerator::generate_legal_moves(p3);
                    let m4 = moves4[rng.gen_range(moves4.len())];
                    eng3.with_move(p3, m4, 4, |eng4, p4| {
                        assert_eq!(eng4.evaluate_at_ply(p4, 4), eval.evaluate(p4));
                    });
                });
            });
        });
        assert_eq!(pos.to_sfen(), Position::startpos().to_sfen());

        // Verify with_pseudo_legal_move rejects a pinned-piece illegal move without corrupting position or accumulator
        let mut pinned_pos = Position::from_sfen("4k4/4r4/9/9/4G4/4K4/9/9/9 b - 1").unwrap();
        let orig_sfen = pinned_pos.to_sfen();
        engine.init_root_accumulator(&pinned_pos);
        let root_eval_before = engine.evaluate_at_ply(&pinned_pos, 0);
        // Moving Gold 5e -> 4e exposes Black King on 5f to White Rook on 5b (illegal!)
        let illegal_mv = Move::from_usi("5e4e").unwrap();
        let rejected = engine.with_pseudo_legal_move(&mut pinned_pos, illegal_mv, 1, |_, _| 1);
        assert!(rejected.is_none());
        assert_eq!(pinned_pos.to_sfen(), orig_sfen);
        assert_eq!(engine.evaluate_at_ply(&pinned_pos, 0), root_eval_before);
        // Moving Gold 5e -> 5d along the pin file is legal and keeps HalfKP accumulator exact
        let legal_mv = Move::from_usi("5e5d").unwrap();
        let accepted = engine.with_pseudo_legal_move(&mut pinned_pos, legal_mv, 1, |eng, p| {
            assert_eq!(eng.evaluate_at_ply(p, 1), eval.evaluate(p));
            42
        });
        assert_eq!(accepted, Some(42));
        assert_eq!(pinned_pos.to_sfen(), orig_sfen);
    }

    #[test]
    fn search_engine_defers_halfkp_updates_and_shares_null_move_slot_zero_copy() {
        let eval = Arc::new(HalfKPEvaluator::new());
        let mut engine = SearchEngine::new(4).with_eval_mode(EvalMode::HalfKP(Arc::clone(&eval)));
        let mut pos = Position::from_sfen(
            "lnsg3nl/1r2gk1b1/p2pppp2/2p3s1p/1p5P1/2P3P2/PP1SPPN1P/1BG1K2R1/LNS2G2L b Pp 35",
        )
        .unwrap();
        engine.init_root_accumulator(&pos);
        assert_eq!(engine.halfkp_acc_stack.is_computed(0), [true, true]);

        // Un-evaluated move must stay lazy; null move must share parent slot zero-copy;
        // evaluating a deeper ply after a king move and null move must match full eval bit-exact.
        let m1 = Move::from_usi("5h5i").unwrap(); // Legal Black king move (5i is empty)
        assert!(MoveGenerator::generate_legal_moves(&mut pos).contains(&m1));
        engine.with_move(&mut pos, m1, 1, |eng1, p1| {
            assert_eq!(eng1.halfkp_acc_stack.is_computed(1), [false, false]);
            let slot1 = eng1.halfkp_acc_stack.slot_index_for_ply(1);
            assert_eq!(slot1, Some(1));
            eng1.with_null_move(p1, 2, |eng2, p2| {
                assert_eq!(eng2.halfkp_acc_stack.slot_index_for_ply(2), slot1);
                let m3 = Move::from_usi("P*6e").unwrap(); // Legal Black drop after null move (no Black pawn on file 6)
                assert!(MoveGenerator::generate_legal_moves(p2).contains(&m3));
                eng2.with_move(p2, m3, 3, |eng3, p3| {
                    assert_eq!(eng3.halfkp_acc_stack.is_computed(3), [false, false]);
                    assert_eq!(eng3.evaluate_at_ply(p3, 3), eval.evaluate(p3));
                    assert_eq!(eng3.halfkp_acc_stack.is_computed(3), [true, true]);
                });
            });
            // Back at ply 1: Black king moved at ply 1 so slot 1 is still exact when evaluated directly
            assert_eq!(eng1.evaluate_at_ply(p1, 1), eval.evaluate(p1));
        });
    }

    #[cfg(debug_assertions)]
    #[test]
    #[should_panic(expected = "HalfKP incremental")]
    fn evaluate_at_ply_panics_in_debug_when_halfkp_accumulator_diverges() {
        let mut eval_inst = HalfKPEvaluator::new();
        eval_inst.output_weights[0] = 64;
        eval_inst.output_bias = 100;

        let eval = Arc::new(eval_inst);
        let mut engine = SearchEngine::new(1).with_eval_mode(EvalMode::HalfKP(eval));
        let pos = Position::startpos();
        engine.init_root_accumulator(&pos);

        // Intentionally corrupt the incremental accumulator to confirm the debug assertion fires.
        engine.halfkp_acc_stack.corrupt_slot_for_test(0);
        let _ = engine.evaluate_at_ply(&pos, 0);
    }

    #[cfg(debug_assertions)]
    #[test]
    #[should_panic(expected = "HalfKP incremental accumulator was not initialized")]
    fn evaluate_at_ply_panics_in_debug_when_halfkp_root_not_initialized_even_after_king_move() {
        let eval = Arc::new(HalfKPEvaluator::new());
        let mut engine = SearchEngine::new(1).with_eval_mode(EvalMode::HalfKP(eval));
        let mut pos = Position::from_sfen("4k4/9/9/9/9/9/9/9/4K4 b - 1").unwrap();
        let king_mv = Move::from_usi("5i4i").unwrap();
        engine.with_move(&mut pos, king_mv, 1, |eng, p| {
            let _ = eng.evaluate_at_ply(p, 1);
        });
    }

    #[test]
    fn search_engine_heuristic_arrays_stay_within_memory_budget() {
        let mut engine = SearchEngine::new(1).with_use_book(false);
        let measure_bytes = |eng: &SearchEngine| -> (usize, usize) {
            // ヒューリスティック配列（インラインおよびヒープ確保分を追加する際はここへ合算する）
            let heuristic_bytes = std::mem::size_of_val(&eng.killer_moves)
                + std::mem::size_of_val(&eng.counter_moves)
                + std::mem::size_of_val(&eng.history)
                + crate::search::lmr::lmr_table_bytes();
            let inner_scratch_bytes: usize = eng
                .ply_move_scratch
                .iter()
                .map(PlyMoveScratch::heap_bytes)
                .sum();
            let ply_scratch_bytes = eng.ply_move_scratch.capacity()
                * std::mem::size_of::<PlyMoveScratch>()
                + inner_scratch_bytes
                + std::mem::size_of_val(&*eng.ply_tried_quiets)
                + eng.halfkp_acc_stack.heap_bytes();
            (heuristic_bytes + ply_scratch_bytes, inner_scratch_bytes)
        };

        let finny_bytes = engine.halfkp_acc_stack.finny_heap_bytes();
        assert!(
            finny_bytes == 2 * 81 * 608,
            "Finny Table heap footprint ({finny_bytes} B) must match 2 × 81 × 608 B"
        );
        assert!(
            engine.dfpn_solver.is_none(),
            "Fresh/helper SearchEngine must not eagerly allocate the flat df-pn table"
        );
        let (fresh_total, _) = measure_bytes(&engine);
        assert!(
            fresh_total < MAX_SEARCH_HEURISTIC_BYTES,
            "Fresh SearchEngine heuristic + scratch tables ({fresh_total} B) must stay below 1 MiB"
        );
        assert!(
            std::mem::size_of::<SearchEngine>() < MAX_SEARCH_ENGINE_INLINE_BYTES,
            "SearchEngine inline size ({} B) must stay below 1 MiB",
            std::mem::size_of::<SearchEngine>()
        );

        // 実探索後の内部 ply_move_scratch ヒープ確保量も含めて 1 MiB 未満を維持すること
        let mut pos = Position::from_sfen(
            "lnsg3nl/1r2gk1b1/p2pppp2/2p3s1p/1p5P1/2P3P2/PP1SPPN1P/1BG1K2R1/LNS2G2L b Pp 35",
        )
        .unwrap();
        let _ = engine.search_fixed_depth_outcome(&mut pos, 3);
        let (post_search_total, post_inner_bytes) = measure_bytes(&engine);
        assert!(
            post_inner_bytes > 0,
            "midgame depth-3 search must populate inner PlyMoveScratch buffers"
        );
        assert!(
            post_search_total < MAX_SEARCH_HEURISTIC_BYTES,
            "Post-search SearchEngine heuristic + scratch tables ({post_search_total} B, inner={post_inner_bytes} B) must stay below 1 MiB"
        );
        assert!(
            engine.dfpn_solver.is_none(),
            "Check-free midgame search must leave dfpn_solver unallocated"
        );

        // Once root df-pn precheck runs on a position with legal checks, verify the lazily
        // allocated flat table stays strictly bounded within 8..=16 MiB.
        let mut mate_pos = Position::from_sfen("4k4/3p1p3/4G4/9/9/9/9/9/4K4 b G 30").unwrap();
        let _ = engine.search_fixed_depth_outcome(&mut mate_pos, 1);
        let dfpn_bytes = engine
            .dfpn_solver
            .as_ref()
            .expect("df-pn precheck on 1-ply mate must lazily allocate dfpn_solver")
            .table_bytes();
        assert!(
            (8 * 1024 * 1024..=16 * 1024 * 1024).contains(&dfpn_bytes),
            "Lazily allocated df-pn flat table ({dfpn_bytes} B) must stay within 8..=16 MiB"
        );
    }

    #[test]
    fn halfkp_finny_table_resets_on_eval_switch_and_handles_rejected_pseudo_legal_moves() {
        let eval_a = Arc::new(HalfKPEvaluator::new());
        let mut eval_b_raw = HalfKPEvaluator::new();
        eval_b_raw.feature_biases = [77i16; crate::eval::HALFKP_HIDDEN_SIZE];
        eval_b_raw.output_bias = 420_000;
        let eval_b = Arc::new(eval_b_raw);

        let mut pos = Position::from_sfen("4k4/9/4P4/9/4r4/9/4G4/4K4/9 b Gp 1").unwrap();
        let mut engine = SearchEngine::new(1).with_eval_mode(EvalMode::HalfKP(Arc::clone(&eval_a)));
        engine.init_root_accumulator(&pos);
        assert_eq!(engine.evaluate_at_ply(&pos, 0), eval_a.evaluate(&pos));

        // Step to ply 1 with a legal move preserving the 5-file pin, then to ply 2 with a legal
        // White move, and assert a rejected pseudo-legal move at ply >= 1 leaves eval bit-exact.
        let pin_preserving_drop = Move::from_usi("G*1i").expect("valid drop");
        assert!(MoveGenerator::generate_legal_moves(&mut pos).contains(&pin_preserving_drop));
        engine.with_move(&mut pos, pin_preserving_drop, 1, |eng, p| {
            assert_eq!(eng.evaluate_at_ply(p, 1), eval_a.evaluate(p));
            let w_quiet = Move::from_usi("5a4a").expect("valid king move");
            assert!(MoveGenerator::generate_legal_moves(p).contains(&w_quiet));
            eng.with_move(p, w_quiet, 2, |eng2, p2| {
                assert_eq!(eng2.evaluate_at_ply(p2, 2), eval_a.evaluate(p2));
                let pseudo = MoveGenerator::generate_pseudo_legal_moves(p2);
                let legals = MoveGenerator::generate_legal_moves(p2);
                let illegal = pseudo
                    .into_iter()
                    .find(|m| !legals.contains(m))
                    .expect("pinned 5g gold must produce an illegal pseudo-legal move at ply 2");
                let rejected = eng2.with_pseudo_legal_move(p2, illegal, 3, |_, _| ());
                assert!(rejected.is_none());
                assert_eq!(eng2.evaluate_at_ply(p2, 2), eval_a.evaluate(p2));
            });
        });

        // Switch via set_eval_mode -> resets Finny Table & accumulator stack
        engine.set_eval_mode(EvalMode::HalfKP(Arc::clone(&eval_b)));
        assert_eq!(engine.halfkp_acc_stack.is_computed(0), [false, false]);
        engine.init_root_accumulator(&pos);
        assert_eq!(engine.evaluate_at_ply(&pos, 0), eval_b.evaluate(&pos));

        // Same Arc passed to set_eval_mode preserves initialized state
        engine.set_eval_mode(EvalMode::HalfKP(Arc::clone(&eval_b)));
        assert_eq!(engine.halfkp_acc_stack.is_computed(0), [true, true]);
        assert_eq!(engine.eval_mode().label(), "HalfKP");

        // Switching through HCE and back to eval_a resets the accumulator stack and Finny Table
        engine.set_eval_mode(EvalMode::Hce);
        assert_eq!(engine.eval_mode().label(), "HCE");
        assert_eq!(engine.halfkp_acc_stack.is_computed(0), [false, false]);
        engine.set_eval_mode(EvalMode::HalfKP(Arc::clone(&eval_a)));
        engine.init_root_accumulator(&pos);
        assert_eq!(engine.evaluate_at_ply(&pos, 0), eval_a.evaluate(&pos));
    }

    #[test]
    fn helper_depth_skip_diversifies_threads_without_skipping_bounds() {
        // Main thread never skips any depth.
        for d in 1u8..=12 {
            assert!(!helper_skips_depth(0, d, 1, 12));
        }

        let seq = |thread_id: usize, max_depth: u8| -> Vec<u8> {
            let start = ((thread_id % 2) as u8 + 1).min(max_depth);
            (start..=max_depth)
                .filter(|&d| !helper_skips_depth(thread_id, d, start, max_depth))
                .collect()
        };

        // Helpers 1..=3 follow distinct iterative-deepening progressions and always include
        // both start_depth and max_depth.
        assert_eq!(seq(1, 10), vec![2, 4, 6, 8, 10]);
        assert_eq!(seq(2, 10), vec![1, 3, 5, 7, 9, 10]);
        assert_eq!(seq(3, 10), vec![2, 3, 5, 6, 8, 9, 10]);
        for tid in 1..=8 {
            assert_eq!(seq(tid, 1), vec![1]);
            assert_eq!(*seq(tid, 7).last().unwrap(), 7);
        }
    }

    #[test]
    fn search_with_events_and_helpers_advances_gen_before_helpers_and_skips_on_nodes_or_book() {
        let mut pos = Position::parse_legal_sfen(
            "lnsg3nl/1r2gk1b1/p2pppp2/2p3s1p/1p5P1/2P3P2/PP1SPPN1P/1BG1K2R1/LNS2G2L b Pp 35",
        );
        let mut main = SearchEngine::new(2).with_use_book(false);
        let shared_tt = Arc::clone(&main.tt);
        let mut helpers: Vec<SearchEngine> = (0..3)
            .map(|_| SearchEngine::with_shared_tt(Arc::clone(&shared_tt)).with_use_book(false))
            .collect();

        // 1. Timed/depth search runs helpers after incrementing TT generation, emits hashfull, and
        //    leaves dfpn_solver unallocated on helpers.
        let mut saw_hashfull = false;
        let tc_depth = TimeControl {
            depth: Some(4),
            ..Default::default()
        };
        let out = main.search_with_events_and_helpers(
            &mut pos,
            &tc_depth,
            Arc::new(AtomicBool::new(false)),
            &mut helpers,
            |ev| {
                if let SearchEvent::Iteration(info) = ev {
                    assert!(info.hashfull <= 1000);
                    saw_hashfull = true;
                }
            },
        );
        assert!(matches!(out, SearchOutcome::Completed { depth: 4, .. }));
        assert!(saw_hashfull);
        assert_eq!(shared_tt.generation(), 1);
        for h in &helpers {
            assert!(
                !h.has_dfpn_solver(),
                "helper must never allocate dfpn_solver"
            );
        }

        // 2. go nodes keeps helpers completely untouched (no decay, no node multiplication).
        let sentinel = Move::from_usi("9i9h").unwrap();
        for h in &mut helpers {
            h.set_history_entry(Color::Black, sentinel, 600);
        }
        let tc_nodes = TimeControl {
            nodes: Some(25),
            ..Default::default()
        };
        let _ = main.search_with_events_and_helpers(
            &mut pos,
            &tc_nodes,
            Arc::new(AtomicBool::new(false)),
            &mut helpers,
            |_| {},
        );
        assert!(main.nodes() <= 25);
        for h in &helpers {
            assert_eq!(
                h.history_entry(Color::Black, sentinel),
                600,
                "go nodes must not launch or decay helpers"
            );
        }

        // 3. Book move skips helpers completely (no decay).
        let mut start_pos = Position::startpos();
        main.use_book = true;
        let book_out = main.search_with_events_and_helpers(
            &mut start_pos,
            &tc_depth,
            Arc::new(AtomicBool::new(false)),
            &mut helpers,
            |_| {},
        );
        assert!(matches!(book_out, SearchOutcome::Book { .. }));
        for h in &helpers {
            assert_eq!(
                h.history_entry(Color::Black, sentinel),
                600,
                "book move must not launch or decay helpers"
            );
        }
    }

    #[test]
    fn timed_search_respects_use_book_flag_and_emits_events() {
        let mut pos = Position::startpos();
        let tc = TimeControl {
            byoyomi: Some(1_000),
            ..Default::default()
        };

        // use_book = true hits opening book on startpos
        let mut book_engine = SearchEngine::new(1);
        book_engine.use_book = true;
        let mut saw_book = false;
        let out =
            book_engine.search_with_events(&mut pos, &tc, Arc::new(AtomicBool::new(false)), |ev| {
                if matches!(ev, SearchEvent::BookMove(_)) {
                    saw_book = true;
                }
            });
        assert!(matches!(out, SearchOutcome::Book { .. }));
        assert!(saw_book);

        // use_book = false skips opening book and runs actual search iterations
        let mut nobook_engine = SearchEngine::new(1);
        nobook_engine.use_book = false;
        nobook_engine.max_nodes = Some(500);
        let mut saw_iter = false;
        let out2 = nobook_engine.search_with_events(
            &mut pos,
            &tc,
            Arc::new(AtomicBool::new(false)),
            |ev| {
                if matches!(ev, SearchEvent::Iteration(_)) {
                    saw_iter = true;
                }
            },
        );
        assert!(!matches!(out2, SearchOutcome::Book { .. }));
        assert!(saw_iter || matches!(out2, SearchOutcome::Aborted { .. }));
    }

    #[test]
    fn quiet_drop_cutoff_records_killer_countermove_and_applies_malus_to_failed_quiets() {
        let mut pos = Position::from_sfen(
            "lns4nl/1r2gk1b1/p2pppp2/2p3s1p/1p5P1/2P3P2/PP1SPPN1P/1BG1K2R1/LNS2G2L b GPp 35",
        )
        .unwrap();
        let mut engine = SearchEngine::new(4).with_use_book(false);
        let outcome = engine.search_fixed_depth_outcome(&mut pos, 4);
        assert!(outcome.best_move().is_some());

        let has_drop_history = engine.history.iter().any(|color_tbl| {
            color_tbl[81..FROM_OR_DROP_COUNT]
                .iter()
                .any(|row| row.iter().any(|&v| v != 0))
        });
        assert!(
            has_drop_history,
            "search with pieces in hand must populate drop-move history slots (81..88)"
        );

        let has_negative_malus = engine
            .history
            .iter()
            .any(|color_tbl| color_tbl.iter().any(|row| row.iter().any(|&v| v < 0)));
        assert!(
            has_negative_malus,
            "failed quiet moves prior to a quiet beta cutoff must receive negative Malus"
        );

        // 決定論的チェック: 駒打ち静手がベータカットを起こす局面で Killer・Countermove・History すべてに記録され、
        // 先に試行した静手が Malus（負値）を受け取ること
        // 直前の相手手（駒打ち）を履歴に積んでおく
        let mut drop_pos_with_prev = Position::from_sfen("4k4/9/4P4/9/9/9/9/9/4K4 w Gp 1").unwrap();
        let opp_drop = Move::from_usi("P*1g").unwrap();
        drop_pos_with_prev.do_move(opp_drop);
        assert_eq!(drop_pos_with_prev.side_to_move, Color::Black);

        let mut det_engine = SearchEngine::new(1).with_use_book(false);
        // 弱い静手 5i4i に高履歴を与えて最初に試させ（失敗静手）、次に G*5b（頭金で即勝ち・非捕獲駒打ち）でカットを起こす
        let failed_quiet = Move::from_usi("5i4i").unwrap();
        let winning_drop = Move::from_usi("G*5b").unwrap();
        let failed_idx = move_from_or_drop_index(failed_quiet).unwrap();
        let win_idx = move_from_or_drop_index(winning_drop).unwrap();
        det_engine.history[Color::Black.index()][failed_idx][failed_quiet.to().index()] = 4_000;
        det_engine.history[Color::Black.index()][win_idx][winning_drop.to().index()] = 2_000;

        let stop_flag = Arc::new(AtomicBool::new(false));
        let tc = TimeControl {
            infinite: true,
            ..Default::default()
        };
        let time_mgr = TimeManager::new(&tc, drop_pos_with_prev.side_to_move);
        let ctx = SearchContext {
            time_mgr: &time_mgr,
            stop_flag: &stop_flag,
            max_nodes: None,
        };
        // ply=1 で 1 手詰めウィンドウ (beta = MATE_SCORE - 2) で探索すると 5i4i が失敗し、
        // G*5b（頭金で即詰み・非捕獲駒打ち）が駒打ち静手ベータカットを起こす
        let mate1_beta = MATE_SCORE - 2;
        let score = det_engine.negamax(
            &mut drop_pos_with_prev,
            2,
            mate1_beta - 1,
            mate1_beta,
            1,
            false,
            &ctx,
        );
        assert_eq!(
            score, mate1_beta,
            "G*5b must cause beta cutoff at mate-in-1 score (got {score})"
        );
        assert_eq!(
            det_engine.killer_moves[1][0],
            Some(winning_drop),
            "quiet drop cutoff move must be recorded in killer_moves"
        );
        assert!(
            det_engine.history[Color::Black.index()][win_idx][winning_drop.to().index()] > 2_000,
            "cutoff drop move must receive positive gravity bonus"
        );
        assert!(
            det_engine.history[Color::Black.index()][failed_idx][failed_quiet.to().index()] < 4_000,
            "failed quiet move tried before drop cutoff must receive negative Malus"
        );

        // allow_null = true のときは直前の相手の駒打ち手に対する応手も Countermove テーブルへ記録される
        det_engine.clear();
        det_engine.history[Color::Black.index()][failed_idx][failed_quiet.to().index()] = 4_000;
        det_engine.history[Color::Black.index()][win_idx][winning_drop.to().index()] = 2_000;
        let _ = det_engine.negamax(
            &mut drop_pos_with_prev,
            2,
            mate1_beta - 1,
            mate1_beta,
            1,
            true,
            &ctx,
        );
        assert_eq!(
            det_engine.probe_counter_move(Color::Black, opp_drop),
            Some(winning_drop),
            "countermove table must record quiet drop reply to opponent drop move"
        );
        // 後手側テーブルには混線しないこと
        assert_eq!(det_engine.probe_counter_move(Color::White, opp_drop), None);
    }

    #[test]
    fn consecutive_root_searches_decay_history_preserve_countermove_and_clear_resets_all() {
        let mut pos = Position::from_sfen("4k4/9/9/9/9/9/4P4/9/4K4 b - 30").unwrap();
        let mut engine = SearchEngine::new(1).with_use_book(false);

        // 探索で使用されない別マスへ履歴・応手・キラーを事前注入
        let sentinel_pos_mv = Move::from_usi("9i9h").unwrap();
        let sentinel_neg_mv = Move::from_usi("1i1h").unwrap();
        let sentinel_one_pos = Move::from_usi("9a9b").unwrap();
        let sentinel_one_neg = Move::from_usi("1a1b").unwrap();
        let prev_drop = Move::from_usi("P*8e").unwrap();
        let reply_drop = Move::from_usi("S*7e").unwrap();

        let p_idx = move_from_or_drop_index(sentinel_pos_mv).unwrap();
        let n_idx = move_from_or_drop_index(sentinel_neg_mv).unwrap();
        let op_idx = move_from_or_drop_index(sentinel_one_pos).unwrap();
        let on_idx = move_from_or_drop_index(sentinel_one_neg).unwrap();

        engine.history[Color::Black.index()][p_idx][sentinel_pos_mv.to().index()] = 1_000;
        engine.history[Color::White.index()][n_idx][sentinel_neg_mv.to().index()] = -1_000;
        engine.history[Color::Black.index()][op_idx][sentinel_one_pos.to().index()] = 1;
        engine.history[Color::White.index()][on_idx][sentinel_one_neg.to().index()] = -1;
        engine.record_counter_move(Color::Black, prev_drop, reply_drop);
        engine.killer_moves[2][0] = Some(reply_drop);

        // 新しいルート探索を実行すると History は 1/2 へ減衰（負の -1 も 0 へ収束）、Countermove は維持、Killer はクリア
        let _ = engine.search_fixed_depth_outcome(&mut pos, 1);
        assert_eq!(
            engine.history[Color::Black.index()][p_idx][sentinel_pos_mv.to().index()],
            500
        );
        assert_eq!(
            engine.history[Color::White.index()][n_idx][sentinel_neg_mv.to().index()],
            -500
        );
        assert_eq!(
            engine.history[Color::Black.index()][op_idx][sentinel_one_pos.to().index()],
            0
        );
        assert_eq!(
            engine.history[Color::White.index()][on_idx][sentinel_one_neg.to().index()],
            0
        );
        assert_eq!(
            engine.probe_counter_move(Color::Black, prev_drop),
            Some(reply_drop),
            "countermove must persist across consecutive searches in the same game"
        );
        assert_eq!(
            engine.killer_moves[2][0], None,
            "ply-local killers from previous root search must be cleared on new search"
        );

        // clear() ですべて全リセットされること
        engine.clear();
        assert_eq!(
            engine.history[Color::Black.index()][p_idx][sentinel_pos_mv.to().index()],
            0
        );
        assert_eq!(
            engine.history[Color::White.index()][n_idx][sentinel_neg_mv.to().index()],
            0
        );
        assert_eq!(engine.probe_counter_move(Color::Black, prev_drop), None);
        assert_eq!(engine.killer_moves, [[None; 2]; 64]);
    }

    #[test]
    fn negamax_lmr_applies_to_enemy_zone_quiet_drop_and_reads_pre_move_side_history() {
        use super::super::ordering::HISTORY_MAX;

        // 5a 後手玉・5i 先手玉・先手持ち駒金（王手でない敵陣駒打ち G*1c が静手として存在する合法局面）
        let sfen = "4k4/9/9/9/9/9/9/9/4K4 b G 1";
        let tt_mv = Move::from_usi("5i4h").unwrap();
        let k1 = Move::from_usi("5i6h").unwrap();
        let enemy_drop = Move::from_usi("G*1c").unwrap();
        let drop_idx = move_from_or_drop_index(enemy_drop).unwrap();

        let run_case = |black_hist: i16, white_hist: i16| -> u64 {
            let mut pos = Position::from_sfen(sfen).unwrap();
            let mut engine = SearchEngine::new(2).with_use_book(false);
            // tt_mv (#1) -> k1 (#2) -> enemy_drop (#3, Killer 2 のため History 値に関わらず着手順位 3 固定)
            engine
                .tt
                .store(pos.hash, 1, 0, None, NodeType::UpperBound, Some(tt_mv));
            engine.killer_moves[1] = [Some(k1), Some(enemy_drop)];
            engine.history[Color::Black.index()][drop_idx][enemy_drop.to().index()] = black_hist;
            engine.history[Color::White.index()][drop_idx][enemy_drop.to().index()] = white_hist;

            let stop_flag = Arc::new(AtomicBool::new(false));
            let tc = TimeControl {
                infinite: true,
                ..Default::default()
            };
            let time_mgr = TimeManager::new(&tc, pos.side_to_move);
            let ctx = SearchContext {
                time_mgr: &time_mgr,
                stop_flag: &stop_flag,
                max_nodes: None,
            };
            // 高めのゼロウィンドウ [2000, 2001] で全手を Fail-Low させ、enemy_drop の LMR 削減差を純粋に観測
            let _ = engine.negamax(&mut pos, 5, 2_000, 2_001, 1, false, &ctx);
            engine.nodes()
        };

        let nodes_good_hist = run_case(HISTORY_MAX as i16, 0);
        let nodes_good_hist_with_opp_malus = run_case(HISTORY_MAX as i16, -(HISTORY_MAX as i16));
        let nodes_bad_hist = run_case(-(HISTORY_MAX as i16), 0);

        assert_eq!(
            nodes_good_hist, nodes_good_hist_with_opp_malus,
            "LMR must read pre-move side-to-move history (not opponent table after do_move)"
        );
        assert!(
            nodes_bad_hist < nodes_good_hist,
            "enemy-zone quiet drop must be LMR-eligible and reduce deeper on negative history (bad={nodes_bad_hist} vs good={nodes_good_hist})"
        );
    }

    #[test]
    fn negamax_rfp_respects_pv_and_negative_mate_window_guards() {
        // 先手飛車得（static_eval が大きく正・双方玉非王手）な合法到達局面
        let sfen = "4k4/9/9/9/9/9/3R5/9/4K4 b - 1";
        let check_pos = Position::from_sfen(sfen).unwrap();
        assert!(!check_pos.is_in_check(Color::Black) && !check_pos.is_in_check(Color::White));
        let run_window = |alpha: i32, beta: i32| -> (i32, u64) {
            let mut pos = Position::from_sfen(sfen).unwrap();
            let mut engine = SearchEngine::new(1).with_use_book(false);
            let stop_flag = Arc::new(AtomicBool::new(false));
            let tc = TimeControl {
                infinite: true,
                ..Default::default()
            };
            let time_mgr = TimeManager::new(&tc, pos.side_to_move);
            let ctx = SearchContext {
                time_mgr: &time_mgr,
                stop_flag: &stop_flag,
                max_nodes: None,
            };
            let score = engine.negamax(&mut pos, 1, alpha, beta, 1, false, &ctx);
            (score, engine.nodes())
        };

        // 1. 非PV・非詰み窓 (beta = 0, static_eval - 120 >= 0): RFP が 1 ノードでベータカット
        let (non_pv_score, non_pv_nodes) = run_window(-1, 0);
        assert_eq!(non_pv_score, 0);
        assert_eq!(
            non_pv_nodes, 1,
            "non-PV non-mate RFP must cut immediately in 1 node"
        );

        // 2. PV 窓 (beta - alpha > 1): static_eval - 120 >= beta でも RFP せず実探索する
        let (_pv_score, pv_nodes) = run_window(-2_000, 0);
        assert!(
            pv_nodes > 1,
            "PV node must NOT fire RFP (got nodes={pv_nodes})"
        );

        // 3. 負の詰み域ゼロ窓 (beta <= -(MATE_SCORE - 200)): RFP せず実探索する
        let neg_mate_beta = -(MATE_SCORE - 10);
        let (_neg_mate_score, neg_mate_nodes) = run_window(neg_mate_beta - 1, neg_mate_beta);
        assert!(
            neg_mate_nodes > 1,
            "negative mate window must NOT fire RFP (got nodes={neg_mate_nodes})"
        );
    }

    #[test]
    fn negamax_futility_pruning_protects_checking_quiet_moves_and_pv_window() {
        // 先手は大幅駒損（static_eval << 0）かつ成り手ゼロだが、非戦術静手 4c5b / 5c5b が 1 手詰め王手
        let sfen = "4k4/3p1p3/4GG3/9/9/9/r1r1g1g2/9/4K4 b - 1";
        let non_mate_first = Move::from_usi("5i4i").unwrap();

        let mut pos = Position::from_sfen(sfen).unwrap();
        let mut engine = SearchEngine::new(1).with_use_book(false);
        assert!(
            engine.evaluate(&pos) + 180 < 0,
            "fixture static_eval must be deep in futility range"
        );
        // Killer 1 で弱い手 5i4i を最優先にし（TT depth=1 カットオフを避けつつ）、legal_move_count >= 1 の状態で王手静手を評価させる
        engine.killer_moves[1][0] = Some(non_mate_first);

        let stop_flag = Arc::new(AtomicBool::new(false));
        let tc = TimeControl {
            infinite: true,
            ..Default::default()
        };
        let time_mgr = TimeManager::new(&tc, pos.side_to_move);
        let ctx = SearchContext {
            time_mgr: &time_mgr,
            stop_flag: &stop_flag,
            max_nodes: None,
        };

        // 1. depth=1 非PV ゼロ窓 [0, 1]: Futility 条件成立下でも王手静手 4c5b / 5c5b を保護し詰みを発見する
        let score = engine.negamax(&mut pos, 1, 0, 1, 1, false, &ctx);
        assert!(
            score >= MATE_SCORE - 200,
            "Futility Pruning must protect checking quiet moves 4c5b/5c5b (got score={score})"
        );

        // 2. 王手手・被 1 手詰め脅威のない劣勢局面では、PV 窓は全静手を探索する一方、非PV 窓は Futility で非王手静手を枝刈りする
        let quiet_losing_sfen = "4k4/9/r1rg1g3/9/9/9/9/9/4K4 b - 1";
        let run_case = |alpha: i32, beta: i32| -> u64 {
            let mut p = Position::from_sfen(quiet_losing_sfen).unwrap();
            let mut eng = SearchEngine::new(1).with_use_book(false);
            let _ = eng.negamax(&mut p, 1, alpha, beta, 1, false, &ctx);
            eng.nodes()
        };
        let pv_nodes = run_case(-1, 1);
        let non_pv_nodes = run_case(0, 1);
        assert!(
            non_pv_nodes < pv_nodes,
            "Futility Pruning must prune non-checking quiet moves on non-PV while keeping PV unpruned (non_pv={non_pv_nodes}, pv={pv_nodes})"
        );
    }

    #[test]
    fn negamax_lmp_prunes_late_non_checking_quiets_protects_checks_and_never_false_stalemates() {
        // 1. 非PV depth=2 では LMP が遅い非王手静手を枝刈りし、PV 窓より大幅に少ないノード数となる
        let drop_sfen = "4k4/9/9/9/9/9/9/9/4K4 b G 1";
        let run_drop = |alpha: i32, beta: i32| -> u64 {
            let mut pos = Position::from_sfen(drop_sfen).unwrap();
            let mut engine = SearchEngine::new(2).with_use_book(false);
            let stop_flag = Arc::new(AtomicBool::new(false));
            let tc = TimeControl {
                infinite: true,
                ..Default::default()
            };
            let time_mgr = TimeManager::new(&tc, pos.side_to_move);
            let ctx = SearchContext {
                time_mgr: &time_mgr,
                stop_flag: &stop_flag,
                max_nodes: None,
            };
            let _ = engine.negamax(&mut pos, 2, alpha, beta, 1, false, &ctx);
            engine.nodes()
        };
        let pv_nodes = run_drop(1_999, 2_001);
        let non_pv_nodes = run_drop(2_000, 2_001);
        assert!(
            non_pv_nodes * 2 < pv_nodes,
            "LMP at depth=2 non-PV must prune late quiet moves sharply (non_pv={non_pv_nodes}, pv={pv_nodes})"
        );

        // 2. LMP しきい値（depth=2: 7 手）より後ろに並んだ王手静手 4c5b / 5c5b でも保護され詰みを発見する
        let check_sfen = "4k4/3p1p3/4GG3/9/9/9/r1r1g1g2/9/4K4 b - 1";
        let mate_mv_1 = Move::from_usi("4c5b").unwrap();
        let mate_mv_2 = Move::from_usi("5c5b").unwrap();
        let mut check_pos = Position::from_sfen(check_sfen).unwrap();
        let mut check_engine = SearchEngine::new(2).with_use_book(false);
        // 詰み王手静手すべてに最低履歴を与えて全静手の最後尾（>= 10 手目）へ追いやる
        check_engine.set_history_entry(Color::Black, mate_mv_1, -16_000);
        check_engine.set_history_entry(Color::Black, mate_mv_2, -16_000);
        let stop_flag = Arc::new(AtomicBool::new(false));
        let tc = TimeControl {
            infinite: true,
            ..Default::default()
        };
        let time_mgr = TimeManager::new(&tc, check_pos.side_to_move);
        let ctx = SearchContext {
            time_mgr: &time_mgr,
            stop_flag: &stop_flag,
            max_nodes: None,
        };
        let check_score = check_engine.negamax(&mut check_pos, 2, 0, 1, 1, false, &ctx);
        assert!(
            check_score >= MATE_SCORE - 200,
            "LMP must protect late checking quiet moves 4c5b/5c5b (got score={check_score})"
        );

        // 3. ピンされた非合法疑似合法手が先頭に多数並んでも legal_move_count == 0 の合法静手を刈らない
        //    5a 後手飛が 5g 先手飛をピン（横移動 8 手はすべて非合法）、後手は 2b 角・1b 金得で先手劣勢
        let pinned_sfen = "4r3k/7bg/9/9/9/9/4R4/9/4K4 b - 1";
        let mut pinned_pos = Position::from_sfen(pinned_sfen).unwrap();
        assert!(!pinned_pos.is_in_check(Color::Black) && !pinned_pos.is_in_check(Color::White));
        let legal_moves = MoveGenerator::generate_legal_moves(&mut pinned_pos);
        assert!(
            !legal_moves.is_empty(),
            "pinned fixture must have legal moves"
        );
        let mut pinned_engine = SearchEngine::new(1).with_use_book(false);
        // 合法手すべてに負履歴、横移動の非合法疑似合法手へ正履歴を与えて非合法手を先頭に集める
        for mv in MoveGenerator::generate_pseudo_legal_moves(&pinned_pos) {
            if legal_moves.contains(&mv) {
                pinned_engine.set_history_entry(Color::Black, mv, -16_000);
            } else {
                pinned_engine.set_history_entry(Color::Black, mv, 16_000);
            }
        }
        let score = pinned_engine.negamax(&mut pinned_pos, 1, 2_000, 2_001, 1, false, &ctx);
        assert!(
            score > -MATE_SCORE + 200,
            "illegal pseudo-legal moves must not trigger Futility/LMP false stalemate loss (got score={score})"
        );
    }

    #[test]
    fn negamax_see_pruning_protects_checking_sacrifice_captures() {
        // 先手大幅駒損（static_eval << 0 で RFP 非発火・全駒枚数合法）だが、5c5b（飛で歩を取る王手、SEE < -240）→ 4a5b → G*4a で詰み
        let sfen = "3lkg3/3pppG2/4R4/2B6/9/9/r2g1s1s1/1b7/4K4 b G 1";
        let sac_mv = Move::from_usi("5c5b").unwrap();
        let quiet_tt = Move::from_usi("5i4i").unwrap();
        let mut pos = Position::from_sfen(sfen).unwrap();
        assert!(!pos.is_in_check(Color::Black) && !pos.is_in_check(Color::White));
        assert!(
            super::super::see::SEE::evaluate(&pos, sac_mv) < -240,
            "fixture capture 5c5b must have SEE < -240 to exercise SEE pruning"
        );

        let mut engine = SearchEngine::new(2).with_use_book(false);
        assert!(
            engine.evaluate(&pos) < -500,
            "fixture static_eval must be negative so RFP does not cut"
        );
        engine.tt.store(
            pos.hash,
            1,
            -2_000,
            None,
            NodeType::UpperBound,
            Some(quiet_tt),
        );
        let stop_flag = Arc::new(AtomicBool::new(false));
        let tc = TimeControl {
            infinite: true,
            ..Default::default()
        };
        let time_mgr = TimeManager::new(&tc, pos.side_to_move);
        let ctx = SearchContext {
            time_mgr: &time_mgr,
            stop_flag: &stop_flag,
            max_nodes: None,
        };
        // depth=2 非PV ゼロ窓 [0, 1]: SEE Pruning 発動条件下でも王手駒取り 5c5b を保護し詰み発見
        let score = engine.negamax(&mut pos, 2, 0, 1, 1, false, &ctx);
        assert!(
            score >= MATE_SCORE - 200,
            "SEE Pruning must protect checking sacrifice capture 5c5b (got score={score})"
        );
    }

    #[test]
    fn check_extension_respects_in_check_depth_and_ply_bounds() {
        assert_eq!(CHECK_EXT_MAX_DEPTH, 20);
        assert_eq!(CHECK_EXT_MAX_PLY, 32);

        // 非王手では深さ・ply に関わらず延長しない
        for depth in [0u8, 1, 19, 20, u8::MAX] {
            for ply in [0usize, 1, 31, 32, 63] {
                assert_eq!(check_extension(false, depth, ply), 0);
            }
        }

        // 王手中かつ depth < 20 かつ ply < 32 でのみ +1 延長（depth == 0 境界も含む）
        assert_eq!(check_extension(true, 0, 1), 1);
        assert_eq!(check_extension(true, 19, 31), 1);
        assert_eq!(check_extension(true, 0, 31), 1);
        assert_eq!(check_extension(true, 19, 0), 1);

        // 上限到達時（depth >= 20 または ply >= 32）および u8::MAX で延長停止・オーバーフローなし
        assert_eq!(check_extension(true, 20, 1), 0);
        assert_eq!(check_extension(true, 20, 31), 0);
        assert_eq!(check_extension(true, 19, 32), 0);
        assert_eq!(check_extension(true, 0, 32), 0);
        assert_eq!(check_extension(true, u8::MAX, 1), 0);
        assert_eq!(check_extension(true, 10, usize::MAX), 0);
    }

    fn with_infinite_ctx<R>(side: Color, f: impl FnOnce(&SearchContext<'_>) -> R) -> R {
        let stop_flag = Arc::new(AtomicBool::new(false));
        let tc = TimeControl {
            infinite: true,
            ..Default::default()
        };
        let time_mgr = TimeManager::new(&tc, side);
        let ctx = SearchContext {
            time_mgr: &time_mgr,
            stop_flag: &stop_flag,
            max_nodes: None,
        };
        f(&ctx)
    }

    #[test]
    fn negamax_does_not_apply_unconditional_recapture_extension() {
        // 5b 後手飛が 5e を紐付けた状態で、後手 5d 歩が 5e 先手歩を取る -> 先手 5g 飛による 5g5e は
        // 直前駒取りマスへの取り返し手（かつ SEE < 0）となる。
        // 先手に金・銀・角の余剰駒を置き、5g5e 後の子局面で後手側が RFP / NMP 早期カットせず必ず TT へ深さを保存するようにする。
        let before_cap_sfen = "8k/4r4/9/4p4/4P4/9/4R4/2G1S1B2/4K4 w - 1";
        let white_cap = Move::from_usi("5d5e").unwrap();
        let black_recap = Move::from_usi("5g5e").unwrap();

        let mut pos_with_cap_history = Position::from_sfen(before_cap_sfen).unwrap();
        pos_with_cap_history.do_move(white_cap);
        assert!(
            pos_with_cap_history
                .history
                .last()
                .is_some_and(|rec| rec.captured.is_some() && rec.mv == white_cap),
            "fixture must record previous capture on 5e in position history"
        );
        assert!(
            !pos_with_cap_history.is_in_check(Color::Black)
                && !pos_with_cap_history.is_in_check(Color::White)
        );
        assert!(
            super::super::see::SEE::evaluate(&pos_with_cap_history, black_recap) < 0,
            "5g5e recapture must have SEE < 0 to verify non-PV negative-SEE recapture is not extended"
        );

        // 同一盤面だが履歴が空（prev_rec == None）の比較局面
        let mut pos_without_history = Position::from_sfen(&pos_with_cap_history.to_sfen()).unwrap();
        assert!(pos_without_history.history.is_empty());

        // 5g5e 後の子局面ハッシュを事前計算（非王手）
        let mut child_probe = pos_without_history.clone();
        child_probe.do_move(black_recap);
        assert!(!child_probe.is_in_check(child_probe.side_to_move));
        let recap_child_hash = child_probe.hash;

        let run_non_pv_depth3 = |pos: &mut Position| -> (u64, u8) {
            let mut engine = SearchEngine::new(2).with_use_book(false);
            // depth=0 の TT ヒントで 5g5e を最優先手にして非PVゼロ窓 [0, 1] で必ず探索させる
            engine.tt.store(
                pos.hash,
                0,
                0,
                None,
                NodeType::UpperBound,
                Some(black_recap),
            );
            // depth=3（旧 Recapture Extension の depth<=6 対象）の非PVゼロ窓で探索
            with_infinite_ctx(pos.side_to_move, |ctx| {
                let _ = engine.negamax(pos, 3, 0, 1, 1, false, ctx);
            });
            let child_depth = engine
                .tt
                .probe(recap_child_hash)
                .expect("5g5e recapture child must be searched and stored in TT")
                .depth;
            (engine.nodes(), child_depth)
        };

        let (nodes_with_history, child_depth_with_history) =
            run_non_pv_depth3(&mut pos_with_cap_history);
        let (nodes_without_history, child_depth_without_history) =
            run_non_pv_depth3(&mut pos_without_history);

        assert_eq!(
            child_depth_with_history, 2,
            "recapture at depth=3 must search child at depth=2 (no +1 recapture extension)"
        );
        assert_eq!(child_depth_without_history, 2);
        assert_eq!(
            nodes_with_history, nodes_without_history,
            "previous capture history must not trigger extra recapture search nodes"
        );
    }

    #[test]
    fn negamax_check_extension_extends_below_bounds_and_stops_at_ply_and_depth_caps() {
        // 先手玉 9i が 9g 後手飛から王手を受け、唯一の合法回避手が 9i8h の局面
        let sfen = "8k/9/9/9/9/9/r8/2p6/K1g6 b - 1";
        let mut pos = Position::from_sfen(sfen).unwrap();
        assert!(pos.is_in_check(Color::Black));
        assert!(!pos.is_in_check(Color::White));
        let evasions = MoveGenerator::generate_legal_moves(&mut pos);
        assert_eq!(
            evasions,
            vec![Move::from_usi("9i8h").unwrap()],
            "fixture must have a unique legal evasion 9i8h"
        );
        let evasion = evasions[0];

        let mut child_probe = pos.clone();
        child_probe.do_move(evasion);
        let child_hash = child_probe.hash;

        let run_at = |depth: u8, ply: usize| -> Option<u8> {
            let mut p = Position::from_sfen(sfen).unwrap();
            let mut engine = SearchEngine::new(2).with_use_book(false);
            // 唯一の回避手後の子局面へ高深度 Exact TT を注入し、depth=19/20 でも 1 ノードで安全に終了させる
            engine
                .tt
                .store(child_hash, 25, 0, None, NodeType::Exact, None);
            with_infinite_ctx(p.side_to_move, |ctx| {
                let _ = engine.negamax(&mut p, depth, -1, 0, ply, false, ctx);
            });
            engine.tt.probe(p.hash).map(|e| e.depth)
        };

        // 1. depth=0, ply=1: Check Extension により depth=1 の negamax として探索・TT 格納される
        assert_eq!(run_at(0, 1), Some(1));
        // 2. depth=1, ply=31: ply 上限未満のため depth=2 へ延長
        assert_eq!(run_at(1, 31), Some(2));
        // 3. depth=1, ply=32: ply 上限到達のため延長せず depth=1 のまま
        assert_eq!(run_at(1, 32), Some(1));
        // 4. depth=0, ply=32: ply 上限到達のため延長せず qsearch へ落ち、negamax TT 格納なし
        assert_eq!(run_at(0, 32), None);
        // 5. depth=19, ply=1: depth 上限未満のため depth=20 へ延長
        assert_eq!(run_at(19, 1), Some(20));
        // 6. depth=20, ply=1: depth 上限到達のため延長せず depth=20 のまま（21 にならない）
        assert_eq!(run_at(20, 1), Some(20));
    }

    #[test]
    fn warm_tt_gate2a_ply132_depth4_does_not_explode_in_qsearch() {
        // Gate 2a (pair=24, game=2, ply=130 -> ply=132) の最小化再現回帰テスト:
        // 修正前は Warm TT/History 下で qsearch 非捕獲成り連鎖により 7,824,411 nodes / 55.7s へ爆発していた。
        let moves_str = "6g6f 8b5b 4i4h 2c2d 1i1h 3c3d 7g7f 5a4b 5i6h 3a3b 6h7h 3b2c 2g2f 2a3c 4h3h 8c8d 6f6e 8d8e 5g5f 5b5a 8i7g 7a7b 7g8e 1c1d 7h8i 1d1e 6i7h 6a5b 3i4h 7b8c 8h5e 5b6b 6e6d 8c7d 6d6c 6b6c 8g8f 7d6e P*6d 6c6b 7h6g P*8d 6d6c+ 6b6c P*6f 6e5d 5e4f 8d8e 8f8e 6c7d 7i7h 5d4e 4f6h N*6d 5f5e 6d5f 6h7g 5f4h+ 3h4h S*3i 2h3h 3i4h+ 3h4h P*6e 6f6e 7d6e N*5g P*6f 6g6f 6e6f 7g6f G*5f 6f8d 5f5e 5g4e 5e4e G*2a N*5f 4h4i 2b1c 2a1a G*5h 4i7i 5f6h+ 7i3i 4a3b S*2a 3b2b S*6b 5a4a P*5d 4b3a L*4b 3a4b 5d5c+ 4b3a 5c5b L*8f 8i9h 2b2a 5b4a 3a2b 1a2a 2b2a G*3a 2a1b 7h8g 8f8g+ 9h8g S*2h R*5b 1c2b 3i3h S*7h 8g9f 2h2i 3h5h 6h5h 5b5h+ R*8h G*7g 7h8g 7g8g 8h5h+ 6b7a+ 9c9d S*2a 1b1c 8g8f G*9e 8f9e 9d9e";
        let moves: Vec<Move> = moves_str
            .split_whitespace()
            .map(|s| Move::from_usi(s).unwrap())
            .collect();
        let make_pos = |n: usize| {
            let mut p = Position::startpos();
            for &mv in &moves[..n] {
                p.do_move(mv);
            }
            p
        };

        let tc4 = TimeControl {
            depth: Some(4),
            ..Default::default()
        };
        let mut engine = SearchEngine::new(32).with_use_book(false);

        let mut p130 = make_pos(130);
        let out130 =
            engine.search_with_events(&mut p130, &tc4, Arc::new(AtomicBool::new(false)), |_| {});
        assert_eq!(out130.best_move(), Some(Move::from_usi("8f9e").unwrap()));

        let mut p132 = make_pos(132);
        let out132 =
            engine.search_with_events(&mut p132, &tc4, Arc::new(AtomicBool::new(false)), |_| {});
        assert_eq!(
            out132,
            SearchOutcome::Completed {
                depth: 4,
                score: -3443,
                best_move: Some(Move::from_usi("8d9e").unwrap()),
            }
        );
        assert!(
            engine.nodes() < 200_000,
            "Warm TT ply=132 depth 4 exploded to {} nodes (expected < 200,000)",
            engine.nodes()
        );
    }

    #[test]
    fn negamax_staged_picker_handles_colliding_tt_and_only_legal_bad_capture_stage5() {
        // 1. Only legal move is a Stage-5 bad capture (4h Rook takes 5h Pawn defended by 5g Gold; SEE = -900 < 0).
        //    Black King at 5i is in check from 5h Pawn; 6h/6i are cut off by 6a Rook, 4i by 2g Bishop,
        //    and 5h is defended by 5g Gold, so 4h5h is the unique legal evasion.
        let sfen = "k2r5/9/9/9/9/9/4g2b1/4pR3/4K4 b - 1";
        let mut pos = Position::from_sfen(sfen).unwrap();
        assert!(pos.is_in_check(Color::Black));
        assert!(!pos.is_in_check(Color::White));
        let legal = MoveGenerator::generate_legal_moves(&mut pos);
        let only_mv = Move::from_usi("4h5h").unwrap();
        assert_eq!(
            legal,
            vec![only_mv],
            "fixture must have unique legal move 4h5h"
        );
        assert!(
            super::super::see::SEE::evaluate(&pos, only_mv) < 0,
            "4h5h must be a Stage-5 bad capture (SEE < 0)"
        );

        let mut engine = SearchEngine::new(2).with_use_book(false);
        // Inject an illegal/colliding TT move and bogus killers to prove Stage 1/3 reject safely
        // and Stage 5 still finds the sole legal move (no false stalemate loss at ply 1).
        engine.tt.store(
            pos.hash,
            0,
            0,
            None,
            NodeType::UpperBound,
            Some(Move::from_usi("1a9i+").unwrap()),
        );
        engine.killer_moves[1] = [
            Some(Move::from_usi("P*5e").unwrap()),
            Some(Move::from_usi("9i9h").unwrap()),
        ];

        let score = with_infinite_ctx(pos.side_to_move, |ctx| {
            engine.negamax(&mut pos, 1, -INF, INF, 1, false, ctx)
        });
        assert!(
            score > -MATE_SCORE + 1,
            "sole legal Stage-5 bad capture must be played, not misreported as no-legal-moves loss at ply 1 (got {score})"
        );
        assert_eq!(
            engine.tt.probe(pos.hash).and_then(|e| e.best_move),
            Some(only_mv),
            "TT must record the sole legal Stage-5 move 4h5h"
        );

        // 2. Colliding TT move + HalfKP accumulator lockstep verification
        let eval = Arc::new(HalfKPEvaluator::new());
        let mut hk_pos = Position::from_sfen(
            "lnsg3nl/1r2gk1b1/p2pppp2/2p3s1p/1p5P1/2P3P2/PP1SPPN1P/1BG1K2R1/LNS2G2L b Pp 35",
        )
        .unwrap();
        let orig_sfen = hk_pos.to_sfen();
        let mut hk_engine = SearchEngine::new(2)
            .with_use_book(false)
            .with_eval_mode(EvalMode::HalfKP(Arc::clone(&eval)));
        hk_engine.init_root_accumulator(&hk_pos);
        hk_engine.tt.store(
            hk_pos.hash,
            0,
            0,
            None,
            NodeType::UpperBound,
            Some(Move::from_usi("1a9i+").unwrap()),
        );
        hk_engine.killer_moves[1] = [
            Some(Move::from_usi("R*5e").unwrap()),
            Some(Move::from_usi("2h2c+").unwrap()),
        ];
        let _ = with_infinite_ctx(hk_pos.side_to_move, |ctx| {
            hk_engine.negamax(&mut hk_pos, 2, -INF, INF, 1, true, ctx)
        });
        assert_eq!(hk_pos.to_sfen(), orig_sfen);
        assert_eq!(
            hk_engine.evaluate_at_ply(&hk_pos, 0),
            eval.evaluate(&hk_pos)
        );
    }

    #[test]
    fn negamax_structured_nmp_enforces_pv_static_eval_mate_window_and_depth_only_reduction() {
        // 1a 後手玉・5i 先手玉・5h 先手金（双方非王手・1 手で王手不可のため depth=3 子ノードで Check Extension が起きない）
        let sfen = "8k/9/9/9/9/9/9/4G4/4K4 b - 1";
        let check_pos = Position::from_sfen(sfen).unwrap();
        assert!(!check_pos.is_in_check(Color::Black) && !check_pos.is_in_check(Color::White));

        let run_case = |depth: u8, alpha: i32, beta: i32, allow_null: bool| -> (i32, u64) {
            let mut pos = Position::from_sfen(sfen).unwrap();
            let mut engine = SearchEngine::new(2).with_use_book(false);
            let score = with_infinite_ctx(pos.side_to_move, |ctx| {
                engine.negamax(&mut pos, depth, alpha, beta, 1, allow_null, ctx)
            });
            (score, engine.nodes())
        };

        // 1. 非PV・static_eval >= beta・非詰み域 (depth=3, [0, 1]): NMP 発動し fail-hard beta=1 で即カット
        let (nmp_score, nmp_nodes) = run_case(3, 0, 1, true);
        let (_, no_nmp_nodes) = run_case(3, 0, 1, false);
        assert_eq!(nmp_score, 1, "structured NMP cutoff must return beta");
        assert_eq!(
            nmp_nodes, 3,
            "depth=3 NMP cutoff via qsearch stand-pat must finish in 3 nodes (parent + null negamax(0) + qsearch)"
        );
        assert!(
            nmp_nodes < no_nmp_nodes,
            "structured NMP must visit fewer nodes than allow_null=false (nmp={nmp_nodes}, no_nmp={no_nmp_nodes})"
        );

        // 2. PV 窓 (beta - alpha > 1): static_eval >= beta でも NMP は発火しない
        let (_, pv_allow_nodes) = run_case(3, -10, 1, true);
        let (_, pv_disallow_nodes) = run_case(3, -10, 1, false);
        assert_eq!(
            pv_allow_nodes, pv_disallow_nodes,
            "PV node must suppress NMP completely"
        );

        // 3. static_eval < beta (beta = 2001): NMP は発火しない
        let (_, low_eval_allow_nodes) = run_case(3, 2_000, 2_001, true);
        let (_, low_eval_disallow_nodes) = run_case(3, 2_000, 2_001, false);
        assert_eq!(
            low_eval_allow_nodes, low_eval_disallow_nodes,
            "static_eval < beta must suppress NMP completely"
        );

        // 4. 負の詰み域ゼロ窓 (beta <= -(MATE_SCORE - 200)): static_eval >= beta でも NMP は発火しない
        let neg_mate_beta = -(MATE_SCORE - 10);
        let (_, neg_mate_allow) = run_case(3, neg_mate_beta - 1, neg_mate_beta, true);
        let (_, neg_mate_disallow) = run_case(3, neg_mate_beta - 1, neg_mate_beta, false);
        assert_eq!(
            neg_mate_allow, neg_mate_disallow,
            "negative mate beta window must suppress NMP"
        );

        // 5. 深さのみ依存 R = 3 + depth / 6（cp 評価差割戻し項なし）の検証:
        //    null_move 後の子局面ハッシュに保存される TT 深さで残深さ depth.saturating_sub(1 + R) を直接検証
        let mut null_probe = Position::from_sfen(sfen).unwrap();
        null_probe.do_null_move();
        let null_hash = null_probe.hash;

        let probe_null_child_depth = |depth: u8, beta: i32| -> Option<u8> {
            let mut pos = Position::from_sfen(sfen).unwrap();
            let mut engine = SearchEngine::new(2).with_use_book(false);
            with_infinite_ctx(pos.side_to_move, |ctx| {
                let _ = engine.negamax(&mut pos, depth, beta - 1, beta, 1, true, ctx);
            });
            engine.tt.probe(null_hash).map(|e| e.depth)
        };

        // depth=4: R=3 -> child_depth=0 (qsearch: negamax TT 未格納)
        assert_eq!(
            probe_null_child_depth(4, 1),
            None,
            "depth=4 with R=3+4/6=3 must search null child at depth 0 (qsearch)"
        );
        // depth=5: R=3 -> child_depth=1
        assert_eq!(
            probe_null_child_depth(5, 1),
            Some(1),
            "depth=5 with R=3+5/6=3 must search null child at depth 1"
        );
        // depth=6: R=4 -> child_depth=1
        assert_eq!(
            probe_null_child_depth(6, 1),
            Some(1),
            "depth=6 with R=3+6/6=4 must search null child at depth 1"
        );
        // depth=7: R=4 -> child_depth=2（巨大な eval - beta 差でも cp 割戻し項により縮小しない）
        assert_eq!(
            probe_null_child_depth(7, 1),
            Some(2),
            "depth=7 with R=3+7/6=4 must search null child at depth 2"
        );
        assert_eq!(
            probe_null_child_depth(7, -10_000),
            Some(2),
            "large (static_eval - beta) must NOT add any centipawn-difference reduction to R"
        );
    }

    #[test]
    fn negamax_nmp_caches_static_eval_at_depth3_refines_with_tt_and_suppresses_false_mate() {
        let sfen = "8k/9/9/9/9/9/9/4G4/4K4 b - 1";
        let base_pos = Position::from_sfen(sfen).unwrap();
        let raw_eval = SearchEngine::new(1).evaluate(&base_pos);
        assert!(raw_eval > 100, "fixture must have positive static_eval");

        let mut null_probe = base_pos.clone();
        null_probe.do_null_move();
        let null_hash = null_probe.hash;

        // 1. depth=3 非王手ノードでも static_eval が TT キャッシュへ保存される
        {
            let mut pos = base_pos.clone();
            let mut engine = SearchEngine::new(2).with_use_book(false);
            with_infinite_ctx(pos.side_to_move, |ctx| {
                let _ = engine.negamax(&mut pos, 3, -INF, INF, 1, false, ctx);
            });
            let entry = engine
                .tt
                .probe(pos.hash)
                .expect("depth=3 search must store TT entry");
            assert_eq!(
                entry.static_eval,
                Some(raw_eval),
                "depth >= 3 non-check node must populate TT static_eval cache"
            );
        }

        // 2. TT UpperBound < beta は refined_eval を下げて NMP を抑止しつつ、TT の raw static_eval は汚染しない
        {
            let run_with_upper_bound = |allow_null: bool| -> (u64, Option<i32>) {
                let mut pos = base_pos.clone();
                let mut eng = SearchEngine::new(2).with_use_book(false);
                eng.tt
                    .store(pos.hash, 1, -50, Some(raw_eval), NodeType::UpperBound, None);
                with_infinite_ctx(pos.side_to_move, |ctx| {
                    let _ = eng.negamax(&mut pos, 3, 0, 1, 1, allow_null, ctx);
                });
                (
                    eng.nodes(),
                    eng.tt.probe(pos.hash).and_then(|e| e.static_eval),
                )
            };

            let (nodes_no_null, _) = run_with_upper_bound(false);
            let (nodes_with_null, stored_static_eval) = run_with_upper_bound(true);

            assert_eq!(
                nodes_with_null, nodes_no_null,
                "TT UpperBound below beta must refine eval downward and suppress NMP"
            );
            assert_eq!(
                stored_static_eval,
                Some(raw_eval),
                "TT must keep raw static_eval rather than refined_eval"
            );
        }

        // 3. TT LowerBound >= beta は raw_eval < beta でも refined_eval を引き上げて NMP を発火させる
        {
            let high_beta = raw_eval + 200;
            let mut pos = base_pos.clone();
            let mut engine = SearchEngine::new(2).with_use_book(false);
            engine.tt.store(
                pos.hash,
                1,
                high_beta + 50,
                Some(raw_eval),
                NodeType::LowerBound,
                None,
            );
            // null child が即座に fail-high (-(- (high_beta + 100)) >= high_beta) となる TT エントリを注入
            engine.tt.store(
                null_hash,
                5,
                -(high_beta + 100),
                None,
                NodeType::Exact,
                None,
            );
            let score = with_infinite_ctx(pos.side_to_move, |ctx| {
                engine.negamax(&mut pos, 5, high_beta - 1, high_beta, 1, true, ctx)
            });
            assert_eq!(
                score, high_beta,
                "TT LowerBound >= beta must refine eval upward and enable NMP cutoff"
            );
            assert_eq!(
                engine.nodes(),
                2,
                "refined NMP cutoff via TT hit on null child must finish in 2 nodes"
            );
        }

        // 4. 偽詰みスコア遮断: null_move 子探索が詰みスコアを返しても、NMP は fail-hard の beta を返す
        {
            let mut pos = base_pos.clone();
            let mut engine = SearchEngine::new(2).with_use_book(false);
            // null child が「後手詰まされ (-MATE_SCORE + 2)」を返す -> 親視点 null_score = +MATE_SCORE - 2
            engine.tt.store(
                null_hash,
                5,
                SearchEngine::score_to_tt(-MATE_SCORE + 2, 2),
                None,
                NodeType::Exact,
                None,
            );
            let score = with_infinite_ctx(pos.side_to_move, |ctx| {
                engine.negamax(&mut pos, 5, 0, 1, 1, true, ctx)
            });
            assert_eq!(
                score, 1,
                "NMP must clamp false mate score from null search to beta=1 (got {score})"
            );
        }
    }

    #[test]
    fn negamax_mate_1ply_soundness_across_pruning_gates_and_defense() {
        // 1. Offensive Futility (depth=1) & LMP (depth=2) at non-PV ply=1 return exact MATE_SCORE - 2 (27_998)
        {
            let sfen = "4k4/3p1p3/4GG3/9/9/9/r1r1g1g2/9/4K4 b - 1";
            let mut pos_f = Position::from_sfen(sfen).unwrap();
            let mut eng_f = SearchEngine::new(2).with_use_book(false);
            eng_f.killer_moves[1][0] = Some(Move::from_usi("5i4i").unwrap());
            let score_f = with_infinite_ctx(pos_f.side_to_move, |ctx| {
                eng_f.negamax(&mut pos_f, 1, 0, 1, 1, false, ctx)
            });
            assert_eq!(score_f, MATE_SCORE - 2);

            let mut pos_l = Position::from_sfen(sfen).unwrap();
            let mut eng_l = SearchEngine::new(2).with_use_book(false);
            eng_l.set_history_entry(Color::Black, Move::from_usi("4c5b").unwrap(), -16_000);
            eng_l.set_history_entry(Color::Black, Move::from_usi("5c5b").unwrap(), -16_000);
            let score_l = with_infinite_ctx(pos_l.side_to_move, |ctx| {
                eng_l.negamax(&mut pos_l, 2, 0, 1, 1, false, ctx)
            });
            assert_eq!(score_l, MATE_SCORE - 2);
        }

        // 2. Defensive leaf mate avoidance:
        //    先手玉 5i は 6h/4h 歩・6i/4i 香で囲われ、後手は持ち駒 g + 5g 金で g*5h が 1 手詰め脅威。
        //    先手は大きく駒得（飛角等）だが、放置手は qsearch(ply=2, qply=0) の mate_1ply で
        //    -MATE_SCORE + 3 (-27_997) と正確に評価されるため、NMP(depth=3) も偽カットせず防衛手を選ぶ。
        let threat_sfen = "4k4/9/9/9/9/9/R3g4/3P1P3/3LKL3 b RBg 1";
        let threat_base = Position::from_sfen(threat_sfen).unwrap();
        assert!(!threat_base.is_in_check(Color::Black));
        assert!(!threat_base.is_in_check(Color::White));
        // Sanity: if Black passes (null move), White has an immediate 1-ply mate (g*5h) via qsearch
        {
            let mut after_pass = threat_base.clone();
            after_pass.do_null_move();
            let mut eng_pass = SearchEngine::new(1).with_use_book(false);
            let white_mate_score = with_infinite_ctx(after_pass.side_to_move, |ctx| {
                super::super::qsearch::quiescence(&mut eng_pass, &mut after_pass, -INF, INF, 2, ctx)
            });
            assert_eq!(
                white_mate_score,
                MATE_SCORE - 3,
                "after null move, White must have an exact 1-ply mate (g*5h) at ply=2"
            );
        }
        // Check Black's non-PV depth=1 detects the mate loss on a blundering quiet move
        {
            let mut blunder = threat_base.clone();
            let blunder_mv = Move::from_usi("9g9f").unwrap();
            assert!(MoveGenerator::generate_legal_moves(&mut blunder).contains(&blunder_mv));
            let mut eng = SearchEngine::new(2).with_use_book(false);
            let score = eng.with_move(&mut blunder, blunder_mv, 2, |e, p| {
                with_infinite_ctx(p.side_to_move, |ctx| {
                    -e.negamax(p, 0, -INF, INF, 2, false, ctx)
                })
            });
            assert_eq!(
                score,
                -MATE_SCORE + 3,
                "blundering quiet move at depth=1 must return exact -MATE_SCORE + 3 (-27_997) via qsearch mate_1ply"
            );
        }
        // Check Black's non-PV NMP at depth=3 does NOT falsely beta-cut in 3 nodes
        {
            let mut pos = threat_base.clone();
            let mut eng = SearchEngine::new(2).with_use_book(false);
            assert!(eng.evaluate(&pos) > 100);
            let score = with_infinite_ctx(pos.side_to_move, |ctx| {
                eng.negamax(&mut pos, 3, 0, 1, 1, true, ctx)
            });
            assert!(
                eng.nodes() > 3,
                "NMP at depth=3 must NOT falsely beta-cut in 3 nodes when opponent threatens mate-in-1 (nodes={})",
                eng.nodes()
            );
            assert_eq!(
                score, 1,
                "Black has legal defenses stopping g*5h (e.g., 9g5g) so depth=3 [0,1] must succeed after real search"
            );
        }

        // 3. RFP audit (non-PV vs PV):
        //    PV windows suppress RFP so root/PV searches catch unavoidable opponent 1-ply mates.
        //    Non-PV zero-window RFP (depth=1..2, non-mate beta) deliberately keeps ADR-0010's
        //    static-eval cutoff without running a null-move threat search inside RFP.
        {
            let mut pos_pv = threat_base.clone();
            let mut eng_pv = SearchEngine::new(2).with_use_book(false);
            let eval = eng_pv.evaluate(&pos_pv);
            let pv_score = with_infinite_ctx(pos_pv.side_to_move, |ctx| {
                eng_pv.negamax(&mut pos_pv, 1, -INF, INF, 1, false, ctx)
            });
            assert!(
                eng_pv.nodes() > 1,
                "PV depth=1 must suppress RFP and search defenses against opponent mate-in-1"
            );
            assert!(
                pv_score > -MATE_SCORE + 200,
                "PV depth=1 must avoid g*5h mate loss (got {pv_score})"
            );

            // Non-PV zero-window RFP with static_eval - 120 >= beta fires immediately in 1 node
            let mut pos_rfp = threat_base.clone();
            let mut eng_rfp = SearchEngine::new(2).with_use_book(false);
            let rfp_beta = eval - 200;
            let rfp_score = with_infinite_ctx(pos_rfp.side_to_move, |ctx| {
                eng_rfp.negamax(&mut pos_rfp, 1, rfp_beta - 1, rfp_beta, 1, false, ctx)
            });
            assert_eq!(rfp_score, rfp_beta);
            assert_eq!(eng_rfp.nodes(), 1);
        }

        // 4. qsearch SEE audit:
        //    mate_1ply runs at qply == 0 before stand_pat and capture SEE pruning, so a quiet/drop
        //    1-ply mate is never masked by negative-SEE capture pruning or stand_pat cutoff.
        {
            let mut mate_pos = Position::from_sfen("4k4/3p1p3/4G4/9/9/9/r1r6/9/4K4 b G 1").unwrap();
            let mut eng_qs = SearchEngine::new(1).with_use_book(false);
            assert!(eng_qs.evaluate(&mate_pos) < 0);
            let qs_score = with_infinite_ctx(mate_pos.side_to_move, |ctx| {
                super::super::qsearch::quiescence(&mut eng_qs, &mut mate_pos, -INF, INF, 2, ctx)
            });
            assert_eq!(qs_score, MATE_SCORE - 3);
            assert_eq!(eng_qs.nodes(), 1);
        }
    }
}
