use crate::arena::match_runner::MatchRunner;
use crate::arena::sprt::{
    Sprt, SprtConfig, SprtMode, SprtStatus, elo_diff_from_win_rate, evaluate_promotion_verdict,
    win_rate,
};
use crate::arena::usi_match::cli::{SearchControl, UsiMatchConfig};
use crate::arena::usi_match::openings::{OpeningSuite, load_openings_file};
use crate::arena::usi_match::session::{
    EngineSide, HandshakeError, ProcessUsiSession, RecvError, UsiEngineOptions, UsiSession,
    prepare_new_game,
};
use crate::arena::usi_match::summary::format_progress_line;
use crate::board::Position;
use crate::movegen::MoveGenerator;
use crate::types::{Color, Move};
use std::fmt;
use std::io::{self, Write};
use std::path::Path;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::thread;
use std::time::{Duration, Instant};

/// Classification of how a `USI Match` game terminated.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TerminationReason {
    Checkmate,
    Resign,
    DeclarationWin,
    IllegalMove,
    ProtocolError,
    Timeout,
    Crash,
    PerpetualCheckForfeit,
    RepetitionDraw,
    MaxPliesDraw,
}

impl TerminationReason {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Checkmate => "checkmate",
            Self::Resign => "resign",
            Self::DeclarationWin => "declaration_win",
            Self::IllegalMove => "illegal_move",
            Self::ProtocolError => "protocol_error",
            Self::Timeout => "timeout",
            Self::Crash => "crash",
            Self::PerpetualCheckForfeit => "perpetual_check_forfeit",
            Self::RepetitionDraw => "repetition_draw",
            Self::MaxPliesDraw => "max_plies_draw",
        }
    }

    pub fn requires_session_restart(self) -> bool {
        matches!(self, Self::Timeout | Self::Crash | Self::ProtocolError)
    }
}

impl fmt::Display for TerminationReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Board-color game outcome.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GameOutcome {
    BlackWin,
    WhiteWin,
    Draw,
}

impl GameOutcome {
    pub fn win_for(side: Color) -> Self {
        match side {
            Color::Black => Self::BlackWin,
            Color::White => Self::WhiteWin,
        }
    }

    pub fn loss_for(side: Color) -> Self {
        match side {
            Color::Black => Self::WhiteWin,
            Color::White => Self::BlackWin,
        }
    }
}

/// Maximum number of structured fault diagnostic records retained in `UsiMatchSummary`.
pub const MAX_FAULT_RECORDS: usize = 20;

/// Self-contained reproducible diagnostic record captured on any engine fault or rule forfeit.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FaultRecord {
    pub pair_index: usize,
    pub game_in_pair: u8,
    pub opening_seed: u64,
    pub engine: EngineSide,
    pub side_to_move: Color,
    pub reason: TerminationReason,
    pub detail: String,
    pub ply: usize,
    pub sfen: String,
    pub position_cmd: String,
    pub go_cmd: String,
    pub stderr_tail: Vec<String>,
}

pub(crate) fn color_name(color: Color) -> &'static str {
    match color {
        Color::Black => "black",
        Color::White => "white",
    }
}

pub(crate) fn sprt_status_str(status: SprtStatus) -> &'static str {
    match status {
        SprtStatus::Pass => "pass",
        SprtStatus::Fail => "fail",
        SprtStatus::Continue => "continue",
    }
}

/// Formats a self-contained structured diagnostic block for a game fault.
pub fn format_fault_diagnostic(record: &FaultRecord) -> String {
    let mut out = format!(
        "[USI-MATCH FAULT] pair={} game={} seed={} engine={} side={} reason={} ply={}\n\
         \x20 detail   : {}\n\
         \x20 sfen     : {}\n\
         \x20 position : {}\n\
         \x20 go       : {}\n",
        record.pair_index,
        record.game_in_pair,
        record.opening_seed,
        record.engine,
        color_name(record.side_to_move),
        record.reason,
        record.ply,
        record.detail,
        record.sfen,
        record.position_cmd,
        record.go_cmd,
    );
    if record.stderr_tail.is_empty() {
        out.push_str("  stderr   : (empty)\n");
    } else {
        out.push_str("  stderr   :\n");
        for line in &record.stderr_tail {
            out.push_str("    ");
            out.push_str(line);
            out.push('\n');
        }
    }
    out
}

/// Formats a structured diagnostic block for startup or restart handshake failures.
pub fn format_handshake_fault_diagnostic(
    engine: EngineSide,
    phase: &str,
    detail: &str,
    stderr_tail: &[String],
) -> String {
    let mut out = format!(
        "[USI-MATCH FAULT] phase={phase} engine={engine}\n\
         \x20 detail   : {detail}\n"
    );
    if stderr_tail.is_empty() {
        out.push_str("  stderr   : (empty)\n");
    } else {
        out.push_str("  stderr   :\n");
        for line in stderr_tail {
            out.push_str("    ");
            out.push_str(line);
            out.push('\n');
        }
    }
    out
}

/// Per-engine fault counts attributed to either `Baseline Engine` or `Test Engine`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EngineFaultCounts {
    pub illegal_move: usize,
    pub protocol_error: usize,
    pub timeout: usize,
    pub crash: usize,
    pub perpetual_check_forfeit: usize,
}

impl EngineFaultCounts {
    pub fn total(&self) -> usize {
        self.illegal_move
            + self.protocol_error
            + self.timeout
            + self.crash
            + self.perpetual_check_forfeit
    }

    pub fn record(&mut self, reason: TerminationReason) {
        match reason {
            TerminationReason::IllegalMove => self.illegal_move += 1,
            TerminationReason::ProtocolError => self.protocol_error += 1,
            TerminationReason::Timeout => self.timeout += 1,
            TerminationReason::Crash => self.crash += 1,
            TerminationReason::PerpetualCheckForfeit => self.perpetual_check_forfeit += 1,
            TerminationReason::Checkmate
            | TerminationReason::Resign
            | TerminationReason::DeclarationWin
            | TerminationReason::RepetitionDraw
            | TerminationReason::MaxPliesDraw => {}
        }
    }
}

/// Complete termination-reason breakdown (overall + per-engine fault counts).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TerminationStats {
    pub checkmate: usize,
    pub resign: usize,
    pub declaration_win: usize,
    pub illegal_move: usize,
    pub protocol_error: usize,
    pub timeout: usize,
    pub crash: usize,
    pub perpetual_check_forfeit: usize,
    pub repetition_draw: usize,
    pub max_plies_draw: usize,
    pub baseline_faults: EngineFaultCounts,
    pub test_faults: EngineFaultCounts,
}

impl TerminationStats {
    pub fn record(&mut self, reason: TerminationReason, offending_engine: Option<EngineSide>) {
        match reason {
            TerminationReason::Checkmate => self.checkmate += 1,
            TerminationReason::Resign => self.resign += 1,
            TerminationReason::DeclarationWin => self.declaration_win += 1,
            TerminationReason::IllegalMove => self.illegal_move += 1,
            TerminationReason::ProtocolError => self.protocol_error += 1,
            TerminationReason::Timeout => self.timeout += 1,
            TerminationReason::Crash => self.crash += 1,
            TerminationReason::PerpetualCheckForfeit => self.perpetual_check_forfeit += 1,
            TerminationReason::RepetitionDraw => self.repetition_draw += 1,
            TerminationReason::MaxPliesDraw => self.max_plies_draw += 1,
        }
        if let Some(engine) = offending_engine {
            match engine {
                EngineSide::Baseline => self.baseline_faults.record(reason),
                EngineSide::Test => self.test_faults.record(reason),
            }
        }
    }

    pub fn total_games(&self) -> usize {
        self.checkmate
            + self.resign
            + self.declaration_win
            + self.illegal_move
            + self.protocol_error
            + self.timeout
            + self.crash
            + self.perpetual_check_forfeit
            + self.repetition_draw
            + self.max_plies_draw
    }

    pub fn total_faults(&self) -> usize {
        self.illegal_move
            + self.protocol_error
            + self.timeout
            + self.crash
            + self.perpetual_check_forfeit
    }
}

/// Result of a single game within a `USI Match` pair.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GameResult {
    pub pair_index: usize,
    pub game_in_pair: u8,
    pub opening_seed: u64,
    pub test_color: Color,
    pub outcome: GameOutcome,
    pub reason: TerminationReason,
    pub plies: usize,
    pub offending_engine: Option<EngineSide>,
    pub detail: Option<String>,
    pub fault: Option<FaultRecord>,
}

/// Exact pentanomial pair-outcome breakdown from the `Test Engine` perspective.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PairBreakdown {
    pub ww: usize,
    pub wd: usize,
    pub wl: usize,
    pub dd: usize,
    pub ld: usize,
    pub ll: usize,
}

impl PairBreakdown {
    pub fn record_pair(&mut self, pair_wins: usize, pair_losses: usize, pair_draws: usize) {
        match (pair_wins, pair_losses, pair_draws) {
            (2, 0, 0) => self.ww += 1,
            (1, 0, 1) => self.wd += 1,
            (1, 1, 0) => self.wl += 1,
            (0, 0, 2) => self.dd += 1,
            (0, 1, 1) => self.ld += 1,
            (0, 2, 0) => self.ll += 1,
            other => {
                debug_assert!(
                    false,
                    "invalid pair W/L/D counts (must sum to 2): {other:?}"
                );
            }
        }
    }

    pub fn wl_plus_dd(&self) -> usize {
        self.wl + self.dd
    }

    pub fn total_pairs(&self) -> usize {
        self.ww + self.wd + self.wl + self.dd + self.ld + self.ll
    }

    pub fn wins(&self) -> usize {
        2 * self.ww + self.wd + self.wl
    }

    pub fn losses(&self) -> usize {
        2 * self.ll + self.ld + self.wl
    }

    pub fn draws(&self) -> usize {
        self.wd + 2 * self.dd + self.ld
    }
}

/// Snapshot of SPRT configuration, status, LLR, bounds, and fail-closed acceptance verdict.
#[derive(Clone, Debug, PartialEq)]
pub struct SprtSummary {
    pub enabled: bool,
    pub mode: SprtMode,
    pub status: Option<SprtStatus>,
    pub llr: Option<f64>,
    pub lower_bound: Option<f64>,
    pub upper_bound: Option<f64>,
    pub evaluated_games: usize,
    pub evaluated_pairs: usize,
    pub min_games: usize,
    pub accepted: bool,
    pub elo0: f64,
    pub elo1: f64,
    pub alpha: f64,
    pub beta: f64,
}

impl SprtSummary {
    pub fn status_str(&self) -> &'static str {
        if !self.enabled {
            return "disabled";
        }
        match self.status {
            Some(status) => sprt_status_str(status),
            None => "continue",
        }
    }
}

/// Aggregated summary of a `USI Match` from the `Test Engine` perspective.
#[derive(Clone, Debug)]
pub struct UsiMatchSummary {
    pub pairs_completed: usize,
    pub total_games: usize,
    pub wins: usize,
    pub losses: usize,
    pub draws: usize,
    pub pairs: PairBreakdown,
    pub sprt: SprtSummary,
    pub stopped_early: bool,
    pub fault_limit_reached: bool,
    pub terminations: TerminationStats,
    pub total_faults: usize,
    pub faults: Vec<FaultRecord>,
    pub games: Vec<GameResult>,
}

impl UsiMatchSummary {
    pub fn win_rate(&self) -> f64 {
        win_rate(self.wins, self.losses, self.draws)
    }

    pub fn elo_diff(&self) -> f64 {
        elo_diff_from_win_rate(self.win_rate())
    }
}

/// Generates the deterministic opening seed and move list for a pair using `MatchRunner` SSOT.
pub fn generate_pair_opening(
    seed: usize,
    pair_index: usize,
    opening_plies: usize,
) -> (u64, Vec<Move>) {
    let opening_seed = MatchRunner::opening_seed(seed, pair_index);
    let opening_pos = MatchRunner::generate_opening_position(opening_plies, opening_seed);
    let moves = opening_pos.history.iter().map(|rec| rec.mv).collect();
    (opening_seed, moves)
}

/// Arbiter adjudication for a 4-fold repeated position.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RepetitionAdjudication {
    Draw,
    PerpetualCheckForfeit {
        checking_side: Color,
        first_idx: usize,
        last_idx: usize,
    },
}

/// Distinguishes one-sided continuous check (`PerpetualCheckForfeit`) from normal 4-fold
/// repetition (`Draw`) over the interval `(first_idx + 1)..=last_idx`.
pub fn adjudicate_fourfold_repetition(
    hash_history: &[u64],
    in_check_history: &[bool],
    side_history: &[Color],
) -> RepetitionAdjudication {
    debug_assert_eq!(hash_history.len(), in_check_history.len());
    debug_assert_eq!(hash_history.len(), side_history.len());
    let Some(&last_hash) = hash_history.last() else {
        return RepetitionAdjudication::Draw;
    };
    let last_idx = hash_history.len() - 1;
    let Some(first_idx) = hash_history.iter().position(|&h| h == last_hash) else {
        return RepetitionAdjudication::Draw;
    };
    if first_idx >= last_idx {
        return RepetitionAdjudication::Draw;
    }

    let mut black_moved = false;
    let mut black_all_checks = true;
    let mut white_moved = false;
    let mut white_all_checks = true;

    for k in (first_idx + 1)..=last_idx {
        let mover = side_history[k - 1];
        let gave_check = in_check_history[k];
        match mover {
            Color::Black => {
                black_moved = true;
                if !gave_check {
                    black_all_checks = false;
                }
            }
            Color::White => {
                white_moved = true;
                if !gave_check {
                    white_all_checks = false;
                }
            }
        }
    }

    let black_perpetual = black_moved && black_all_checks;
    let white_perpetual = white_moved && white_all_checks;
    match (black_perpetual, white_perpetual) {
        (true, false) => RepetitionAdjudication::PerpetualCheckForfeit {
            checking_side: Color::Black,
            first_idx,
            last_idx,
        },
        (false, true) => RepetitionAdjudication::PerpetualCheckForfeit {
            checking_side: Color::White,
            first_idx,
            last_idx,
        },
        _ => RepetitionAdjudication::Draw,
    }
}

fn build_initial_check_history(pos: &Position) -> (Vec<bool>, Vec<Color>) {
    let mut in_check = Vec::with_capacity(pos.hash_history.len());
    let mut sides = Vec::with_capacity(pos.hash_history.len());
    if pos.history.is_empty() {
        in_check.push(pos.is_in_check(pos.side_to_move));
        sides.push(pos.side_to_move);
        return (in_check, sides);
    }
    let mut scratch = pos.clone();
    in_check.push(scratch.is_in_check(scratch.side_to_move));
    sides.push(scratch.side_to_move);
    while !scratch.history.is_empty() {
        scratch.undo_move();
        in_check.push(scratch.is_in_check(scratch.side_to_move));
        sides.push(scratch.side_to_move);
    }
    in_check.reverse();
    sides.reverse();
    debug_assert_eq!(in_check.len(), pos.hash_history.len());
    debug_assert_eq!(sides.len(), pos.hash_history.len());
    (in_check, sides)
}

/// Strictly parses a USI move token without surrounding whitespace.
pub fn parse_strict_usi_move(token: &str) -> Option<Move> {
    if token.trim() != token {
        return None;
    }
    Move::from_usi(token)
}

enum BestMoveResponse<'a> {
    Resign,
    Win,
    Move(&'a str),
}

fn parse_bestmove_line(line: &str) -> Result<BestMoveResponse<'_>, String> {
    let tokens: Vec<&str> = line.split_whitespace().collect();
    match tokens.as_slice() {
        ["bestmove", "resign"] => Ok(BestMoveResponse::Resign),
        ["bestmove", "win"] => Ok(BestMoveResponse::Win),
        ["bestmove", mv_tok] => Ok(BestMoveResponse::Move(mv_tok)),
        ["bestmove", mv_tok, "ponder", _ponder_tok] if *mv_tok != "resign" && *mv_tok != "win" => {
            Ok(BestMoveResponse::Move(mv_tok))
        }
        _ => Err(format!("Malformed bestmove line: '{line}'")),
    }
}

fn format_position_cmd(base_sfen: Option<&str>, moves: &[Move]) -> String {
    let mut cmd = match base_sfen {
        Some(sfen) => format!("position sfen {sfen}"),
        None => "position startpos".to_string(),
    };
    if !moves.is_empty() {
        cmd.push_str(" moves");
        for mv in moves {
            cmd.push(' ');
            cmd.push_str(&mv.to_usi());
        }
    }
    cmd
}

fn format_go_cmd(search_control: SearchControl, remaining_ms: [u64; 2]) -> String {
    match search_control {
        SearchControl::Fischer { inc_ms, .. } => format!(
            "go btime {} wtime {} binc {} winc {}",
            remaining_ms[Color::Black.index()],
            remaining_ms[Color::White.index()],
            inc_ms,
            inc_ms
        ),
        SearchControl::Byoyomi { byoyomi_ms } => {
            format!("go btime 0 wtime 0 byoyomi {byoyomi_ms}")
        }
        SearchControl::Nodes { nodes } => format!("go nodes {nodes}"),
        SearchControl::Depth { depth } => format!("go depth {depth}"),
    }
}

#[derive(Clone, Copy)]
struct GameMeta {
    pair_index: usize,
    game_in_pair: u8,
    opening_seed: u64,
    test_color: Color,
}

struct FaultContext {
    offending_side: Color,
    offending_engine: EngineSide,
    reason: TerminationReason,
    detail: String,
    ply: usize,
    sfen: String,
    position_cmd: String,
    go_cmd: String,
    stderr_tail: Vec<String>,
}

struct LastTurnCmd {
    mover: Color,
    position_cmd: String,
    go_cmd: String,
    sfen: String,
}

impl GameMeta {
    fn normal(self, outcome: GameOutcome, reason: TerminationReason, plies: usize) -> GameResult {
        GameResult {
            pair_index: self.pair_index,
            game_in_pair: self.game_in_pair,
            opening_seed: self.opening_seed,
            test_color: self.test_color,
            outcome,
            reason,
            plies,
            offending_engine: None,
            detail: None,
            fault: None,
        }
    }

    fn fault(self, ctx: FaultContext) -> GameResult {
        let record = FaultRecord {
            pair_index: self.pair_index,
            game_in_pair: self.game_in_pair,
            opening_seed: self.opening_seed,
            engine: ctx.offending_engine,
            side_to_move: ctx.offending_side,
            reason: ctx.reason,
            detail: ctx.detail.clone(),
            ply: ctx.ply,
            sfen: ctx.sfen,
            position_cmd: ctx.position_cmd,
            go_cmd: ctx.go_cmd,
            stderr_tail: ctx.stderr_tail,
        };
        eprint!("{}", format_fault_diagnostic(&record));
        GameResult {
            pair_index: self.pair_index,
            game_in_pair: self.game_in_pair,
            opening_seed: self.opening_seed,
            test_color: self.test_color,
            outcome: GameOutcome::loss_for(ctx.offending_side),
            reason: ctx.reason,
            plies: ctx.ply,
            offending_engine: Some(ctx.offending_engine),
            detail: Some(ctx.detail),
            fault: Some(record),
        }
    }
}

fn prepare_engine_for_game(
    meta: GameMeta,
    side: EngineSide,
    color: Color,
    session: &mut dyn UsiSession,
    watchdog: Duration,
    pos: &Position,
    initial_pos_cmd: &str,
) -> Option<GameResult> {
    if let Err(e) = prepare_new_game(session, watchdog) {
        let reason = match e {
            HandshakeError::Timeout(_) => TerminationReason::Timeout,
            HandshakeError::Protocol(_) => TerminationReason::ProtocolError,
            HandshakeError::Crash(_) => TerminationReason::Crash,
        };
        let stderr_tail = session.stderr_tail();
        return Some(meta.fault(FaultContext {
            offending_side: color,
            offending_engine: side,
            reason,
            detail: format!("{} failed usinewgame/isready: {e}", side.label()),
            ply: pos.history.len(),
            sfen: pos.to_sfen(),
            position_cmd: initial_pos_cmd.to_string(),
            go_cmd: "usinewgame / isready".to_string(),
            stderr_tail,
        }));
    }
    None
}

/// Plays a single game starting from `initial_pos` with `opening_moves` already applied to it.
///
/// Both sessions are prepared via `usinewgame` -> `isready` -> `readyok` before play begins.
/// Early score-based resignation is intentionally disabled.
#[allow(clippy::too_many_arguments)]
pub fn play_game_from_position(
    config: &UsiMatchConfig,
    pair_index: usize,
    game_in_pair: u8,
    opening_seed: u64,
    test_color: Color,
    mut pos: Position,
    opening_moves: &[Move],
    base_session: &mut dyn UsiSession,
    test_session: &mut dyn UsiSession,
) -> GameResult {
    let meta = GameMeta {
        pair_index,
        game_in_pair,
        opening_seed,
        test_color,
    };

    let base_sfen = if opening_moves.is_empty() && pos.to_sfen() != Position::startpos().to_sfen() {
        Some(pos.to_sfen())
    } else {
        None
    };
    let initial_pos_cmd = format_position_cmd(base_sfen.as_deref(), opening_moves);
    let watchdog = Duration::from_secs(config.watchdog_sec);

    if let Some(result) = prepare_engine_for_game(
        meta,
        EngineSide::Baseline,
        test_color.opposite(),
        base_session,
        watchdog,
        &pos,
        &initial_pos_cmd,
    ) {
        return result;
    }
    if let Some(result) = prepare_engine_for_game(
        meta,
        EngineSide::Test,
        test_color,
        test_session,
        watchdog,
        &pos,
        &initial_pos_cmd,
    ) {
        return result;
    }

    let mut moves = opening_moves.to_vec();
    let (mut in_check_history, mut side_history) = build_initial_check_history(&pos);

    let mut remaining_ms = match config.search_control {
        SearchControl::Fischer { tc_ms, .. } => [tc_ms, tc_ms],
        _ => [0, 0],
    };

    // Remember the last turn's commands & SFEN so `PerpetualCheckForfeit` reports the exact
    // reproducible command when the checking side's own move triggered the 4th repetition.
    let mut last_turn_cmd: Option<LastTurnCmd> = None;

    loop {
        if pos.repetition_count() >= 4 {
            return match adjudicate_fourfold_repetition(
                &pos.hash_history,
                &in_check_history,
                &side_history,
            ) {
                RepetitionAdjudication::PerpetualCheckForfeit {
                    checking_side,
                    first_idx,
                    last_idx,
                } => {
                    let offending = if checking_side == test_color {
                        EngineSide::Test
                    } else {
                        EngineSide::Baseline
                    };
                    let stderr_tail = match offending {
                        EngineSide::Test => test_session.stderr_tail(),
                        EngineSide::Baseline => base_session.stderr_tail(),
                    };
                    let (diag_sfen, diag_pos_cmd, diag_go_cmd) = match last_turn_cmd {
                        Some(ref last) if last.mover == checking_side => (
                            last.sfen.clone(),
                            last.position_cmd.clone(),
                            last.go_cmd.clone(),
                        ),
                        _ => (
                            pos.to_sfen(),
                            format_position_cmd(base_sfen.as_deref(), &moves),
                            format_go_cmd(config.search_control, remaining_ms),
                        ),
                    };
                    meta.fault(FaultContext {
                        offending_side: checking_side,
                        offending_engine: offending,
                        reason: TerminationReason::PerpetualCheckForfeit,
                        detail: format!(
                            "{checking_side:?} forfeited by perpetual check (4-fold repetition over states {first_idx}..={last_idx})"
                        ),
                        ply: pos.history.len(),
                        sfen: diag_sfen,
                        position_cmd: diag_pos_cmd,
                        go_cmd: diag_go_cmd,
                        stderr_tail,
                    })
                }
                RepetitionAdjudication::Draw => meta.normal(
                    GameOutcome::Draw,
                    TerminationReason::RepetitionDraw,
                    pos.history.len(),
                ),
            };
        }

        let side_to_move = pos.side_to_move;
        let legal_moves = MoveGenerator::generate_legal_moves(&mut pos);
        if legal_moves.is_empty() {
            return meta.normal(
                GameOutcome::loss_for(side_to_move),
                TerminationReason::Checkmate,
                pos.history.len(),
            );
        }

        if pos.history.len() >= config.max_plies {
            return meta.normal(
                GameOutcome::Draw,
                TerminationReason::MaxPliesDraw,
                pos.history.len(),
            );
        }

        let mover_engine = if side_to_move == test_color {
            EngineSide::Test
        } else {
            EngineSide::Baseline
        };
        let session: &mut dyn UsiSession = match mover_engine {
            EngineSide::Test => test_session,
            EngineSide::Baseline => base_session,
        };

        let pos_cmd = format_position_cmd(base_sfen.as_deref(), &moves);
        let go_cmd = format_go_cmd(config.search_control, remaining_ms);
        let ply = pos.history.len();

        let make_turn_fault =
            |reason: TerminationReason, detail: String, sfen: String, stderr_tail: Vec<String>| {
                FaultContext {
                    offending_side: side_to_move,
                    offending_engine: mover_engine,
                    reason,
                    detail,
                    ply,
                    sfen,
                    position_cmd: pos_cmd.clone(),
                    go_cmd: go_cmd.clone(),
                    stderr_tail,
                }
            };

        let budget_ms: u64 = match config.search_control {
            SearchControl::Fischer { .. } => {
                remaining_ms[side_to_move.index()].saturating_add(config.overhead_ms)
            }
            SearchControl::Byoyomi { byoyomi_ms } => byoyomi_ms.saturating_add(config.overhead_ms),
            SearchControl::Nodes { .. } | SearchControl::Depth { .. } => {
                config.watchdog_sec.saturating_mul(1000)
            }
        };
        let turn_timeout = Duration::from_millis(budget_ms);

        if let Err(e) = session.send_line(&pos_cmd) {
            let suffix = session
                .exit_detail()
                .map(|d| format!(" ({d})"))
                .unwrap_or_default();
            let stderr_tail = session.stderr_tail();
            return meta.fault(make_turn_fault(
                TerminationReason::Crash,
                format!("Failed sending position: {e}{suffix}"),
                pos.to_sfen(),
                stderr_tail,
            ));
        }

        let turn_start = Instant::now();
        if let Err(e) = session.send_line(&go_cmd) {
            let suffix = session
                .exit_detail()
                .map(|d| format!(" ({d})"))
                .unwrap_or_default();
            let stderr_tail = session.stderr_tail();
            return meta.fault(make_turn_fault(
                TerminationReason::Crash,
                format!("Failed sending go: {e}{suffix}"),
                pos.to_sfen(),
                stderr_tail,
            ));
        }

        let deadline = turn_start + turn_timeout;
        let bestmove_line = loop {
            let Some(rem) = deadline.checked_duration_since(Instant::now()) else {
                let stderr_tail = session.stderr_tail();
                return meta.fault(make_turn_fault(
                    TerminationReason::Timeout,
                    format!("Timed out waiting for bestmove (budget {budget_ms}ms)"),
                    pos.to_sfen(),
                    stderr_tail,
                ));
            };
            match session.recv_line_timeout(rem) {
                Ok(line) => {
                    let trimmed = line.trim();
                    if trimmed.is_empty() || trimmed == "info" || trimmed.starts_with("info ") {
                        // Early score resignation is disabled; ignore all info lines.
                        continue;
                    }
                    if trimmed == "bestmove" || trimmed.starts_with("bestmove ") {
                        break trimmed.to_string();
                    }
                    let stderr_tail = session.stderr_tail();
                    return meta.fault(make_turn_fault(
                        TerminationReason::ProtocolError,
                        format!("Unexpected USI line while waiting for bestmove: '{trimmed}'"),
                        pos.to_sfen(),
                        stderr_tail,
                    ));
                }
                Err(RecvError::Timeout) => {
                    let stderr_tail = session.stderr_tail();
                    return meta.fault(make_turn_fault(
                        TerminationReason::Timeout,
                        format!("Timed out waiting for bestmove (budget {budget_ms}ms)"),
                        pos.to_sfen(),
                        stderr_tail,
                    ));
                }
                Err(RecvError::Eof | RecvError::Io(_)) => {
                    let detail = session
                        .exit_detail()
                        .unwrap_or_else(|| "Engine EOF".to_string());
                    let stderr_tail = session.stderr_tail();
                    return meta.fault(make_turn_fault(
                        TerminationReason::Crash,
                        detail,
                        pos.to_sfen(),
                        stderr_tail,
                    ));
                }
            }
        };

        let elapsed = session
            .take_simulated_elapsed()
            .unwrap_or_else(|| turn_start.elapsed());
        let elapsed_ms = elapsed.as_millis().min(u64::MAX as u128) as u64;
        match config.search_control {
            SearchControl::Fischer { inc_ms, .. } => {
                if elapsed > turn_timeout {
                    let rem_before = remaining_ms[side_to_move.index()];
                    let stderr_tail = session.stderr_tail();
                    return meta.fault(make_turn_fault(
                        TerminationReason::Timeout,
                        format!(
                            "Elapsed {elapsed_ms}ms exceeded remaining {rem_before}ms + overhead {}ms (budget {budget_ms}ms)",
                            config.overhead_ms
                        ),
                        pos.to_sfen(),
                        stderr_tail,
                    ));
                }
                let side_idx = side_to_move.index();
                remaining_ms[side_idx] = remaining_ms[side_idx]
                    .saturating_sub(elapsed_ms)
                    .saturating_add(inc_ms);
            }
            SearchControl::Byoyomi { byoyomi_ms } => {
                if elapsed > turn_timeout {
                    let stderr_tail = session.stderr_tail();
                    return meta.fault(make_turn_fault(
                        TerminationReason::Timeout,
                        format!(
                            "Elapsed {elapsed_ms}ms exceeded byoyomi {byoyomi_ms}ms + overhead {}ms (budget {budget_ms}ms)",
                            config.overhead_ms
                        ),
                        pos.to_sfen(),
                        stderr_tail,
                    ));
                }
            }
            SearchControl::Nodes { .. } | SearchControl::Depth { .. } => {
                if elapsed > turn_timeout {
                    let stderr_tail = session.stderr_tail();
                    return meta.fault(make_turn_fault(
                        TerminationReason::Timeout,
                        format!(
                            "Elapsed {elapsed_ms}ms exceeded watchdog {}s ({budget_ms}ms)",
                            config.watchdog_sec
                        ),
                        pos.to_sfen(),
                        stderr_tail,
                    ));
                }
            }
        }

        let mv_tok = match parse_bestmove_line(&bestmove_line) {
            Ok(BestMoveResponse::Resign) => {
                return meta.normal(
                    GameOutcome::loss_for(side_to_move),
                    TerminationReason::Resign,
                    ply,
                );
            }
            Ok(BestMoveResponse::Win) => {
                if pos.can_declare_win() {
                    return meta.normal(
                        GameOutcome::win_for(side_to_move),
                        TerminationReason::DeclarationWin,
                        ply,
                    );
                }
                let stderr_tail = session.stderr_tail();
                return meta.fault(make_turn_fault(
                    TerminationReason::IllegalMove,
                    "Invalid entering-king win declaration (27-point rule not satisfied)"
                        .to_string(),
                    pos.to_sfen(),
                    stderr_tail,
                ));
            }
            Ok(BestMoveResponse::Move(tok)) => tok,
            Err(detail) => {
                let stderr_tail = session.stderr_tail();
                return meta.fault(make_turn_fault(
                    TerminationReason::ProtocolError,
                    detail,
                    pos.to_sfen(),
                    stderr_tail,
                ));
            }
        };

        let Some(mv) = parse_strict_usi_move(mv_tok) else {
            let stderr_tail = session.stderr_tail();
            return meta.fault(make_turn_fault(
                TerminationReason::IllegalMove,
                format!("Unparseable USI move token: '{mv_tok}'"),
                pos.to_sfen(),
                stderr_tail,
            ));
        };

        if !legal_moves.contains(&mv) {
            let stderr_tail = session.stderr_tail();
            return meta.fault(make_turn_fault(
                TerminationReason::IllegalMove,
                format!("Illegal move '{mv_tok}' in current position"),
                pos.to_sfen(),
                stderr_tail,
            ));
        }

        let sfen_before = pos.to_sfen();
        last_turn_cmd = Some(LastTurnCmd {
            mover: side_to_move,
            position_cmd: pos_cmd,
            go_cmd,
            sfen: sfen_before,
        });
        pos.do_move(mv);
        moves.push(mv);
        in_check_history.push(pos.is_in_check(pos.side_to_move));
        side_history.push(pos.side_to_move);
    }
}

pub(crate) struct MatchAggregator {
    pairs_completed: usize,
    wins: usize,
    losses: usize,
    draws: usize,
    pairs: PairBreakdown,
    terminations: TerminationStats,
    total_faults: usize,
    faults: Vec<FaultRecord>,
    games: Vec<GameResult>,
    sprt: Option<Sprt>,
    max_pairs: usize,
    max_faults: Option<usize>,
    min_games: usize,
    elo0: f64,
    elo1: f64,
    alpha: f64,
    beta: f64,
}

impl MatchAggregator {
    pub(crate) fn new(config: &UsiMatchConfig) -> Self {
        let sprt = if config.no_sprt {
            None
        } else {
            Some(Sprt::new_pentanomial(SprtConfig {
                elo0: config.elo0,
                elo1: config.elo1,
                alpha: config.alpha,
                beta: config.beta,
                min_games: config.min_games,
            }))
        };
        Self {
            pairs_completed: 0,
            wins: 0,
            losses: 0,
            draws: 0,
            pairs: PairBreakdown::default(),
            terminations: TerminationStats::default(),
            total_faults: 0,
            faults: Vec::new(),
            games: Vec::with_capacity(config.max_pairs.min(1024).saturating_mul(2)),
            sprt,
            max_pairs: config.max_pairs,
            max_faults: config.max_faults,
            min_games: config.min_games,
            elo0: config.elo0,
            elo1: config.elo1,
            alpha: config.alpha,
            beta: config.beta,
        }
    }

    pub(crate) fn record_completed_pair(&mut self, game1: GameResult, game2: GameResult) -> bool {
        let mut pair_wins = 0usize;
        let mut pair_losses = 0usize;
        let mut pair_draws = 0usize;

        for mut result in [game1, game2] {
            match (result.outcome, result.test_color) {
                (GameOutcome::Draw, _) => pair_draws += 1,
                (GameOutcome::BlackWin, Color::Black) | (GameOutcome::WhiteWin, Color::White) => {
                    pair_wins += 1;
                }
                (GameOutcome::BlackWin, Color::White) | (GameOutcome::WhiteWin, Color::Black) => {
                    pair_losses += 1;
                }
            }
            self.terminations
                .record(result.reason, result.offending_engine);
            if let Some(fault) = result.fault.take() {
                self.total_faults += 1;
                if self.faults.len() < MAX_FAULT_RECORDS {
                    self.faults.push(fault);
                }
            }
            self.games.push(result);
        }

        self.pairs_completed += 1;
        self.wins += pair_wins;
        self.losses += pair_losses;
        self.draws += pair_draws;
        self.pairs.record_pair(pair_wins, pair_losses, pair_draws);

        let sprt_decided = if let Some(ref mut sprt) = self.sprt {
            sprt.record_pair(pair_wins, pair_losses, pair_draws);
            sprt.is_decided()
        } else {
            false
        };
        let fault_limit_reached = self
            .max_faults
            .is_some_and(|limit| self.total_faults >= limit);
        sprt_decided || fault_limit_reached
    }

    pub(crate) fn progress_line_if_due(&self, early_stop: bool) -> Option<String> {
        if self.pairs_completed <= 10
            || self.pairs_completed.is_multiple_of(5)
            || early_stop
            || self.pairs_completed == self.max_pairs
        {
            let mut line = format_progress_line(
                self.pairs_completed,
                self.max_pairs,
                self.wins,
                self.losses,
                self.draws,
                &self.pairs,
                self.sprt.as_ref(),
            );
            if self.total_faults > 0 {
                line.push_str(&format!(" faults={}", self.total_faults));
            }
            Some(line)
        } else {
            None
        }
    }

    pub(crate) fn into_summary(mut self) -> UsiMatchSummary {
        self.games.sort_by_key(|g| (g.pair_index, g.game_in_pair));
        self.faults.sort_by_key(|f| (f.pair_index, f.game_in_pair));
        let total_games = self.games.len();
        let fault_limit_reached = self
            .max_faults
            .is_some_and(|limit| self.total_faults >= limit);
        // Fail-closed: never accept a match that tripped --max-faults.
        let accepted = !fault_limit_reached
            && evaluate_promotion_verdict(self.sprt.as_ref(), total_games, self.min_games)
                .is_promoted();
        let stopped_early = (self.sprt.as_ref().is_some_and(Sprt::is_decided)
            || fault_limit_reached)
            && self.pairs_completed < self.max_pairs;

        let sprt = match self.sprt {
            Some(ref s) => SprtSummary {
                enabled: true,
                mode: s.mode(),
                status: Some(s.status),
                llr: Some(s.llr),
                lower_bound: Some(s.lower_bound),
                upper_bound: Some(s.upper_bound),
                evaluated_games: s.total_games(),
                evaluated_pairs: s.total_pairs(),
                min_games: self.min_games,
                accepted,
                elo0: self.elo0,
                elo1: self.elo1,
                alpha: self.alpha,
                beta: self.beta,
            },
            None => SprtSummary {
                enabled: false,
                mode: SprtMode::Pentanomial,
                status: None,
                llr: None,
                lower_bound: None,
                upper_bound: None,
                evaluated_games: 0,
                evaluated_pairs: 0,
                min_games: self.min_games,
                accepted: false,
                elo0: self.elo0,
                elo1: self.elo1,
                alpha: self.alpha,
                beta: self.beta,
            },
        };

        UsiMatchSummary {
            pairs_completed: self.pairs_completed,
            total_games,
            wins: self.wins,
            losses: self.losses,
            draws: self.draws,
            pairs: self.pairs,
            sprt,
            stopped_early,
            fault_limit_reached,
            terminations: self.terminations,
            total_faults: self.total_faults,
            faults: self.faults,
            games: self.games,
        }
    }
}

fn restart_offending_session(side: EngineSide, session: &mut dyn UsiSession) -> Result<(), String> {
    if let Err(e) = session.restart() {
        let tail = session.stderr_tail();
        eprint!(
            "{}",
            format_handshake_fault_diagnostic(side, "restart_handshake", &e, &tail)
        );
        return Err(format!("Failed to restart {}: {e}", side.label()));
    }
    Ok(())
}

pub(crate) fn load_optional_openings(
    config: &UsiMatchConfig,
) -> Result<Option<OpeningSuite>, String> {
    if config.openings_file.is_some() && config.opening_plies > 0 {
        return Err(
            "Conflicting opening source options: openings_file and opening_plies > 0 cannot both be set (fail-closed)."
                .to_string(),
        );
    }
    match config.openings_file {
        Some(ref path) => Ok(Some(load_openings_file(Path::new(path), config.seed)?)),
        None => Ok(None),
    }
}

enum PairOpening<'a> {
    Suite { sfen: &'a str },
    Generated { moves: Vec<Move> },
}

fn play_pair_with_recovery(
    config: &UsiMatchConfig,
    pair_index: usize,
    opening_suite: Option<&OpeningSuite>,
    base_session: &mut dyn UsiSession,
    test_session: &mut dyn UsiSession,
) -> Result<(GameResult, GameResult), String> {
    let (opening_seed, opening) = match opening_suite {
        Some(suite) => (
            MatchRunner::opening_seed(config.seed, pair_index),
            PairOpening::Suite {
                sfen: suite.sfen_for_pair(pair_index),
            },
        ),
        None => {
            let (seed, moves) =
                generate_pair_opening(config.seed, pair_index, config.opening_plies);
            (seed, PairOpening::Generated { moves })
        }
    };

    let mut run_one = |game_in_pair: u8, test_color: Color| -> Result<GameResult, String> {
        let (pos, opening_moves): (Position, &[Move]) = match opening {
            PairOpening::Suite { sfen } => (Position::from_sfen(sfen)?, &[]),
            PairOpening::Generated { ref moves } => {
                let mut p = Position::startpos();
                for &mv in moves {
                    p.do_move(mv);
                }
                (p, moves.as_slice())
            }
        };

        let result = play_game_from_position(
            config,
            pair_index,
            game_in_pair,
            opening_seed,
            test_color,
            pos,
            opening_moves,
            base_session,
            test_session,
        );

        if result.reason.requires_session_restart() {
            match result.offending_engine {
                Some(EngineSide::Baseline) => {
                    restart_offending_session(EngineSide::Baseline, base_session)?;
                }
                Some(EngineSide::Test) => {
                    restart_offending_session(EngineSide::Test, test_session)?;
                }
                None => {}
            }
        }

        Ok(result)
    };

    let game1 = run_one(1, Color::Black)?;
    let game2 = run_one(2, Color::White)?;
    Ok((game1, game2))
}

/// Runs up to `config.max_pairs` color-swapped pairs sequentially using the injected sessions,
/// updating pair-level Pentanomial SPRT and stopping early on `Pass` / `Fail` unless
/// `config.no_sprt` is set.
pub fn run_match_with_sessions(
    config: &UsiMatchConfig,
    base_session: &mut dyn UsiSession,
    test_session: &mut dyn UsiSession,
) -> Result<UsiMatchSummary, String> {
    let opening_suite = load_optional_openings(config)?;
    let mut agg = MatchAggregator::new(config);

    for pair_index in 0..config.max_pairs {
        let (game1, game2) = play_pair_with_recovery(
            config,
            pair_index,
            opening_suite.as_ref(),
            base_session,
            test_session,
        )?;
        if agg.record_completed_pair(game1, game2) {
            break;
        }
    }

    Ok(agg.into_summary())
}

/// Runs up to `config.max_pairs` color-swapped pairs in parallel across
/// `min(config.concurrency, config.max_pairs)` worker threads, each owning an independent
/// `(Baseline Engine, Test Engine)` session pair produced by `make_sessions`.
///
/// Pair indices are claimed dynamically from a shared `AtomicUsize`, SPRT is updated per completed
/// pair under a shared aggregator, and all worker threads & sessions are cleanly joined and
/// dropped before returning (including on early stop or error).
pub fn run_match_with_session_factory<F, B, T>(
    config: &UsiMatchConfig,
    make_sessions: F,
) -> Result<UsiMatchSummary, String>
where
    F: Fn(usize) -> Result<(B, T), String> + Sync,
    B: UsiSession,
    T: UsiSession,
{
    let opening_suite = load_optional_openings(config)?;
    let worker_count = config.concurrency.min(config.max_pairs).max(1);
    let mut workers = Vec::with_capacity(worker_count);
    for worker_id in 0..worker_count {
        workers.push(make_sessions(worker_id)?);
    }

    let next_pair = AtomicUsize::new(0);
    let stop_flag = AtomicBool::new(false);
    let aggregator = Mutex::new(MatchAggregator::new(config));
    let fatal_error: Mutex<Option<String>> = Mutex::new(None);
    let opening_suite_ref = opening_suite.as_ref();

    thread::scope(|scope| {
        for (mut base_session, mut test_session) in workers {
            let next_pair = &next_pair;
            let stop_flag = &stop_flag;
            let aggregator = &aggregator;
            let fatal_error = &fatal_error;

            scope.spawn(move || {
                loop {
                    if stop_flag.load(Ordering::Acquire) {
                        break;
                    }
                    let pair_index = next_pair.fetch_add(1, Ordering::Relaxed);
                    if pair_index >= config.max_pairs {
                        break;
                    }

                    match play_pair_with_recovery(
                        config,
                        pair_index,
                        opening_suite_ref,
                        &mut base_session,
                        &mut test_session,
                    ) {
                        Ok((game1, game2)) => {
                            let Ok(mut agg) = aggregator.lock() else {
                                stop_flag.store(true, Ordering::Release);
                                break;
                            };
                            let decided = agg.record_completed_pair(game1, game2);
                            if let Some(line) = agg.progress_line_if_due(decided) {
                                println!("{line}");
                                let _ = io::stdout().flush();
                            }
                            if decided {
                                stop_flag.store(true, Ordering::Release);
                            }
                        }
                        Err(e) => {
                            if let Ok(mut err_slot) = fatal_error.lock()
                                && err_slot.is_none()
                            {
                                *err_slot = Some(e);
                            }
                            stop_flag.store(true, Ordering::Release);
                            break;
                        }
                    }
                }
            });
        }
    });

    if let Some(err) = fatal_error
        .into_inner()
        .map_err(|_| "Match worker error mutex poisoned".to_string())?
    {
        return Err(err);
    }

    let agg = aggregator
        .into_inner()
        .map_err(|_| "Match aggregator mutex poisoned".to_string())?;
    Ok(agg.into_summary())
}

fn spawn_worker_engine(
    worker_id: usize,
    side: EngineSide,
    path: &str,
    opts: &UsiEngineOptions,
) -> Result<ProcessUsiSession, String> {
    ProcessUsiSession::spawn(path, opts.clone()).map_err(|e| {
        let msg = format!(
            "Worker {worker_id}: failed to initialize {} '{path}': {}",
            side.label(),
            e.detail
        );
        eprint!(
            "{}",
            format_handshake_fault_diagnostic(side, "startup_handshake", &msg, &e.stderr_tail)
        );
        msg
    })
}

/// Spawns `min(config.concurrency, config.max_pairs)` persistent `(Baseline Engine, Test Engine)`
/// process pairs and runs the `USI Match` in parallel.
pub fn run_usi_match(config: &UsiMatchConfig) -> Result<UsiMatchSummary, String> {
    let watchdog = Duration::from_secs(config.watchdog_sec);
    let base_opts = UsiEngineOptions {
        threads: config.threads,
        hash_mb: config.hash_mb,
        own_book: config.own_book,
        eval_spec: config.base_eval.clone(),
        watchdog,
    };
    let test_opts = UsiEngineOptions {
        threads: config.threads,
        hash_mb: config.hash_mb,
        own_book: config.own_book,
        eval_spec: config.new_eval.clone(),
        watchdog,
    };

    run_match_with_session_factory(config, |worker_id| {
        let base_session = spawn_worker_engine(
            worker_id,
            EngineSide::Baseline,
            &config.base_path,
            &base_opts,
        )?;
        let test_session =
            spawn_worker_engine(worker_id, EngineSide::Test, &config.new_path, &test_opts)?;
        Ok((base_session, test_session))
    })
}
