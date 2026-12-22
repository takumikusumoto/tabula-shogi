pub mod arbiter;
pub mod cli;
pub mod openings;
pub mod session;
pub mod summary;

pub use arbiter::{
    EngineFaultCounts, FaultRecord, GameOutcome, GameResult, MAX_FAULT_RECORDS, PairBreakdown,
    RepetitionAdjudication, SprtSummary, TerminationReason, TerminationStats, UsiMatchSummary,
    adjudicate_fourfold_repetition, format_fault_diagnostic, format_handshake_fault_diagnostic,
    generate_pair_opening, parse_strict_usi_move, play_game_from_position,
    run_match_with_session_factory, run_match_with_sessions, run_usi_match,
};
pub use cli::{
    DEFAULT_ALPHA, DEFAULT_BETA, DEFAULT_CONCURRENCY, DEFAULT_ELO0, DEFAULT_ELO1, DEFAULT_HASH_MB,
    DEFAULT_INC_MS, DEFAULT_MAX_PAIRS, DEFAULT_MAX_PLIES, DEFAULT_MIN_GAMES, DEFAULT_OPENING_PLIES,
    DEFAULT_OVERHEAD_MS, DEFAULT_OWN_BOOK, DEFAULT_SEED, DEFAULT_TC_MS, DEFAULT_THREADS,
    DEFAULT_WATCHDOG_SEC, EvalSpec, SearchControl, UsiMatchCliAction, UsiMatchConfig, help_text,
    inspect_eval_spec, parse_usi_match_args, validate_config_preflight,
};
pub use openings::{OpeningSuite, load_openings_file, validate_opening_sfen};
pub use session::{
    EngineSide, HandshakeError, ProcessUsiSession, RecvError, STDERR_MAX_BYTES,
    STDERR_MAX_LINE_BYTES, STDERR_MAX_LINES, SessionInitError, UsiEngineOptions, UsiSession,
    initialize_usi_session, prepare_new_game,
};
pub use summary::{
    format_progress_line, format_summary, serialize_summary_json, write_summary_json_atomic,
};

/// CLI entrypoint invoked by `tabula-shogi usi-match`.
pub fn run_cli(args: &[String]) -> Result<(), String> {
    match parse_usi_match_args(args)? {
        UsiMatchCliAction::Help => {
            print!("{}", help_text());
            Ok(())
        }
        UsiMatchCliAction::Run(config) => {
            validate_config_preflight(&config)?;
            let summary = run_usi_match(&config)?;
            print!("{}", format_summary(&config, &summary));
            if let Some(ref json_path) = config.summary_json {
                write_summary_json_atomic(json_path, &config, &summary)?;
            }
            Ok(())
        }
    }
}
