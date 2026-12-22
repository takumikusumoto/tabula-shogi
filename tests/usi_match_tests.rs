mod common;

use common::TestTempDir;
use std::collections::VecDeque;
use std::fs;
use std::process::Command;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;
use tabula_shogi::arena::MatchRunner;
use tabula_shogi::arena::sprt::{SprtMode, SprtStatus};
use tabula_shogi::arena::usi_match::{
    EngineSide, EvalSpec, FaultRecord, GameOutcome, HandshakeError, MAX_FAULT_RECORDS,
    PairBreakdown, ProcessUsiSession, RecvError, RepetitionAdjudication, STDERR_MAX_BYTES,
    STDERR_MAX_LINES, SearchControl, SprtSummary, TerminationReason, UsiEngineOptions,
    UsiMatchCliAction, UsiMatchConfig, UsiMatchSummary, UsiSession, adjudicate_fourfold_repetition,
    format_fault_diagnostic, format_summary, generate_pair_opening, help_text,
    initialize_usi_session, inspect_eval_spec, load_openings_file, parse_usi_match_args,
    play_game_from_position, prepare_new_game, run_match_with_session_factory,
    run_match_with_sessions, serialize_summary_json, validate_config_preflight,
    write_summary_json_atomic,
};
use tabula_shogi::board::Position;
use tabula_shogi::types::Color;

fn args(slice: &[&str]) -> Vec<String> {
    slice.iter().map(|s| (*s).to_string()).collect()
}

#[test]
fn cli_help_and_default_config_values() {
    let action = parse_usi_match_args(&args(&["--help"])).expect("--help must succeed");
    assert!(matches!(action, UsiMatchCliAction::Help));

    let action = parse_usi_match_args(&args(&["--base", "/tmp/base", "--new", "/tmp/new"]))
        .expect("minimal required args must parse");
    let UsiMatchCliAction::Run(cfg) = action else {
        panic!("expected Run action");
    };

    assert_eq!(cfg.base_path, "/tmp/base");
    assert_eq!(cfg.new_path, "/tmp/new");
    assert_eq!(cfg.base_eval, EvalSpec::Hce);
    assert_eq!(cfg.new_eval, EvalSpec::Hce);
    assert_eq!(cfg.threads, 1);
    assert_eq!(cfg.hash_mb, 16);
    assert!(!cfg.own_book);
    assert_eq!(cfg.opening_plies, 6);
    assert_eq!(cfg.seed, 0);
    assert_eq!(cfg.max_plies, 320);
    assert_eq!(cfg.max_pairs, 500);
    assert_eq!(
        cfg.search_control,
        SearchControl::Fischer {
            tc_ms: 10_000,
            inc_ms: 100,
        }
    );
}

#[test]
fn cli_rejects_missing_required_unknown_flags_and_conflicting_search_modes() {
    // Missing --base or --new
    assert!(parse_usi_match_args(&args(&[])).is_err());
    assert!(parse_usi_match_args(&args(&["--base", "/tmp/a"])).is_err());
    assert!(parse_usi_match_args(&args(&["--new", "/tmp/b"])).is_err());

    // Unknown flag & stray positional
    assert!(parse_usi_match_args(&args(&["--base", "a", "--new", "b", "--bogus"])).is_err());
    assert!(parse_usi_match_args(&args(&["--base", "a", "--new", "b", "extra"])).is_err());

    // Conflicting search control modes
    assert!(
        parse_usi_match_args(&args(&[
            "--base",
            "a",
            "--new",
            "b",
            "--tc-ms",
            "5000",
            "--byoyomi",
            "1000"
        ]))
        .is_err()
    );
    assert!(
        parse_usi_match_args(&args(&[
            "--base", "a", "--new", "b", "--nodes", "1000", "--depth", "4"
        ]))
        .is_err()
    );
    assert!(
        parse_usi_match_args(&args(&[
            "--base",
            "a",
            "--new",
            "b",
            "--byoyomi",
            "1000",
            "--nodes",
            "1000"
        ]))
        .is_err()
    );
    assert!(
        parse_usi_match_args(&args(&[
            "--base", "a", "--new", "b", "--inc-ms", "50", "--depth", "2"
        ]))
        .is_err()
    );

    // Zero / invalid values fail closed
    assert!(parse_usi_match_args(&args(&["--base", "a", "--new", "b", "--threads", "0"])).is_err());
    assert!(parse_usi_match_args(&args(&["--base", "a", "--new", "b", "--hash", "0"])).is_err());
    assert!(
        parse_usi_match_args(&args(&["--base", "a", "--new", "b", "--max-plies", "0"])).is_err()
    );
    assert!(
        parse_usi_match_args(&args(&["--base", "a", "--new", "b", "--max-pairs", "0"])).is_err()
    );
    assert!(parse_usi_match_args(&args(&["--base", "a", "--new", "b", "--byoyomi", "0"])).is_err());
    assert!(parse_usi_match_args(&args(&["--base", "a", "--new", "b", "--nodes", "0"])).is_err());
    assert!(parse_usi_match_args(&args(&["--base", "a", "--new", "b", "--depth", "0"])).is_err());
    assert!(
        parse_usi_match_args(&args(&[
            "--base", "a", "--new", "b", "--tc-ms", "0", "--inc-ms", "0"
        ]))
        .is_err()
    );
}

#[test]
fn eval_spec_inspection_fails_closed_on_missing_legacy_corrupt_and_truncated_models() {
    let dir = TestTempDir::new("usi_match_eval_inspect");

    // Built-in keywords (case-insensitive)
    assert_eq!(inspect_eval_spec("HCE").unwrap(), EvalSpec::Hce);
    assert_eq!(inspect_eval_spec("hce").unwrap(), EvalSpec::Hce);
    assert_eq!(
        inspect_eval_spec("HalfKP").unwrap(),
        EvalSpec::BuiltinHalfKP
    );
    assert_eq!(inspect_eval_spec("nnue").unwrap(), EvalSpec::BuiltinNnue);

    // Non-existent path
    let missing = dir.path().join("does_not_exist.bin");
    assert!(inspect_eval_spec(missing.to_str().unwrap()).is_err());

    // Legacy TABU_HKP magic
    let legacy = dir.path().join("legacy.bin");
    fs::write(&legacy, b"TABU_HKP\x00\x00\x00\x00\x00\x00\x00\x00").unwrap();
    let err = inspect_eval_spec(legacy.to_str().unwrap()).unwrap_err();
    assert!(
        err.contains("TABU_HKP"),
        "legacy error should mention TABU_HKP: {err}"
    );

    // Corrupt / unrecognized magic
    let corrupt = dir.path().join("corrupt.bin");
    fs::write(&corrupt, b"NOT_A_MODEL_HEADER_1234").unwrap();
    assert!(inspect_eval_spec(corrupt.to_str().unwrap()).is_err());

    // Truncated TABU_HK2 (valid 16-byte header, wrong total length)
    let trunc_hk2 = dir.path().join("trunc_hk2.bin");
    let mut hdr = Vec::new();
    hdr.extend_from_slice(b"TABU_HK2");
    hdr.extend_from_slice(&(204_120u32).to_le_bytes());
    hdr.extend_from_slice(&(128u32).to_le_bytes());
    fs::write(&trunc_hk2, &hdr).unwrap();
    assert!(inspect_eval_spec(trunc_hk2.to_str().unwrap()).is_err());

    // Valid NNUE binary header + exact minimum size (0 weights, small ~646 KiB file)
    let valid_nnue = dir.path().join("valid_nnue.bin");
    let expected_nnue_len = 16 + 2_520 * 128 * 2 + 128 * 2 + 256 * 2 + 4;
    let mut nnue_bytes = vec![0u8; expected_nnue_len];
    nnue_bytes[0..8].copy_from_slice(b"TABU_NN5");
    nnue_bytes[8..12].copy_from_slice(&(2_520u32).to_le_bytes());
    nnue_bytes[12..16].copy_from_slice(&(128u32).to_le_bytes());
    fs::write(&valid_nnue, &nnue_bytes).unwrap();
    assert_eq!(
        inspect_eval_spec(valid_nnue.to_str().unwrap()).unwrap(),
        EvalSpec::NnueFile(valid_nnue.to_str().unwrap().to_string())
    );
    // Typed prefix mismatch fails closed
    assert!(inspect_eval_spec(&format!("halfkp:{}", valid_nnue.display())).is_err());
    assert_eq!(
        inspect_eval_spec(&format!("nnue:{}", valid_nnue.display())).unwrap(),
        EvalSpec::NnueFile(valid_nnue.to_str().unwrap().to_string())
    );
}

#[test]
fn preflight_validation_rejects_missing_and_non_executable_binaries() {
    let dir = TestTempDir::new("usi_match_preflight");
    let non_exec = dir.path().join("not_exec");
    fs::write(&non_exec, b"hello").unwrap();

    let UsiMatchCliAction::Run(cfg_missing) = parse_usi_match_args(&args(&[
        "--base",
        dir.path().join("missing").to_str().unwrap(),
        "--new",
        env!("CARGO_BIN_EXE_tabula-shogi"),
    ]))
    .unwrap() else {
        panic!("expected Run");
    };
    assert!(validate_config_preflight(&cfg_missing).is_err());

    let UsiMatchCliAction::Run(cfg_non_exec) = parse_usi_match_args(&args(&[
        "--base",
        non_exec.to_str().unwrap(),
        "--new",
        env!("CARGO_BIN_EXE_tabula-shogi"),
    ]))
    .unwrap() else {
        panic!("expected Run");
    };
    assert!(validate_config_preflight(&cfg_non_exec).is_err());

    let UsiMatchCliAction::Run(cfg_ok) = parse_usi_match_args(&args(&[
        "--base",
        env!("CARGO_BIN_EXE_tabula-shogi"),
        "--new",
        env!("CARGO_BIN_EXE_tabula-shogi"),
    ]))
    .unwrap() else {
        panic!("expected Run");
    };
    assert!(validate_config_preflight(&cfg_ok).is_ok());
}

struct RecordingMockSession {
    sent: Vec<String>,
    incoming: VecDeque<Result<String, RecvError>>,
    restarts: usize,
}

impl RecordingMockSession {
    fn new(lines: Vec<&str>) -> Self {
        Self {
            sent: Vec::new(),
            incoming: lines.into_iter().map(|s| Ok(s.to_string())).collect(),
            restarts: 0,
        }
    }
}

impl UsiSession for RecordingMockSession {
    fn send_line(&mut self, line: &str) -> Result<(), String> {
        self.sent.push(line.to_string());
        Ok(())
    }

    fn recv_line_timeout(&mut self, _timeout: Duration) -> Result<String, RecvError> {
        self.incoming.pop_front().unwrap_or(Err(RecvError::Eof))
    }

    fn restart(&mut self) -> Result<(), String> {
        self.restarts += 1;
        Ok(())
    }

    fn stderr_tail(&self) -> Vec<String> {
        Vec::new()
    }

    fn exit_detail(&mut self) -> Option<String> {
        None
    }
}

#[test]
fn handshake_sends_required_setoptions_with_model_file_before_eval_type() {
    // HalfKP file: HalfKP_File MUST be sent before Eval_Type value HalfKP
    let mut mock = RecordingMockSession::new(vec![
        "id name MockEngine",
        "option name OwnBook type check default true",
        "usiok",
        "info string Loaded HalfKP weights from /models/hk2.bin",
        "info string Evaluation mode switched to HalfKP",
        "readyok",
    ]);
    let opts = UsiEngineOptions {
        threads: 2,
        hash_mb: 32,
        own_book: false,
        eval_spec: EvalSpec::HalfKPFile("/models/hk2.bin".to_string()),
        watchdog: Duration::from_secs(5),
    };
    initialize_usi_session(&mut mock, &opts).expect("handshake must succeed");

    assert_eq!(
        mock.sent,
        vec![
            "usi",
            "setoption name Threads value 2",
            "setoption name USI_Hash value 32",
            "setoption name OwnBook value false",
            "setoption name HalfKP_File value /models/hk2.bin",
            "setoption name Eval_Type value HalfKP",
            "isready",
        ]
    );

    // NNUE file: NNUE_File MUST be sent before Eval_Type value NNUE
    let mut mock_nnue = RecordingMockSession::new(vec!["usiok", "readyok"]);
    let opts_nnue = UsiEngineOptions {
        threads: 1,
        hash_mb: 16,
        own_book: true,
        eval_spec: EvalSpec::NnueFile("/models/nn5.bin".to_string()),
        watchdog: Duration::from_secs(5),
    };
    initialize_usi_session(&mut mock_nnue, &opts_nnue).expect("NNUE handshake must succeed");
    assert_eq!(
        mock_nnue.sent,
        vec![
            "usi",
            "setoption name Threads value 1",
            "setoption name USI_Hash value 16",
            "setoption name OwnBook value true",
            "setoption name NNUE_File value /models/nn5.bin",
            "setoption name Eval_Type value NNUE",
            "isready",
        ]
    );

    // Inter-game prepare_new_game sends usinewgame -> isready -> readyok
    mock_nnue.incoming.push_back(Ok("readyok".to_string()));
    prepare_new_game(&mut mock_nnue, Duration::from_secs(5))
        .expect("prepare_new_game must succeed");
    assert_eq!(
        &mock_nnue.sent[mock_nnue.sent.len() - 2..],
        &["usinewgame", "isready"]
    );
}

#[test]
fn process_usi_session_spawns_initializes_reuses_and_cleans_up_real_binary() {
    let opts = UsiEngineOptions {
        threads: 1,
        hash_mb: 16,
        own_book: false,
        eval_spec: EvalSpec::Hce,
        watchdog: Duration::from_secs(10),
    };
    let mut session = ProcessUsiSession::spawn(env!("CARGO_BIN_EXE_tabula-shogi"), opts)
        .expect("real engine process session must start and complete handshake");
    prepare_new_game(&mut session, Duration::from_secs(10))
        .expect("usinewgame -> isready -> readyok must succeed on live process");
    session
        .send_line("position startpos")
        .expect("position send must succeed");
    session
        .send_line("go depth 1")
        .expect("go depth 1 send must succeed");

    let mut got_bestmove = false;
    for _ in 0..200 {
        let line = session
            .recv_line_timeout(Duration::from_secs(10))
            .expect("must receive line before timeout");
        if line.starts_with("bestmove ") {
            got_bestmove = true;
            break;
        }
    }
    assert!(got_bestmove, "expected bestmove from real engine binary");
    // Drop cleans up child process without leaving zombies
    drop(session);
}

/// Scripted mock session: responds `readyok` to `isready`, and pops scripted bestmove lines on `go`.
struct ScriptedUsiSession {
    sent: Vec<String>,
    go_responses: VecDeque<Vec<String>>,
    pending_out: VecDeque<String>,
    restarts: usize,
}

impl ScriptedUsiSession {
    fn new(go_responses: Vec<Vec<&str>>) -> Self {
        Self {
            sent: Vec::new(),
            go_responses: go_responses
                .into_iter()
                .map(|v| v.into_iter().map(str::to_string).collect())
                .collect(),
            pending_out: VecDeque::new(),
            restarts: 0,
        }
    }
}

impl UsiSession for ScriptedUsiSession {
    fn send_line(&mut self, line: &str) -> Result<(), String> {
        self.sent.push(line.to_string());
        if line == "isready" {
            self.pending_out.push_back("readyok".to_string());
        } else if line.starts_with("go ")
            && let Some(lines) = self.go_responses.pop_front()
        {
            for l in lines {
                self.pending_out.push_back(l);
            }
        }
        Ok(())
    }

    fn recv_line_timeout(&mut self, _timeout: Duration) -> Result<String, RecvError> {
        self.pending_out.pop_front().ok_or(RecvError::Eof)
    }

    fn restart(&mut self) -> Result<(), String> {
        self.restarts += 1;
        Ok(())
    }

    fn stderr_tail(&self) -> Vec<String> {
        Vec::new()
    }

    fn exit_detail(&mut self) -> Option<String> {
        None
    }
}

fn base_test_config(
    search_control: SearchControl,
    opening_plies: usize,
    max_plies: usize,
    max_pairs: usize,
) -> UsiMatchConfig {
    UsiMatchConfig {
        base_path: "mock_base".to_string(),
        new_path: "mock_new".to_string(),
        base_eval: EvalSpec::Hce,
        new_eval: EvalSpec::Hce,
        threads: 1,
        hash_mb: 16,
        own_book: false,
        concurrency: 1,
        opening_plies,
        openings_file: None,
        seed: 42,
        max_plies,
        max_pairs,
        min_games: 60,
        elo0: 0.0,
        elo1: 15.0,
        alpha: 0.05,
        beta: 0.05,
        no_sprt: false,
        max_faults: None,
        summary_json: None,
        search_control,
        overhead_ms: 100,
        watchdog_sec: 10,
    }
}

#[test]
fn opening_generation_matches_match_runner_and_is_shared_across_pair() {
    let seed = 7usize;
    let pair_idx = 3usize;
    let opening_plies = 6usize;

    let expected_seed = MatchRunner::opening_seed(seed, pair_idx);
    let expected_pos = MatchRunner::generate_opening_position(opening_plies, expected_seed);
    let expected_moves: Vec<String> = expected_pos.history.iter().map(|r| r.mv.to_usi()).collect();

    let (got_seed, got_moves) = generate_pair_opening(seed, pair_idx, opening_plies);
    assert_eq!(got_seed, expected_seed);
    assert_eq!(
        got_moves.iter().map(|m| m.to_usi()).collect::<Vec<_>>(),
        expected_moves
    );

    // Run 1 pair where Black resigns on the first turn in Game 1 (Test=Black) and
    // Black resigns on the first turn in Game 2 (Baseline=Black), verifying:
    // 1. Both games receive the exact same `position startpos moves <opening>`
    // 2. Sessions are reused via `usinewgame` + `isready` without restarting
    // 3. Test Engine perspective records 1 win (Game 2) and 1 loss (Game 1)
    let mut cfg = base_test_config(SearchControl::Depth { depth: 1 }, opening_plies, 320, 1);
    cfg.seed = seed;
    let (pair0_seed, pair0_moves) = generate_pair_opening(seed, 0, opening_plies);
    let expected_pos_cmd = format!(
        "position startpos moves {}",
        pair0_moves
            .iter()
            .map(|m| m.to_usi())
            .collect::<Vec<_>>()
            .join(" ")
    );

    let mut base = ScriptedUsiSession::new(vec![vec!["bestmove resign"]]);
    let mut test = ScriptedUsiSession::new(vec![vec!["bestmove resign"]]);

    let summary = run_match_with_sessions(&cfg, &mut base, &mut test)
        .expect("pair match must complete cleanly");

    assert_eq!(summary.pairs_completed, 1);
    assert_eq!(summary.total_games, 2);
    assert_eq!(summary.wins, 1);
    assert_eq!(summary.losses, 1);
    assert_eq!(summary.draws, 0);
    assert_eq!(summary.games[0].opening_seed, pair0_seed);
    assert_eq!(summary.games[1].opening_seed, pair0_seed);
    assert_eq!(summary.games[0].reason, TerminationReason::Resign);
    assert_eq!(summary.games[1].reason, TerminationReason::Resign);

    // Both engines must have received the exact opening move history and usinewgame between games
    assert!(test.sent.contains(&expected_pos_cmd));
    assert!(base.sent.contains(&expected_pos_cmd));
    assert_eq!(
        test.sent
            .iter()
            .filter(|s| s.as_str() == "usinewgame")
            .count(),
        2
    );
    assert_eq!(
        base.sent
            .iter()
            .filter(|s| s.as_str() == "usinewgame")
            .count(),
        2
    );
    assert_eq!(test.restarts, 0);
    assert_eq!(base.restarts, 0);
}

#[test]
fn arbiter_adjudicates_checkmate_repetition_max_plies_illegal_and_disables_score_resign() {
    // 1. Checkmate: Black plays G*5b -> White has 0 legal moves -> BlackWin (Checkmate)
    let mate_in_1 = Position::from_sfen("4k4/3p1p3/4G4/9/9/9/9/9/4K4 b G 1").unwrap();
    let cfg = base_test_config(SearchControl::Nodes { nodes: 1000 }, 0, 320, 1);
    let mut base = ScriptedUsiSession::new(vec![]);
    let mut test = ScriptedUsiSession::new(vec![vec!["info score cp 9999", "bestmove G*5b"]]);
    let res = play_game_from_position(
        &cfg,
        0,
        1,
        0,
        Color::Black,
        mate_in_1,
        &[],
        &mut base,
        &mut test,
    );
    assert_eq!(res.outcome, GameOutcome::BlackWin);
    assert_eq!(res.reason, TerminationReason::Checkmate);

    // 2. 4-fold normal repetition from startpos (2h3h 8b7b 3h2h 7b8b x3 -> 4th occurrence)
    let mut base_rep = ScriptedUsiSession::new(vec![
        vec!["bestmove 8b7b"],
        vec!["bestmove 7b8b"],
        vec!["bestmove 8b7b"],
        vec!["bestmove 7b8b"],
        vec!["bestmove 8b7b"],
        vec!["bestmove 7b8b"],
    ]);
    let mut test_rep = ScriptedUsiSession::new(vec![
        vec!["info score cp -99999", "bestmove 2h3h"], // extreme negative score must NOT trigger resign
        vec!["bestmove 3h2h"],
        vec!["bestmove 2h3h"],
        vec!["bestmove 3h2h"],
        vec!["bestmove 2h3h"],
        vec!["bestmove 3h2h"],
    ]);
    let res_rep = play_game_from_position(
        &cfg,
        0,
        1,
        0,
        Color::Black,
        Position::startpos(),
        &[],
        &mut base_rep,
        &mut test_rep,
    );
    assert_eq!(res_rep.outcome, GameOutcome::Draw);
    assert_eq!(res_rep.reason, TerminationReason::RepetitionDraw);
    assert_eq!(res_rep.plies, 12);

    // 3. Max plies draw (max_plies = 2) with full move history sent on ply 2
    let cfg_max = base_test_config(SearchControl::Byoyomi { byoyomi_ms: 500 }, 0, 2, 1);
    let mut base_max = ScriptedUsiSession::new(vec![vec!["bestmove 3c3d"]]);
    let mut test_max = ScriptedUsiSession::new(vec![vec!["info score cp -50000", "bestmove 7g7f"]]);
    let res_max = play_game_from_position(
        &cfg_max,
        0,
        1,
        0,
        Color::Black,
        Position::startpos(),
        &[],
        &mut base_max,
        &mut test_max,
    );
    assert_eq!(res_max.outcome, GameOutcome::Draw);
    assert_eq!(res_max.reason, TerminationReason::MaxPliesDraw);
    assert_eq!(res_max.plies, 2);
    assert!(
        base_max
            .sent
            .contains(&"position startpos moves 7g7f".to_string())
    );
    assert!(
        base_max
            .sent
            .contains(&"go btime 0 wtime 0 byoyomi 500".to_string())
    );

    // 4. Illegal move: UTF-8 multi-byte & trailing junk must not panic and must forfeit mover
    let mut base_ill = ScriptedUsiSession::new(vec![]);
    let mut test_utf8 = ScriptedUsiSession::new(vec![vec!["bestmove ７ｇ７ｆ"]]);
    let res_utf8 = play_game_from_position(
        &cfg,
        0,
        1,
        0,
        Color::Black,
        Position::startpos(),
        &[],
        &mut base_ill,
        &mut test_utf8,
    );
    assert_eq!(res_utf8.outcome, GameOutcome::WhiteWin);
    assert_eq!(res_utf8.reason, TerminationReason::IllegalMove);

    let mut test_junk = ScriptedUsiSession::new(vec![vec!["bestmove 7g7fXYZ"]]);
    let res_junk = play_game_from_position(
        &cfg,
        0,
        1,
        0,
        Color::Black,
        Position::startpos(),
        &[],
        &mut base_ill,
        &mut test_junk,
    );
    assert_eq!(res_junk.outcome, GameOutcome::WhiteWin);
    assert_eq!(res_junk.reason, TerminationReason::IllegalMove);
}

#[test]
fn cli_binary_help_and_fail_closed_validation() {
    let bin = env!("CARGO_BIN_EXE_tabula-shogi");

    // --help exits 0 and documents all major options & defaults
    let help = Command::new(bin)
        .args(["usi-match", "--help"])
        .output()
        .expect("failed to run usi-match --help");
    assert!(help.status.success(), "usi-match --help must exit 0");
    let stdout = String::from_utf8_lossy(&help.stdout);
    for expected in [
        "--base",
        "--new",
        "--base-eval",
        "--new-eval",
        "--threads",
        "--hash",
        "--own-book",
        "--tc-ms",
        "--inc-ms",
        "--byoyomi",
        "--nodes",
        "--depth",
        "--opening",
        "--seed",
        "--max-plies",
        "--max-pairs",
        "10000",
        "100",
        "320",
        "500",
    ] {
        assert!(
            stdout.contains(expected),
            "help output missing '{expected}':\n{stdout}"
        );
    }

    let dir = TestTempDir::new("usi_match_cli_fail_closed");
    let legacy = dir.path().join("legacy.bin");
    fs::write(&legacy, b"TABU_HKP\x00\x00\x00\x00\x00\x00\x00\x00").unwrap();
    let corrupt = dir.path().join("corrupt.bin");
    fs::write(&corrupt, b"BAD_MAGIC_HEADER_0000").unwrap();
    let missing_bin = dir.path().join("no_such_engine");

    let fail_cases: Vec<Vec<&str>> = vec![
        vec!["usi-match"],
        vec!["usi-match", "--base", bin],
        vec![
            "usi-match",
            "--base",
            bin,
            "--new",
            bin,
            "--nodes",
            "100",
            "--depth",
            "1",
        ],
        vec![
            "usi-match",
            "--base",
            missing_bin.to_str().unwrap(),
            "--new",
            bin,
        ],
        vec![
            "usi-match",
            "--base",
            bin,
            "--new",
            bin,
            "--base-eval",
            legacy.to_str().unwrap(),
        ],
        vec![
            "usi-match",
            "--base",
            bin,
            "--new",
            bin,
            "--new-eval",
            corrupt.to_str().unwrap(),
        ],
    ];

    for case in fail_cases {
        let out = Command::new(bin)
            .args(&case)
            .output()
            .expect("failed to execute fail-closed cli case");
        assert!(
            !out.status.success(),
            "expected non-zero exit for args {:?}, got stdout:\n{}",
            case,
            String::from_utf8_lossy(&out.stdout)
        );
        assert!(
            !out.stderr.is_empty(),
            "expected diagnostic message on stderr for args {:?}",
            case
        );
    }
}

#[test]
fn cli_binary_e2e_completes_color_swapped_pairs_in_all_four_search_modes() {
    let bin = env!("CARGO_BIN_EXE_tabula-shogi");

    let modes: &[(&str, &[&str])] = &[
        ("fischer", &["--tc-ms", "2000", "--inc-ms", "50"]),
        ("byoyomi", &["--byoyomi", "50"]),
        ("nodes", &["--nodes", "300"]),
        ("depth", &["--depth", "1"]),
    ];

    for &(label, mode_args) in modes {
        let mut cmd = Command::new(bin);
        cmd.args([
            "usi-match",
            "--base",
            bin,
            "--new",
            bin,
            "--base-eval",
            "HCE",
            "--new-eval",
            "HCE",
            "--threads",
            "1",
            "--hash",
            "16",
            "--opening",
            "4",
            "--seed",
            "1",
            "--max-plies",
            "8",
            "--max-pairs",
            "1",
        ]);
        cmd.args(mode_args);

        let out = cmd
            .output()
            .unwrap_or_else(|e| panic!("failed to run usi-match mode {label}: {e}"));
        let stdout = String::from_utf8_lossy(&out.stdout);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            out.status.success(),
            "mode '{label}' failed (status {:?}):\nstdout:\n{stdout}\nstderr:\n{stderr}",
            out.status
        );
        assert!(
            stdout.contains("Pairs / Games   : 1 pairs (2 games)"),
            "mode '{label}' summary missing pair/game count:\n{stdout}"
        );
        assert!(
            stdout.contains("Test Engine W/L/D:"),
            "mode '{label}' summary missing Test Engine W/L/D:\n{stdout}"
        );
        assert!(
            stdout.contains("OwnBook=false"),
            "mode '{label}' summary must confirm OwnBook=false:\n{stdout}"
        );
        assert!(
            stdout.contains("illegal=0 protocol=0 timeout=0 crash=0"),
            "mode '{label}' had unexpected faults:\n{stdout}"
        );
    }
}

#[test]
fn cli_parses_overhead_ms_and_watchdog_sec_fail_closed_and_documents_them_in_help() {
    // Defaults
    let UsiMatchCliAction::Run(defaults) =
        parse_usi_match_args(&args(&["--base", "a", "--new", "b"])).unwrap()
    else {
        panic!("expected Run");
    };
    assert_eq!(defaults.overhead_ms, 100);
    assert_eq!(defaults.watchdog_sec, 60);

    // Custom values including --overhead-ms 0 and inline --flag=value syntax
    let UsiMatchCliAction::Run(custom) = parse_usi_match_args(&args(&[
        "--base",
        "a",
        "--new",
        "b",
        "--overhead-ms",
        "0",
        "--watchdog-sec=15",
    ]))
    .expect("valid overhead_ms=0 and watchdog_sec=15 must parse") else {
        panic!("expected Run");
    };
    assert_eq!(custom.overhead_ms, 0);
    assert_eq!(custom.watchdog_sec, 15);

    let UsiMatchCliAction::Run(custom2) = parse_usi_match_args(&args(&[
        "--base",
        "a",
        "--new",
        "b",
        "--overhead-ms=250",
        "--watchdog-sec",
        "120",
    ]))
    .expect("valid overhead_ms=250 and watchdog_sec=120 must parse") else {
        panic!("expected Run");
    };
    assert_eq!(custom2.overhead_ms, 250);
    assert_eq!(custom2.watchdog_sec, 120);

    // Fail-closed invalid values
    assert!(
        parse_usi_match_args(&args(&["--base", "a", "--new", "b", "--watchdog-sec", "0"])).is_err()
    );
    assert!(
        parse_usi_match_args(&args(&[
            "--base",
            "a",
            "--new",
            "b",
            "--watchdog-sec",
            "-5"
        ]))
        .is_err()
    );
    assert!(
        parse_usi_match_args(&args(&[
            "--base",
            "a",
            "--new",
            "b",
            "--watchdog-sec",
            "abc"
        ]))
        .is_err()
    );
    assert!(
        parse_usi_match_args(&args(&["--base", "a", "--new", "b", "--overhead-ms", "-1"])).is_err()
    );
    assert!(
        parse_usi_match_args(&args(&[
            "--base",
            "a",
            "--new",
            "b",
            "--overhead-ms",
            "notanint"
        ]))
        .is_err()
    );
    assert!(parse_usi_match_args(&args(&["--base", "a", "--new", "b", "--overhead-ms"])).is_err());
    assert!(parse_usi_match_args(&args(&["--base", "a", "--new", "b", "--watchdog-sec"])).is_err());

    // --help documents both flags and their defaults
    let help = tabula_shogi::arena::usi_match::help_text();
    assert!(help.contains("--overhead-ms"), "help missing --overhead-ms");
    assert!(
        help.contains("--watchdog-sec"),
        "help missing --watchdog-sec"
    );
    assert!(help.contains("60"), "help missing default watchdog 60");
}

struct TimedStep {
    lines: Vec<Result<String, RecvError>>,
    elapsed: Option<Duration>,
}

struct FaultInjectingMockSession {
    sent: Vec<String>,
    observed_timeouts: Vec<Duration>,
    isready_responses: VecDeque<Vec<Result<String, RecvError>>>,
    go_steps: VecDeque<TimedStep>,
    pending_out: VecDeque<Result<String, RecvError>>,
    pending_elapsed: Option<Duration>,
    stderr_lines: Vec<String>,
    exit_msg: Option<String>,
    restarts: usize,
    fail_send_on_prefix: Option<String>,
}

impl FaultInjectingMockSession {
    fn new(go_steps: Vec<TimedStep>) -> Self {
        Self {
            sent: Vec::new(),
            observed_timeouts: Vec::new(),
            isready_responses: VecDeque::new(),
            go_steps: go_steps.into(),
            pending_out: VecDeque::new(),
            pending_elapsed: None,
            stderr_lines: Vec::new(),
            exit_msg: None,
            restarts: 0,
            fail_send_on_prefix: None,
        }
    }

    fn with_isready(mut self, responses: Vec<Vec<Result<String, RecvError>>>) -> Self {
        self.isready_responses = responses.into();
        self
    }

    fn with_stderr(mut self, lines: Vec<&str>) -> Self {
        self.stderr_lines = lines.into_iter().map(str::to_string).collect();
        self
    }

    fn with_exit_detail(mut self, detail: &str) -> Self {
        self.exit_msg = Some(detail.to_string());
        self
    }
}

impl UsiSession for FaultInjectingMockSession {
    fn send_line(&mut self, line: &str) -> Result<(), String> {
        self.sent.push(line.to_string());
        if let Some(ref prefix) = self.fail_send_on_prefix
            && line.starts_with(prefix)
        {
            return Err(format!("broken pipe writing '{line}'"));
        }
        if line == "isready" {
            if let Some(resp) = self.isready_responses.pop_front() {
                for item in resp {
                    self.pending_out.push_back(item);
                }
            } else {
                self.pending_out.push_back(Ok("readyok".to_string()));
            }
        } else if line.starts_with("go ")
            && let Some(step) = self.go_steps.pop_front()
        {
            for item in step.lines {
                self.pending_out.push_back(item);
            }
            self.pending_elapsed = step.elapsed;
        }
        Ok(())
    }

    fn recv_line_timeout(&mut self, timeout: Duration) -> Result<String, RecvError> {
        self.observed_timeouts.push(timeout);
        self.pending_out.pop_front().unwrap_or(Err(RecvError::Eof))
    }

    fn restart(&mut self) -> Result<(), String> {
        self.restarts += 1;
        self.pending_out.clear();
        self.pending_elapsed = None;
        self.fail_send_on_prefix = None;
        Ok(())
    }

    fn stderr_tail(&self) -> Vec<String> {
        self.stderr_lines.clone()
    }

    fn exit_detail(&mut self) -> Option<String> {
        self.exit_msg.clone()
    }

    fn take_simulated_elapsed(&mut self) -> Option<Duration> {
        self.pending_elapsed.take()
    }
}

#[test]
fn fischer_and_byoyomi_enforce_overhead_margin_and_saturating_clock_update() {
    // 1. Fischer: tc=100ms, inc=50ms, overhead=100ms -> budget initially 200ms
    let mut cfg = base_test_config(
        SearchControl::Fischer {
            tc_ms: 100,
            inc_ms: 50,
        },
        0,
        320,
        1,
    );
    cfg.overhead_ms = 100;

    let mut test = FaultInjectingMockSession::new(vec![
        // Turn 1 (Black): 150ms (> 100ms remaining, <= 200ms remaining+overhead) -> survives!
        // Remaining becomes 100.saturating_sub(150) + 50 = 50ms.
        TimedStep {
            lines: vec![Ok("bestmove 7g7f".to_string())],
            elapsed: Some(Duration::from_millis(150)),
        },
        // Turn 3 (Black): budget is now 50 + 100 = 150ms. 151ms -> Timeout!
        TimedStep {
            lines: vec![Ok("bestmove 2g2f".to_string())],
            elapsed: Some(Duration::from_millis(151)),
        },
    ]);
    let mut base = FaultInjectingMockSession::new(vec![
        // Turn 2 (White): 200ms (== 100 + 100 exact boundary) -> survives!
        // Remaining becomes 100.saturating_sub(200) + 50 = 50ms.
        TimedStep {
            lines: vec![Ok("bestmove 3c3d".to_string())],
            elapsed: Some(Duration::from_millis(200)),
        },
    ]);

    let res = play_game_from_position(
        &cfg,
        0,
        1,
        0,
        Color::Black,
        Position::startpos(),
        &[],
        &mut base,
        &mut test,
    );
    assert_eq!(res.outcome, GameOutcome::WhiteWin);
    assert_eq!(res.reason, TerminationReason::Timeout);
    assert_eq!(res.offending_engine, Some(EngineSide::Test));
    assert_eq!(res.plies, 2);
    // Verify Turn 3 received the exact saturated + increment clock (btime 50 wtime 50)
    assert!(
        test.sent
            .contains(&"go btime 50 wtime 50 binc 50 winc 50".to_string()),
        "expected saturated+increment go cmd, got: {:?}",
        test.sent
    );

    // 2. Byoyomi: 200ms + overhead 50ms = 250ms budget
    let mut cfg_byo = base_test_config(SearchControl::Byoyomi { byoyomi_ms: 200 }, 0, 320, 1);
    cfg_byo.overhead_ms = 50;

    let mut test_byo = FaultInjectingMockSession::new(vec![
        // 250ms == byoyomi + overhead -> survives
        TimedStep {
            lines: vec![Ok("bestmove 7g7f".to_string())],
            elapsed: Some(Duration::from_millis(250)),
        },
    ]);
    let mut base_byo = FaultInjectingMockSession::new(vec![
        // 251ms > byoyomi + overhead -> Timeout!
        TimedStep {
            lines: vec![Ok("bestmove 3c3d".to_string())],
            elapsed: Some(Duration::from_millis(251)),
        },
    ]);

    let res_byo = play_game_from_position(
        &cfg_byo,
        0,
        1,
        0,
        Color::Black,
        Position::startpos(),
        &[],
        &mut base_byo,
        &mut test_byo,
    );
    assert_eq!(res_byo.outcome, GameOutcome::BlackWin);
    assert_eq!(res_byo.reason, TerminationReason::Timeout);
    assert_eq!(res_byo.offending_engine, Some(EngineSide::Baseline));
    assert_eq!(res_byo.plies, 1);
}

#[test]
fn nodes_depth_and_handshakes_enforce_watchdog_and_classify_errors() {
    // 1. Nodes mode: RecvError::Timeout with watchdog=5s
    let mut cfg_nodes = base_test_config(SearchControl::Nodes { nodes: 5000 }, 0, 320, 1);
    cfg_nodes.watchdog_sec = 5;
    let mut base_n = FaultInjectingMockSession::new(vec![]);
    let mut test_n = FaultInjectingMockSession::new(vec![TimedStep {
        lines: vec![Err(RecvError::Timeout)],
        elapsed: None,
    }]);
    let res_n = play_game_from_position(
        &cfg_nodes,
        0,
        1,
        0,
        Color::Black,
        Position::startpos(),
        &[],
        &mut base_n,
        &mut test_n,
    );
    assert_eq!(res_n.outcome, GameOutcome::WhiteWin);
    assert_eq!(res_n.reason, TerminationReason::Timeout);
    assert_eq!(res_n.offending_engine, Some(EngineSide::Test));
    // The timeout passed on the go turn (2nd recv after isready) must be ~5s
    let go_timeout = *test_n.observed_timeouts.last().unwrap();
    assert!(
        go_timeout > Duration::from_secs(4) && go_timeout <= Duration::from_secs(5),
        "expected ~5s watchdog budget, got {go_timeout:?}"
    );

    // 2. Depth mode: simulated elapsed > watchdog_sec (3s) -> Timeout
    let mut cfg_depth = base_test_config(SearchControl::Depth { depth: 4 }, 0, 320, 1);
    cfg_depth.watchdog_sec = 3;
    let mut base_d = FaultInjectingMockSession::new(vec![]);
    let mut test_d = FaultInjectingMockSession::new(vec![TimedStep {
        lines: vec![Ok("bestmove 7g7f".to_string())],
        elapsed: Some(Duration::from_millis(3001)),
    }]);
    let res_d = play_game_from_position(
        &cfg_depth,
        0,
        1,
        0,
        Color::Black,
        Position::startpos(),
        &[],
        &mut base_d,
        &mut test_d,
    );
    assert_eq!(res_d.outcome, GameOutcome::WhiteWin);
    assert_eq!(res_d.reason, TerminationReason::Timeout);
    assert_eq!(res_d.offending_engine, Some(EngineSide::Test));

    // 3. Startup handshake watchdog timeout, protocol violation, and crash/EOF
    let opts = UsiEngineOptions {
        threads: 1,
        hash_mb: 16,
        own_book: false,
        eval_spec: EvalSpec::Hce,
        watchdog: Duration::from_secs(2),
    };
    let mut mock_to = RecordingMockSession {
        sent: Vec::new(),
        incoming: VecDeque::from(vec![Err(RecvError::Timeout)]),
        restarts: 0,
    };
    assert!(matches!(
        initialize_usi_session(&mut mock_to, &opts),
        Err(HandshakeError::Timeout(_))
    ));

    let mut mock_proto = RecordingMockSession {
        sent: Vec::new(),
        incoming: VecDeque::from(vec![
            Ok("usiok".to_string()),
            Ok("bestmove 7g7f".to_string()),
        ]),
        restarts: 0,
    };
    assert!(matches!(
        initialize_usi_session(&mut mock_proto, &opts),
        Err(HandshakeError::Protocol(_))
    ));

    let mut mock_eof = RecordingMockSession {
        sent: Vec::new(),
        incoming: VecDeque::from(vec![Ok("usiok".to_string()), Err(RecvError::Eof)]),
        restarts: 0,
    };
    assert!(matches!(
        initialize_usi_session(&mut mock_eof, &opts),
        Err(HandshakeError::Crash(_))
    ));

    // 4. Inter-game prepare_new_game (usinewgame/isready) failure classification
    let mut base_ok = FaultInjectingMockSession::new(vec![]);
    let mut test_ready_to =
        FaultInjectingMockSession::new(vec![]).with_isready(vec![vec![Err(RecvError::Timeout)]]);
    let res_ready_to = play_game_from_position(
        &cfg_nodes,
        0,
        1,
        0,
        Color::Black,
        Position::startpos(),
        &[],
        &mut base_ok,
        &mut test_ready_to,
    );
    assert_eq!(res_ready_to.outcome, GameOutcome::WhiteWin);
    assert_eq!(res_ready_to.reason, TerminationReason::Timeout);
    assert_eq!(res_ready_to.offending_engine, Some(EngineSide::Test));

    let mut base_ready_proto = FaultInjectingMockSession::new(vec![])
        .with_isready(vec![vec![Ok("BOGUS_PROTOCOL_LINE".to_string())]]);
    let mut test_ok = FaultInjectingMockSession::new(vec![]);
    let res_ready_proto = play_game_from_position(
        &cfg_nodes,
        0,
        1,
        0,
        Color::Black,
        Position::startpos(),
        &[],
        &mut base_ready_proto,
        &mut test_ok,
    );
    assert_eq!(res_ready_proto.outcome, GameOutcome::BlackWin);
    assert_eq!(res_ready_proto.reason, TerminationReason::ProtocolError);
    assert_eq!(res_ready_proto.offending_engine, Some(EngineSide::Baseline));
}

#[test]
fn arbiter_strictly_classifies_illegal_moves_protocol_errors_and_crashes() {
    let cfg = base_test_config(SearchControl::Depth { depth: 1 }, 0, 320, 1);

    // 1a. Self-check / suicide: rook on 6h attacks 5h; 4i is legal, so 5i5h is suicide
    let suicide_pos = Position::from_sfen("4k4/9/9/9/9/9/9/3r5/4K4 b - 1").unwrap();
    let mut base = FaultInjectingMockSession::new(vec![]);
    let mut test = FaultInjectingMockSession::new(vec![TimedStep {
        lines: vec![Ok("bestmove 5i5h".to_string())],
        elapsed: None,
    }]);
    let res = play_game_from_position(
        &cfg,
        0,
        1,
        0,
        Color::Black,
        suicide_pos,
        &[],
        &mut base,
        &mut test,
    );
    assert_eq!(res.outcome, GameOutcome::WhiteWin);
    assert_eq!(res.reason, TerminationReason::IllegalMove);
    assert_eq!(res.offending_engine, Some(EngineSide::Test));

    // 1b. Uchifudzume (pawn drop mate): P*1b is illegal
    let uchifudzume_pos = Position::from_sfen("6GGk/9/8L/9/9/9/9/9/4K4 b P 1").unwrap();
    let mut base = FaultInjectingMockSession::new(vec![]);
    let mut test = FaultInjectingMockSession::new(vec![TimedStep {
        lines: vec![Ok("bestmove P*1b".to_string())],
        elapsed: None,
    }]);
    let res = play_game_from_position(
        &cfg,
        0,
        1,
        0,
        Color::Black,
        uchifudzume_pos,
        &[],
        &mut base,
        &mut test,
    );
    assert_eq!(res.outcome, GameOutcome::WhiteWin);
    assert_eq!(res.reason, TerminationReason::IllegalMove);
    assert_eq!(res.offending_engine, Some(EngineSide::Test));

    // 1c. Nifu (two pawns on same file): P*7f with Black pawn already on 7g
    let nifu_pos =
        Position::from_sfen("lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b P 1")
            .unwrap();
    let mut base = FaultInjectingMockSession::new(vec![]);
    let mut test = FaultInjectingMockSession::new(vec![TimedStep {
        lines: vec![Ok("bestmove P*7f".to_string())],
        elapsed: None,
    }]);
    let res = play_game_from_position(
        &cfg,
        0,
        1,
        0,
        Color::Black,
        nifu_pos,
        &[],
        &mut base,
        &mut test,
    );
    assert_eq!(res.outcome, GameOutcome::WhiteWin);
    assert_eq!(res.reason, TerminationReason::IllegalMove);
    assert_eq!(res.offending_engine, Some(EngineSide::Test));

    // 1d. Valid `bestmove <mv> ponder <mv>` is accepted cleanly
    let mut base = FaultInjectingMockSession::new(vec![TimedStep {
        lines: vec![Ok("bestmove resign".to_string())],
        elapsed: None,
    }]);
    let mut test = FaultInjectingMockSession::new(vec![TimedStep {
        lines: vec![Ok("bestmove 7g7f ponder 3c3d".to_string())],
        elapsed: None,
    }]);
    let res = play_game_from_position(
        &cfg,
        0,
        1,
        0,
        Color::Black,
        Position::startpos(),
        &[],
        &mut base,
        &mut test,
    );
    assert_eq!(res.outcome, GameOutcome::BlackWin);
    assert_eq!(res.reason, TerminationReason::Resign);
    assert_eq!(res.offending_engine, None);

    // 2. Malformed bestmove lines & unexpected non-info protocol lines -> ProtocolError
    for bad_line in [
        "bestmove",
        "bestmove resign extra",
        "bestmove 7g7f bogus",
        "bestmove 7g7f ponder",
        "bestmove 7g7f ponder 3c3d extra",
        "readyok",
        "option name Threads type spin default 1 min 1 max 64",
        "id name BrokenEngine",
        "GARBAGE_OUTPUT",
    ] {
        let mut base = FaultInjectingMockSession::new(vec![]);
        let mut test = FaultInjectingMockSession::new(vec![TimedStep {
            lines: vec![Ok(bad_line.to_string())],
            elapsed: None,
        }]);
        let res = play_game_from_position(
            &cfg,
            0,
            1,
            0,
            Color::Black,
            Position::startpos(),
            &[],
            &mut base,
            &mut test,
        );
        assert_eq!(
            res.reason,
            TerminationReason::ProtocolError,
            "expected ProtocolError for line '{bad_line}', got {:?}",
            res.reason
        );
        assert_eq!(res.outcome, GameOutcome::WhiteWin);
        assert_eq!(res.offending_engine, Some(EngineSide::Test));
    }

    // 3. Crash (EOF with exit detail) -> Crash
    let mut base = FaultInjectingMockSession::new(vec![]);
    let mut test_crash = FaultInjectingMockSession::new(vec![TimedStep {
        lines: vec![Err(RecvError::Eof)],
        elapsed: None,
    }])
    .with_exit_detail("exited with signal: 11 (SIGSEGV)");
    let res = play_game_from_position(
        &cfg,
        0,
        1,
        0,
        Color::Black,
        Position::startpos(),
        &[],
        &mut base,
        &mut test_crash,
    );
    assert_eq!(res.outcome, GameOutcome::WhiteWin);
    assert_eq!(res.reason, TerminationReason::Crash);
    assert_eq!(res.offending_engine, Some(EngineSide::Test));
    assert!(
        res.detail.as_deref().unwrap_or("").contains("SIGSEGV"),
        "crash detail should include exit_detail: {:?}",
        res.detail
    );

    // 4. Crash on send_line (broken pipe)
    let mut base = FaultInjectingMockSession::new(vec![]);
    let mut test_broken = FaultInjectingMockSession::new(vec![]);
    test_broken.fail_send_on_prefix = Some("go ".to_string());
    let res = play_game_from_position(
        &cfg,
        0,
        1,
        0,
        Color::Black,
        Position::startpos(),
        &[],
        &mut base,
        &mut test_broken,
    );
    assert_eq!(res.outcome, GameOutcome::WhiteWin);
    assert_eq!(res.reason, TerminationReason::Crash);
    assert_eq!(res.offending_engine, Some(EngineSide::Test));
}

#[test]
fn arbiter_distinguishes_perpetual_check_forfeit_from_repetition_draw() {
    let cfg = base_test_config(SearchControl::Depth { depth: 1 }, 0, 320, 1);

    // 1. Black perpetual check where 4th repetition completes on White's evasion (ply 12)
    // k at 5a, R at 4c, K at 5i, Black to move (state 0 = 1st occurrence).
    let black_perp_pos = Position::from_sfen("4k4/9/5R3/9/9/9/9/9/4K4 b - 1").unwrap();
    let mut test_black = ScriptedUsiSession::new(vec![
        vec!["bestmove 4c5c"],
        vec!["bestmove 5c4c"],
        vec!["bestmove 4c5c"],
        vec!["bestmove 5c4c"],
        vec!["bestmove 4c5c"],
        vec!["bestmove 5c4c"],
    ]);
    let mut base_white = ScriptedUsiSession::new(vec![
        vec!["bestmove 5a4a"],
        vec!["bestmove 4a5a"],
        vec!["bestmove 5a4a"],
        vec!["bestmove 4a5a"],
        vec!["bestmove 5a4a"],
        vec!["bestmove 4a5a"],
    ]);
    let res1 = play_game_from_position(
        &cfg,
        0,
        1,
        0,
        Color::Black,
        black_perp_pos,
        &[],
        &mut base_white,
        &mut test_black,
    );
    assert_eq!(res1.outcome, GameOutcome::WhiteWin);
    assert_eq!(res1.reason, TerminationReason::PerpetualCheckForfeit);
    assert_eq!(res1.offending_engine, Some(EngineSide::Test));
    assert_eq!(res1.plies, 12);
    let fault1 = res1
        .fault
        .as_ref()
        .expect("PerpetualCheckForfeit must carry FaultRecord");
    assert_eq!(fault1.engine, EngineSide::Test);
    assert_eq!(fault1.side_to_move, Color::Black);
    assert_eq!(fault1.reason, TerminationReason::PerpetualCheckForfeit);
    assert!(fault1.position_cmd.contains("4c5c"));
    assert_eq!(fault1.go_cmd, "go depth 1");

    // 2. White perpetual check where 4th repetition completes on White's own checking move (ply 13)
    // k at 5a, r at 3g, K at 5i, White to move. State 1 (after 3g5g) is 1st occurrence.
    let white_perp_pos = Position::from_sfen("4k4/9/9/9/9/9/6r2/9/4K4 w - 1").unwrap();
    let mut base_w = ScriptedUsiSession::new(vec![
        vec!["bestmove 3g5g"], // ply 1 -> state 1 (1st occurrence)
        vec!["bestmove 5g4g"], // ply 3
        vec!["bestmove 4g5g"], // ply 5 -> 2nd occurrence
        vec!["bestmove 5g4g"], // ply 7
        vec!["bestmove 4g5g"], // ply 9 -> 3rd occurrence
        vec!["bestmove 5g4g"], // ply 11
        vec!["bestmove 4g5g"], // ply 13 -> 4th occurrence!
    ]);
    let mut test_b = ScriptedUsiSession::new(vec![
        vec!["bestmove 5i4i"],
        vec!["bestmove 4i5i"],
        vec!["bestmove 5i4i"],
        vec!["bestmove 4i5i"],
        vec!["bestmove 5i4i"],
        vec!["bestmove 4i5i"],
    ]);
    let res2 = play_game_from_position(
        &cfg,
        0,
        1,
        0,
        Color::Black,
        white_perp_pos,
        &[],
        &mut base_w,
        &mut test_b,
    );
    assert_eq!(res2.outcome, GameOutcome::BlackWin);
    assert_eq!(res2.reason, TerminationReason::PerpetualCheckForfeit);
    assert_eq!(res2.offending_engine, Some(EngineSide::Baseline));
    assert_eq!(res2.plies, 13);
    let fault2 = res2
        .fault
        .as_ref()
        .expect("PerpetualCheckForfeit must carry FaultRecord");
    assert_eq!(fault2.engine, EngineSide::Baseline);
    assert_eq!(fault2.side_to_move, Color::White);
    assert!(fault2.position_cmd.contains("3g5g"));
    assert_eq!(fault2.go_cmd, "go depth 1");

    // 3. Broken check inside (first_idx + 1)..=n: cycle 1 has non-check 4c3c, cycles 2 & 3 check -> RepetitionDraw
    let broken_pos = Position::from_sfen("4k4/9/5R3/9/9/9/9/9/4K4 b - 1").unwrap();
    let mut test_broken = ScriptedUsiSession::new(vec![
        vec!["bestmove 4c3c"], // NOT a check -> breaks continuous check from state 0!
        vec!["bestmove 3c4c"], // check
        vec!["bestmove 4c5c"], // check
        vec!["bestmove 5c4c"], // check
        vec!["bestmove 4c5c"], // check
        vec!["bestmove 5c4c"], // check
    ]);
    let mut base_broken = ScriptedUsiSession::new(vec![
        vec!["bestmove 5a4a"],
        vec!["bestmove 4a5a"], // 2nd occurrence of state 0
        vec!["bestmove 5a4a"],
        vec!["bestmove 4a5a"], // 3rd occurrence
        vec!["bestmove 5a4a"],
        vec!["bestmove 4a5a"], // 4th occurrence
    ]);
    let res3 = play_game_from_position(
        &cfg,
        0,
        1,
        0,
        Color::Black,
        broken_pos,
        &[],
        &mut base_broken,
        &mut test_broken,
    );
    assert_eq!(res3.outcome, GameOutcome::Draw);
    assert_eq!(res3.reason, TerminationReason::RepetitionDraw);
    assert_eq!(res3.offending_engine, None);

    // 4. Check BEFORE first_idx, then non-checking 4-fold repetition -> RepetitionDraw
    let pre_check_pos = Position::from_sfen("4k4/9/5R3/9/9/9/9/9/4K4 b - 1").unwrap();
    let mut test_pre = ScriptedUsiSession::new(vec![
        vec!["bestmove 4c5c"], // ply 1: check!
        vec!["bestmove 5c6c"], // ply 3: non-check (state 2 is 1st occurrence of loop!)
        vec!["bestmove 6c5c"],
        vec!["bestmove 5c6c"],
        vec!["bestmove 6c5c"],
        vec!["bestmove 5c6c"],
        vec!["bestmove 6c5c"],
    ]);
    let mut base_pre = ScriptedUsiSession::new(vec![
        vec!["bestmove 5a4a"], // ply 2 -> state 2 (k at 4a, R at 5c, Black to move: 1st occurrence)
        vec!["bestmove 4a3a"],
        vec!["bestmove 3a4a"], // 2nd occurrence
        vec!["bestmove 4a3a"],
        vec!["bestmove 3a4a"], // 3rd occurrence
        vec!["bestmove 4a3a"],
        vec!["bestmove 3a4a"], // 4th occurrence
    ]);
    let res4 = play_game_from_position(
        &cfg,
        0,
        1,
        0,
        Color::Black,
        pre_check_pos,
        &[],
        &mut base_pre,
        &mut test_pre,
    );
    assert_eq!(res4.outcome, GameOutcome::Draw);
    assert_eq!(res4.reason, TerminationReason::RepetitionDraw);
    assert_eq!(res4.offending_engine, None);

    // 5. Mutual continuous checks (both Black and White check every move) -> Draw, NOT forfeit
    let hashes = vec![10, 20, 30, 40, 10, 20, 30, 40, 10, 20, 30, 40, 10];
    let in_check = vec![
        false, true, true, true, true, true, true, true, true, true, true, true, true,
    ];
    let sides = (0..hashes.len())
        .map(|i| {
            if i % 2 == 0 {
                Color::Black
            } else {
                Color::White
            }
        })
        .collect::<Vec<_>>();
    assert_eq!(
        adjudicate_fourfold_repetition(&hashes, &in_check, &sides),
        RepetitionAdjudication::Draw
    );
}

#[test]
fn fault_isolation_restarts_only_offending_engine_and_accumulates_diagnostics() {
    let mut cfg = base_test_config(SearchControl::Depth { depth: 2 }, 2, 320, 3);
    cfg.seed = 9;

    // Pair 0 Game 1 (Test=Black): Test times out on go -> restart ONLY Test
    // Pair 0 Game 2 (Base=Black): Base crashes (EOF) on go -> restart ONLY Base
    // Pair 1 Game 1 (Test=Black): Test sends ProtocolError -> restart ONLY Test
    // Pair 1 Game 2 (Base=Black): Base sends IllegalMove -> restart NEITHER
    // Pair 2 Game 1 (Test=Black): Test times out on inter-game isready -> restart ONLY Test
    // Pair 2 Game 2 (Base=Black): Base resigns cleanly -> restart NEITHER
    let mut test = FaultInjectingMockSession::new(vec![
        // P0 G1 (Test=Black): Timeout
        TimedStep {
            lines: vec![Err(RecvError::Timeout)],
            elapsed: None,
        },
        // P1 G1 (Test=Black): ProtocolError
        TimedStep {
            lines: vec![Ok("UNEXPECTED_GARBAGE".to_string())],
            elapsed: None,
        },
    ])
    .with_isready(vec![
        vec![Ok("readyok".to_string())], // P0 G1
        vec![Ok("readyok".to_string())], // P0 G2
        vec![Ok("readyok".to_string())], // P1 G1
        vec![Ok("readyok".to_string())], // P1 G2
        vec![Err(RecvError::Timeout)],   // P2 G1: fails inter-game isready!
        vec![Ok("readyok".to_string())], // P2 G2
    ])
    .with_stderr(vec!["test stderr line 1", "test stderr line 2"]);

    let mut base = FaultInjectingMockSession::new(vec![
        // P0 G2 (Base=Black): Crash (EOF)
        TimedStep {
            lines: vec![Err(RecvError::Eof)],
            elapsed: None,
        },
        // P1 G2 (Base=Black): IllegalMove
        TimedStep {
            lines: vec![Ok("bestmove 9z1a".to_string())],
            elapsed: None,
        },
        // P2 G2 (Base=Black): Resign (normal termination)
        TimedStep {
            lines: vec![Ok("bestmove resign".to_string())],
            elapsed: None,
        },
    ])
    .with_stderr(vec!["base crash backtrace"])
    .with_exit_detail("exited with status 139");

    let summary = run_match_with_sessions(&cfg, &mut base, &mut test)
        .expect("match must recover from faults and finish all pairs");

    assert_eq!(summary.pairs_completed, 3);
    assert_eq!(summary.total_games, 6);
    // Test wins: P0G2 (Base crash), P1G2 (Base illegal), P2G2 (Base resign) = 3 wins
    // Test losses: P0G1 (Test timeout), P1G1 (Test protocol), P2G1 (Test ready timeout) = 3 losses
    assert_eq!(summary.wins, 3);
    assert_eq!(summary.losses, 3);
    assert_eq!(summary.draws, 0);

    // Fault isolation: ONLY the offending engine is restarted on Timeout/Crash/ProtocolError,
    // and NEITHER engine is restarted on IllegalMove or Resign.
    assert_eq!(test.restarts, 3);
    assert_eq!(base.restarts, 1);

    // Exact termination breakdown (overall + per-engine)
    let t = &summary.terminations;
    assert_eq!(t.timeout, 2);
    assert_eq!(t.crash, 1);
    assert_eq!(t.protocol_error, 1);
    assert_eq!(t.illegal_move, 1);
    assert_eq!(t.resign, 1);
    assert_eq!(t.checkmate, 0);
    assert_eq!(t.repetition_draw, 0);
    assert_eq!(t.perpetual_check_forfeit, 0);
    assert_eq!(t.max_plies_draw, 0);
    assert_eq!(t.total_games(), 6);
    assert_eq!(t.total_faults(), 5);

    assert_eq!(t.test_faults.timeout, 2);
    assert_eq!(t.test_faults.protocol_error, 1);
    assert_eq!(t.test_faults.crash, 0);
    assert_eq!(t.test_faults.illegal_move, 0);
    assert_eq!(t.test_faults.perpetual_check_forfeit, 0);
    assert_eq!(t.test_faults.total(), 3);

    assert_eq!(t.baseline_faults.crash, 1);
    assert_eq!(t.baseline_faults.illegal_move, 1);
    assert_eq!(t.baseline_faults.timeout, 0);
    assert_eq!(t.baseline_faults.protocol_error, 0);
    assert_eq!(t.baseline_faults.perpetual_check_forfeit, 0);
    assert_eq!(t.baseline_faults.total(), 2);

    // Structured fault records & formatted diagnostic text
    assert_eq!(summary.total_faults, 5);
    assert_eq!(summary.faults.len(), 5);

    let f0 = &summary.faults[0];
    assert_eq!(f0.pair_index, 0);
    assert_eq!(f0.game_in_pair, 1);
    assert_eq!(f0.engine, EngineSide::Test);
    assert_eq!(f0.side_to_move, Color::Black);
    assert_eq!(f0.reason, TerminationReason::Timeout);
    assert_eq!(f0.ply, 2);
    assert!(f0.position_cmd.starts_with("position startpos moves "));
    assert_eq!(f0.go_cmd, "go depth 2");
    assert_eq!(
        f0.stderr_tail,
        vec!["test stderr line 1", "test stderr line 2"]
    );
    let diag0 = format_fault_diagnostic(f0);
    assert!(diag0.contains("[USI-MATCH FAULT]"));
    assert!(diag0.contains("pair=0 game=1"));
    assert!(diag0.contains("engine=test"));
    assert!(diag0.contains("reason=timeout"));
    assert!(diag0.contains(&f0.position_cmd));
    assert!(diag0.contains("go depth 2"));
    assert!(diag0.contains("test stderr line 2"));

    let f1 = &summary.faults[1];
    assert_eq!(f1.pair_index, 0);
    assert_eq!(f1.game_in_pair, 2);
    assert_eq!(f1.engine, EngineSide::Baseline);
    assert_eq!(f1.reason, TerminationReason::Crash);
    assert!(f1.detail.contains("139"));
    assert_eq!(f1.stderr_tail, vec!["base crash backtrace"]);

    let f3 = &summary.faults[3];
    assert_eq!(f3.pair_index, 1);
    assert_eq!(f3.game_in_pair, 2);
    assert_eq!(f3.engine, EngineSide::Baseline);
    assert_eq!(f3.reason, TerminationReason::IllegalMove);
    assert!(f3.detail.contains("9z1a"));
}

#[test]
fn fault_records_are_bounded_while_total_faults_stays_exact() {
    let cfg = base_test_config(SearchControl::Depth { depth: 1 }, 0, 320, 12);
    // 12 pairs = 24 games; Test plays illegal move on every single turn (both as Black and as White)
    let mut base_moves = Vec::new();
    let mut test_moves = Vec::new();
    for _ in 0..12 {
        // Game 1 (Test=Black): Test immediately plays illegal move
        test_moves.push(TimedStep {
            lines: vec![Ok("bestmove 9z1a".to_string())],
            elapsed: None,
        });
        // Game 2 (Base=Black): Base plays legal 7g7f, then Test plays illegal move
        base_moves.push(TimedStep {
            lines: vec![Ok("bestmove 7g7f".to_string())],
            elapsed: None,
        });
        test_moves.push(TimedStep {
            lines: vec![Ok("bestmove 9z1a".to_string())],
            elapsed: None,
        });
    }
    let mut base = FaultInjectingMockSession::new(base_moves);
    let mut test = FaultInjectingMockSession::new(test_moves);

    let summary =
        run_match_with_sessions(&cfg, &mut base, &mut test).expect("match must complete all pairs");

    assert_eq!(summary.total_games, 24);
    assert_eq!(summary.losses, 24);
    assert_eq!(summary.total_faults, 24);
    assert_eq!(summary.faults.len(), MAX_FAULT_RECORDS);
    assert!(
        summary.games.iter().all(|g| g.fault.is_none()),
        "summary.games must not retain FaultRecord payloads (bounded memory hygiene)"
    );
    assert_eq!(summary.terminations.illegal_move, 24);
    assert_eq!(summary.terminations.test_faults.illegal_move, 24);
    assert_eq!(summary.terminations.baseline_faults.total(), 0);
}

#[cfg(unix)]
fn write_executable_script(path: &std::path::Path, body: &str) {
    use std::io::Write;
    use std::process::Stdio;
    // Write and chmod inside an isolated child process so the multi-threaded test runner
    // never holds a writable fd to `path` across concurrent `fork()` calls (prevents Linux ETXTBSY).
    let mut child = Command::new("/bin/sh")
        .args(["-c", r#"cat > "$1" && chmod 0755 -- "$1""#, "sh"])
        .arg(path)
        .stdin(Stdio::piped())
        .spawn()
        .expect("failed to spawn /bin/sh to write test script");
    child
        .stdin
        .take()
        .expect("stdin piped")
        .write_all(body.as_bytes())
        .expect("failed to pipe test script body");
    let status = child.wait().expect("failed to wait for test script writer");
    assert!(status.success(), "test script writer failed: {status}");
}

#[cfg(unix)]
#[test]
fn process_session_bounds_stderr_ring_buffer_restarts_without_zombies_and_enforces_startup_watchdog()
 {
    let dir = TestTempDir::new("usi_match_proc_recovery");

    // 1. Fake engine that floods stderr (>32 lines + >512 byte line) and crashes with exit code 42 on `go`
    let crash_script = dir.path().join("crash_engine.sh");
    let long_payload = "X".repeat(650);
    write_executable_script(
        &crash_script,
        &format!(
            r#"#!/bin/sh
while IFS= read -r line; do
  case "$line" in
    usi) echo "usiok" ;;
    isready) echo "readyok" ;;
    go*)
      i=1
      while [ "$i" -le 50 ]; do
        echo "stderr-line-$i" >&2
        i=$((i + 1))
      done
      echo "{long_payload}" >&2
      exit 42
      ;;
    quit) exit 0 ;;
  esac
done
"#
        ),
    );

    let opts = UsiEngineOptions {
        threads: 1,
        hash_mb: 16,
        own_book: false,
        eval_spec: EvalSpec::Hce,
        watchdog: Duration::from_secs(5),
    };
    let mut session = ProcessUsiSession::spawn(crash_script.to_str().unwrap(), opts)
        .expect("crash_engine handshake must succeed");
    let old_pid = session.pid().expect("live process must have pid");

    prepare_new_game(&mut session, Duration::from_secs(5)).expect("isready must succeed");
    session.send_line("go depth 1").expect("go must send");
    assert_eq!(
        session.recv_line_timeout(Duration::from_secs(5)),
        Err(RecvError::Eof)
    );

    let exit_info = session
        .exit_detail()
        .expect("exited child must report exit status");
    assert!(
        exit_info.contains("42"),
        "expected exit code 42 in exit_detail, got: {exit_info}"
    );

    let tail = session.stderr_tail();
    assert!(
        tail.len() <= STDERR_MAX_LINES,
        "stderr ring buffer exceeded max lines: {}",
        tail.len()
    );
    let total_bytes: usize = tail.iter().map(String::len).sum();
    assert!(
        total_bytes <= STDERR_MAX_BYTES,
        "stderr ring buffer exceeded max bytes: {total_bytes}"
    );
    assert!(
        !tail.iter().any(|l| l == "stderr-line-1"),
        "oldest stderr line should have been evicted"
    );
    assert!(
        tail.iter().any(|l| l == "stderr-line-50"),
        "recent stderr line should be retained: {tail:?}"
    );
    assert!(
        tail.last()
            .is_some_and(|l| l.ends_with("...[truncated]") && l.len() < 600),
        "oversized stderr line should be truncated: {:?}",
        tail.last()
    );

    // Restart must reap old child (zero zombies), clear stderr buffer, and spawn fresh PID
    session.restart().expect("restart must succeed");
    let new_pid = session.pid().expect("restarted process must have pid");
    assert_ne!(old_pid, new_pid, "restart must spawn a new OS process");
    assert!(
        session.stderr_tail().is_empty(),
        "restart must clear previous stderr ring buffer"
    );
    #[cfg(target_os = "linux")]
    assert!(
        !std::path::Path::new(&format!("/proc/{old_pid}")).exists(),
        "old pid {old_pid} must be reaped (no zombie)"
    );
    drop(session);

    // 2. Startup handshake watchdog timeout on real hanging process (`exec sleep` avoids child leak)
    let hang_script = dir.path().join("hang_startup.sh");
    write_executable_script(
        &hang_script,
        r#"#!/bin/sh
echo "booting hung engine" >&2
exec sleep 10
"#,
    );
    let hang_opts = UsiEngineOptions {
        threads: 1,
        hash_mb: 16,
        own_book: false,
        eval_spec: EvalSpec::Hce,
        watchdog: Duration::from_millis(150),
    };
    let start = std::time::Instant::now();
    let err = match ProcessUsiSession::spawn(hang_script.to_str().unwrap(), hang_opts) {
        Ok(_) => panic!("hanging startup must fail with watchdog timeout"),
        Err(e) => e,
    };
    assert!(
        start.elapsed() < Duration::from_secs(3),
        "startup watchdog took too long: {:?}",
        start.elapsed()
    );
    assert!(
        err.detail.contains("Timed out"),
        "startup timeout detail must mention timeout, got: {}",
        err.detail
    );
    assert!(
        !err.detail.contains("booting hung engine"),
        "startup timeout detail must stay separate from stderr_tail, got: {}",
        err.detail
    );
    assert!(
        err.stderr_tail
            .iter()
            .any(|l| l.contains("booting hung engine")),
        "startup timeout stderr_tail must capture child stderr, got: {:?}",
        err.stderr_tail
    );
}

#[cfg(unix)]
#[test]
fn cli_e2e_recovers_from_real_crash_emits_fault_diagnostic_and_hides_healthy_stderr() {
    let bin = env!("CARGO_BIN_EXE_tabula-shogi");
    let dir = TestTempDir::new("usi_match_cli_fault_e2e");

    // Healthy engine that writes debug noise to stderr and cleanly resigns
    let healthy_script = dir.path().join("healthy_noisy.sh");
    write_executable_script(
        &healthy_script,
        r#"#!/bin/sh
while IFS= read -r line; do
  case "$line" in
    usi) echo "usiok" ;;
    isready) echo "readyok" ;;
    go*)
      echo "HEALTHY_DEBUG_NOISE_DO_NOT_LEAK" >&2
      echo "bestmove resign"
      ;;
    quit) exit 0 ;;
  esac
done
"#,
    );

    // 1. Normal match: child stderr MUST stay silent on parent stderr
    let normal_out = Command::new(bin)
        .args([
            "usi-match",
            "--base",
            healthy_script.to_str().unwrap(),
            "--new",
            healthy_script.to_str().unwrap(),
            "--opening",
            "0",
            "--max-pairs",
            "1",
            "--depth",
            "1",
            "--overhead-ms",
            "50",
            "--watchdog-sec",
            "5",
        ])
        .output()
        .expect("failed to run normal usi-match");
    assert!(normal_out.status.success(), "normal match must exit 0");
    let normal_stderr = String::from_utf8_lossy(&normal_out.stderr);
    assert!(
        normal_stderr.trim().is_empty(),
        "healthy child stderr must stay silent during normal play, got:\n{normal_stderr}"
    );

    // 2. Crash-once Test Engine: crashes on first `go`, then after restart plays cleanly!
    let marker = dir.path().join("crashed_once.flag");
    let crash_once_script = dir.path().join("crash_once.sh");
    write_executable_script(
        &crash_once_script,
        &format!(
            r#"#!/bin/sh
while IFS= read -r line; do
  case "$line" in
    usi) echo "usiok" ;;
    isready) echo "readyok" ;;
    go*)
      if [ ! -f "{marker}" ]; then
        : > "{marker}"
        echo "FATAL: simulated engine panic" >&2
        exit 7
      fi
      echo "bestmove resign"
      ;;
    quit) exit 0 ;;
  esac
done
"#,
            marker = marker.display()
        ),
    );

    let fault_out = Command::new(bin)
        .args([
            "usi-match",
            "--base",
            healthy_script.to_str().unwrap(),
            "--new",
            crash_once_script.to_str().unwrap(),
            "--opening",
            "2",
            "--seed",
            "3",
            "--max-pairs",
            "1",
            "--depth",
            "1",
            "--overhead-ms",
            "50",
            "--watchdog-sec",
            "5",
        ])
        .output()
        .expect("failed to run fault-recovery usi-match");

    let stdout = String::from_utf8_lossy(&fault_out.stdout);
    let stderr = String::from_utf8_lossy(&fault_out.stderr);
    assert!(
        fault_out.status.success(),
        "fault-recovered match must exit 0:\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
    assert!(
        stdout.contains("Pairs / Games   : 1 pairs (2 games)"),
        "match must complete all games after restarting crashing engine:\n{stdout}"
    );
    assert!(
        stdout.contains("crash=1"),
        "summary must count crash=1:\n{stdout}"
    );
    assert!(
        stdout.contains("baseline=0") && stdout.contains("test=1"),
        "summary must attribute fault to test engine only:\n{stdout}"
    );
    assert!(
        stderr.contains("[USI-MATCH FAULT]")
            && stderr.contains("engine=test")
            && stderr.contains("reason=crash")
            && stderr.contains("position startpos moves ")
            && stderr.contains("go depth 1")
            && stderr.contains("FATAL: simulated engine panic"),
        "stderr must contain reproducible fault diagnostic with child stderr tail:\n{stderr}"
    );
    assert!(
        !stderr.contains("HEALTHY_DEBUG_NOISE_DO_NOT_LEAK"),
        "healthy baseline stderr must not leak into fault output:\n{stderr}"
    );
}

#[test]
fn cli_parses_parallel_sprt_and_summary_json_flags_fail_closed_and_documents_them_in_help() {
    // Defaults
    let UsiMatchCliAction::Run(defaults) =
        parse_usi_match_args(&args(&["--base", "a", "--new", "b"])).unwrap()
    else {
        panic!("expected Run");
    };
    assert_eq!(defaults.concurrency, 8);
    assert_eq!(defaults.min_games, 60);
    assert_eq!(defaults.elo0, 0.0);
    assert_eq!(defaults.elo1, 15.0);
    assert_eq!(defaults.alpha, 0.05);
    assert_eq!(defaults.beta, 0.05);
    assert!(!defaults.no_sprt);
    assert_eq!(defaults.summary_json, None);

    // Custom values including negative Elo non-regression bounds, --no-sprt, and --summary-json
    let UsiMatchCliAction::Run(custom) = parse_usi_match_args(&args(&[
        "--base",
        "a",
        "--new",
        "b",
        "--concurrency=4",
        "--min-games",
        "0",
        "--elo0",
        "-10.0",
        "--elo1",
        "0.0",
        "--alpha=0.01",
        "--beta",
        "0.02",
        "--no-sprt",
        "--summary-json",
        "nested/summary.json",
    ]))
    .expect("valid parallel/SPRT/JSON flags must parse") else {
        panic!("expected Run");
    };
    assert_eq!(custom.concurrency, 4);
    assert_eq!(custom.min_games, 0);
    assert_eq!(custom.elo0, -10.0);
    assert_eq!(custom.elo1, 0.0);
    assert_eq!(custom.alpha, 0.01);
    assert_eq!(custom.beta, 0.02);
    assert!(custom.no_sprt);
    assert_eq!(custom.summary_json.as_deref(), Some("nested/summary.json"));

    // Fail-closed invalid values
    let invalid_cases: Vec<Vec<&str>> = vec![
        vec!["--base", "a", "--new", "b", "--concurrency", "0"],
        vec!["--base", "a", "--new", "b", "--concurrency", "-2"],
        vec!["--base", "a", "--new", "b", "--concurrency", "abc"],
        vec!["--base", "a", "--new", "b", "--min-games", "-1"],
        vec!["--base", "a", "--new", "b", "--min-games", "xyz"],
        vec!["--base", "a", "--new", "b", "--elo0", "NaN"],
        vec!["--base", "a", "--new", "b", "--elo0", "inf"],
        vec!["--base", "a", "--new", "b", "--elo1", "-inf"],
        vec![
            "--base", "a", "--new", "b", "--elo0", "15.0", "--elo1", "15.0",
        ],
        vec![
            "--base", "a", "--new", "b", "--elo0", "20.0", "--elo1", "10.0",
        ],
        vec!["--base", "a", "--new", "b", "--alpha", "0.0"],
        vec!["--base", "a", "--new", "b", "--alpha", "0.5"],
        vec!["--base", "a", "--new", "b", "--alpha", "1.0"],
        vec!["--base", "a", "--new", "b", "--alpha", "-0.05"],
        vec!["--base", "a", "--new", "b", "--alpha", "NaN"],
        vec!["--base", "a", "--new", "b", "--beta", "0.0"],
        vec!["--base", "a", "--new", "b", "--beta", "0.5"],
        vec!["--base", "a", "--new", "b", "--beta", "inf"],
        vec!["--base", "a", "--new", "b", "--no-sprt=maybe"],
        vec!["--base", "a", "--new", "b", "--summary-json", ""],
        vec!["--base", "a", "--new", "b", "--summary-json", "."],
        vec!["--base", "a", "--new", "b", "--summary-json"],
    ];
    for case in invalid_cases {
        assert!(
            parse_usi_match_args(&args(&case)).is_err(),
            "expected parse error for args {:?}",
            case
        );
    }

    // Preflight rejects --summary-json pointing to an existing directory
    let dir = TestTempDir::new("usi_match_json_preflight_dir");
    let UsiMatchCliAction::Run(cfg_dir_json) = parse_usi_match_args(&args(&[
        "--base",
        env!("CARGO_BIN_EXE_tabula-shogi"),
        "--new",
        env!("CARGO_BIN_EXE_tabula-shogi"),
        "--summary-json",
        dir.path().to_str().unwrap(),
    ]))
    .unwrap() else {
        panic!("expected Run");
    };
    assert!(
        validate_config_preflight(&cfg_dir_json).is_err(),
        "preflight must reject directory path for --summary-json"
    );

    // --help documents all new flags and defaults
    let help = tabula_shogi::arena::usi_match::help_text();
    for expected in [
        "--concurrency",
        "--min-games",
        "--elo0",
        "--elo1",
        "--alpha",
        "--beta",
        "--no-sprt",
        "--summary-json",
        "15.0",
        "0.05",
    ] {
        assert!(
            help.contains(expected),
            "help missing '{expected}':\n{help}"
        );
    }
}

/// Deterministic mock session that reacts to each `position` / `go` with a scripted per-turn
/// behavior (always resigns, always plays a legal startpos move, or alternates by ply) so
/// arbitrarily many pairs can be driven without pre-allocating huge queues.
#[derive(Clone, Copy)]
enum RepeatingPolicy {
    /// Resigns immediately on its turn.
    AlwaysResign,
    /// Plays `7g7f` when Black (ply 0) and `3c3d` when White (ply 1), driving 2-ply MaxPliesDraw.
    LegalTwoPly,
}

struct RepeatingMockSession {
    policy: RepeatingPolicy,
    last_position_has_moves: bool,
    pending_out: VecDeque<Result<String, RecvError>>,
    restarts: usize,
}

impl RepeatingMockSession {
    fn new(policy: RepeatingPolicy) -> Self {
        Self {
            policy,
            last_position_has_moves: false,
            pending_out: VecDeque::new(),
            restarts: 0,
        }
    }
}

impl UsiSession for RepeatingMockSession {
    fn send_line(&mut self, line: &str) -> Result<(), String> {
        if line == "isready" {
            self.pending_out.push_back(Ok("readyok".to_string()));
        } else if line.starts_with("position ") {
            self.last_position_has_moves = line.contains(" moves ");
        } else if line.starts_with("go ") {
            let reply = match self.policy {
                RepeatingPolicy::AlwaysResign => "bestmove resign",
                RepeatingPolicy::LegalTwoPly => {
                    if self.last_position_has_moves {
                        "bestmove 3c3d"
                    } else {
                        "bestmove 7g7f"
                    }
                }
            };
            self.pending_out.push_back(Ok(reply.to_string()));
        }
        Ok(())
    }

    fn recv_line_timeout(&mut self, _timeout: Duration) -> Result<String, RecvError> {
        self.pending_out.pop_front().unwrap_or(Err(RecvError::Eof))
    }

    fn restart(&mut self) -> Result<(), String> {
        self.restarts += 1;
        self.pending_out.clear();
        Ok(())
    }

    fn stderr_tail(&self) -> Vec<String> {
        Vec::new()
    }

    fn exit_detail(&mut self) -> Option<String> {
        None
    }
}

#[test]
fn pair_breakdown_matches_wld_and_termination_totals_across_all_six_buckets() {
    let mut cfg = base_test_config(SearchControl::Depth { depth: 1 }, 0, 2, 6);
    cfg.no_sprt = true;

    // 6 pairs (12 games) with max_plies=2, opening=0 covering WW, WD, WL, DD, LD, LL:
    // Game 1: Test=Black (moves first), Base=White (moves second)
    // Game 2: Base=Black (moves first), Test=White (moves second)
    let mut base_steps = Vec::new();
    let mut test_steps = Vec::new();

    // Helper: queue a Test win in Game 1 (Test plays 7g7f, Base resigns)
    let push_g1_test_win = |b: &mut Vec<Vec<&'static str>>, t: &mut Vec<Vec<&'static str>>| {
        t.push(vec!["bestmove 7g7f"]);
        b.push(vec!["bestmove resign"]);
    };
    // Helper: queue a Test loss in Game 1 (Test resigns immediately)
    let push_g1_test_loss = |t: &mut Vec<Vec<&'static str>>| {
        t.push(vec!["bestmove resign"]);
    };
    // Helper: queue a Draw in Game 1 (Test plays 7g7f, Base plays 3c3d -> max_plies=2 draw)
    let push_g1_draw = |b: &mut Vec<Vec<&'static str>>, t: &mut Vec<Vec<&'static str>>| {
        t.push(vec!["bestmove 7g7f"]);
        b.push(vec!["bestmove 3c3d"]);
    };
    // Helper: queue a Test win in Game 2 (Base resigns immediately)
    let push_g2_test_win = |b: &mut Vec<Vec<&'static str>>| {
        b.push(vec!["bestmove resign"]);
    };
    // Helper: queue a Test loss in Game 2 (Base plays 7g7f, Test resigns)
    let push_g2_test_loss = |b: &mut Vec<Vec<&'static str>>, t: &mut Vec<Vec<&'static str>>| {
        b.push(vec!["bestmove 7g7f"]);
        t.push(vec!["bestmove resign"]);
    };
    // Helper: queue a Draw in Game 2 (Base plays 7g7f, Test plays 3c3d -> max_plies=2 draw)
    let push_g2_draw = |b: &mut Vec<Vec<&'static str>>, t: &mut Vec<Vec<&'static str>>| {
        b.push(vec!["bestmove 7g7f"]);
        t.push(vec!["bestmove 3c3d"]);
    };

    // Pair 0: WW
    push_g1_test_win(&mut base_steps, &mut test_steps);
    push_g2_test_win(&mut base_steps);
    // Pair 1: WD
    push_g1_test_win(&mut base_steps, &mut test_steps);
    push_g2_draw(&mut base_steps, &mut test_steps);
    // Pair 2: WL
    push_g1_test_win(&mut base_steps, &mut test_steps);
    push_g2_test_loss(&mut base_steps, &mut test_steps);
    // Pair 3: DD
    push_g1_draw(&mut base_steps, &mut test_steps);
    push_g2_draw(&mut base_steps, &mut test_steps);
    // Pair 4: LD
    push_g1_test_loss(&mut test_steps);
    push_g2_draw(&mut base_steps, &mut test_steps);
    // Pair 5: LL
    push_g1_test_loss(&mut test_steps);
    push_g2_test_loss(&mut base_steps, &mut test_steps);

    let mut base = ScriptedUsiSession::new(base_steps);
    let mut test = ScriptedUsiSession::new(test_steps);
    let summary = run_match_with_sessions(&cfg, &mut base, &mut test)
        .expect("6-bucket pair match must succeed");

    assert_eq!(
        summary.pairs,
        PairBreakdown {
            ww: 1,
            wd: 1,
            wl: 1,
            dd: 1,
            ld: 1,
            ll: 1,
        }
    );
    assert_eq!(summary.pairs.wl_plus_dd(), 2);
    assert_eq!(summary.pairs.total_pairs(), summary.pairs_completed);
    assert_eq!(summary.pairs_completed, 6);
    assert_eq!(summary.total_games, 12);
    assert_eq!(summary.wins, 4);
    assert_eq!(summary.losses, 4);
    assert_eq!(summary.draws, 4);
    assert_eq!(summary.wins, summary.pairs.wins());
    assert_eq!(summary.losses, summary.pairs.losses());
    assert_eq!(summary.draws, summary.pairs.draws());
    assert_eq!(summary.terminations.total_games(), summary.total_games);
    assert_eq!(summary.terminations.resign, 8);
    assert_eq!(summary.terminations.max_plies_draw, 4);
}

#[test]
fn sprt_stops_early_on_pass_and_fail_respects_no_sprt_and_enforces_fail_closed_acceptance() {
    // 1. SPRT Pass early stop (< max_pairs) -> accepted == true
    let mut cfg_pass = base_test_config(SearchControl::Depth { depth: 1 }, 0, 2, 50);
    cfg_pass.min_games = 10;
    cfg_pass.elo0 = 0.0;
    cfg_pass.elo1 = 50.0;
    let mut base_lose = RepeatingMockSession::new(RepeatingPolicy::AlwaysResign);
    let mut test_win = RepeatingMockSession::new(RepeatingPolicy::LegalTwoPly);
    let sum_pass =
        run_match_with_sessions(&cfg_pass, &mut base_lose, &mut test_win).expect("pass run ok");
    assert!(
        sum_pass.pairs_completed < 50,
        "SPRT Pass must stop early before max_pairs=50, completed={}",
        sum_pass.pairs_completed
    );
    assert!(sum_pass.stopped_early);
    assert!(sum_pass.sprt.enabled);
    assert_eq!(sum_pass.sprt.status, Some(SprtStatus::Pass));
    assert!(sum_pass.sprt.accepted);
    assert!(sum_pass.sprt.evaluated_games >= 10);
    assert_eq!(sum_pass.pairs.ww, sum_pass.pairs_completed);

    // 2. SPRT Fail early stop (< max_pairs) -> accepted == false
    let mut base_win = RepeatingMockSession::new(RepeatingPolicy::LegalTwoPly);
    let mut test_lose = RepeatingMockSession::new(RepeatingPolicy::AlwaysResign);
    let sum_fail =
        run_match_with_sessions(&cfg_pass, &mut base_win, &mut test_lose).expect("fail run ok");
    assert!(
        sum_fail.pairs_completed < 50,
        "SPRT Fail must stop early before max_pairs=50, completed={}",
        sum_fail.pairs_completed
    );
    assert!(sum_fail.stopped_early);
    assert_eq!(sum_fail.sprt.status, Some(SprtStatus::Fail));
    assert!(!sum_fail.sprt.accepted);
    assert_eq!(sum_fail.pairs.ll, sum_fail.pairs_completed);

    // 3. --no-sprt runs all max_pairs and sets accepted == false
    let mut cfg_no_sprt = cfg_pass.clone();
    cfg_no_sprt.max_pairs = 15;
    cfg_no_sprt.no_sprt = true;
    let mut base_ns = RepeatingMockSession::new(RepeatingPolicy::AlwaysResign);
    let mut test_ns = RepeatingMockSession::new(RepeatingPolicy::LegalTwoPly);
    let sum_ns =
        run_match_with_sessions(&cfg_no_sprt, &mut base_ns, &mut test_ns).expect("no-sprt run ok");
    assert_eq!(sum_ns.pairs_completed, 15);
    assert_eq!(sum_ns.total_games, 30);
    assert!(!sum_ns.stopped_early);
    assert!(!sum_ns.sprt.enabled);
    assert_eq!(sum_ns.sprt.status, None);
    assert_eq!(sum_ns.sprt.llr, None);
    assert!(!sum_ns.sprt.accepted);

    // 4. Fail-Closed Continue when max_pairs ends below min_games (even with 100% win rate)
    let mut cfg_short = cfg_pass.clone();
    cfg_short.max_pairs = 4; // 8 games < min_games(20)
    cfg_short.min_games = 20;
    let mut base_s = RepeatingMockSession::new(RepeatingPolicy::AlwaysResign);
    let mut test_s = RepeatingMockSession::new(RepeatingPolicy::LegalTwoPly);
    let sum_short =
        run_match_with_sessions(&cfg_short, &mut base_s, &mut test_s).expect("short run ok");
    assert_eq!(sum_short.pairs_completed, 4);
    assert!(!sum_short.stopped_early);
    assert_eq!(sum_short.sprt.status, Some(SprtStatus::Continue));
    assert!(!sum_short.sprt.accepted);

    // 5. Negative Elo non-regression bounds (elo0 = -10.0, elo1 = 0.0)
    let mut cfg_nonreg = base_test_config(SearchControl::Depth { depth: 1 }, 0, 2, 60);
    cfg_nonreg.min_games = 12;
    cfg_nonreg.elo0 = -10.0;
    cfg_nonreg.elo1 = 0.0;

    // 5a. Winning Test Engine passes non-regression SPRT early -> accepted == true
    let mut b_nr_pass = RepeatingMockSession::new(RepeatingPolicy::AlwaysResign);
    let mut t_nr_pass = RepeatingMockSession::new(RepeatingPolicy::LegalTwoPly);
    let sum_nr_pass =
        run_match_with_sessions(&cfg_nonreg, &mut b_nr_pass, &mut t_nr_pass).expect("nr pass ok");
    assert!(sum_nr_pass.pairs_completed < 60);
    assert_eq!(sum_nr_pass.sprt.status, Some(SprtStatus::Pass));
    assert!(sum_nr_pass.sprt.accepted);

    // 5b. Losing Test Engine fails non-regression SPRT early -> accepted == false
    let mut b_nr_fail = RepeatingMockSession::new(RepeatingPolicy::LegalTwoPly);
    let mut t_nr_fail = RepeatingMockSession::new(RepeatingPolicy::AlwaysResign);
    let sum_nr_fail =
        run_match_with_sessions(&cfg_nonreg, &mut b_nr_fail, &mut t_nr_fail).expect("nr fail ok");
    assert!(sum_nr_fail.pairs_completed < 60);
    assert_eq!(sum_nr_fail.sprt.status, Some(SprtStatus::Fail));
    assert!(!sum_nr_fail.sprt.accepted);

    // 5c. Even (50% WL) over 10 pairs -> Continue at max_pairs -> Fail-Closed accepted == false
    let mut cfg_nr_cont = cfg_nonreg.clone();
    cfg_nr_cont.max_pairs = 10;
    let mut b_nr_cont = RepeatingMockSession::new(RepeatingPolicy::AlwaysResign);
    let mut t_nr_cont = RepeatingMockSession::new(RepeatingPolicy::AlwaysResign);
    let sum_nr_cont = run_match_with_sessions(&cfg_nr_cont, &mut b_nr_cont, &mut t_nr_cont)
        .expect("nr continue ok");
    assert_eq!(sum_nr_cont.pairs_completed, 10);
    assert_eq!(sum_nr_cont.pairs.wl, 10);
    assert_eq!(sum_nr_cont.sprt.status, Some(SprtStatus::Continue));
    assert!(!sum_nr_cont.sprt.accepted);
}

struct TrackedMockSession {
    inner: RepeatingMockSession,
    crash_first_go: bool,
    crashed_once: bool,
    start_barrier: Option<Arc<std::sync::Barrier>>,
    restart_counter: Arc<AtomicUsize>,
    drop_counter: Arc<AtomicUsize>,
}

impl TrackedMockSession {
    fn new(
        policy: RepeatingPolicy,
        crash_first_go: bool,
        restart_counter: Arc<AtomicUsize>,
        drop_counter: Arc<AtomicUsize>,
    ) -> Self {
        Self {
            inner: RepeatingMockSession::new(policy),
            crash_first_go,
            crashed_once: false,
            start_barrier: None,
            restart_counter,
            drop_counter,
        }
    }

    fn with_start_barrier(mut self, barrier: Arc<std::sync::Barrier>) -> Self {
        self.start_barrier = Some(barrier);
        self
    }
}

impl UsiSession for TrackedMockSession {
    fn send_line(&mut self, line: &str) -> Result<(), String> {
        if line == "usinewgame"
            && let Some(barrier) = self.start_barrier.take()
        {
            barrier.wait();
        }
        if line.starts_with("go ") && self.crash_first_go && !self.crashed_once {
            self.crashed_once = true;
            self.inner.pending_out.push_back(Err(RecvError::Eof));
            return Ok(());
        }
        self.inner.send_line(line)
    }

    fn recv_line_timeout(&mut self, timeout: Duration) -> Result<String, RecvError> {
        self.inner.recv_line_timeout(timeout)
    }

    fn restart(&mut self) -> Result<(), String> {
        self.restart_counter.fetch_add(1, Ordering::Relaxed);
        self.inner.restart()
    }

    fn stderr_tail(&self) -> Vec<String> {
        if self.crashed_once {
            vec!["worker simulated crash".to_string()]
        } else {
            Vec::new()
        }
    }

    fn exit_detail(&mut self) -> Option<String> {
        if self.crashed_once {
            Some("exited with code 139".to_string())
        } else {
            None
        }
    }
}

impl Drop for TrackedMockSession {
    fn drop(&mut self) {
        self.drop_counter.fetch_add(1, Ordering::Relaxed);
    }
}

#[test]
fn parallel_workers_complete_all_pairs_without_duplicates_gaps_or_cross_worker_fault_abort() {
    // 1. concurrency=4, max_pairs=24, worker 1 crashes once and recovers while other workers keep going
    let mut cfg = base_test_config(SearchControl::Depth { depth: 1 }, 0, 2, 24);
    cfg.concurrency = 4;
    cfg.no_sprt = true;

    let spawned_workers = Arc::new(AtomicUsize::new(0));
    let restarts = Arc::new(AtomicUsize::new(0));
    let dropped = Arc::new(AtomicUsize::new(0));
    let start_barrier = Arc::new(std::sync::Barrier::new(4));

    let summary = run_match_with_session_factory(&cfg, |worker_id| {
        spawned_workers.fetch_add(1, Ordering::Relaxed);
        let base = TrackedMockSession::new(
            RepeatingPolicy::AlwaysResign,
            false,
            Arc::clone(&restarts),
            Arc::clone(&dropped),
        );
        let test = TrackedMockSession::new(
            RepeatingPolicy::LegalTwoPly,
            worker_id == 1,
            Arc::clone(&restarts),
            Arc::clone(&dropped),
        )
        .with_start_barrier(Arc::clone(&start_barrier));
        Ok((base, test))
    })
    .expect("parallel match must complete cleanly despite single-worker crash");

    assert_eq!(spawned_workers.load(Ordering::Relaxed), 4);
    assert_eq!(
        dropped.load(Ordering::Relaxed),
        8,
        "all 4 worker session pairs (8 sessions) must be dropped cleanly"
    );
    assert_eq!(restarts.load(Ordering::Relaxed), 1);
    assert_eq!(summary.pairs_completed, 24);
    assert_eq!(summary.total_games, 48);
    assert_eq!(summary.pairs.total_pairs(), 24);
    assert_eq!(summary.wins, summary.pairs.wins());
    assert_eq!(summary.losses, summary.pairs.losses());
    assert_eq!(summary.draws, summary.pairs.draws());
    assert_eq!(summary.wins + summary.losses + summary.draws, 48);
    assert_eq!(summary.terminations.total_games(), 48);
    assert_eq!(summary.terminations.crash, 1);
    assert_eq!(summary.terminations.test_faults.crash, 1);
    assert_eq!(summary.terminations.baseline_faults.total(), 0);
    assert_eq!(summary.total_faults, 1);

    // Every pair_index 0..24 must appear with game_in_pair=1 and game_in_pair=2 (no dupes/gaps)
    let mut seen_slots: Vec<(usize, u8)> = summary
        .games
        .iter()
        .map(|g| (g.pair_index, g.game_in_pair))
        .collect();
    seen_slots.sort();
    let expected_slots: Vec<(usize, u8)> = (0..24).flat_map(|p| [(p, 1), (p, 2)]).collect();
    assert_eq!(seen_slots, expected_slots);

    // 2. Worker count is capped at min(concurrency, max_pairs)
    let mut cfg_small = base_test_config(SearchControl::Depth { depth: 1 }, 0, 2, 3);
    cfg_small.concurrency = 8;
    cfg_small.no_sprt = true;
    let spawned_small = Arc::new(AtomicUsize::new(0));
    let dropped_small = Arc::new(AtomicUsize::new(0));
    let restarts_small = Arc::new(AtomicUsize::new(0));
    let sum_small = run_match_with_session_factory(&cfg_small, |_| {
        spawned_small.fetch_add(1, Ordering::Relaxed);
        Ok((
            TrackedMockSession::new(
                RepeatingPolicy::AlwaysResign,
                false,
                Arc::clone(&restarts_small),
                Arc::clone(&dropped_small),
            ),
            TrackedMockSession::new(
                RepeatingPolicy::AlwaysResign,
                false,
                Arc::clone(&restarts_small),
                Arc::clone(&dropped_small),
            ),
        ))
    })
    .expect("capped worker match must succeed");
    assert_eq!(spawned_small.load(Ordering::Relaxed), 3);
    assert_eq!(dropped_small.load(Ordering::Relaxed), 6);
    assert_eq!(sum_small.pairs_completed, 3);
}

#[test]
fn parallel_workers_stop_early_on_sprt_and_clean_up_on_startup_failure() {
    // 1. Parallel SPRT Pass early stop across 4 workers
    let mut cfg = base_test_config(SearchControl::Depth { depth: 1 }, 0, 2, 120);
    cfg.concurrency = 4;
    cfg.min_games = 12;
    cfg.elo0 = 0.0;
    cfg.elo1 = 50.0;

    let dropped = Arc::new(AtomicUsize::new(0));
    let restarts = Arc::new(AtomicUsize::new(0));
    let summary = run_match_with_session_factory(&cfg, |_| {
        Ok((
            TrackedMockSession::new(
                RepeatingPolicy::AlwaysResign,
                false,
                Arc::clone(&restarts),
                Arc::clone(&dropped),
            ),
            TrackedMockSession::new(
                RepeatingPolicy::LegalTwoPly,
                false,
                Arc::clone(&restarts),
                Arc::clone(&dropped),
            ),
        ))
    })
    .expect("parallel SPRT early stop must succeed");

    assert!(
        summary.pairs_completed < 120,
        "parallel SPRT must stop early before max_pairs=120, completed={}",
        summary.pairs_completed
    );
    assert!(summary.stopped_early);
    assert_eq!(summary.sprt.status, Some(SprtStatus::Pass));
    assert!(summary.sprt.accepted);
    assert_eq!(summary.pairs.total_pairs(), summary.pairs_completed);
    assert_eq!(summary.total_games, summary.pairs_completed * 2);
    assert_eq!(summary.terminations.total_games(), summary.total_games);
    assert_eq!(summary.wins, summary.pairs.wins());
    assert_eq!(summary.losses, summary.pairs.losses());
    assert_eq!(summary.draws, summary.pairs.draws());
    assert_eq!(
        dropped.load(Ordering::Relaxed),
        8,
        "all 4 worker session pairs must be dropped on early stop"
    );

    // Every completed pair must have both game 1 and game 2 with zero duplicate pair_index
    let mut pair_counts = std::collections::BTreeMap::<usize, Vec<u8>>::new();
    for g in &summary.games {
        pair_counts
            .entry(g.pair_index)
            .or_default()
            .push(g.game_in_pair);
    }
    assert_eq!(pair_counts.len(), summary.pairs_completed);
    for (p, mut games_in_pair) in pair_counts {
        games_in_pair.sort();
        assert_eq!(games_in_pair, vec![1, 2], "pair {p} must have games 1 & 2");
    }

    // 2. Startup failure in one worker returns Err and drops all previously spawned sessions
    let dropped_fail = Arc::new(AtomicUsize::new(0));
    let restarts_fail = Arc::new(AtomicUsize::new(0));
    let err = run_match_with_session_factory(&cfg, |worker_id| {
        if worker_id == 2 {
            return Err("simulated worker 2 startup failure".to_string());
        }
        Ok((
            TrackedMockSession::new(
                RepeatingPolicy::AlwaysResign,
                false,
                Arc::clone(&restarts_fail),
                Arc::clone(&dropped_fail),
            ),
            TrackedMockSession::new(
                RepeatingPolicy::AlwaysResign,
                false,
                Arc::clone(&restarts_fail),
                Arc::clone(&dropped_fail),
            ),
        ))
    })
    .expect_err("worker startup failure must fail closed");
    assert!(err.contains("worker 2 startup failure"));
    assert_eq!(
        dropped_fail.load(Ordering::Relaxed),
        4,
        "workers 0 and 1 (4 sessions) must be dropped on worker 2 startup error"
    );
}

#[derive(Debug, PartialEq)]
enum JsonValue {
    Null,
    Bool(bool),
    Number(f64),
    String(String),
    Array(Vec<JsonValue>),
    Object(std::collections::BTreeMap<String, JsonValue>),
}

impl JsonValue {
    fn as_object(&self) -> &std::collections::BTreeMap<String, JsonValue> {
        match self {
            Self::Object(m) => m,
            other => panic!("expected JSON object, got {other:?}"),
        }
    }

    fn as_array(&self) -> &[JsonValue] {
        match self {
            Self::Array(a) => a,
            other => panic!("expected JSON array, got {other:?}"),
        }
    }

    fn as_str(&self) -> &str {
        match self {
            Self::String(s) => s,
            other => panic!("expected JSON string, got {other:?}"),
        }
    }

    fn as_f64(&self) -> f64 {
        match self {
            Self::Number(n) => *n,
            other => panic!("expected JSON number, got {other:?}"),
        }
    }

    fn as_bool(&self) -> bool {
        match self {
            Self::Bool(b) => *b,
            other => panic!("expected JSON bool, got {other:?}"),
        }
    }

    fn get(&self, key: &str) -> &JsonValue {
        self.as_object()
            .get(key)
            .unwrap_or_else(|| panic!("missing JSON key '{key}' in {self:?}"))
    }
}

/// Minimal strict RFC 8259 JSON parser used solely to verify Pure-Rust JSON output in tests.
fn parse_json_strict(input: &str) -> Result<JsonValue, String> {
    struct Parser<'a> {
        bytes: &'a [u8],
        pos: usize,
    }

    impl<'a> Parser<'a> {
        fn skip_ws(&mut self) {
            while self.pos < self.bytes.len()
                && matches!(self.bytes[self.pos], b' ' | b'\t' | b'\r' | b'\n')
            {
                self.pos += 1;
            }
        }

        fn peek(&self) -> Option<u8> {
            self.bytes.get(self.pos).copied()
        }

        fn parse_value(&mut self) -> Result<JsonValue, String> {
            self.skip_ws();
            match self.peek() {
                Some(b'{') => self.parse_object(),
                Some(b'[') => self.parse_array(),
                Some(b'"') => self.parse_string().map(JsonValue::String),
                Some(b't') => self.parse_literal(b"true", JsonValue::Bool(true)),
                Some(b'f') => self.parse_literal(b"false", JsonValue::Bool(false)),
                Some(b'n') => self.parse_literal(b"null", JsonValue::Null),
                Some(b'-' | b'0'..=b'9') => self.parse_number(),
                other => Err(format!("unexpected byte {other:?} at offset {}", self.pos)),
            }
        }

        fn parse_literal(&mut self, lit: &[u8], val: JsonValue) -> Result<JsonValue, String> {
            if self.bytes[self.pos..].starts_with(lit) {
                self.pos += lit.len();
                Ok(val)
            } else {
                Err(format!("invalid literal at offset {}", self.pos))
            }
        }

        fn parse_string(&mut self) -> Result<String, String> {
            if self.peek() != Some(b'"') {
                return Err(format!("expected '\"' at offset {}", self.pos));
            }
            self.pos += 1;
            let mut out = String::new();
            while self.pos < self.bytes.len() {
                let b = self.bytes[self.pos];
                if b == b'"' {
                    self.pos += 1;
                    return Ok(out);
                }
                if b < 0x20 {
                    return Err(format!(
                        "unescaped control byte 0x{b:02x} in JSON string at offset {}",
                        self.pos
                    ));
                }
                if b == b'\\' {
                    self.pos += 1;
                    let esc = self
                        .peek()
                        .ok_or_else(|| "unterminated escape in JSON string".to_string())?;
                    self.pos += 1;
                    match esc {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\x08'),
                        b'f' => out.push('\x0c'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            if self.pos + 4 > self.bytes.len() {
                                return Err("truncated \\uXXXX escape".to_string());
                            }
                            let hex = std::str::from_utf8(&self.bytes[self.pos..self.pos + 4])
                                .map_err(|_| "non-utf8 \\u escape".to_string())?;
                            let code = u32::from_str_radix(hex, 16)
                                .map_err(|_| format!("invalid \\u escape '{hex}'"))?;
                            self.pos += 4;
                            let ch = char::from_u32(code)
                                .ok_or_else(|| format!("invalid unicode scalar {code:#x}"))?;
                            out.push(ch);
                        }
                        other => return Err(format!("invalid escape '\\{}'", other as char)),
                    }
                } else {
                    let s = std::str::from_utf8(&self.bytes[self.pos..])
                        .map_err(|_| "invalid UTF-8 in JSON string".to_string())?;
                    let ch = s.chars().next().unwrap();
                    out.push(ch);
                    self.pos += ch.len_utf8();
                }
            }
            Err("unterminated JSON string".to_string())
        }

        fn parse_number(&mut self) -> Result<JsonValue, String> {
            let start = self.pos;
            if self.peek() == Some(b'-') {
                self.pos += 1;
            }
            match self.peek() {
                Some(b'0') => self.pos += 1,
                Some(b'1'..=b'9') => {
                    while matches!(self.peek(), Some(b'0'..=b'9')) {
                        self.pos += 1;
                    }
                }
                _ => return Err(format!("invalid number at offset {start}")),
            }
            if self.peek() == Some(b'.') {
                self.pos += 1;
                if !matches!(self.peek(), Some(b'0'..=b'9')) {
                    return Err(format!("missing fractional digits at offset {}", self.pos));
                }
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
            }
            if matches!(self.peek(), Some(b'e' | b'E')) {
                self.pos += 1;
                if matches!(self.peek(), Some(b'+' | b'-')) {
                    self.pos += 1;
                }
                if !matches!(self.peek(), Some(b'0'..=b'9')) {
                    return Err(format!("missing exponent digits at offset {}", self.pos));
                }
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
            }
            let slice = std::str::from_utf8(&self.bytes[start..self.pos])
                .map_err(|_| "invalid utf8 number".to_string())?;
            let n = slice
                .parse::<f64>()
                .map_err(|e| format!("invalid f64 '{slice}': {e}"))?;
            if !n.is_finite() {
                return Err(format!("non-finite number '{slice}'"));
            }
            Ok(JsonValue::Number(n))
        }

        fn parse_array(&mut self) -> Result<JsonValue, String> {
            self.pos += 1;
            let mut items = Vec::new();
            self.skip_ws();
            if self.peek() == Some(b']') {
                self.pos += 1;
                return Ok(JsonValue::Array(items));
            }
            loop {
                items.push(self.parse_value()?);
                self.skip_ws();
                match self.peek() {
                    Some(b',') => self.pos += 1,
                    Some(b']') => {
                        self.pos += 1;
                        return Ok(JsonValue::Array(items));
                    }
                    other => {
                        return Err(format!(
                            "expected ',' or ']' in array at offset {}, got {other:?}",
                            self.pos
                        ));
                    }
                }
            }
        }

        fn parse_object(&mut self) -> Result<JsonValue, String> {
            self.pos += 1;
            let mut map = std::collections::BTreeMap::new();
            self.skip_ws();
            if self.peek() == Some(b'}') {
                self.pos += 1;
                return Ok(JsonValue::Object(map));
            }
            loop {
                self.skip_ws();
                let key = self.parse_string()?;
                self.skip_ws();
                if self.peek() != Some(b':') {
                    return Err(format!("expected ':' at offset {}", self.pos));
                }
                self.pos += 1;
                let val = self.parse_value()?;
                map.insert(key, val);
                self.skip_ws();
                match self.peek() {
                    Some(b',') => self.pos += 1,
                    Some(b'}') => {
                        self.pos += 1;
                        return Ok(JsonValue::Object(map));
                    }
                    other => {
                        return Err(format!(
                            "expected ',' or '}}' in object at offset {}, got {other:?}",
                            self.pos
                        ));
                    }
                }
            }
        }
    }

    let mut p = Parser {
        bytes: input.as_bytes(),
        pos: 0,
    };
    let val = p.parse_value()?;
    p.skip_ws();
    if p.pos != p.bytes.len() {
        return Err(format!(
            "trailing bytes after JSON value at offset {}",
            p.pos
        ));
    }
    Ok(val)
}

#[test]
fn human_summary_includes_pair_breakdown_sprt_verdict_and_terminations() {
    let mut cfg = base_test_config(SearchControl::Depth { depth: 1 }, 0, 2, 20);
    cfg.seed = 99;
    cfg.concurrency = 4;
    cfg.min_games = 10;
    cfg.elo0 = 0.0;
    cfg.elo1 = 50.0;

    let mut base = RepeatingMockSession::new(RepeatingPolicy::AlwaysResign);
    let mut test = RepeatingMockSession::new(RepeatingPolicy::LegalTwoPly);
    let summary = run_match_with_sessions(&cfg, &mut base, &mut test).unwrap();
    let rendered = format_summary(&cfg, &summary);

    for expected in [
        "seed=99",
        "Concurrency=4",
        "Test Engine W/L/D:",
        "Pair Breakdown",
        "WW=",
        "WD=",
        "WL+DD=",
        "LD=",
        "LL=",
        "WinRate:",
        "Est. Elo:",
        "SPRT Verdict",
        "status=pass",
        "accepted=true",
        "LLR=",
        "Terminations",
        "Engine Faults",
    ] {
        assert!(
            rendered.contains(expected),
            "human summary missing '{expected}':\n{rendered}"
        );
    }

    // Disabled SPRT summary
    let mut cfg_no_sprt = cfg.clone();
    cfg_no_sprt.max_pairs = 2;
    cfg_no_sprt.no_sprt = true;
    let mut b2 = RepeatingMockSession::new(RepeatingPolicy::AlwaysResign);
    let mut t2 = RepeatingMockSession::new(RepeatingPolicy::AlwaysResign);
    let sum_ns = run_match_with_sessions(&cfg_no_sprt, &mut b2, &mut t2).unwrap();
    let rendered_ns = format_summary(&cfg_no_sprt, &sum_ns);
    assert!(
        rendered_ns.contains("status=disabled") && rendered_ns.contains("accepted=false"),
        "disabled SPRT summary must report status=disabled accepted=false:\n{rendered_ns}"
    );
}

#[test]
fn summary_json_escapes_special_chars_handles_non_finite_floats_and_writes_atomically() {
    let mut cfg = base_test_config(SearchControl::Depth { depth: 2 }, 6, 320, 10);
    cfg.base_path = "engines/\"base\"\\bin\t1".to_string();
    cfg.new_path = "engines/new_将棋\nline".to_string();

    let tricky_detail = "bad \"line\" \\ \x08\x0c\r\n\t\x00\x1f 将棋";
    let fault = FaultRecord {
        pair_index: 3,
        game_in_pair: 2,
        opening_seed: 12345,
        engine: EngineSide::Test,
        side_to_move: Color::White,
        reason: TerminationReason::ProtocolError,
        detail: tricky_detail.to_string(),
        ply: 7,
        sfen: "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL w - 1".to_string(),
        position_cmd: "position startpos moves 7g7f".to_string(),
        go_cmd: "go depth 2".to_string(),
        stderr_tail: vec!["err \"1\" \\ \x01\x02".to_string()],
    };

    let summary = UsiMatchSummary {
        pairs_completed: 6,
        total_games: 12,
        wins: 5,
        losses: 3,
        draws: 4,
        pairs: PairBreakdown {
            ww: 1,
            wd: 2,
            wl: 1,
            dd: 1,
            ld: 0,
            ll: 1,
        },
        sprt: SprtSummary {
            enabled: true,
            mode: SprtMode::Pentanomial,
            status: Some(SprtStatus::Continue),
            llr: Some(f64::NAN),
            lower_bound: Some(f64::NEG_INFINITY),
            upper_bound: Some(f64::INFINITY),
            evaluated_games: 12,
            evaluated_pairs: 6,
            min_games: 60,
            accepted: false,
            elo0: -10.0,
            elo1: 0.0,
            alpha: 0.05,
            beta: 0.05,
        },
        stopped_early: false,
        fault_limit_reached: false,
        terminations: Default::default(),
        total_faults: 25,
        faults: vec![fault],
        games: Vec::new(),
    };

    let raw_json = serialize_summary_json(&cfg, &summary);
    let parsed = parse_json_strict(&raw_json).unwrap_or_else(|e| {
        panic!("serialized JSON failed strict RFC 8259 parse: {e}\n{raw_json}")
    });

    // Escaped strings round-trip faithfully
    assert_eq!(
        parsed.get("config").get("base_path").as_str(),
        cfg.base_path
    );
    assert_eq!(parsed.get("config").get("new_path").as_str(), cfg.new_path);

    // Non-finite floats serialized as JSON null
    let sprt_obj = parsed.get("sprt");
    assert_eq!(sprt_obj.get("llr"), &JsonValue::Null);
    assert_eq!(sprt_obj.get("lower_bound"), &JsonValue::Null);
    assert_eq!(sprt_obj.get("upper_bound"), &JsonValue::Null);
    assert!(!sprt_obj.get("accepted").as_bool());
    assert_eq!(sprt_obj.get("status").as_str(), "continue");
    assert_eq!(sprt_obj.get("elo0").as_f64(), -10.0);
    assert_eq!(sprt_obj.get("elo1").as_f64(), 0.0);

    // Pair breakdown & results
    let pb = parsed.get("pair_breakdown");
    assert_eq!(pb.get("ww").as_f64() as usize, 1);
    assert_eq!(pb.get("wd").as_f64() as usize, 2);
    assert_eq!(pb.get("wl").as_f64() as usize, 1);
    assert_eq!(pb.get("dd").as_f64() as usize, 1);
    assert_eq!(pb.get("ld").as_f64() as usize, 0);
    assert_eq!(pb.get("ll").as_f64() as usize, 1);
    assert_eq!(pb.get("wl_plus_dd").as_f64() as usize, 2);

    // Top-level total_faults & faults array with escaped special chars
    assert_eq!(parsed.get("total_faults").as_f64() as usize, 25);
    let faults_arr = parsed.get("faults").as_array();
    assert_eq!(faults_arr.len(), 1);
    let rec0 = &faults_arr[0];
    assert_eq!(rec0.get("detail").as_str(), tricky_detail);
    assert_eq!(
        rec0.get("stderr_tail").as_array()[0].as_str(),
        "err \"1\" \\ \x01\x02"
    );

    // Atomic write to nested non-existent directory + overwrite + zero leftover .tmp files
    let dir = TestTempDir::new("usi_match_atomic_json");
    let nested = dir.path().join("deep/nested/summary.json");
    write_summary_json_atomic(nested.to_str().unwrap(), &cfg, &summary)
        .expect("atomic write to nested path must succeed");
    let disk_json = fs::read_to_string(&nested).expect("written JSON must be readable");
    parse_json_strict(&disk_json).expect("JSON read from disk must parse strictly");
    let entries: Vec<_> = fs::read_dir(nested.parent().unwrap())
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    assert_eq!(entries, vec!["summary.json".to_string()]);

    // Unwritable path 1: target is an existing directory -> Err + no temp files left
    let existing_dir = dir.path().join("as_dir");
    fs::create_dir_all(&existing_dir).unwrap();
    assert!(write_summary_json_atomic(existing_dir.to_str().unwrap(), &cfg, &summary).is_err());
    let dir_entries: Vec<_> = fs::read_dir(dir.path())
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    assert!(
        !dir_entries.iter().any(|n| n.contains(".tmp")),
        "no temp files may remain after directory-target error: {dir_entries:?}"
    );

    // Unwritable path 2: parent component is a regular file -> Err + no temp files left
    let blocker = dir.path().join("blocker_file");
    fs::write(&blocker, b"not a dir").unwrap();
    let impossible = blocker.join("summary.json");
    assert!(write_summary_json_atomic(impossible.to_str().unwrap(), &cfg, &summary).is_err());
    let after_entries: Vec<_> = fs::read_dir(dir.path())
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    assert!(
        !after_entries.iter().any(|n| n.contains(".tmp")),
        "no temp files may remain after unwritable-parent error: {after_entries:?}"
    );
}

#[test]
fn cli_binary_e2e_parallel_match_writes_valid_bare_and_nested_summary_json() {
    let bin = env!("CARGO_BIN_EXE_tabula-shogi");
    let dir = TestTempDir::new("usi_match_parallel_e2e");

    // 1. Bare relative --summary-json with --concurrency 2 and --no-sprt
    let out_bare = Command::new(bin)
        .current_dir(dir.path())
        .args([
            "usi-match",
            "--base",
            bin,
            "--new",
            bin,
            "--concurrency",
            "2",
            "--depth",
            "1",
            "--opening",
            "4",
            "--seed",
            "5",
            "--max-plies",
            "8",
            "--max-pairs",
            "4",
            "--no-sprt",
            "--summary-json",
            "summary.json",
        ])
        .output()
        .expect("failed to execute parallel usi-match with bare --summary-json");
    let stdout = String::from_utf8_lossy(&out_bare.stdout);
    let stderr = String::from_utf8_lossy(&out_bare.stderr);
    assert!(
        out_bare.status.success(),
        "parallel usi-match must exit 0:\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
    assert!(
        stdout.contains("[USI-MATCH] pairs="),
        "stdout should emit progress lines:\n{stdout}"
    );
    assert!(
        stdout.contains("Pairs / Games   : 4 pairs (8 games)")
            && stdout.contains("Concurrency=2")
            && stdout.contains("seed=5")
            && stdout.contains("Pair Breakdown")
            && stdout.contains("SPRT Verdict    : status=disabled accepted=false"),
        "stdout missing required summary fields:\n{stdout}"
    );

    let bare_path = dir.path().join("summary.json");
    let bare_json = fs::read_to_string(&bare_path).expect("bare summary.json must exist");
    let parsed = parse_json_strict(&bare_json)
        .unwrap_or_else(|e| panic!("bare summary.json invalid: {e}\n{bare_json}"));
    assert_eq!(
        parsed.get("results").get("pairs_completed").as_f64() as usize,
        4
    );
    assert_eq!(
        parsed.get("results").get("total_games").as_f64() as usize,
        8
    );
    let w = parsed.get("results").get("wins").as_f64() as usize;
    let l = parsed.get("results").get("losses").as_f64() as usize;
    let d = parsed.get("results").get("draws").as_f64() as usize;
    let pb = parsed.get("pair_breakdown");
    let ww = pb.get("ww").as_f64() as usize;
    let wd = pb.get("wd").as_f64() as usize;
    let wl = pb.get("wl").as_f64() as usize;
    let dd = pb.get("dd").as_f64() as usize;
    let ld = pb.get("ld").as_f64() as usize;
    let ll = pb.get("ll").as_f64() as usize;
    assert_eq!(ww + wd + wl + dd + ld + ll, 4);
    assert_eq!(2 * ww + wd + wl, w);
    assert_eq!(2 * ll + ld + wl, l);
    assert_eq!(wd + 2 * dd + ld, d);
    assert_eq!(pb.get("wl_plus_dd").as_f64() as usize, wl + dd);
    assert!(!parsed.get("sprt").get("enabled").as_bool());
    assert_eq!(parsed.get("sprt").get("status").as_str(), "disabled");
    assert!(!parsed.get("sprt").get("accepted").as_bool());
    assert_eq!(parsed.get("total_faults").as_f64() as usize, 0);
    assert!(parsed.get("faults").as_array().is_empty());

    let bare_entries: Vec<_> = fs::read_dir(dir.path())
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    assert_eq!(bare_entries, vec!["summary.json".to_string()]);

    // 2. Nested --summary-json with --concurrency 4 and non-regression bounds (Continue -> exit 0)
    let nested_rel = "nested/out/report.json";
    let out_nested = Command::new(bin)
        .current_dir(dir.path())
        .args([
            "usi-match",
            "--base",
            bin,
            "--new",
            bin,
            "--concurrency",
            "4",
            "--depth",
            "1",
            "--opening",
            "4",
            "--seed",
            "9",
            "--max-plies",
            "6",
            "--max-pairs",
            "4",
            "--min-games",
            "20",
            "--elo0",
            "-10.0",
            "--elo1",
            "0.0",
            "--summary-json",
            nested_rel,
        ])
        .output()
        .expect("failed to execute parallel usi-match with nested --summary-json");
    assert!(
        out_nested.status.success(),
        "Continue SPRT run must still exit 0:\nstderr:\n{}",
        String::from_utf8_lossy(&out_nested.stderr)
    );
    let nested_json =
        fs::read_to_string(dir.path().join(nested_rel)).expect("nested summary JSON must exist");
    let parsed_nested = parse_json_strict(&nested_json).expect("nested JSON must parse strictly");
    assert_eq!(parsed_nested.get("sprt").get("status").as_str(), "continue");
    assert!(!parsed_nested.get("sprt").get("accepted").as_bool());
    assert_eq!(parsed_nested.get("sprt").get("elo0").as_f64(), -10.0);
    assert_eq!(parsed_nested.get("sprt").get("elo1").as_f64(), 0.0);
    assert_eq!(
        parsed_nested.get("results").get("pairs_completed").as_f64() as usize,
        4
    );
}

#[cfg(unix)]
#[test]
fn cli_e2e_exit_code_zero_on_sprt_pass_and_fail_fault_json_and_nonzero_on_unwritable_json() {
    let bin = env!("CARGO_BIN_EXE_tabula-shogi");
    let dir = TestTempDir::new("usi_match_cli_sprt_json_e2e");

    let resign_sh = dir.path().join("resign.sh");
    write_executable_script(
        &resign_sh,
        r#"#!/bin/sh
while IFS= read -r line; do
  case "$line" in
    usi) echo "usiok" ;;
    isready) echo "readyok" ;;
    go*) echo "bestmove resign" ;;
    quit) exit 0 ;;
  esac
done
"#,
    );

    let legal_sh = dir.path().join("legal.sh");
    write_executable_script(
        &legal_sh,
        r#"#!/bin/sh
has_moves=0
while IFS= read -r line; do
  case "$line" in
    usi) echo "usiok" ;;
    isready) echo "readyok" ;;
    position*moves*) has_moves=1 ;;
    position*) has_moves=0 ;;
    go*)
      if [ "$has_moves" -eq 1 ]; then
        echo "bestmove 3c3d"
      else
        echo "bestmove 7g7f"
      fi
      ;;
    quit) exit 0 ;;
  esac
done
"#,
    );

    // 1. SPRT Fail early stop -> accepted=false, exit code MUST still be 0
    let fail_json_path = dir.path().join("fail_summary.json");
    let out_fail = Command::new(bin)
        .args([
            "usi-match",
            "--base",
            legal_sh.to_str().unwrap(),
            "--new",
            resign_sh.to_str().unwrap(),
            "--concurrency",
            "2",
            "--depth",
            "1",
            "--opening",
            "0",
            "--max-plies",
            "2",
            "--max-pairs",
            "40",
            "--min-games",
            "8",
            "--elo0",
            "0.0",
            "--elo1",
            "50.0",
            "--summary-json",
            fail_json_path.to_str().unwrap(),
        ])
        .output()
        .expect("failed to execute SPRT Fail E2E");
    assert!(
        out_fail.status.success(),
        "SPRT Fail completion must exit 0:\nstderr:\n{}",
        String::from_utf8_lossy(&out_fail.stderr)
    );
    let fail_parsed =
        parse_json_strict(&fs::read_to_string(&fail_json_path).unwrap()).expect("valid JSON");
    assert_eq!(fail_parsed.get("sprt").get("status").as_str(), "fail");
    assert!(!fail_parsed.get("sprt").get("accepted").as_bool());
    assert!(fail_parsed.get("results").get("stopped_early").as_bool());
    assert!(
        (fail_parsed.get("results").get("pairs_completed").as_f64() as usize) < 40,
        "SPRT Fail must stop before max_pairs=40"
    );

    // 2. SPRT Pass early stop -> accepted=true, exit code 0
    let pass_json_path = dir.path().join("pass_summary.json");
    let out_pass = Command::new(bin)
        .args([
            "usi-match",
            "--base",
            resign_sh.to_str().unwrap(),
            "--new",
            legal_sh.to_str().unwrap(),
            "--concurrency",
            "2",
            "--depth",
            "1",
            "--opening",
            "0",
            "--max-plies",
            "2",
            "--max-pairs",
            "40",
            "--min-games",
            "8",
            "--elo0",
            "0.0",
            "--elo1",
            "50.0",
            "--summary-json",
            pass_json_path.to_str().unwrap(),
        ])
        .output()
        .expect("failed to execute SPRT Pass E2E");
    assert!(out_pass.status.success(), "SPRT Pass must exit 0");
    let pass_parsed =
        parse_json_strict(&fs::read_to_string(&pass_json_path).unwrap()).expect("valid JSON");
    assert_eq!(pass_parsed.get("sprt").get("status").as_str(), "pass");
    assert!(pass_parsed.get("sprt").get("accepted").as_bool());
    assert!(pass_parsed.get("results").get("stopped_early").as_bool());

    // 3. Crashing engine -> fault diagnostic recorded inside --summary-json
    let marker = dir.path().join("crash_marker.flag");
    let crash_sh = dir.path().join("crash_once.sh");
    write_executable_script(
        &crash_sh,
        &format!(
            r#"#!/bin/sh
while IFS= read -r line; do
  case "$line" in
    usi) echo "usiok" ;;
    isready) echo "readyok" ;;
    go*)
      if [ ! -f "{marker}" ]; then
        : > "{marker}"
        echo "JSON_CRASH_STDERR_MARKER" >&2
        exit 9
      fi
      echo "bestmove resign"
      ;;
    quit) exit 0 ;;
  esac
done
"#,
            marker = marker.display()
        ),
    );
    let fault_json_path = dir.path().join("fault_summary.json");
    let out_fault = Command::new(bin)
        .args([
            "usi-match",
            "--base",
            resign_sh.to_str().unwrap(),
            "--new",
            crash_sh.to_str().unwrap(),
            "--concurrency",
            "1",
            "--depth",
            "1",
            "--opening",
            "0",
            "--max-pairs",
            "1",
            "--no-sprt",
            "--summary-json",
            fault_json_path.to_str().unwrap(),
        ])
        .output()
        .expect("failed to execute fault JSON E2E");
    assert!(out_fault.status.success());
    let fault_parsed =
        parse_json_strict(&fs::read_to_string(&fault_json_path).unwrap()).expect("valid JSON");
    assert_eq!(fault_parsed.get("total_faults").as_f64() as usize, 1);
    let rec0 = &fault_parsed.get("faults").as_array()[0];
    assert_eq!(rec0.get("engine").as_str(), "test");
    assert_eq!(rec0.get("reason").as_str(), "crash");
    assert_eq!(rec0.get("go_cmd").as_str(), "go depth 1");
    assert!(
        rec0.get("stderr_tail")
            .as_array()
            .iter()
            .any(|v| v.as_str().contains("JSON_CRASH_STDERR_MARKER")),
        "JSON fault record must preserve stderr_tail: {rec0:?}"
    );

    // 4. Unwritable --summary-json target (regular file used as parent dir) -> non-zero exit + no .tmp files
    let blocker = dir.path().join("not_a_dir");
    fs::write(&blocker, b"file").unwrap();
    let bad_json = blocker.join("summary.json");
    let out_bad = Command::new(bin)
        .args([
            "usi-match",
            "--base",
            resign_sh.to_str().unwrap(),
            "--new",
            resign_sh.to_str().unwrap(),
            "--concurrency",
            "1",
            "--depth",
            "1",
            "--opening",
            "0",
            "--max-pairs",
            "1",
            "--no-sprt",
            "--summary-json",
            bad_json.to_str().unwrap(),
        ])
        .output()
        .expect("failed to execute unwritable --summary-json case");
    assert!(
        !out_bad.status.success(),
        "unwritable --summary-json must exit non-zero"
    );
    assert!(!out_bad.stderr.is_empty());
    let leftovers: Vec<_> = fs::read_dir(dir.path())
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .filter(|n| n.contains(".tmp"))
        .collect();
    assert!(
        leftovers.is_empty(),
        "no temp files may remain after CLI JSON write error: {leftovers:?}"
    );
}

#[cfg(unix)]
#[test]
fn summary_json_validation_fails_closed_on_broken_symlinks_and_invalid_parents() {
    use std::os::unix::fs::symlink;

    let bin = env!("CARGO_BIN_EXE_tabula-shogi");
    let dir = TestTempDir::new("usi_match_json_broken_symlink");

    // 1. Broken symlink as --summary-json target
    let broken_target = dir.path().join("broken_summary.json");
    symlink(dir.path().join("does_not_exist.json"), &broken_target).unwrap();

    let UsiMatchCliAction::Run(cfg_broken) = parse_usi_match_args(&args(&[
        "--base",
        bin,
        "--new",
        bin,
        "--summary-json",
        broken_target.to_str().unwrap(),
    ]))
    .unwrap() else {
        panic!("expected Run");
    };
    assert!(
        validate_config_preflight(&cfg_broken).is_err(),
        "preflight must fail closed on broken symlink --summary-json"
    );

    let dummy_summary = UsiMatchSummary {
        pairs_completed: 0,
        total_games: 0,
        wins: 0,
        losses: 0,
        draws: 0,
        pairs: PairBreakdown::default(),
        sprt: SprtSummary {
            enabled: false,
            mode: SprtMode::Pentanomial,
            status: None,
            llr: None,
            lower_bound: None,
            upper_bound: None,
            evaluated_games: 0,
            evaluated_pairs: 0,
            min_games: 60,
            accepted: false,
            elo0: 0.0,
            elo1: 15.0,
            alpha: 0.05,
            beta: 0.05,
        },
        stopped_early: false,
        fault_limit_reached: false,
        terminations: Default::default(),
        total_faults: 0,
        faults: Vec::new(),
        games: Vec::new(),
    };
    assert!(
        write_summary_json_atomic(broken_target.to_str().unwrap(), &cfg_broken, &dummy_summary)
            .is_err(),
        "write_summary_json_atomic must fail closed on broken symlink"
    );

    // CLI binary must fail closed in preflight with non-zero exit
    let out_broken = Command::new(bin)
        .args([
            "usi-match",
            "--base",
            bin,
            "--new",
            bin,
            "--depth",
            "1",
            "--max-pairs",
            "1",
            "--no-sprt",
            "--summary-json",
            broken_target.to_str().unwrap(),
        ])
        .output()
        .expect("failed to run usi-match with broken symlink --summary-json");
    assert!(
        !out_broken.status.success(),
        "CLI must exit non-zero for broken symlink --summary-json"
    );
    assert!(
        !out_broken.stderr.is_empty(),
        "CLI must print fail-closed diagnostic to stderr"
    );

    // 2. Symlink resolving to an existing directory
    let real_dir = dir.path().join("real_dir");
    fs::create_dir_all(&real_dir).unwrap();
    let dir_link = dir.path().join("dir_link.json");
    symlink(&real_dir, &dir_link).unwrap();
    let UsiMatchCliAction::Run(cfg_dir_link) = parse_usi_match_args(&args(&[
        "--base",
        bin,
        "--new",
        bin,
        "--summary-json",
        dir_link.to_str().unwrap(),
    ]))
    .unwrap() else {
        panic!("expected Run");
    };
    assert!(
        validate_config_preflight(&cfg_dir_link).is_err(),
        "preflight must fail closed on symlink to directory"
    );
    assert!(
        write_summary_json_atomic(dir_link.to_str().unwrap(), &cfg_dir_link, &dummy_summary)
            .is_err(),
        "write_summary_json_atomic must fail closed on symlink to directory"
    );

    // 3. Broken symlink as parent directory (<broken_parent>/summary.json)
    let broken_parent = dir.path().join("broken_parent_dir");
    symlink(dir.path().join("missing_dir_target"), &broken_parent).unwrap();
    let under_broken_parent = broken_parent.join("summary.json");
    let UsiMatchCliAction::Run(cfg_broken_parent) = parse_usi_match_args(&args(&[
        "--base",
        bin,
        "--new",
        bin,
        "--summary-json",
        under_broken_parent.to_str().unwrap(),
    ]))
    .unwrap() else {
        panic!("expected Run");
    };
    assert!(
        validate_config_preflight(&cfg_broken_parent).is_err(),
        "preflight must fail closed on broken parent symlink"
    );
    assert!(
        write_summary_json_atomic(
            under_broken_parent.to_str().unwrap(),
            &cfg_broken_parent,
            &dummy_summary,
        )
        .is_err(),
        "write_summary_json_atomic must fail closed on broken parent symlink"
    );

    // 4. Regular file used as parent directory (<file>/summary.json) fails closed in preflight too
    let file_parent = dir.path().join("regular_file_parent");
    fs::write(&file_parent, b"not a directory").unwrap();
    let under_file_parent = file_parent.join("summary.json");
    let UsiMatchCliAction::Run(cfg_file_parent) = parse_usi_match_args(&args(&[
        "--base",
        bin,
        "--new",
        bin,
        "--summary-json",
        under_file_parent.to_str().unwrap(),
    ]))
    .unwrap() else {
        panic!("expected Run");
    };
    assert!(
        validate_config_preflight(&cfg_file_parent).is_err(),
        "preflight must fail closed when parent is a regular file"
    );
    assert!(
        write_summary_json_atomic(
            under_file_parent.to_str().unwrap(),
            &cfg_file_parent,
            &dummy_summary,
        )
        .is_err(),
        "write_summary_json_atomic must fail closed when parent is a regular file"
    );
}

#[cfg(unix)]
#[test]
fn cli_handshake_fault_diagnostics_populate_stderr_section_cleanly_without_duplication() {
    let bin = env!("CARGO_BIN_EXE_tabula-shogi");
    let dir = TestTempDir::new("usi_match_handshake_diag");

    let healthy_sh = dir.path().join("healthy.sh");
    write_executable_script(
        &healthy_sh,
        r#"#!/bin/sh
while IFS= read -r line; do
  case "$line" in
    usi) echo "usiok" ;;
    isready) echo "readyok" ;;
    go*) echo "bestmove resign" ;;
    quit) exit 0 ;;
  esac
done
"#,
    );

    // 1. Startup handshake failure with child stderr
    let fail_startup_sh = dir.path().join("fail_startup.sh");
    write_executable_script(
        &fail_startup_sh,
        r#"#!/bin/sh
echo "STARTUP_STDERR_LINE_1" >&2
echo "STARTUP_STDERR_LINE_2" >&2
exit 13
"#,
    );

    let out_startup = Command::new(bin)
        .args([
            "usi-match",
            "--base",
            healthy_sh.to_str().unwrap(),
            "--new",
            fail_startup_sh.to_str().unwrap(),
            "--concurrency",
            "1",
            "--depth",
            "1",
            "--opening",
            "0",
            "--max-pairs",
            "1",
            "--no-sprt",
            "--watchdog-sec",
            "5",
        ])
        .output()
        .expect("failed to execute startup-failure usi-match");
    assert!(
        !out_startup.status.success(),
        "startup handshake failure must exit non-zero"
    );
    let startup_stderr = String::from_utf8_lossy(&out_startup.stderr);
    assert!(
        startup_stderr.contains("[USI-MATCH FAULT] phase=startup_handshake engine=test"),
        "missing startup_handshake fault header:\n{startup_stderr}"
    );
    assert!(
        !startup_stderr.contains("stderr   : (empty)"),
        "startup_handshake diagnostic must not report (empty) stderr when child wrote stderr:\n{startup_stderr}"
    );
    assert!(
        startup_stderr
            .contains("  stderr   :\n    STARTUP_STDERR_LINE_1\n    STARTUP_STDERR_LINE_2\n"),
        "startup_handshake diagnostic must populate stderr section cleanly:\n{startup_stderr}"
    );
    let startup_detail_line = startup_stderr
        .lines()
        .find(|l| l.starts_with("  detail   :"))
        .expect("startup diagnostic must contain detail line");
    assert!(
        !startup_detail_line.contains("STARTUP_STDERR_LINE_1")
            && !startup_detail_line.contains("stderr tail"),
        "startup detail line must not duplicate child stderr: '{startup_detail_line}'"
    );

    // 2. Restart handshake failure with child stderr (crashes on first go, fails usi on restart)
    let marker = dir.path().join("restarted_once.flag");
    let fail_restart_sh = dir.path().join("fail_restart.sh");
    write_executable_script(
        &fail_restart_sh,
        &format!(
            r#"#!/bin/sh
if [ -f "{marker}" ]; then
  echo "RESTART_STDERR_LINE_1" >&2
  exit 17
fi
while IFS= read -r line; do
  case "$line" in
    usi) echo "usiok" ;;
    isready) echo "readyok" ;;
    go*)
      : > "{marker}"
      echo "FIRST_CRASH_STDERR" >&2
      exit 9
      ;;
    quit) exit 0 ;;
  esac
done
"#,
            marker = marker.display()
        ),
    );

    let out_restart = Command::new(bin)
        .args([
            "usi-match",
            "--base",
            healthy_sh.to_str().unwrap(),
            "--new",
            fail_restart_sh.to_str().unwrap(),
            "--concurrency",
            "1",
            "--depth",
            "1",
            "--opening",
            "0",
            "--max-pairs",
            "1",
            "--no-sprt",
            "--watchdog-sec",
            "5",
        ])
        .output()
        .expect("failed to execute restart-failure usi-match");
    assert!(
        !out_restart.status.success(),
        "restart handshake failure must exit non-zero"
    );
    let restart_stderr = String::from_utf8_lossy(&out_restart.stderr);
    let (_, restart_block) = restart_stderr
        .split_once("[USI-MATCH FAULT] phase=restart_handshake engine=test")
        .unwrap_or_else(|| panic!("missing restart_handshake fault header:\n{restart_stderr}"));
    assert!(
        !restart_block.contains("stderr   : (empty)"),
        "restart_handshake diagnostic must not report (empty) stderr:\n{restart_block}"
    );
    assert!(
        restart_block.contains("  stderr   :\n    RESTART_STDERR_LINE_1\n"),
        "restart_handshake diagnostic must populate stderr section cleanly:\n{restart_block}"
    );
    let restart_detail_line = restart_block
        .lines()
        .find(|l| l.starts_with("  detail   :"))
        .expect("restart diagnostic must contain detail line");
    assert!(
        !restart_detail_line.contains("RESTART_STDERR_LINE_1")
            && !restart_detail_line.contains("stderr tail"),
        "restart detail line must not duplicate child stderr: '{restart_detail_line}'"
    );
}

#[test]
fn max_faults_cli_and_fail_closed_early_stop_preserve_reproducible_diagnostics() {
    // 1. CLI parsing & help documentation (fail-closed on 0 / invalid values)
    assert!(
        tabula_shogi::arena::usi_match::help_text().contains("--max-faults"),
        "help_text must document --max-faults"
    );
    let parsed_default = parse_usi_match_args(&args(&["--base", "b", "--new", "n"])).unwrap();
    let UsiMatchCliAction::Run(cfg_default) = parsed_default else {
        panic!("expected Run");
    };
    assert_eq!(cfg_default.max_faults, None);

    let parsed_set =
        parse_usi_match_args(&args(&["--base", "b", "--new", "n", "--max-faults", "2"])).unwrap();
    let UsiMatchCliAction::Run(cfg_set) = parsed_set else {
        panic!("expected Run");
    };
    assert_eq!(cfg_set.max_faults, Some(2));

    let parsed_inline =
        parse_usi_match_args(&args(&["--base", "b", "--new", "n", "--max-faults=1"])).unwrap();
    let UsiMatchCliAction::Run(cfg_inline) = parsed_inline else {
        panic!("expected Run");
    };
    assert_eq!(cfg_inline.max_faults, Some(1));

    assert!(
        parse_usi_match_args(&args(&["--base", "b", "--new", "n", "--max-faults", "0"])).is_err()
    );
    assert!(
        parse_usi_match_args(&args(&["--base", "b", "--new", "n", "--max-faults", "abc"])).is_err()
    );

    // 2. Sequential early stop on --max-faults 1 stops after pair 0, forces accepted=false,
    //    and retains reproducible fault records in both human summary and JSON
    let mut cfg_seq = base_test_config(SearchControl::Depth { depth: 1 }, 0, 2, 20);
    cfg_seq.no_sprt = false;
    cfg_seq.min_games = 2;
    cfg_seq.max_faults = Some(1);
    let restarts_seq = Arc::new(AtomicUsize::new(0));
    let dropped_seq = Arc::new(AtomicUsize::new(0));
    let mut base_seq = TrackedMockSession::new(
        RepeatingPolicy::AlwaysResign,
        false,
        Arc::clone(&restarts_seq),
        Arc::clone(&dropped_seq),
    );
    let mut test_seq = TrackedMockSession::new(
        RepeatingPolicy::LegalTwoPly,
        true,
        Arc::clone(&restarts_seq),
        Arc::clone(&dropped_seq),
    );
    let sum_seq = run_match_with_sessions(&cfg_seq, &mut base_seq, &mut test_seq)
        .expect("sequential match must stop cleanly on --max-faults");
    assert_eq!(sum_seq.pairs_completed, 1);
    assert_eq!(sum_seq.total_faults, 1);
    assert!(sum_seq.stopped_early);
    assert!(sum_seq.fault_limit_reached);
    assert!(!sum_seq.sprt.accepted);
    assert_eq!(sum_seq.faults.len(), 1);
    assert!(!sum_seq.faults[0].sfen.is_empty());
    assert!(!sum_seq.faults[0].position_cmd.is_empty());
    assert!(!sum_seq.faults[0].go_cmd.is_empty());

    let human = format_summary(&cfg_seq, &sum_seq);
    assert!(human.contains("[early stop: max-faults reached]"));

    let json = serialize_summary_json(&cfg_seq, &sum_seq);
    let parsed_json = parse_json_strict(&json).expect("valid RFC 8259 JSON");
    assert_eq!(parsed_json.get("config").get("max_faults").as_f64(), 1.0);
    assert!(
        parsed_json
            .get("results")
            .get("fault_limit_reached")
            .as_bool()
    );
    assert!(parsed_json.get("results").get("stopped_early").as_bool());
    assert!(!parsed_json.get("sprt").get("accepted").as_bool());

    // 3. Parallel early stop across 4 workers stops well below max_pairs and drops all sessions
    let mut cfg_par = base_test_config(SearchControl::Depth { depth: 1 }, 0, 2, 100);
    cfg_par.concurrency = 4;
    cfg_par.no_sprt = true;
    cfg_par.max_faults = Some(1);
    let restarts_par = Arc::new(AtomicUsize::new(0));
    let dropped_par = Arc::new(AtomicUsize::new(0));
    let start_barrier = Arc::new(std::sync::Barrier::new(4));
    let sum_par = run_match_with_session_factory(&cfg_par, |_| {
        Ok((
            TrackedMockSession::new(
                RepeatingPolicy::AlwaysResign,
                false,
                Arc::clone(&restarts_par),
                Arc::clone(&dropped_par),
            ),
            TrackedMockSession::new(
                RepeatingPolicy::LegalTwoPly,
                true,
                Arc::clone(&restarts_par),
                Arc::clone(&dropped_par),
            )
            .with_start_barrier(Arc::clone(&start_barrier)),
        ))
    })
    .expect("parallel match must stop cleanly on --max-faults");
    assert!(sum_par.fault_limit_reached);
    assert!(sum_par.stopped_early);
    assert!(
        sum_par.pairs_completed <= 4,
        "parallel --max-faults 1 must stop after in-flight pairs (got {})",
        sum_par.pairs_completed
    );
    assert!(sum_par.total_faults >= 1);
    assert_eq!(dropped_par.load(Ordering::Relaxed), 8);
}

#[test]
fn arbiter_verifies_bestmove_win_and_reports_declaration_win_in_text_and_json() {
    use tabula_shogi::arena::usi_match::TerminationStats;
    use tabula_shogi::movegen::MoveGenerator;

    let mut cfg = base_test_config(
        SearchControl::Fischer {
            tc_ms: 1000,
            inc_ms: 0,
        },
        0,
        20,
        1,
    );
    cfg.overhead_ms = 50;

    let valid_black_sfen = "K4+P+L+N+S/3GGSS2/4PP3/9/9/9/9/9/8k b 2R1B3P 1";
    let invalid_black_27pt_sfen = "K4+P+L+N+S/3GGSS2/4PP3/9/9/9/9/9/8k b 2R1B2P 1";
    let invalid_black_check_sfen = "Kr3+P+L+N+S/3GGSS2/4PP3/9/9/9/9/9/8k b 2R1B3P 1";
    let valid_white_sfen = "K8/9/9/9/9/9/3pp4/2ssgg3/+s+n+l+p4k w 2r1b2p 1";

    // 1a. Valid `bestmove win` by Black (Test engine) -> normal BlackWin, DeclarationWin, no fault
    let mut base = FaultInjectingMockSession::new(vec![]);
    let mut test = FaultInjectingMockSession::new(vec![TimedStep {
        lines: vec![
            Ok("info score mate +".to_string()),
            Ok("bestmove win".to_string()),
        ],
        elapsed: Some(Duration::from_millis(5)),
    }]);
    let res_b = play_game_from_position(
        &cfg,
        0,
        1,
        0,
        Color::Black,
        Position::from_sfen(valid_black_sfen).unwrap(),
        &[],
        &mut base,
        &mut test,
    );
    assert_eq!(res_b.outcome, GameOutcome::BlackWin);
    assert_eq!(res_b.reason, TerminationReason::DeclarationWin);
    assert_eq!(res_b.reason.as_str(), "declaration_win");
    assert!(!res_b.reason.requires_session_restart());
    assert_eq!(res_b.offending_engine, None);
    assert_eq!(res_b.fault, None);

    // 1b. Valid `bestmove win` by White (Baseline engine) -> normal WhiteWin, DeclarationWin, no fault
    let mut base = FaultInjectingMockSession::new(vec![TimedStep {
        lines: vec![
            Ok("info score mate +".to_string()),
            Ok("bestmove win".to_string()),
        ],
        elapsed: Some(Duration::from_millis(5)),
    }]);
    let mut test = FaultInjectingMockSession::new(vec![]);
    let res_w = play_game_from_position(
        &cfg,
        0,
        2,
        0,
        Color::Black,
        Position::from_sfen(valid_white_sfen).unwrap(),
        &[],
        &mut base,
        &mut test,
    );
    assert_eq!(res_w.outcome, GameOutcome::WhiteWin);
    assert_eq!(res_w.reason, TerminationReason::DeclarationWin);
    assert_eq!(res_w.offending_engine, None);
    assert_eq!(res_w.fault, None);

    // 2. Invalid `bestmove win` (startpos, 27-pt Black, in-check Black) -> IllegalMove fault forfeit
    for (label, sfen, test_color, expected_offender, expected_outcome) in [
        (
            "startpos false declaration by test",
            "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1",
            Color::Black,
            EngineSide::Test,
            GameOutcome::WhiteWin,
        ),
        (
            "27-pt black false declaration by baseline",
            invalid_black_27pt_sfen,
            Color::White,
            EngineSide::Baseline,
            GameOutcome::WhiteWin,
        ),
        (
            "in-check black false declaration by test",
            invalid_black_check_sfen,
            Color::Black,
            EngineSide::Test,
            GameOutcome::WhiteWin,
        ),
    ] {
        let step = TimedStep {
            lines: vec![Ok("bestmove win".to_string())],
            elapsed: Some(Duration::from_millis(5)),
        };
        let (mut base, mut test) = match expected_offender {
            EngineSide::Test => (
                FaultInjectingMockSession::new(vec![]),
                FaultInjectingMockSession::new(vec![step]),
            ),
            EngineSide::Baseline => (
                FaultInjectingMockSession::new(vec![step]),
                FaultInjectingMockSession::new(vec![]),
            ),
        };
        let res = play_game_from_position(
            &cfg,
            0,
            1,
            0,
            test_color,
            Position::from_sfen(sfen).unwrap(),
            &[],
            &mut base,
            &mut test,
        );
        assert_eq!(res.outcome, expected_outcome, "{label}");
        assert_eq!(res.reason, TerminationReason::IllegalMove, "{label}");
        assert_eq!(res.offending_engine, Some(expected_offender), "{label}");
        assert!(
            res.fault.is_some(),
            "{label}: fault record must be populated"
        );
    }

    // 3. Malformed `bestmove win` lines with trailing tokens -> ProtocolError fault
    for bad_win_line in [
        "bestmove win ponder 1i2i",
        "bestmove win ponder",
        "bestmove win extra",
    ] {
        let mut base = FaultInjectingMockSession::new(vec![]);
        let mut test = FaultInjectingMockSession::new(vec![TimedStep {
            lines: vec![Ok(bad_win_line.to_string())],
            elapsed: Some(Duration::from_millis(5)),
        }]);
        let res = play_game_from_position(
            &cfg,
            0,
            1,
            0,
            Color::Black,
            Position::from_sfen(valid_black_sfen).unwrap(),
            &[],
            &mut base,
            &mut test,
        );
        assert_eq!(
            res.reason,
            TerminationReason::ProtocolError,
            "expected ProtocolError for '{bad_win_line}'"
        );
        assert_eq!(res.outcome, GameOutcome::WhiteWin);
        assert_eq!(res.offending_engine, Some(EngineSide::Test));
        assert!(res.fault.is_some());
    }

    // 4. Non-declaring engine on valid 27-pt position continues normally (no auto-adjudication)
    let mut non_decl_pos = Position::from_sfen(valid_black_sfen).unwrap();
    let black_legal_mv = MoveGenerator::generate_legal_moves(&mut non_decl_pos)
        .into_iter()
        .next()
        .expect("must have at least one legal move");
    let mut base = FaultInjectingMockSession::new(vec![TimedStep {
        lines: vec![Ok("bestmove resign".to_string())],
        elapsed: Some(Duration::from_millis(5)),
    }]);
    let mut test = FaultInjectingMockSession::new(vec![TimedStep {
        lines: vec![Ok(format!("bestmove {}", black_legal_mv.to_usi()))],
        elapsed: Some(Duration::from_millis(5)),
    }]);
    let res_no_auto = play_game_from_position(
        &cfg,
        0,
        1,
        0,
        Color::Black,
        Position::from_sfen(valid_black_sfen).unwrap(),
        &[],
        &mut base,
        &mut test,
    );
    assert_eq!(res_no_auto.outcome, GameOutcome::BlackWin);
    assert_eq!(
        res_no_auto.reason,
        TerminationReason::Resign,
        "arbiter must not auto-adjudicate declaration win when engine plays a normal move"
    );
    assert_eq!(res_no_auto.plies, 1);
    assert_eq!(res_no_auto.offending_engine, None);

    // 5. Clock timeout still beats `bestmove win` if elapsed exceeds budget
    let mut base = FaultInjectingMockSession::new(vec![]);
    let mut test = FaultInjectingMockSession::new(vec![TimedStep {
        lines: vec![Ok("bestmove win".to_string())],
        elapsed: Some(Duration::from_millis(1200)), // exceeds 1000ms + 50ms overhead
    }]);
    let res_to = play_game_from_position(
        &cfg,
        0,
        1,
        0,
        Color::Black,
        Position::from_sfen(valid_black_sfen).unwrap(),
        &[],
        &mut base,
        &mut test,
    );
    assert_eq!(res_to.reason, TerminationReason::Timeout);
    assert_eq!(res_to.offending_engine, Some(EngineSide::Test));

    // 6. Max-plies draw takes precedence over declaration when max_plies is already reached
    let mut max_cfg = cfg.clone();
    max_cfg.max_plies = 0;
    let mut base = FaultInjectingMockSession::new(vec![]);
    let mut test = FaultInjectingMockSession::new(vec![]);
    let res_max = play_game_from_position(
        &max_cfg,
        0,
        1,
        0,
        Color::Black,
        Position::from_sfen(valid_black_sfen).unwrap(),
        &[],
        &mut base,
        &mut test,
    );
    assert_eq!(res_max.outcome, GameOutcome::Draw);
    assert_eq!(res_max.reason, TerminationReason::MaxPliesDraw);

    // 7. TerminationStats, format_summary, and serialize_summary_json include `declaration_win`
    let mut stats = TerminationStats::default();
    stats.record(TerminationReason::DeclarationWin, None);
    stats.record(TerminationReason::Resign, None);
    assert_eq!(stats.declaration_win, 1);
    assert_eq!(stats.resign, 1);
    assert_eq!(stats.total_games(), 2);
    assert_eq!(stats.total_faults(), 0);

    let summary = UsiMatchSummary {
        pairs_completed: 1,
        total_games: 2,
        wins: 1,
        losses: 1,
        draws: 0,
        pairs: PairBreakdown {
            ww: 0,
            wd: 0,
            wl: 1,
            dd: 0,
            ld: 0,
            ll: 0,
        },
        sprt: SprtSummary {
            enabled: false,
            mode: SprtMode::Pentanomial,
            status: Some(SprtStatus::Continue),
            llr: Some(0.0),
            lower_bound: Some(-2.944),
            upper_bound: Some(2.944),
            evaluated_games: 2,
            evaluated_pairs: 1,
            min_games: 0,
            accepted: false,
            elo0: 0.0,
            elo1: 5.0,
            alpha: 0.05,
            beta: 0.05,
        },
        stopped_early: false,
        fault_limit_reached: false,
        terminations: stats,
        total_faults: 0,
        faults: Vec::new(),
        games: vec![res_b, res_w],
    };

    let text = format_summary(&cfg, &summary);
    assert!(
        text.contains("declaration_win=1"),
        "text summary must include declaration_win=1:\n{text}"
    );
    assert!(
        text.contains("illegal=0 protocol=0 timeout=0 crash=0"),
        "text summary must preserve existing fault substring:\n{text}"
    );

    let json = serialize_summary_json(&cfg, &summary);
    let parsed = parse_json_strict(&json).expect("JSON summary must remain valid RFC 8259 JSON");
    let terms = parsed.get("terminations");
    assert_eq!(terms.get("declaration_win").as_f64(), 1.0);
    assert_eq!(terms.get("resign").as_f64(), 1.0);
    assert_eq!(terms.get("checkmate").as_f64(), 0.0);
    assert_eq!(terms.get("illegal_move").as_f64(), 0.0);
    assert_eq!(terms.get("protocol_error").as_f64(), 0.0);
    assert_eq!(terms.get("timeout").as_f64(), 0.0);
    assert_eq!(terms.get("crash").as_f64(), 0.0);
    assert_eq!(terms.get("perpetual_check_forfeit").as_f64(), 0.0);
    assert_eq!(terms.get("repetition_draw").as_f64(), 0.0);
    assert_eq!(terms.get("max_plies_draw").as_f64(), 0.0);
    assert_eq!(parsed.get("total_faults").as_f64(), 0.0);
}

#[test]
fn arbiter_enforces_official_termination_priority_order() {
    use tabula_shogi::movegen::MoveGenerator;
    use tabula_shogi::types::Move;

    let mut cfg = base_test_config(
        SearchControl::Fischer {
            tc_ms: 1000,
            inc_ms: 0,
        },
        0,
        1, // max_plies = 1
        1,
    );
    cfg.overhead_ms = 50;

    // 1. Checkmate delivered on the final allowed ply (ply 1 of max_plies=1) beats MaxPliesDraw.
    let mut base = FaultInjectingMockSession::new(vec![]);
    let mut test = FaultInjectingMockSession::new(vec![TimedStep {
        lines: vec![Ok("bestmove G*5b".to_string())],
        elapsed: Some(Duration::from_millis(5)),
    }]);
    let res_mate = play_game_from_position(
        &cfg,
        0,
        1,
        0,
        Color::Black,
        Position::from_sfen("4k4/9/4P4/9/9/9/9/9/4K4 b G 1").unwrap(),
        &[],
        &mut base,
        &mut test,
    );
    assert_eq!(res_mate.outcome, GameOutcome::BlackWin);
    assert_eq!(
        res_mate.reason,
        TerminationReason::Checkmate,
        "Checkmate delivered on the final allowed ply must beat MaxPliesDraw"
    );
    assert_eq!(res_mate.plies, 1);

    // 2. 4-fold repetition beats MaxPliesDraw and DeclarationWin.
    let mut rep_pos =
        Position::from_sfen("K4+P+L+N+S/3GGSS2/4PP3/9/9/9/9/9/8k b 2R1B3P 1").unwrap();
    for _ in 0..3 {
        for usi in ["9a8a", "1i2i", "8a9a", "2i1i"] {
            let mv = Move::from_usi(usi).unwrap();
            assert!(MoveGenerator::generate_legal_moves(&mut rep_pos).contains(&mv));
            rep_pos.do_move(mv);
        }
    }
    assert_eq!(rep_pos.repetition_count(), 4);
    assert!(rep_pos.can_declare_win());
    let mut base = FaultInjectingMockSession::new(vec![]);
    let mut test = FaultInjectingMockSession::new(vec![]);
    let res_rep = play_game_from_position(
        &cfg,
        0,
        2,
        0,
        Color::Black,
        rep_pos,
        &[],
        &mut base,
        &mut test,
    );
    assert_eq!(res_rep.outcome, GameOutcome::Draw);
    assert_eq!(
        res_rep.reason,
        TerminationReason::RepetitionDraw,
        "4-fold repetition must beat MaxPliesDraw and DeclarationWin"
    );

    // 3. Checkmate (no legal moves) beats DeclarationWin.
    let mut no_moves_cfg = cfg.clone();
    no_moves_cfg.max_plies = 10;
    let mut no_moves_pos = Position::from_sfen("KRRBBPPPP/NNNNLLLLP/9/9/9/9/9/9/8k b - 1").unwrap();
    assert!(no_moves_pos.can_declare_win());
    assert!(MoveGenerator::generate_legal_moves(&mut no_moves_pos).is_empty());
    let mut base = FaultInjectingMockSession::new(vec![]);
    let mut test = FaultInjectingMockSession::new(vec![]);
    let res_no_moves = play_game_from_position(
        &no_moves_cfg,
        0,
        3,
        0,
        Color::Black,
        no_moves_pos,
        &[],
        &mut base,
        &mut test,
    );
    assert_eq!(res_no_moves.outcome, GameOutcome::WhiteWin);
    assert_eq!(res_no_moves.reason, TerminationReason::Checkmate);
}

#[test]
fn cli_parses_openings_file_mutually_exclusive_with_opening() {
    assert!(
        help_text().contains("--openings-file"),
        "help text must document --openings-file"
    );

    // Space-separated and inline --openings-file succeed and set opening_plies=0
    for argv in [
        vec!["--base", "b", "--new", "n", "--openings-file", "suite.sfen"],
        vec!["--base", "b", "--new", "n", "--openings-file=suite.sfen"],
    ] {
        match parse_usi_match_args(&args(&argv)).expect("valid --openings-file") {
            UsiMatchCliAction::Run(cfg) => {
                assert_eq!(cfg.openings_file.as_deref(), Some("suite.sfen"));
                assert_eq!(cfg.opening_plies, 0);
            }
            UsiMatchCliAction::Help => panic!("unexpected Help"),
        }
    }

    // Default random mode preserves openings_file=None and opening_plies=6
    match parse_usi_match_args(&args(&["--base", "b", "--new", "n"])).expect("default ok") {
        UsiMatchCliAction::Run(cfg) => {
            assert_eq!(cfg.openings_file, None);
            assert_eq!(cfg.opening_plies, 6);
        }
        UsiMatchCliAction::Help => panic!("unexpected Help"),
    }

    // Empty, whitespace-only, missing value, and mutual exclusion with --opening (even default 6)
    for bad in [
        vec!["--base", "b", "--new", "n", "--openings-file"],
        vec!["--base", "b", "--new", "n", "--openings-file", ""],
        vec!["--base", "b", "--new", "n", "--openings-file", "   "],
        vec!["--base", "b", "--new", "n", "--openings-file="],
        vec![
            "--base",
            "b",
            "--new",
            "n",
            "--opening",
            "6",
            "--openings-file",
            "suite.sfen",
        ],
        vec![
            "--base",
            "b",
            "--new",
            "n",
            "--openings-file=suite.sfen",
            "--opening=4",
        ],
        vec![
            "--base",
            "b",
            "--new",
            "n",
            "--opening",
            "0",
            "--openings-file",
            "suite.sfen",
        ],
    ] {
        assert!(
            parse_usi_match_args(&args(&bad)).is_err(),
            "expected CLI error for {bad:?}"
        );
    }
}

#[test]
fn openings_file_preflight_fails_closed_on_invalid_files_and_sfens() {
    let dir = TestTempDir::new("usi_match_openings_fail_closed");
    let dummy_bin = dir.path().join("engine.sh");
    write_executable_script(&dummy_bin, "#!/usr/bin/env bash\nexit 0\n");

    let run_preflight = |path: &std::path::Path| {
        let mut cfg = base_test_config(SearchControl::Depth { depth: 1 }, 0, 100, 1);
        cfg.base_path = dummy_bin.to_string_lossy().into_owned();
        cfg.new_path = dummy_bin.to_string_lossy().into_owned();
        cfg.openings_file = Some(path.to_string_lossy().into_owned());
        validate_config_preflight(&cfg)
    };

    // Missing file
    assert!(run_preflight(&dir.path().join("missing.sfen")).is_err());

    // Directory instead of regular file
    let subdir = dir.path().join("subdir");
    fs::create_dir(&subdir).unwrap();
    assert!(run_preflight(&subdir).is_err());

    // Broken symlink
    #[cfg(unix)]
    {
        let broken = dir.path().join("broken.sfen");
        std::os::unix::fs::symlink(dir.path().join("nonexistent_target.sfen"), &broken).unwrap();
        assert!(run_preflight(&broken).is_err());

        // Valid symlink to valid file succeeds
        let target = dir.path().join("valid_target.sfen");
        fs::write(
            &target,
            "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1\n",
        )
        .unwrap();
        let good_link = dir.path().join("good_link.sfen");
        std::os::unix::fs::symlink(&target, &good_link).unwrap();
        assert!(run_preflight(&good_link).is_ok());

        // Unreadable file (chmod 000) fails closed when not running as root
        use std::os::unix::fs::PermissionsExt;
        let unreadable = dir.path().join("unreadable.sfen");
        fs::write(
            &unreadable,
            "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1\n",
        )
        .unwrap();
        let mut perms = fs::metadata(&unreadable).unwrap().permissions();
        perms.set_mode(0o000);
        fs::set_permissions(&unreadable, perms).unwrap();
        let unreadable_res = run_preflight(&unreadable);
        // Restore readable permissions before assertions/temp cleanup
        let mut restore = fs::symlink_metadata(&unreadable).unwrap().permissions();
        restore.set_mode(0o644);
        fs::set_permissions(&unreadable, restore).unwrap();
        if fs::read_to_string("/proc/self/status")
            .ok()
            .and_then(|s| {
                s.lines()
                    .find(|l| l.starts_with("Uid:"))
                    .map(|l| l.to_string())
            })
            .is_some_and(|line| line.split_whitespace().nth(2) != Some("0"))
        {
            assert!(
                unreadable_res.is_err(),
                "unreadable openings file must fail closed"
            );
        }
    }

    // Empty / whitespace / comment-only files fail closed
    for (name, content) in [
        ("empty.sfen", ""),
        ("ws.sfen", "   \n\t\n"),
        ("comments.sfen", "# comment 1\n   # comment 2\n"),
    ] {
        let p = dir.path().join(name);
        fs::write(&p, content).unwrap();
        assert!(
            run_preflight(&p).is_err(),
            "expected empty error for {name}"
        );
    }

    // Malformed / illegal SFEN cases (all must fail closed before launching engines)
    let invalid_sfens = [
        (
            "too_few_fields",
            "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b",
        ),
        (
            "too_many_fields",
            "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1 extra",
        ),
        (
            "short_row",
            "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSN b - 1",
        ),
        (
            "long_row",
            "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNLP b - 1",
        ),
        (
            "zero_digit_row",
            "lnsgkgsnl/1r5b1/ppppppppp/09/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1",
        ),
        (
            "missing_king",
            "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSG1GSNL b - 1",
        ),
        (
            "duplicate_king",
            "lnsgkgsnl/1r5b1/ppppppppp/9/4K4/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1",
        ),
        (
            "bad_turn",
            "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL x - 1",
        ),
        (
            "bad_hand_leading_zero",
            "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b 0P 1",
        ),
        (
            "bad_hand_dangling_num",
            "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b 2 1",
        ),
        (
            "bad_hand_king",
            "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b K 1",
        ),
        (
            "bad_hand_overflow",
            "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b 200P56P 1",
        ),
        (
            "bad_ply_alpha",
            "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - abc",
        ),
        (
            "bad_ply_zero",
            "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 0",
        ),
        // Non-side-to-move king already in check (White king on 5a attacked by Black rook on 5e; White to move would be legal, Black to move is ILLEGAL)
        ("opponent_in_check", "4k4/9/9/9/4R4/9/9/9/4K4 b - 1"),
        // Zero legal moves (head-gold checkmate position; Black king has no legal moves)
        (
            "zero_legal_moves",
            "KRRBBPPPP/NNNNLLLLP/9/9/9/9/9/9/8k b - 1",
        ),
    ];

    for (name, sfen) in invalid_sfens {
        let p = dir.path().join(format!("{name}.sfen"));
        fs::write(
            &p,
            format!("lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1\n{sfen}\n"),
        )
        .unwrap();
        let err = run_preflight(&p).expect_err(&format!("expected failure for {name}: {sfen}"));
        assert!(
            err.contains("line 2"),
            "error for {name} should report line 2, got: {err}"
        );
    }

    // Valid suite with comments, blanks, and CRLF passes
    let valid_path = dir.path().join("valid_mixed.sfen");
    fs::write(
        &valid_path,
        "# header\r\n\r\nlnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1\r\n\
         lnsgkgsnl/1r5b1/pppppp1pp/6p2/9/2P6/PP1PPPPPP/1B5R1/LNSGKGSNL w - 3\r\n",
    )
    .unwrap();
    let suite = load_openings_file(&valid_path, 123).expect("valid mixed suite should load");
    assert_eq!(suite.len(), 2);
}

#[test]
fn openings_file_deterministic_seed_ordering_and_color_swapped_pairs() {
    let dir = TestTempDir::new("usi_match_openings_seed");
    let suite_path = dir.path().join("suite.sfen");
    let sfens = [
        "lnsgkgsnl/1r5b1/ppppppppp/9/9/2P6/PP1PPPPPP/1B5R1/LNSGKGSNL w - 2",
        "lnsgkgsnl/1r5b1/ppppppppp/9/9/7P1/PPPPPPP1P/1B5R1/LNSGKGSNL w - 2",
        "lnsgkgsnl/1r5b1/pppppp1pp/6p2/9/2P6/PP1PPPPPP/1B5R1/LNSGKGSNL b - 3",
        "lnsgkgsnl/1r5b1/pp1pppppp/2p6/9/2P6/PP1PPPPPP/1B5R1/LNSGKGSNL b - 3",
        "lnsgkgsnl/1r5b1/pppppppp1/8p/9/7P1/PPPPPPP1P/1B5R1/LNSGKGSNL b - 3",
        "lnsgkgsnl/1r5b1/ppppppppp/9/9/5P3/PPPPP1PPP/1B5R1/LNSGKGSNL w - 2",
    ];
    fs::write(&suite_path, format!("{}\n", sfens.join("\n"))).unwrap();

    let s1a = load_openings_file(&suite_path, 42).unwrap();
    let s1b = load_openings_file(&suite_path, 42).unwrap();
    assert_eq!(s1a, s1b, "same seed must yield identical permutation");

    let order_a: Vec<usize> = (0..sfens.len()).map(|i| s1a.index_for_pair(i)).collect();
    let mut different_found = false;
    for alt_seed in 1..16 {
        let s_alt = load_openings_file(&suite_path, alt_seed).unwrap();
        let order_alt: Vec<usize> = (0..sfens.len()).map(|i| s_alt.index_for_pair(i)).collect();
        if order_alt != order_a {
            different_found = true;
            break;
        }
    }
    assert!(
        different_found,
        "different seeds should permute opening order"
    );

    // Verify match plays max_pairs > suite.len() (cycling cleanly), sends exact same position sfen
    // for both games of each pair with colors reversed, and preserves determinism across runs.
    let run_once = |seed: usize| {
        let mut cfg = base_test_config(SearchControl::Depth { depth: 1 }, 0, 100, 8);
        cfg.openings_file = Some(suite_path.to_string_lossy().into_owned());
        cfg.seed = seed;
        cfg.no_sprt = true;
        let mut base = ScriptedUsiSession::new(vec![vec!["bestmove resign"]; 16]);
        let mut test = ScriptedUsiSession::new(vec![vec!["bestmove resign"]; 16]);
        let summary = run_match_with_sessions(&cfg, &mut base, &mut test).expect("match ok");
        let base_pos: Vec<String> = base
            .sent
            .iter()
            .filter(|s| s.starts_with("position "))
            .cloned()
            .collect();
        let test_pos: Vec<String> = test
            .sent
            .iter()
            .filter(|s| s.starts_with("position "))
            .cloned()
            .collect();
        (summary, base_pos, test_pos)
    };

    let (sum_a, base_pos_a, test_pos_a) = run_once(42);
    let (_, base_pos_b, test_pos_b) = run_once(42);
    assert_eq!(base_pos_a, base_pos_b);
    assert_eq!(test_pos_a, test_pos_b);
    assert_eq!(sum_a.pairs_completed, 8);
    assert_eq!(sum_a.total_games, 16);

    // Every SFEN entry in the suite is side-to-move alternating (b or w); Game 1 (Test=Black) and
    // Game 2 (Baseline=Black) must send the exact same `position sfen <sfen>` for every pair in order.
    let suite = load_openings_file(&suite_path, 42).unwrap();
    assert_eq!(base_pos_a.len(), 8);
    assert_eq!(test_pos_a.len(), 8);
    for pair_idx in 0..8 {
        let expected_cmd = format!("position sfen {}", suite.sfen_for_pair(pair_idx));
        assert_eq!(
            base_pos_a[pair_idx], expected_cmd,
            "pair {pair_idx} Baseline must receive exact seeded opening"
        );
        assert_eq!(
            test_pos_a[pair_idx], expected_cmd,
            "pair {pair_idx} Test must receive exact same seeded opening with colors reversed"
        );
        assert_eq!(sum_a.games[pair_idx * 2].test_color, Color::Black);
        assert_eq!(sum_a.games[pair_idx * 2 + 1].test_color, Color::White);
    }
}

#[test]
fn usi_match_pentanomial_sprt_and_additive_json_summary() {
    let dir = TestTempDir::new("usi_match_pentanomial_json");
    let suite_path = dir.path().join("suite.sfen");
    fs::write(
        &suite_path,
        "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1\n",
    )
    .unwrap();

    // 1. Passing Pentanomial SPRT run using --openings-file
    let mut cfg = base_test_config(SearchControl::Depth { depth: 1 }, 0, 2, 50);
    cfg.openings_file = Some(suite_path.to_string_lossy().into_owned());
    cfg.min_games = 10;
    cfg.elo0 = 0.0;
    cfg.elo1 = 50.0;
    let mut base = RepeatingMockSession::new(RepeatingPolicy::AlwaysResign);
    let mut test = RepeatingMockSession::new(RepeatingPolicy::LegalTwoPly);
    let summary = run_match_with_sessions(&cfg, &mut base, &mut test).expect("pass run ok");
    assert_eq!(summary.sprt.mode, SprtMode::Pentanomial);
    assert_eq!(summary.sprt.status, Some(SprtStatus::Pass));
    assert!(summary.sprt.accepted);
    assert_eq!(summary.sprt.evaluated_pairs, summary.pairs_completed);
    assert_eq!(summary.sprt.evaluated_games, summary.pairs_completed * 2);

    let text = format_summary(&cfg, &summary);
    assert!(
        text.contains("file="),
        "human summary must show file=:\n{text}"
    );
    assert!(
        text.contains("model=pentanomial"),
        "human summary must show model=pentanomial:\n{text}"
    );
    assert!(
        text.contains("pairs="),
        "human summary must show pairs=:\n{text}"
    );

    let json = serialize_summary_json(&cfg, &summary);
    let parsed = parse_json_strict(&json).expect("valid RFC 8259 JSON");

    // Existing keys preserved + new additive keys present
    assert_eq!(parsed.get("config").get("opening_plies").as_f64(), 0.0);
    assert_eq!(
        parsed.get("config").get("openings_file").as_str(),
        suite_path.to_string_lossy().as_ref()
    );
    let sprt = parsed.get("sprt");
    assert_eq!(sprt.get("model").as_str(), "pentanomial");
    assert_eq!(sprt.get("status").as_str(), "pass");
    assert!(sprt.get("accepted").as_bool());
    assert_eq!(
        sprt.get("evaluated_pairs").as_f64(),
        summary.pairs_completed as f64
    );
    let penta = sprt.get("pentanomial");
    assert_eq!(penta.get("ll").as_f64(), summary.pairs.ll as f64);
    assert_eq!(penta.get("ld").as_f64(), summary.pairs.ld as f64);
    assert_eq!(
        penta.get("wl_plus_dd").as_f64(),
        summary.pairs.wl_plus_dd() as f64
    );
    assert_eq!(penta.get("wd").as_f64(), summary.pairs.wd as f64);
    assert_eq!(penta.get("ww").as_f64(), summary.pairs.ww as f64);

    // 2. --max-faults still blocks acceptance even if Test Engine wins every game by fault
    let mut cfg_fault = cfg.clone();
    cfg_fault.min_games = 2;
    cfg_fault.max_faults = Some(1);
    let mut b_fault = ScriptedUsiSession::new(vec![vec!["bestmove 9a9a"], vec!["bestmove 9a9a"]]);
    let mut t_win = RepeatingMockSession::new(RepeatingPolicy::LegalTwoPly);
    let sum_fault = run_match_with_sessions(&cfg_fault, &mut b_fault, &mut t_win)
        .expect("fault match should stop cleanly");
    assert!(sum_fault.fault_limit_reached);
    assert!(sum_fault.stopped_early);
    assert!(!sum_fault.sprt.accepted);
    assert_eq!(sum_fault.sprt.mode, SprtMode::Pentanomial);
    assert_eq!(sum_fault.total_faults, 2);
}

#[test]
fn cli_binary_e2e_openings_file_fails_closed_before_spawning_engines() {
    let dir = TestTempDir::new("usi_match_openings_cli_e2e");
    let marker = dir.path().join("engine_spawned.marker");
    let engine_script = dir.path().join("fake_engine.sh");
    let body = format!(
        r#"#!/usr/bin/env bash
set -u
echo spawned >> '{}'
while IFS= read -r line; do
  case "$line" in
    usi) echo "id name FakeOpenings"; echo "usiok" ;;
    isready) echo "readyok" ;;
    go*) echo "bestmove resign" ;;
    quit) exit 0 ;;
  esac
done
"#,
        marker.display()
    );
    write_executable_script(&engine_script, &body);

    let bin = env!("CARGO_BIN_EXE_tabula-shogi");

    // Bad SFEN must fail closed BEFORE spawning either engine binary.
    let bad_suite = dir.path().join("bad.sfen");
    fs::write(&bad_suite, "4k4/9/9/9/4R4/9/9/9/4K4 b - 1\n").unwrap();
    let bad_out = Command::new(bin)
        .args([
            "usi-match",
            "--base",
            engine_script.to_str().unwrap(),
            "--new",
            engine_script.to_str().unwrap(),
            "--openings-file",
            bad_suite.to_str().unwrap(),
            "--depth",
            "1",
            "--max-pairs",
            "1",
        ])
        .output()
        .expect("spawn usi-match");
    assert!(
        !bad_out.status.success(),
        "bad openings suite must exit non-zero"
    );
    assert!(
        !marker.exists(),
        "engine binary must not be spawned when --openings-file fails preflight"
    );

    // Valid SFEN suite runs end-to-end and writes valid additive summary JSON.
    let good_suite = dir.path().join("good.sfen");
    fs::write(
        &good_suite,
        "# Test suite\n\
         lnsgkgsnl/1r5b1/ppppppppp/9/9/2P6/PP1PPPPPP/1B5R1/LNSGKGSNL w - 2\n\
         lnsgkgsnl/1r5b1/ppppppppp/9/9/7P1/PPPPPPP1P/1B5R1/LNSGKGSNL w - 2\n",
    )
    .unwrap();
    let json_path = dir.path().join("summary.json");
    let good_out = Command::new(bin)
        .args([
            "usi-match",
            "--base",
            engine_script.to_str().unwrap(),
            "--new",
            engine_script.to_str().unwrap(),
            "--openings-file",
            good_suite.to_str().unwrap(),
            "--seed",
            "7",
            "--depth",
            "1",
            "--concurrency",
            "2",
            "--max-pairs",
            "2",
            "--summary-json",
            json_path.to_str().unwrap(),
        ])
        .output()
        .expect("spawn usi-match");
    assert!(
        good_out.status.success(),
        "valid openings match failed: {}",
        String::from_utf8_lossy(&good_out.stderr)
    );
    let raw_json = fs::read_to_string(&json_path).expect("summary json written");
    let parsed = parse_json_strict(&raw_json).expect("valid RFC 8259 JSON");
    assert_eq!(parsed.get("results").get("pairs_completed").as_f64(), 2.0);
    assert_eq!(parsed.get("results").get("total_games").as_f64(), 4.0);
    assert_eq!(parsed.get("sprt").get("model").as_str(), "pentanomial");
    assert_eq!(
        parsed.get("config").get("openings_file").as_str(),
        good_suite.to_str().unwrap()
    );
    assert_eq!(
        parsed
            .get("sprt")
            .get("pentanomial")
            .get("wl_plus_dd")
            .as_f64(),
        2.0
    );
}
