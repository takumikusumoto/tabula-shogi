mod common;
use common::TestTempDir;
use std::fs;
use std::sync::Arc;
use tabula_shogi::arena::{
    LoopArenaParams, LoopConfig, LoopStoragePaths, LoopTrainingParams, MatchConfig, MatchRunner,
    SelfImprovementLoop, Sprt, SprtConfig, SprtStatus,
};
use tabula_shogi::eval::{EvalMode, NNUEEvaluator};

#[test]
fn test_sprt_llr_calculation() {
    let config = SprtConfig {
        elo0: 0.0,
        elo1: 10.0,
        alpha: 0.05,
        beta: 0.05,
        min_games: 0,
    };

    // 1. 圧倒的に勝ち越した場合 (Pass 判定)
    let mut sprt_win = Sprt::new(config.clone());
    // 30勝0敗
    sprt_win.record_batch(30, 0, 0);
    assert_eq!(sprt_win.status, SprtStatus::Pass);
    assert!(sprt_win.is_decided());
    assert!(sprt_win.llr >= sprt_win.upper_bound);
    assert!(sprt_win.win_rate() > 0.9);
    assert!(sprt_win.elo_diff() > 100.0);
    // ラッチ検証: Pass確定後に対局を追加してもPass状態が覆らないこと
    sprt_win.record_batch(0, 10, 0);
    assert_eq!(sprt_win.status, SprtStatus::Pass);

    // 2. 圧倒的に負け越した場合 (Fail 判定)
    let mut sprt_loss = Sprt::new(config.clone());
    // 0勝30敗
    sprt_loss.record_batch(0, 30, 0);
    assert_eq!(sprt_loss.status, SprtStatus::Fail);
    assert!(sprt_loss.is_decided());
    assert!(sprt_loss.llr <= sprt_loss.lower_bound);
    assert!(sprt_loss.win_rate() < 0.1);
    assert!(sprt_loss.elo_diff() < -100.0);
    // ラッチ検証: Fail確定後に対局を追加してもFail状態が覆らないこと
    sprt_loss.record_batch(10, 0, 0);
    assert_eq!(sprt_loss.status, SprtStatus::Fail);

    // 3. 互角の対局の場合 (Continue 判定)
    let mut sprt_even = Sprt::new(config);
    sprt_even.record_batch(5, 5, 2);
    assert_eq!(sprt_even.status, SprtStatus::Continue);
    assert!(!sprt_even.is_decided());
    assert!(sprt_even.llr > sprt_even.lower_bound && sprt_even.llr < sprt_even.upper_bound);
    assert!((sprt_even.win_rate() - 0.5).abs() < 0.1);
}

#[test]
fn test_arena_opening_generation() {
    let seed = MatchRunner::opening_seed(42, 3);
    assert_eq!(seed, MatchRunner::opening_seed(42, 3));
    assert_ne!(seed, MatchRunner::opening_seed(43, 3));
    assert_ne!(seed, MatchRunner::opening_seed(42, 4));

    let pos = MatchRunner::generate_opening_position(6, seed);
    let rerun = MatchRunner::generate_opening_position(6, MatchRunner::opening_seed(42, 3));
    assert_eq!(pos.board.len(), 81);
    assert!(!pos.is_in_check(pos.side_to_move));
    assert_eq!(pos.to_sfen(), rerun.to_sfen());

    let next_generation =
        MatchRunner::generate_opening_position(6, MatchRunner::opening_seed(43, 3));
    assert_ne!(
        pos.to_sfen(),
        next_generation.to_sfen(),
        "the same pair index must receive a different opening in a different generation"
    );
}

#[test]
fn test_arena_pair_match() {
    let nnue = NNUEEvaluator::new();
    let config = MatchConfig {
        name_a: "HCE".to_string(),
        name_b: "NNUE".to_string(),
        eval_a: EvalMode::Hce,
        eval_b: EvalMode::Nnue(Arc::new(nnue)),
        pairs: 2, // 2ペア = 4局
        depth: 1,
        threads: 2,
        generation: 7,
        random_opening: 4,
        max_plies: 40,
        tt_size_mb: 8,
        sprt_config: Some(SprtConfig::default()),
    };

    let result = MatchRunner::run_match(&config);

    assert_eq!(result.total_games, 4);
    assert_eq!(result.wins_a + result.wins_b + result.draws, 4);
    assert!(result.win_rate_a >= 0.0 && result.win_rate_a <= 1.0);
    assert!(result.sprt.is_some());
}

#[test]
fn test_autonomous_loop_single_iteration() {
    let ws = TestTempDir::new("phase5_loop_test");
    let data_path = ws.file_path("test_loop_data.tsv");
    let best_path = ws.file_path("test_loop_best.bin");
    let cand_path = ws.file_path("test_loop_cand.bin");
    let cand_ckpt_path = ws.file_path("test_loop_cand_ckpt.bin");
    let summary_path = ws.file_path("test_loop_summary.csv");
    let state_path = ws.file_path("test_loop_state.txt");
    let deep_data_path = ws.file_path("test_deep_dataset.tsv");

    let config = LoopConfig {
        iterations: 1,
        start_iteration: Some(1),
        games_per_iteration: 4,
        arena: LoopArenaParams {
            eval_pairs: 2,
            threads: 2,
            depth: 1,
            min_promotion_games: 20,
            ..Default::default()
        },
        training: LoopTrainingParams {
            epochs: 2,
            lr: 0.01,
            batch_size: 16,
            ..Default::default()
        },
        paths: LoopStoragePaths {
            state_path: state_path.clone(),
            data_path: data_path.clone(),
            deep_data_path: deep_data_path.clone(),
            best_model_path: best_path.clone(),
            candidate_model_path: cand_path.clone(),
            candidate_ckpt_path: cand_ckpt_path.clone(),
            summary_path: summary_path.clone(),
        },
        ..Default::default()
    };

    assert!(SelfImprovementLoop::run(&config).is_ok());

    // データセットおよび候補モデルが正常生成されたことを確認
    assert!(
        fs::metadata(&data_path).is_ok(),
        "Dataset should be created"
    );
    assert!(
        fs::metadata(&cand_path).is_ok(),
        "Candidate model should be saved"
    );
    assert!(
        fs::metadata(&cand_ckpt_path).is_ok(),
        "Candidate checkpoint should be saved"
    );
}

#[test]
fn test_arena_play_game_awards_declaration_win_to_declaring_side() {
    use tabula_shogi::board::Position;
    use tabula_shogi::search::SearchEngine;
    use tabula_shogi::types::Color;

    let mut eng_b = SearchEngine::new(4).with_use_book(false);
    let mut eng_w = SearchEngine::new(4).with_use_book(false);

    // 1. Immediate Black declaration win -> Some(Color::Black)
    let mut black_decl =
        Position::from_sfen("K4+P+L+N+S/3GGSS2/4PP3/9/9/9/9/9/8k b 2R1B3P 1").unwrap();
    assert!(black_decl.can_declare_win());
    assert_eq!(
        MatchRunner::play_game(&mut eng_b, &mut eng_w, &mut black_decl, 2, 10),
        Some(Color::Black),
        "Black entering-king declaration win must return Some(Color::Black)"
    );

    // 2. Immediate White declaration win -> Some(Color::White)
    let mut white_decl =
        Position::from_sfen("K8/9/9/9/9/9/3pp4/2ssgg3/+s+n+l+p4k w 2r1b2p 1").unwrap();
    assert!(white_decl.can_declare_win());
    assert_eq!(
        MatchRunner::play_game(&mut eng_b, &mut eng_w, &mut white_decl, 2, 10),
        Some(Color::White),
        "White entering-king declaration win must return Some(Color::White)"
    );

    // 3. Multi-ply path into Black declaration win (Black K enters zone on ply 1;
    //    White either resigns seeing unstoppable declaration loss or Black declares on ply 3).
    let mut two_ply_black_decl =
        Position::from_sfen("4+P+L+N+S1/3GGSS2/4PP3/K8/9/9/9/9/8k b 2R1B3P 1").unwrap();
    assert!(!two_ply_black_decl.can_declare_win());
    assert_eq!(
        MatchRunner::play_game(&mut eng_b, &mut eng_w, &mut two_ply_black_decl, 2, 10),
        Some(Color::Black),
        "Arena game reaching Black entering-king declaration win must award win to Black"
    );
    assert!(
        !two_ply_black_decl.history.is_empty(),
        "Black must play the zone-entry move to force the declaration win"
    );
}

#[test]
fn test_arena_play_game_enforces_official_termination_priority_order() {
    use tabula_shogi::board::Position;
    use tabula_shogi::movegen::MoveGenerator;
    use tabula_shogi::search::SearchEngine;
    use tabula_shogi::types::{Color, Move};

    let mut eng_b = SearchEngine::new(4).with_use_book(false);
    let mut eng_w = SearchEngine::new(4).with_use_book(false);

    // 1. Checkmate delivered on the final allowed ply (max_plies = 1) beats max-plies draw.
    let mut mate_in_one = Position::from_sfen("4k4/9/4P4/9/9/9/9/9/4K4 b G 1").unwrap();
    assert_eq!(
        MatchRunner::play_game(&mut eng_b, &mut eng_w, &mut mate_in_one, 2, 1),
        Some(Color::Black),
        "Checkmate delivered on the final allowed ply must win instead of drawing on max_plies"
    );
    assert_eq!(mate_in_one.history.len(), 1);

    // 2. Checkmate already present at max_plies = 0 beats max-plies draw.
    let mut checkmated = Position::from_sfen("4k4/9/4P4/9/9/9/9/9/4K4 b G 1").unwrap();
    let mate_mv = Move::from_usi("G*5b").unwrap();
    assert!(MoveGenerator::generate_legal_moves(&mut checkmated).contains(&mate_mv));
    checkmated.do_move(mate_mv);
    assert!(MoveGenerator::generate_legal_moves(&mut checkmated).is_empty());
    assert_eq!(
        MatchRunner::play_game(&mut eng_b, &mut eng_w, &mut checkmated, 2, 0),
        Some(Color::Black),
        "Checkmate at max_plies boundary must beat max-plies draw"
    );

    // 3. Max-plies draw beats entering-king declaration win.
    let mut black_decl =
        Position::from_sfen("K4+P+L+N+S/3GGSS2/4PP3/9/9/9/9/9/8k b 2R1B3P 1").unwrap();
    assert!(black_decl.can_declare_win());
    assert_eq!(
        MatchRunner::play_game(&mut eng_b, &mut eng_w, &mut black_decl, 2, 0),
        None,
        "Max-plies draw must beat Black entering-king declaration win"
    );

    let mut white_decl =
        Position::from_sfen("K8/9/9/9/9/9/3pp4/2ssgg3/+s+n+l+p4k w 2r1b2p 1").unwrap();
    assert!(white_decl.can_declare_win());
    assert_eq!(
        MatchRunner::play_game(&mut eng_b, &mut eng_w, &mut white_decl, 2, 0),
        None,
        "Max-plies draw must beat White entering-king declaration win"
    );

    // 4. 4-fold normal repetition beats declaration win and max-plies draw -> draw (None).
    let mut rep_decl =
        Position::from_sfen("K4+P+L+N+S/3GGSS2/4PP3/9/9/9/9/9/8k b 2R1B3P 1").unwrap();
    for _ in 0..3 {
        for usi in ["9a8a", "1i2i", "8a9a", "2i1i"] {
            let mv = Move::from_usi(usi).unwrap();
            assert!(MoveGenerator::generate_legal_moves(&mut rep_decl).contains(&mv));
            rep_decl.do_move(mv);
        }
    }
    assert_eq!(rep_decl.repetition_count(), 4);
    assert!(rep_decl.can_declare_win());
    assert_eq!(
        MatchRunner::play_game(&mut eng_b, &mut eng_w, &mut rep_decl, 2, 10),
        None,
        "4-fold normal repetition must beat declaration win"
    );
    assert_eq!(
        MatchRunner::play_game(&mut eng_b, &mut eng_w, &mut rep_decl, 2, 0),
        None,
        "4-fold normal repetition must remain draw at max_plies = 0"
    );

    // 5. 4-fold repetition check precedes checkmate (no legal moves), max-plies, and declaration win.
    let mut rep_over_mate =
        Position::from_sfen("KRRBBPPPP/NNNNLLLLP/9/9/9/9/9/9/8k b - 1").unwrap();
    for _ in 0..3 {
        rep_over_mate.hash_history.push(rep_over_mate.hash);
    }
    assert_eq!(rep_over_mate.repetition_count(), 4);
    assert!(MoveGenerator::generate_legal_moves(&mut rep_over_mate).is_empty());
    assert!(rep_over_mate.can_declare_win());
    assert_eq!(
        MatchRunner::play_game(&mut eng_b, &mut eng_w, &mut rep_over_mate, 2, 10),
        None,
        "4-fold repetition must precede checkmate, max-plies, and declaration win"
    );

    // 6. Checkmate (no legal moves) beats entering-king declaration win.
    let mut no_moves_decl =
        Position::from_sfen("KRRBBPPPP/NNNNLLLLP/9/9/9/9/9/9/8k b - 1").unwrap();
    assert!(no_moves_decl.can_declare_win());
    assert!(MoveGenerator::generate_legal_moves(&mut no_moves_decl).is_empty());
    assert_eq!(
        MatchRunner::play_game(&mut eng_b, &mut eng_w, &mut no_moves_decl, 2, 10),
        Some(Color::White),
        "No-legal-moves checkmate check must precede declaration win per unified harness priority"
    );
}

#[test]
fn test_arena_non_tty_piped_progress_emits_flushed_newlines_before_completion() {
    use std::io::{BufRead, BufReader};
    use std::process::{Command, Stdio};

    let bin = env!("CARGO_BIN_EXE_tabula-shogi");
    let mut child = Command::new(bin)
        .args([
            "match",
            "--engine1",
            "HCE",
            "--engine2",
            "HCE",
            "--pairs",
            "10",
            "--depth",
            "1",
            "--threads",
            "2",
            "--opening",
            "4",
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("failed to spawn tabula-shogi match");

    let stdout = child.stdout.take().expect("stdout pipe must be captured");
    let mut reader = BufReader::new(stdout);

    let mut raw_lines = Vec::new();
    let mut progress_lines = Vec::new();
    let mut saw_pair5_while_running = false;

    loop {
        let mut line = String::new();
        let n = reader.read_line(&mut line).expect("failed to read stdout");
        if n == 0 {
            break;
        }
        if line.contains("[Progress]") {
            assert!(
                !line.contains('\r'),
                "non-TTY progress line must not contain carriage return: {line:?}"
            );
            assert!(
                line.starts_with("[Progress] Pair "),
                "non-TTY progress line must be standalone and newline-terminated: {line:?}"
            );
            assert!(
                line.ends_with('\n'),
                "non-TTY progress line must end with newline: {line:?}"
            );
            if line.starts_with("[Progress] Pair 5/10 ") {
                saw_pair5_while_running = child
                    .try_wait()
                    .expect("try_wait failed while reading Pair 5 progress")
                    .is_none();
            }
            progress_lines.push(line.clone());
        }
        raw_lines.push(line);
    }

    let status = child.wait().expect("failed to wait for child process");
    assert!(status.success(), "tabula-shogi match must exit 0");

    assert!(
        saw_pair5_while_running,
        "Pair 5/10 progress line must be flushed live while child process is still running"
    );
    assert_eq!(
        progress_lines.len(),
        2,
        "expected progress lines at pairs 5 and 10, got: {progress_lines:?}"
    );
    assert!(progress_lines[0].starts_with("[Progress] Pair 5/10 "));
    assert!(progress_lines[1].starts_with("[Progress] Pair 10/10 "));

    let last_progress_idx = raw_lines
        .iter()
        .rposition(|l| l.contains("[Progress]"))
        .expect("must contain progress line");
    assert_eq!(
        raw_lines.get(last_progress_idx + 1).map(String::as_str),
        Some("--------------------------------------\n"),
        "non-TTY output must not emit a spurious blank line after the final progress line"
    );
}
