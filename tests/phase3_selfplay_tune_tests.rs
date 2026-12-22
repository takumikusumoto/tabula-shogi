mod common;

use common::TestTempDir;
use tabula_shogi::board::Position;
use tabula_shogi::selfplay::csa::CsaSerializer;
use tabula_shogi::selfplay::dataset::{DatasetEntry, DatasetHandler};
use tabula_shogi::selfplay::game::{
    DrawReason, GameEndReason, GameRecord, GameResult, GameRunner, PlyRecord, SimpleRng,
};
use tabula_shogi::selfplay::{SelfPlayConfig, SelfPlayManager};
use tabula_shogi::tune::params::TunableParams;
use tabula_shogi::tune::texel::{PositionFeatures, TexelTuner};
use tabula_shogi::types::{Color, Move, PieceType, Square};

#[test]
fn test_position_to_sfen_startpos_roundtrip() {
    let start_pos = Position::startpos();
    let sfen = start_pos.to_sfen();

    // 平手初期局面のSFEN形式検証
    assert!(sfen.starts_with("lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1"));

    let restored = Position::from_sfen(&sfen).expect("SFEN parse should succeed");
    assert_eq!(start_pos.side_to_move, restored.side_to_move);
    assert_eq!(start_pos.board, restored.board);
    assert_eq!(start_pos.hand, restored.hand);
    assert_eq!(start_pos.hash, restored.hash);
}

#[test]
fn test_position_to_sfen_with_hand_roundtrip() {
    let mut pos = Position::startpos();
    // 7七歩 -> 7六歩
    let mv1 = Move::normal(Square::new(6, 6), Square::new(6, 5), false);
    pos.do_move(mv1);
    // 3三歩 -> 3四歩
    let mv2 = Move::normal(Square::new(2, 2), Square::new(2, 3), false);
    pos.do_move(mv2);
    // 8八角成 (2二角を取って手駒に角を獲得)
    let mv3 = Move::normal(Square::new(7, 7), Square::new(1, 1), true);
    pos.do_move(mv3);

    assert_eq!(
        pos.hand[Color::Black.index()][PieceType::Bishop.hand_index().unwrap()],
        1
    );

    let sfen = pos.to_sfen();
    assert!(sfen.contains(" B "));

    let restored = Position::from_sfen(&sfen).expect("Roundtrip SFEN parse should succeed");
    assert_eq!(pos.side_to_move, restored.side_to_move);
    assert_eq!(pos.board, restored.board);
    assert_eq!(pos.hand, restored.hand);
    assert_eq!(pos.hash, restored.hash);
}

#[test]
fn test_csa_serializer_output() {
    let mv1 = Move::normal(Square::new(6, 6), Square::new(6, 5), false); // 7七歩(6,6) -> 7六歩(6,5)
    let csa_mv = CsaSerializer::format_move(Color::Black, mv1, PieceType::Pawn);
    assert_eq!(csa_mv, "+7776FU");

    let record = GameRecord {
        game_id: 1,
        plies: vec![PlyRecord {
            ply: 1,
            sfen: "dummy".to_string(),
            side_to_move: Color::Black,
            mv: mv1,
            score: 25,
        }],
        result: GameResult::BlackWin(GameEndReason::Resignation),
        total_plies: 1,
    };

    let csa_text = CsaSerializer::serialize_game(&record);
    assert!(csa_text.contains("V2.2"));
    assert!(csa_text.contains("N+TabulaShogi"));
    assert!(csa_text.contains("+7776FU"));
    assert!(csa_text.contains("%TORYO"));
}

#[test]
fn test_dataset_entry_format_and_parse() {
    let entry = DatasetEntry {
        sfen: "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1".to_string(),
        score: 120,
        result: 1.0,
        move_usi: "7g7f".to_string(),
    };

    let line = DatasetHandler::format_entry(&entry);
    let parsed = DatasetHandler::parse_entry(&line).expect("Should parse TSV line");

    assert_eq!(entry, parsed);
}

fn two_ply_record(result: GameResult) -> GameRecord {
    let pos = Position::startpos();
    GameRecord {
        game_id: 99,
        plies: vec![
            PlyRecord {
                ply: 1,
                sfen: pos.to_sfen(),
                side_to_move: Color::Black,
                mv: Move::normal(Square::new(6, 6), Square::new(6, 5), false),
                score: 12,
            },
            PlyRecord {
                ply: 2,
                sfen: pos.to_sfen(),
                side_to_move: Color::White,
                mv: Move::normal(Square::new(2, 2), Square::new(2, 3), false),
                score: -12,
            },
        ],
        result,
        total_plies: 2,
    }
}

#[test]
fn test_dataset_retains_max_plies_draw_as_half_result() {
    let pos = Position::startpos();
    let sfen = pos.to_sfen();
    let plies = (1..=256)
        .map(|ply| PlyRecord {
            ply,
            sfen: sfen.clone(),
            side_to_move: if ply % 2 == 1 {
                Color::Black
            } else {
                Color::White
            },
            mv: Move::normal(Square::new(6, 6), Square::new(6, 5), false),
            score: 0,
        })
        .collect();
    let game = GameRecord {
        game_id: 256,
        plies,
        result: GameResult::Draw(DrawReason::MaxPliesExceeded),
        total_plies: 256,
    };
    let entries = DatasetHandler::extract_entries_checked(&game, 1)
        .expect("a structurally valid maximum-plies draw must be retained");

    assert_eq!(entries.len(), 256);
    assert!(entries.iter().all(|entry| entry.result == 0.5));
}

#[test]
fn test_dataset_keeps_normal_draw_distinct_and_rejects_invalid_record() {
    let ordinary_draw = two_ply_record(GameResult::Draw(DrawReason::Sennichite));
    let entries = DatasetHandler::extract_entries_checked(&ordinary_draw, 1)
        .expect("an ordinary draw must remain valid");
    assert_eq!(entries.len(), 2);
    assert!(entries.iter().all(|entry| entry.result == 0.5));

    let mut invalid = two_ply_record(GameResult::Draw(DrawReason::MaxPliesExceeded));
    invalid.total_plies = 3;
    let error = DatasetHandler::extract_entries_checked(&invalid, 1)
        .expect_err("a malformed record must not be relabelled as a draw");
    assert!(error.contains("total_plies"));
}

#[test]
fn test_selfplay_single_game_simulation() {
    let config = SelfPlayConfig {
        num_games: 1,
        threads: 1,
        depth: 1, // 高速テストのため深さ1
        nodes: None,
        random_opening_plies: 2,
        max_plies: 8, // 最大8手で終了
        resign_threshold: -3000,
        csa_output: None,
        data_output: None,
        tt_size_mb: 4,
        seed: 12345,
        eval_mode: tabula_shogi::eval::EvalMode::Hce,
        temperature_plies: 2,
        use_book: false,
        start_game_id: 0,
    };

    let mut engine = tabula_shogi::search::SearchEngine::new(config.tt_size_mb);
    let mut rng = SimpleRng::new(config.seed);

    let game = GameRunner::play_game(1, &config, &mut engine, &mut rng);

    assert_eq!(game.game_id, 1);
    assert!(game.total_plies > 0 && game.total_plies <= 8);
    assert_eq!(game.plies.len(), game.total_plies);

    // 最大手数に達した場合はDraw(MaxPliesExceeded)
    if game.total_plies == 8 {
        assert_eq!(game.result, GameResult::Draw(DrawReason::MaxPliesExceeded));
    }
}

#[test]
fn test_selfplay_manager_small_batch() {
    let config = SelfPlayConfig {
        num_games: 2,
        threads: 2,
        depth: 1,
        nodes: None,
        random_opening_plies: 2,
        max_plies: 6,
        resign_threshold: -3000,
        csa_output: None,
        data_output: None,
        tt_size_mb: 4,
        seed: 99999,
        eval_mode: tabula_shogi::eval::EvalMode::Hce,
        temperature_plies: 2,
        use_book: false,
        start_game_id: 0,
    };

    let stats = SelfPlayManager::run(config).expect("Small batch self-play should succeed");
    assert_eq!(stats.completed_games, 2);
    assert!(stats.total_plies > 0);
}

#[test]
fn test_search_with_temperature_behavior() {
    let mut pos = Position::startpos();
    let mut engine = tabula_shogi::search::SearchEngine::new(4);

    // 温度0.0での探索: search_fixed_depth と一致すること
    let (fixed_mv, fixed_score) = engine.search_fixed_depth(&mut pos, 1);
    let (temp_zero_mv, temp_zero_score) = engine.search_with_temperature(&mut pos, 1, 0.0, 42);
    assert_eq!(fixed_mv, temp_zero_mv);
    assert_eq!(fixed_score, temp_zero_score);

    // 温度1.0での探索: 合法手が選ばれること
    let legal_moves = tabula_shogi::movegen::MoveGenerator::generate_legal_moves(&mut pos);
    let (temp_mv, score) = engine.search_with_temperature(&mut pos, 1, 1.0, 12345);
    assert!(temp_mv.is_some());
    assert!(legal_moves.contains(&temp_mv.unwrap()));
    // 序盤の評価値は妥当な範囲内であること
    assert!(score.abs() < 500);
}

#[test]
fn test_texel_tuning_convergence() {
    // 合成データセットによる損失収束テスト
    let pos_start = Position::startpos();
    let mut pos_black_adv = Position::startpos();
    // 先手有利局面 (角得)
    pos_black_adv.hand[Color::Black.index()][PieceType::Bishop.hand_index().unwrap()] = 1;

    let feat_start = PositionFeatures::extract(&pos_start, 0.5); // 引分
    let feat_black_adv = PositionFeatures::extract(&pos_black_adv, 1.0); // 先手勝ち

    let dataset = vec![feat_start, feat_black_adv];
    let initial_params = TunableParams::default();

    let (tuned, initial_loss, final_loss) = TexelTuner::train_adam(
        &dataset,
        &initial_params,
        25,  // 25 epochs
        5.0, // learning rate
        TexelTuner::DEFAULT_K,
    );

    assert!(
        final_loss <= initial_loss,
        "Final MSE loss ({final_loss}) should be less than or equal to initial loss ({initial_loss})"
    );
    // 駒価値が最低閾値(10.0以上)を維持していることを検証
    for &v in &tuned.piece_values {
        assert!(v >= 10.0);
    }
}

#[test]
fn test_dataset_load_sampled() {
    let tmp_path = "test_sampled_dataset.tsv";
    let pos_start = Position::startpos();

    // 100件のテスト用エントリーを作成
    let mut entries = Vec::new();
    for i in 1..=100 {
        entries.push(DatasetEntry {
            sfen: pos_start.to_sfen(),
            score: i,
            result: if i % 2 == 0 { 1.0 } else { 0.0 },
            move_usi: "7g7f".to_string(),
        });
    }

    DatasetHandler::append_to_file(tmp_path, &entries).expect("Write test dataset");

    // 20件サンプリング (最新50% = 10件, 過去50% = 10件)
    let sampled =
        DatasetHandler::load_sampled(tmp_path, 20, 0.5, 12345).expect("Load sampled dataset");

    assert_eq!(sampled.len(), 20, "Should sample exactly 20 entries");

    // クリーンアップ
    let _ = std::fs::remove_file(tmp_path);
}

#[test]
fn test_dataset_relabel_deep() {
    let pos_start = Position::startpos();
    let mut entries = vec![
        DatasetEntry {
            sfen: pos_start.to_sfen(),
            score: 9999,
            result: 0.5,
            move_usi: "7g7f".to_string(),
        };
        4
    ];

    let successes = tabula_shogi::selfplay::relabel_deep(
        &mut entries,
        4,
        1,
        2,
        &tabula_shogi::eval::EvalMode::Hce,
    );
    assert_eq!(successes.len(), 4, "All valid positions should succeed");

    for entry in &entries {
        assert_ne!(
            entry.score, 9999,
            "Score should be re-evaluated and updated"
        );
    }
}

#[test]
fn test_streaming_batch_reader() {
    use tabula_shogi::selfplay::DatasetBatchReader;

    let temp = TestTempDir::new("streaming_dataset");
    let test_path = temp.file_path("test_streaming_dataset.tsv");
    let pos_start = Position::startpos();
    let entries = vec![
        DatasetEntry {
            sfen: pos_start.to_sfen(),
            score: 10,
            result: 1.0,
            move_usi: "7g7f".to_string(),
        };
        15
    ];
    DatasetHandler::append_to_file(&test_path, &entries).expect("Failed to write test dataset");

    // バッチサイズ 4 でストリーミング読込 (4, 4, 4, 3, None)
    let mut reader = DatasetBatchReader::from_file(&test_path, 4).expect("Failed to open reader");
    let mut total_read = 0;
    let mut batch_count = 0;

    while let Some(batch) = reader.next_batch().expect("Failed to read next batch") {
        batch_count += 1;
        total_read += batch.len();
        if batch_count <= 3 {
            assert_eq!(batch.len(), 4);
        } else {
            assert_eq!(batch.len(), 3);
        }
    }

    assert_eq!(total_read, 15);
    assert_eq!(batch_count, 4);
}

#[test]
fn test_selfplay_config_use_book_default() {
    let default_cfg = SelfPlayConfig::default();
    assert!(
        !default_cfg.use_book,
        "SelfPlayConfig::default() must have use_book = false for Tabula Rasa"
    );
    assert_eq!(
        default_cfg.nodes, None,
        "SelfPlayConfig::default() must default nodes to None to preserve fixed-depth behavior"
    );
}

#[test]
fn test_selfplay_fixed_nodes_preserves_opening_sampling_and_bounds_post_opening() {
    let seed = 0xCAFE_BABE_1234_5678u64;

    // 1. Zero node limit must fail closed in SelfPlayManager::run (even when num_games == 0).
    let zero_cfg = SelfPlayConfig {
        num_games: 0,
        nodes: Some(0),
        ..Default::default()
    };
    let err = SelfPlayManager::run(zero_cfg)
        .expect_err("nodes = Some(0) must fail closed in SelfPlayManager::run");
    assert!(err.contains("--nodes"), "unexpected error message: {err}");

    // 2. Opening temperature-sampling plies (ply <= temperature_plies) must remain identical
    //    to fixed-depth mode (depth = 1), while post-opening plies (ply > temperature_plies)
    //    use iterative deepening bounded by nodes (overriding a lower engine.max_nodes cap).
    let fixed_depth_cfg = SelfPlayConfig {
        depth: 1,
        nodes: None,
        temperature_plies: 4,
        random_opening_plies: 2,
        max_plies: 6,
        tt_size_mb: 4,
        seed,
        use_book: false,
        ..Default::default()
    };
    let fixed_nodes_cfg = SelfPlayConfig {
        nodes: Some(1_200),
        ..fixed_depth_cfg.clone()
    };

    let mut depth_engine = tabula_shogi::search::SearchEngine::new(4).with_use_book(false);
    let mut depth_rng = SimpleRng::new(seed);
    let depth_game = GameRunner::play_game(1, &fixed_depth_cfg, &mut depth_engine, &mut depth_rng);

    let mut nodes_engine = tabula_shogi::search::SearchEngine::new(4).with_use_book(false);
    let mut nodes_rng = SimpleRng::new(seed);
    let nodes_game = GameRunner::play_game(1, &fixed_nodes_cfg, &mut nodes_engine, &mut nodes_rng);

    assert_eq!(depth_game.total_plies, 6);
    assert_eq!(nodes_game.total_plies, 6);

    // Opening temperature plies (1..=4) must produce identical moves and scores.
    for ply_idx in 0..4 {
        assert_eq!(
            nodes_game.plies[ply_idx].sfen,
            depth_game.plies[ply_idx].sfen,
            "opening ply {} SFEN diverged under fixed-nodes mode",
            ply_idx + 1
        );
        assert_eq!(
            nodes_game.plies[ply_idx].mv,
            depth_game.plies[ply_idx].mv,
            "opening ply {} move diverged under fixed-nodes mode",
            ply_idx + 1
        );
        assert_eq!(
            nodes_game.plies[ply_idx].score,
            depth_game.plies[ply_idx].score,
            "opening ply {} score diverged under fixed-nodes mode",
            ply_idx + 1
        );
    }

    // Final move (ply 6 > temperature_plies=4) ran iterative deepening bounded by 1_200 nodes
    // (exceeding depth-1 fixed-depth node count while never exceeding the 1_200 budget).
    assert!(
        nodes_engine.nodes() > depth_engine.nodes() && nodes_engine.nodes() <= 1_200,
        "post-opening fixed-nodes search must exceed depth-1 nodes ({}) and stay <= 1200, got {}",
        depth_engine.nodes(),
        nodes_engine.nodes()
    );
    assert_eq!(
        nodes_engine.max_nodes, None,
        "play_game must restore caller engine.max_nodes"
    );

    // Also verify post-opening fixed-nodes overrides an explicit lower engine.max_nodes cap.
    nodes_engine.clear();
    nodes_engine.max_nodes = Some(40);
    let override_cfg = SelfPlayConfig {
        depth: 1,
        nodes: Some(600),
        temperature_plies: 0,
        random_opening_plies: 0,
        max_plies: 2,
        tt_size_mb: 4,
        seed,
        use_book: false,
        ..Default::default()
    };
    let mut override_rng = SimpleRng::new(seed);
    let override_game =
        GameRunner::play_game(2, &override_cfg, &mut nodes_engine, &mut override_rng);
    assert_eq!(override_game.total_plies, 2);
    assert_eq!(nodes_engine.max_nodes, Some(40));
    assert!(
        nodes_engine.nodes() > 40 && nodes_engine.nodes() <= 600,
        "fixed-nodes post-opening search must override lower engine.max_nodes (40) and stay <= 600, got {}",
        nodes_engine.nodes()
    );
}

#[test]
fn test_selfplay_cli_parses_defaults_and_nodes_and_help_documents_opening_behavior() {
    use tabula_shogi::selfplay::{SelfPlayCliAction, parse_selfplay_cli_args, selfplay_help_text};

    let help = selfplay_help_text();
    assert!(help.contains("--nodes"), "help must document --nodes");
    assert!(
        help.contains("temperature") && help.contains("--depth"),
        "help must clearly document that opening temperature-sampling plies remain on --depth"
    );

    let SelfPlayCliAction::Run(default_cfg) =
        parse_selfplay_cli_args(&[]).expect("empty args must parse to defaults")
    else {
        panic!("expected Run action");
    };
    assert_eq!(default_cfg.nodes, None);
    assert_eq!(default_cfg.depth, 3);
    assert!(!default_cfg.use_book);

    let to_args = |xs: &[&str]| xs.iter().map(|s| (*s).to_string()).collect::<Vec<_>>();

    let SelfPlayCliAction::Run(space_cfg) =
        parse_selfplay_cli_args(&to_args(&["--nodes", "5000", "--depth", "2", "-g", "4"]))
            .expect("space-separated --nodes must parse")
    else {
        panic!("expected Run action");
    };
    assert_eq!(space_cfg.nodes, Some(5_000));
    assert_eq!(space_cfg.depth, 2);
    assert_eq!(space_cfg.num_games, 4);

    let SelfPlayCliAction::Run(inline_cfg) =
        parse_selfplay_cli_args(&to_args(&["--nodes=7500", "--depth=1"]))
            .expect("inline --nodes=N must parse")
    else {
        panic!("expected Run action");
    };
    assert_eq!(inline_cfg.nodes, Some(7_500));
    assert_eq!(inline_cfg.depth, 1);

    assert!(matches!(
        parse_selfplay_cli_args(&to_args(&["--help"])).unwrap(),
        SelfPlayCliAction::Help
    ));
}

#[test]
fn test_selfplay_cli_binary_fails_closed_and_runs_fixed_nodes_end_to_end() {
    use std::process::Command;

    let bin = env!("CARGO_BIN_EXE_tabula-shogi");
    let invalid_cases: &[(&str, &[&str])] = &[
        ("nodes zero", &["--nodes", "0"]),
        ("nodes inline zero", &["--nodes=0"]),
        ("nodes negative", &["--nodes", "-5"]),
        ("nodes non-numeric", &["--nodes", "abc"]),
        ("nodes empty space", &["--nodes", ""]),
        ("nodes empty inline", &["--nodes="]),
        ("nodes missing value", &["--nodes"]),
        ("depth zero", &["--depth", "0"]),
        ("threads zero", &["--threads", "0"]),
        ("max-plies zero", &["--max-plies", "0"]),
        ("tt-size zero", &["--tt-size", "0"]),
        ("csa empty", &["--csa", ""]),
        ("data empty inline", &["--data="]),
        ("unknown flag", &["--does-not-exist", "1"]),
        ("bool flag with value", &["--use-book=true"]),
    ];

    for (label, extra_args) in invalid_cases {
        let output = Command::new(bin)
            .arg("selfplay")
            .args(*extra_args)
            .output()
            .unwrap_or_else(|e| panic!("failed to spawn binary for case '{label}': {e}"));
        assert!(
            !output.status.success(),
            "case '{label}' ({extra_args:?}) must exit non-zero, stdout={}, stderr={}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            !stderr.contains("Warning:"),
            "case '{label}' must fail closed without warning fallback, got stderr: {stderr}"
        );
    }

    // End-to-end fixed-nodes selfplay run preserves CSA and TSV training dataset compatibility.
    let tmp = TestTempDir::new("selfplay_nodes_cli_e2e");
    let csa_path = tmp.file_path("games.csa");
    let data_path = tmp.file_path("dataset.tsv");

    let output = Command::new(bin)
        .args([
            "selfplay",
            "--games",
            "1",
            "--threads",
            "1",
            "--depth",
            "1",
            "--nodes",
            "300",
            "--random-opening",
            "2",
            "--max-plies",
            "30",
            "--seed",
            "42",
            "--csa",
            &csa_path,
            "--data",
            &data_path,
        ])
        .output()
        .expect("failed to execute tabula-shogi selfplay");
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success(),
        "selfplay --nodes CLI must succeed, stdout:\n{stdout}\nstderr:\n{stderr}"
    );
    assert!(
        stdout.contains("FixedNodes(300"),
        "stdout must report FixedNodes mode, got:\n{stdout}"
    );

    let csa_text = std::fs::read_to_string(&csa_path).expect("CSA file must be created");
    assert!(csa_text.contains("V2.2"));
    assert!(csa_text.contains("N+TabulaShogi"));

    let entries = DatasetHandler::load_from_file(&data_path).expect("TSV dataset must parse");
    assert!(
        !entries.is_empty(),
        "fixed-nodes selfplay must emit valid training dataset records"
    );
    for entry in &entries {
        assert!(
            Position::from_sfen(&entry.sfen).is_ok(),
            "dataset SFEN must be valid: {}",
            entry.sfen
        );
        assert!(
            (entry.result - 0.0).abs() < 1e-6
                || (entry.result - 0.5).abs() < 1e-6
                || (entry.result - 1.0).abs() < 1e-6
        );
    }
}

#[test]
fn test_selfplay_declaration_win_outcome_csa_kachi_and_ply_exclusion() {
    use tabula_shogi::search::SearchEngine;
    use tabula_shogi::selfplay::SelfPlayStats;

    let black_decl_sfen = "K4+P+L+N+S/3GGSS2/4PP3/9/9/9/9/9/8k b 2R1B3P 1";
    let white_decl_sfen = "K8/9/9/9/9/9/3pp4/2ssgg3/+s+n+l+p4k w 2r1b2p 1";
    // Black has only K at 9a; any legal king move leaves White declaration-eligible on ply 2.
    let one_ply_to_white_decl_sfen = "K8/9/9/9/9/9/3pp4/2ssgg3/+s+n+l+p4k b 2r1b2p 1";
    // Black K at 9d enters enemy zone on ply 1 (9d9c / 9d8c), White K at 1i cannot interfere,
    // and Black declares win on ply 3.
    // (Replaces the earlier `2R1B3P` hand fixture where `B*3g` is actually a forced mate.)
    let two_plies_to_black_decl_sfen = "1RRBBGGGG/1PPPPPPPP/9/K8/9/9/9/9/8k b - 1";

    let mut engine = SearchEngine::new(4).with_use_book(false);
    let mut rng = SimpleRng::new(0x5eed_cafe);

    // 1. Immediate Black declaration win during both temperature-sampling and search phases
    //    (fixed-depth and fixed-nodes).
    for (label, temp_plies, nodes) in [
        ("temperature phase", 4usize, None),
        ("fixed-depth search phase", 0usize, None),
        ("fixed-nodes search phase", 0usize, Some(500u64)),
    ] {
        let cfg = SelfPlayConfig {
            depth: 2,
            nodes,
            temperature_plies: temp_plies,
            max_plies: 10,
            use_book: false,
            ..Default::default()
        };
        let pos = Position::from_sfen(black_decl_sfen).unwrap();
        assert!(pos.can_declare_win(), "{label}");
        let rec = GameRunner::play_game_from_position(1, pos, &cfg, &mut engine, &mut rng);
        assert_eq!(
            rec.result,
            GameResult::BlackWin(GameEndReason::DeclarationWin),
            "{label}"
        );
        assert_eq!(rec.result.score_black(), 1.0, "{label}");
        assert_eq!(rec.result.to_csa_end_comment(), "%KACHI", "{label}");
        assert!(
            rec.plies.is_empty(),
            "{label}: declaration turn must not be appended to recorded plies"
        );
        assert_eq!(rec.total_plies, 0, "{label}");
    }

    // 2. Immediate White declaration win -> 0.0 for Black, %KACHI, no ply pushed.
    let search_cfg = SelfPlayConfig {
        depth: 2,
        temperature_plies: 0,
        max_plies: 10,
        use_book: false,
        ..Default::default()
    };
    let rec_w = GameRunner::play_game_from_position(
        2,
        Position::from_sfen(white_decl_sfen).unwrap(),
        &search_cfg,
        &mut engine,
        &mut rng,
    );
    assert_eq!(
        rec_w.result,
        GameResult::WhiteWin(GameEndReason::DeclarationWin)
    );
    assert_eq!(rec_w.result.score_black(), 0.0);
    assert_eq!(rec_w.result.to_csa_end_comment(), "%KACHI");
    assert!(rec_w.plies.is_empty());
    assert_eq!(rec_w.total_plies, 0);

    // 3. 1 ply played (Black), then White declares on ply 2:
    //    declaration turn excluded, ply 1 gets White-win label (0.0 for Black).
    let rec_1ply_w = GameRunner::play_game_from_position(
        3,
        Position::from_sfen(one_ply_to_white_decl_sfen).unwrap(),
        &search_cfg,
        &mut engine,
        &mut rng,
    );
    assert_eq!(
        rec_1ply_w.result,
        GameResult::WhiteWin(GameEndReason::DeclarationWin)
    );
    assert_eq!(rec_1ply_w.total_plies, 1);
    assert_eq!(rec_1ply_w.plies.len(), 1);
    assert_eq!(rec_1ply_w.plies[0].ply, 1);
    assert_eq!(rec_1ply_w.plies[0].side_to_move, Color::Black);
    let entries_w = DatasetHandler::extract_entries_checked(&rec_1ply_w, 1).unwrap();
    assert_eq!(entries_w.len(), 1);
    assert_eq!(entries_w[0].result, 0.0);

    // 4. 2 plies played (Black enters zone on ply 1, White replies ply 2), then Black declares on ply 3:
    //    declaration turn excluded, preceding plies carry 1.0 (Black) and 0.0 (White).
    let rec_2ply_b = GameRunner::play_game_from_position(
        4,
        Position::from_sfen(two_plies_to_black_decl_sfen).unwrap(),
        &search_cfg,
        &mut engine,
        &mut rng,
    );
    assert_eq!(
        rec_2ply_b.result,
        GameResult::BlackWin(GameEndReason::DeclarationWin)
    );
    assert_eq!(rec_2ply_b.total_plies, 2);
    assert_eq!(rec_2ply_b.plies.len(), 2);
    assert_eq!(rec_2ply_b.plies[0].side_to_move, Color::Black);
    assert_eq!(rec_2ply_b.plies[1].side_to_move, Color::White);
    let entries_b = DatasetHandler::extract_entries_checked(&rec_2ply_b, 1).unwrap();
    assert_eq!(entries_b.len(), 2);
    assert_eq!(entries_b[0].result, 1.0);
    assert_eq!(entries_b[1].result, 0.0);

    // 5. SelfPlayStats counts DeclarationWin as decisive wins (not draws).
    let mut stats = SelfPlayStats::default();
    stats.update(&rec_2ply_b);
    stats.update(&rec_1ply_w);
    assert_eq!(stats.completed_games, 2);
    assert_eq!(stats.black_wins, 1);
    assert_eq!(stats.white_wins, 1);
    assert_eq!(stats.draws_sennichite, 0);
    assert_eq!(stats.draws_max_plies, 0);

    // 6. CsaSerializer emits `%KACHI` for both Black and White declaration wins.
    let mv1 = Move::normal(Square::new(6, 6), Square::new(6, 5), false);
    for decl_result in [
        GameResult::BlackWin(GameEndReason::DeclarationWin),
        GameResult::WhiteWin(GameEndReason::DeclarationWin),
    ] {
        let csa_rec = GameRecord {
            game_id: 10,
            plies: vec![PlyRecord {
                ply: 1,
                sfen: Position::startpos().to_sfen(),
                side_to_move: Color::Black,
                mv: mv1,
                score: 100,
            }],
            result: decl_result,
            total_plies: 1,
        };
        let csa_text = CsaSerializer::serialize_game(&csa_rec);
        assert!(csa_text.contains("V2.2"));
        assert!(csa_text.contains("+7776FU"));
        assert!(
            csa_text.ends_with("\n%KACHI\n"),
            "CSA output must end with %KACHI for {decl_result:?}, got:\n{csa_text}"
        );
    }
}

#[test]
fn test_selfplay_termination_priority_order_on_max_plies_boundary() {
    use tabula_shogi::movegen::MoveGenerator;
    use tabula_shogi::search::SearchEngine;

    let mut engine = SearchEngine::new(4).with_use_book(false);
    let mut rng = SimpleRng::new(0x1357_2468);

    // 1. Checkmate on the final allowed ply beats max-plies draw:
    //    Black has 1-ply mate (G*5b) on ply 1 with max_plies = 1.
    //    After G*5b, pos.ply == 2 (> max_plies) AND White has 0 legal moves -> Checkmate wins.
    let mate_in_one_sfen = "4k4/9/4P4/9/9/9/9/9/4K4 b G 1";
    let mate_cfg = SelfPlayConfig {
        depth: 2,
        temperature_plies: 0,
        max_plies: 1,
        use_book: false,
        ..Default::default()
    };
    let mate_rec = GameRunner::play_game_from_position(
        1,
        Position::from_sfen(mate_in_one_sfen).unwrap(),
        &mate_cfg,
        &mut engine,
        &mut rng,
    );
    assert_eq!(
        mate_rec.result,
        GameResult::BlackWin(GameEndReason::Checkmate),
        "Checkmate delivered on the final allowed ply must beat max-plies draw"
    );
    assert_eq!(mate_rec.total_plies, 1);

    // 2. Max-plies draw beats entering-king declaration win:
    //    2a. Black plays ply 1 (final allowed ply), leaving White declaration-eligible on ply 2 (> max_plies=1).
    let one_ply_to_white_decl_sfen = "K8/9/9/9/9/9/3pp4/2ssgg3/+s+n+l+p4k b 2r1b2p 1";
    let max_beats_decl_rec = GameRunner::play_game_from_position(
        2,
        Position::from_sfen(one_ply_to_white_decl_sfen).unwrap(),
        &mate_cfg,
        &mut engine,
        &mut rng,
    );
    assert_eq!(
        max_beats_decl_rec.result,
        GameResult::Draw(DrawReason::MaxPliesExceeded),
        "Declaration after max_plies must be disallowed in favor of max-plies draw"
    );
    assert_eq!(max_beats_decl_rec.total_plies, 1);

    //    2b. Starting directly at a declaration-eligible position when pos.ply > max_plies (max_plies = 0).
    let black_decl_sfen = "K4+P+L+N+S/3GGSS2/4PP3/9/9/9/9/9/8k b 2R1B3P 1";
    let zero_ply_cfg = SelfPlayConfig {
        depth: 2,
        temperature_plies: 0,
        max_plies: 0,
        use_book: false,
        ..Default::default()
    };
    let zero_ply_rec = GameRunner::play_game_from_position(
        3,
        Position::from_sfen(black_decl_sfen).unwrap(),
        &zero_ply_cfg,
        &mut engine,
        &mut rng,
    );
    assert_eq!(
        zero_ply_rec.result,
        GameResult::Draw(DrawReason::MaxPliesExceeded),
        "Max-plies draw must take precedence over declaration win at ply > max_plies"
    );
    assert_eq!(zero_ply_rec.total_plies, 0);

    // 3. 4-fold repetition beats max-plies draw and declaration win:
    //    Repeat a declaration-eligible position 4 times via legal king moves so repetition_count() == 4,
    //    can_declare_win() == true, and pos.ply > max_plies.
    let mut rep_pos = Position::from_sfen(black_decl_sfen).unwrap();
    let cycle = ["9a8a", "1i2i", "8a9a", "2i1i"];
    for _ in 0..3 {
        for usi in cycle {
            let mv = Move::from_usi(usi).unwrap();
            assert!(
                MoveGenerator::generate_legal_moves(&mut rep_pos).contains(&mv),
                "cycle move {usi} must be legal"
            );
            rep_pos.do_move(mv);
        }
    }
    assert_eq!(rep_pos.repetition_count(), 4);
    assert!(rep_pos.can_declare_win());
    let rep_cfg = SelfPlayConfig {
        depth: 2,
        temperature_plies: 0,
        max_plies: 5, // rep_pos.ply == 13 > 5
        use_book: false,
        ..Default::default()
    };
    let rep_rec = GameRunner::play_game_from_position(4, rep_pos, &rep_cfg, &mut engine, &mut rng);
    assert_eq!(
        rep_rec.result,
        GameResult::Draw(DrawReason::Sennichite),
        "4-fold repetition must beat max-plies draw and declaration win"
    );
    assert_eq!(rep_rec.total_plies, 0);

    // 4. Checkmate (no legal moves) beats entering-king declaration win.
    let mut no_moves_pos = Position::from_sfen("KRRBBPPPP/NNNNLLLLP/9/9/9/9/9/9/8k b - 1").unwrap();
    assert!(no_moves_pos.can_declare_win());
    assert!(MoveGenerator::generate_legal_moves(&mut no_moves_pos).is_empty());
    let no_moves_cfg = SelfPlayConfig {
        depth: 2,
        temperature_plies: 0,
        max_plies: 10,
        use_book: false,
        ..Default::default()
    };
    let no_moves_rec =
        GameRunner::play_game_from_position(5, no_moves_pos, &no_moves_cfg, &mut engine, &mut rng);
    assert_eq!(
        no_moves_rec.result,
        GameResult::WhiteWin(GameEndReason::Checkmate),
        "No-legal-moves checkmate check must precede declaration win"
    );
    assert_eq!(no_moves_rec.total_plies, 0);
}
