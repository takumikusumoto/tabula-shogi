mod common;
use common::TestTempDir;
use std::fs;
use tabula_shogi::arena::{
    LoopArenaParams, LoopConfig, LoopStoragePaths, LoopTrainingParams, LoopWorkspace, MatchResult,
    PromotionVerdict, SelfImprovementLoop, Sprt, SprtConfig, SprtStatus,
};
use tabula_shogi::eval::EvalMode;
use tabula_shogi::eval::halfkp::HalfKPEvaluator;
use tabula_shogi::eval::halfkp_trainer::{
    DEFAULT_SIGMOID_K, HalfKPInitPolicy, HalfKPTargetPolicy, HalfKPTrainSessionConfig,
    HalfKPTrainSource, inspect_halfkp_checkpoint, train_halfkp_session,
};
use tabula_shogi::selfplay::dataset::DatasetEntry;

#[test]
fn test_halfkp_autonomous_loop_single_iteration() {
    let ws = TestTempDir::new("hkp_loop_test");
    let data_path = ws.file_path("data.tsv");
    let deep_data_path = ws.file_path("deep.tsv");
    let best_path = ws.file_path("best.bin");
    let cand_path = ws.file_path("cand.bin");
    let cand_ckpt_path = ws.file_path("cand_ckpt.bin");
    let state_path = ws.file_path("state.txt");
    let summary_path = ws.file_path("summary.csv");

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
            lr: 0.001,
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

    // 1. 自己対局データセットが生成されていることを確認
    assert!(fs::metadata(&data_path).is_ok(), "Dataset must be created");

    // 2. 候補モデル（HalfKPバイナリ）が正常保存され、読み込み可能であることを検証
    assert!(
        fs::metadata(&cand_path).is_ok(),
        "Candidate model must be saved"
    );
    let loaded_eval = HalfKPEvaluator::load_from_file(&cand_path);
    assert!(
        loaded_eval.is_ok(),
        "Candidate model must load successfully"
    );

    // 3. 候補チェックポイント（AdamWモーメンタムバイナリ）が正常保存され、読み込み可能であることを検証
    assert!(
        fs::metadata(&cand_ckpt_path).is_ok(),
        "Candidate AdamW checkpoint must be saved"
    );
    let ckpt_summary = inspect_halfkp_checkpoint(&cand_ckpt_path);
    assert!(
        ckpt_summary.is_ok(),
        "Candidate AdamW checkpoint must load successfully"
    );

    // 4. 世代番号が永続化されていることを確認
    assert!(
        fs::metadata(&state_path).is_ok(),
        "State file must be written"
    );
    let saved_gen = fs::read_to_string(&state_path).unwrap();
    assert_eq!(saved_gen.trim(), "1");

    // 5. 進捗サマリ CSV が出力されていることを確認
    assert!(
        fs::metadata(&summary_path).is_ok(),
        "Summary CSV must be written"
    );
    let summary_content = fs::read_to_string(&summary_path).unwrap();
    assert!(summary_content.contains("generation,timestamp,champion_mode"));
    assert!(summary_content.lines().count() >= 2);
}

#[test]
fn test_halfkp_loop_memory_release_and_checkpoint_continuation() {
    let ws = TestTempDir::new("hkp_cont_test");
    let data_path = ws.file_path("data.tsv");
    let deep_data_path = ws.file_path("deep.tsv");
    let best_path = ws.file_path("best.bin");
    let cand_path = ws.file_path("cand.bin");
    let cand_ckpt_path = ws.file_path("cand_ckpt.bin");
    let state_path = ws.file_path("state.txt");
    let summary_path = ws.file_path("summary.csv");

    // 事前に 1 ステップ学習済みの Training Checkpoint を作成
    let mut seed_entries = vec![DatasetEntry {
        sfen: "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1".to_string(),
        score: 100,
        result: 1.0,
        move_usi: "7g7f".to_string(),
    }];
    train_halfkp_session(
        HalfKPTrainSessionConfig {
            init: HalfKPInitPolicy::Fresh,
            target: HalfKPTargetPolicy::OutcomeOnly,
            epochs: 1,
            batch_size: 1,
            lr: 0.01,
            k: DEFAULT_SIGMOID_K,
            model_output_path: None,
            checkpoint_output_path: Some(cand_ckpt_path.clone()),
            checkpoint_interval_batches: 0,
            persist_each_epoch: false,
        },
        HalfKPTrainSource::InMemory {
            entries: &mut seed_entries,
            shuffle_seed: 1,
        },
    )
    .expect("Failed to create seed checkpoint");
    let before_ckpt =
        inspect_halfkp_checkpoint(&cand_ckpt_path).expect("Seed checkpoint must be inspectable");

    let config = LoopConfig {
        iterations: 1,
        start_iteration: Some(2),
        games_per_iteration: 4,
        arena: LoopArenaParams {
            eval_pairs: 2,
            threads: 2,
            depth: 1,
            min_promotion_games: 20,
            ..Default::default()
        },
        training: LoopTrainingParams {
            epochs: 1,
            lr: 0.001,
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

    // チェックポイントから Resume されて学習が実行され、オプティマイザステップが前進したことを検証
    let continued_ckpt = inspect_halfkp_checkpoint(&cand_ckpt_path)
        .expect("Must be able to load continued checkpoint");
    assert!(
        continued_ckpt.total_feature_steps > before_ckpt.total_feature_steps,
        "Total feature steps should advance from {}, got {}",
        before_ckpt.total_feature_steps,
        continued_ckpt.total_feature_steps
    );
    assert!(
        continued_ckpt.beta1_pow < before_ckpt.beta1_pow,
        "Adam beta1_pow should decay further from {}, got {}",
        before_ckpt.beta1_pow,
        continued_ckpt.beta1_pow
    );

    // 世代番号が 2 に更新されていることを確認
    let saved_gen = fs::read_to_string(&state_path).unwrap();
    assert_eq!(saved_gen.trim(), "2");
}

#[test]
fn test_halfkp_loop_fails_closed_on_corrupt_checkpoint() {
    let ws = TestTempDir::new("hkp_corrupt_ckpt_test");
    let cand_ckpt_path = ws.file_path("cand_ckpt.bin");
    fs::write(&cand_ckpt_path, vec![0u8; 64]).unwrap();

    let config = LoopConfig {
        iterations: 1,
        start_iteration: Some(1),
        games_per_iteration: 2,
        arena: LoopArenaParams {
            eval_pairs: 1,
            threads: 1,
            depth: 1,
            min_promotion_games: 20,
            ..Default::default()
        },
        training: LoopTrainingParams {
            epochs: 1,
            lr: 0.001,
            batch_size: 16,
            ..Default::default()
        },
        paths: LoopStoragePaths {
            state_path: ws.file_path("state.txt"),
            data_path: ws.file_path("data.tsv"),
            deep_data_path: ws.file_path("deep.tsv"),
            best_model_path: ws.file_path("best.bin"),
            candidate_model_path: ws.file_path("cand.bin"),
            candidate_ckpt_path: cand_ckpt_path,
            summary_path: ws.file_path("summary.csv"),
        },
        ..Default::default()
    };

    let res = SelfImprovementLoop::run(&config);
    assert!(
        res.is_err(),
        "Loop must fail closed when candidate checkpoint is corrupted"
    );
}

#[test]
fn test_halfkp_loop_rejects_best_and_checkpoint_path_collision() {
    let ws = TestTempDir::new("hkp_ckpt_collision_test");
    let shared = ws.file_path("models/shared.bin");
    let shared_alias = ws.file_path("models/./shared.bin");

    let config = LoopConfig {
        iterations: 1,
        start_iteration: Some(1),
        games_per_iteration: 1,
        arena: LoopArenaParams {
            eval_pairs: 1,
            threads: 1,
            depth: 1,
            min_promotion_games: 20,
            ..Default::default()
        },
        training: LoopTrainingParams {
            epochs: 1,
            lr: 0.001,
            batch_size: 16,
            ..Default::default()
        },
        paths: LoopStoragePaths {
            state_path: ws.file_path("state.txt"),
            data_path: ws.file_path("data.tsv"),
            deep_data_path: ws.file_path("deep.tsv"),
            best_model_path: shared,
            candidate_model_path: ws.file_path("models/cand.bin"),
            candidate_ckpt_path: shared_alias,
            summary_path: ws.file_path("summary.csv"),
        },
        ..Default::default()
    };

    let res = SelfImprovementLoop::run(&config);
    assert!(
        res.is_err(),
        "Loop must reject best_model_path == candidate_ckpt_path even before files exist"
    );
}

#[test]
fn test_halfkp_loop_promotion_gate_blocks_small_samples() {
    let ws = TestTempDir::new("hkp_gate_test");
    let best_path = ws.file_path("best.bin");
    let ckpt_path = ws.file_path("cand_ckpt.bin");
    let workspace = LoopWorkspace::open(LoopStoragePaths {
        state_path: ws.file_path("state.txt"),
        data_path: ws.file_path("data.tsv"),
        deep_data_path: ws.file_path("deep.tsv"),
        best_model_path: best_path.clone(),
        candidate_model_path: ws.file_path("cand.bin"),
        candidate_ckpt_path: ckpt_path.clone(),
        summary_path: ws.file_path("summary.csv"),
    })
    .expect("workspace open should succeed");
    fs::write(&ckpt_path, b"pending-ckpt").unwrap();

    let candidate_eval = std::sync::Arc::new(HalfKPEvaluator::new());
    let mut current_best = EvalMode::Hce;

    let mut sprt = Sprt::new(SprtConfig {
        elo0: 0.0,
        elo1: 50.0,
        alpha: 0.05,
        beta: 0.05,
        min_games: 0,
    });
    sprt.record_batch(6, 0, 0);
    assert_eq!(sprt.status, SprtStatus::Pass);

    // 6連勝で SPRT Pass だが対局数が 6局 (< 20局) の状況をシミュレート
    let match_res = MatchResult {
        total_games: 6,
        wins_a: 6,
        wins_b: 0,
        draws: 0,
        win_rate_a: 1.0,
        elo_diff_a: 1000.0,
        sprt: Some(sprt),
    };

    // min_promotion_games = 20 の場合: 6局では昇格がゲートによってブロックされ、チェックポイントは維持される
    let verdict = workspace
        .apply_promotion(1, &match_res, &candidate_eval, &mut current_best, 20)
        .expect("apply_promotion should succeed");

    assert_eq!(
        verdict,
        PromotionVerdict::DeferredInsufficientGames {
            played: 6,
            required: 20,
        },
        "Promotion must be deferred when total_games < min_promotion_games (6 < 20)"
    );
    assert!(
        matches!(current_best, EvalMode::Hce),
        "Current best must remain HCE"
    );
    assert!(
        !std::path::Path::new(&best_path).exists(),
        "Best model file must not be created"
    );
    assert!(
        std::path::Path::new(&ckpt_path).exists(),
        "Candidate checkpoint must be retained when promotion is deferred"
    );
}

#[test]
fn test_halfkp_loop_promotion_gate_permits_when_threshold_met() {
    let ws = TestTempDir::new("hkp_gate_pass");
    let best_path = ws.file_path("best.bin");
    let ckpt_path = ws.file_path("cand_ckpt.bin");
    let ckpt_bak_path = format!("{ckpt_path}.bak");
    let workspace = LoopWorkspace::open(LoopStoragePaths {
        state_path: ws.file_path("state.txt"),
        data_path: ws.file_path("data.tsv"),
        deep_data_path: ws.file_path("deep.tsv"),
        best_model_path: best_path.clone(),
        candidate_model_path: ws.file_path("cand.bin"),
        candidate_ckpt_path: ckpt_path.clone(),
        summary_path: ws.file_path("summary.csv"),
    })
    .expect("workspace open should succeed");
    fs::write(&ckpt_path, b"stale-ckpt").unwrap();
    fs::write(&ckpt_bak_path, b"stale-bak").unwrap();

    let candidate_eval = std::sync::Arc::new(HalfKPEvaluator::new());
    let mut current_best = EvalMode::Hce;

    let mut sprt = Sprt::new(SprtConfig::default());
    sprt.record_batch(30, 0, 0);
    assert_eq!(sprt.status, SprtStatus::Pass);

    // 30局消化して SPRT Pass (20局以上)
    let match_res = MatchResult {
        total_games: 30,
        wins_a: 30,
        wins_b: 0,
        draws: 0,
        win_rate_a: 1.0,
        elo_diff_a: 300.0,
        sprt: Some(sprt),
    };

    // min_promotion_games = 20 の場合: 30局 >= 20局 かつ SPRT Pass なので昇格し、古いチェックポイントと .bak を整理
    let verdict = workspace
        .apply_promotion(1, &match_res, &candidate_eval, &mut current_best, 20)
        .expect("apply_promotion should succeed");

    assert_eq!(
        verdict,
        PromotionVerdict::Promote,
        "Promotion must be accepted when total_games >= min_promotion_games (30 >= 20) and SPRT Pass"
    );
    assert!(
        matches!(current_best, EvalMode::HalfKP(_)),
        "Current best must be updated to HalfKP"
    );
    assert!(
        std::path::Path::new(&best_path).exists(),
        "Best model file must be saved"
    );
    assert!(
        !std::path::Path::new(&ckpt_path).exists(),
        "Stale candidate checkpoint must be removed on promotion"
    );
    assert!(
        !std::path::Path::new(&ckpt_bak_path).exists(),
        "Stale candidate checkpoint backup must be removed on promotion"
    );

    // 保存されたモデルがロード可能であることを検証
    let loaded = HalfKPEvaluator::load_from_file(&best_path);
    assert!(loaded.is_ok(), "Promoted model must be valid HalfKP binary");
}

#[test]
fn test_halfkp_loop_fails_closed_on_unwritable_deep_pool() {
    let ws = TestTempDir::new("hkp_deep_pool_fail");
    let deep_dir = ws.file_path("deep_is_a_dir");
    fs::create_dir_all(&deep_dir).unwrap();

    let config = LoopConfig {
        iterations: 1,
        start_iteration: Some(1),
        games_per_iteration: 2,
        arena: LoopArenaParams {
            eval_pairs: 1,
            threads: 1,
            depth: 1,
            min_promotion_games: 20,
            ..Default::default()
        },
        training: LoopTrainingParams {
            epochs: 1,
            lr: 0.001,
            batch_size: 16,
            ..Default::default()
        },
        paths: LoopStoragePaths {
            state_path: ws.file_path("state.txt"),
            data_path: ws.file_path("data.tsv"),
            deep_data_path: deep_dir,
            best_model_path: ws.file_path("best.bin"),
            candidate_model_path: ws.file_path("cand.bin"),
            candidate_ckpt_path: ws.file_path("cand_ckpt.bin"),
            summary_path: ws.file_path("summary.csv"),
        },
        ..Default::default()
    };

    let res = SelfImprovementLoop::run(&config);
    assert!(
        res.is_err(),
        "Loop must fail closed when persisting deep relabeled pool fails"
    );
}

#[test]
fn test_relabel_deep_with_halfkp_champion() {
    use std::sync::Arc;
    use tabula_shogi::board::Position;
    use tabula_shogi::selfplay::dataset::DatasetEntry;
    use tabula_shogi::selfplay::relabel_deep;

    let start_pos = Position::startpos();
    let mut entries = vec![DatasetEntry {
        sfen: start_pos.to_sfen(),
        score: 9999,
        result: 0.5,
        move_usi: "7g7f".to_string(),
    }];

    let halfkp = Arc::new(HalfKPEvaluator::new());
    let eval_mode = EvalMode::HalfKP(halfkp);

    let successes = relabel_deep(&mut entries, 1, 1, 1, &eval_mode);
    assert_eq!(successes.len(), 1, "HalfKP deep relabeling must succeed");
    assert_ne!(
        entries[0].score, 9999,
        "Score must be re-evaluated using HalfKP model"
    );
}

#[test]
fn test_relabel_deep_min_accept_depth_and_hygiene_filters() {
    use tabula_shogi::board::Position;
    use tabula_shogi::selfplay::{
        RELABEL_MAX_ABS_EVAL_CP, RelabelConfig, compute_relabel_min_accept_depth,
        relabel_deep_with_config,
    };

    // min_accept_depth boundary rules
    assert_eq!(compute_relabel_min_accept_depth(4, 2), 3);
    assert_eq!(compute_relabel_min_accept_depth(5, 3), 4);
    assert_eq!(compute_relabel_min_accept_depth(6, 4), 5);
    assert_eq!(compute_relabel_min_accept_depth(3, 3), 3);
    assert_eq!(compute_relabel_min_accept_depth(1, 2), 1);
    assert_eq!(compute_relabel_min_accept_depth(2, 0), 1);

    let start_sfen = Position::startpos().to_sfen();
    // Black king on 5i in check from White rook on 5h (White king on 5a not in check)
    let in_check_sfen = "4k4/9/9/9/9/9/9/4r4/4K4 b - 1".to_string();
    let in_check_pos = Position::from_sfen(&in_check_sfen).unwrap();
    assert!(in_check_pos.is_in_check(in_check_pos.side_to_move));
    assert!(!in_check_pos.is_in_check(in_check_pos.side_to_move.opposite()));

    // 1-ply mate position (not in check, MateProven / mate score)
    let mate_sfen = "4k4/3p1p3/4G4/9/9/9/9/9/4K4 b G 30".to_string();
    let mate_pos = Position::from_sfen(&mate_sfen).unwrap();
    assert!(!mate_pos.is_in_check(mate_pos.side_to_move));

    // Extreme material advantage (> 3000 cp) without check or drop explosion
    let extreme_sfen = "4k4/9/9/9/9/9/2R3R2/1B5B1/LNSGKGSNL b - 1".to_string();
    let extreme_pos = Position::from_sfen(&extreme_sfen).unwrap();
    assert!(!extreme_pos.is_in_check(extreme_pos.side_to_move));
    assert!(
        tabula_shogi::eval::Evaluator::evaluate(&extreme_pos) > RELABEL_MAX_ABS_EVAL_CP,
        "fixture must exceed RELABEL_MAX_ABS_EVAL_CP"
    );

    let mut entries = vec![
        DatasetEntry {
            sfen: start_sfen.clone(),
            score: 111,
            result: 0.5,
            move_usi: "7g7f".to_string(),
        },
        DatasetEntry {
            sfen: in_check_sfen,
            score: 222,
            result: 0.5,
            move_usi: "5i4h".to_string(),
        },
        DatasetEntry {
            sfen: mate_sfen,
            score: 333,
            result: 1.0,
            move_usi: "G*5b".to_string(),
        },
        DatasetEntry {
            sfen: extreme_sfen,
            score: 444,
            result: 1.0,
            move_usi: "7g7f".to_string(),
        },
        DatasetEntry {
            sfen: "not-a-valid-sfen".to_string(),
            score: 555,
            result: 0.5,
            move_usi: "7g7f".to_string(),
        },
    ];

    let cfg = RelabelConfig {
        depth: 2,
        selfplay_depth: 1,
        max_nodes: 30_000,
        threads: 4,
        max_abs_eval_cp: RELABEL_MAX_ABS_EVAL_CP,
    };
    let count = entries.len();
    let report = relabel_deep_with_config(&mut entries, count, &cfg, &EvalMode::Hce);

    assert_eq!(report.attempted, 5);
    assert_eq!(report.min_accept_depth, 2);
    assert_eq!(report.full, 1, "only startpos must be accepted as full");
    assert_eq!(report.salvaged, 0);
    assert_eq!(report.entries.len(), 1);
    assert_eq!(report.entries[0].sfen, start_sfen);
    assert!(report.entries[0].score.abs() <= RELABEL_MAX_ABS_EVAL_CP);
    assert_eq!(report.discarded, 4);
    assert_eq!(report.discarded_in_check, 1);
    assert_eq!(report.discarded_extreme_eval, 2);
    assert_eq!(report.discarded_invalid_sfen, 1);
    assert_eq!(
        report.full + report.salvaged + report.discarded,
        report.attempted
    );

    // Discarded entries must NOT have their original scores overwritten
    assert_eq!(entries[1].score, 222);
    assert_eq!(entries[2].score, 333);
    assert_eq!(entries[3].score, 444);
    assert_eq!(entries[4].score, 555);
}

#[test]
fn test_relabel_deep_aborted_salvage_vs_discard() {
    use tabula_shogi::board::Position;
    use tabula_shogi::search::SearchEngine;
    use tabula_shogi::selfplay::{
        RELABEL_MAX_ABS_EVAL_CP, RelabelConfig, relabel_deep_with_config,
    };

    let mut pos = Position::startpos();
    let start_sfen = pos.to_sfen();

    // Measure exact nodes needed for depth 2 vs depth 5 on startpos so the salvage test is deterministic.
    let mut probe = SearchEngine::new(4).with_use_book(false);
    let _ = probe.search_fixed_depth_outcome(&mut pos, 2);
    let depth2_nodes = probe.nodes();
    probe.clear();
    let _ = probe.search_fixed_depth_outcome(&mut pos, 5);
    let depth5_nodes = probe.nodes();
    assert!(
        depth5_nodes > depth2_nodes + 100,
        "depth 5 ({depth5_nodes}) should require significantly more nodes than depth 2 ({depth2_nodes})"
    );
    let salvage_budget = depth2_nodes.saturating_add(50);

    // Case 1: Aborted after completing depth >= min_accept_depth (2) -> salvaged
    let mut entries = vec![DatasetEntry {
        sfen: start_sfen.clone(),
        score: 7777,
        result: 0.5,
        move_usi: "7g7f".to_string(),
    }];
    let cfg_salvage = RelabelConfig {
        depth: 5,
        selfplay_depth: 1, // min_accept_depth = 2
        max_nodes: salvage_budget,
        threads: 2,
        max_abs_eval_cp: RELABEL_MAX_ABS_EVAL_CP,
    };
    let report = relabel_deep_with_config(&mut entries, 1, &cfg_salvage, &EvalMode::Hce);
    assert_eq!(report.min_accept_depth, 2);
    assert_eq!(report.full, 0);
    assert_eq!(report.salvaged, 1);
    assert_eq!(report.discarded, 0);
    assert_eq!(report.entries.len(), 1);
    assert_ne!(entries[0].score, 7777);

    // Case 2: Aborted before reaching min_accept_depth (max_nodes = 1) -> discarded
    let mut entries_discard = vec![DatasetEntry {
        sfen: start_sfen,
        score: 8888,
        result: 0.5,
        move_usi: "7g7f".to_string(),
    }];
    let cfg_discard = RelabelConfig {
        depth: 5,
        selfplay_depth: 3, // min_accept_depth = 4
        max_nodes: 1,
        threads: 2,
        max_abs_eval_cp: RELABEL_MAX_ABS_EVAL_CP,
    };
    let report_discard =
        relabel_deep_with_config(&mut entries_discard, 1, &cfg_discard, &EvalMode::Hce);
    assert_eq!(report_discard.min_accept_depth, 4);
    assert_eq!(report_discard.full, 0);
    assert_eq!(report_discard.salvaged, 0);
    assert_eq!(report_discard.discarded, 1);
    assert_eq!(report_discard.discarded_incomplete, 1);
    assert!(report_discard.entries.is_empty());
    assert_eq!(entries_discard[0].score, 8888);
}

#[test]
fn test_loop_cli_parses_defaults_and_ten_new_knobs() {
    use tabula_shogi::arena::{
        DEFAULT_ARENA_TT_MB, DEFAULT_SPRT_ELO0, DEFAULT_SPRT_ELO1, DISTILLATION_TEACHER_WEIGHT,
        LoopCliAction, MAX_DATASET_SAMPLE_LIMIT, MAX_IIZ_RELABEL_PER_GEN, parse_loop_cli_args,
    };
    use tabula_shogi::selfplay::DEFAULT_RELABEL_MAX_NODES;

    // 1. Empty args preserve exact backward-compatible defaults
    let default_action = parse_loop_cli_args(&[]).expect("empty args must parse to defaults");
    let LoopCliAction::Run(default_cfg) = default_action else {
        panic!("expected Run action");
    };
    assert_eq!(default_cfg.iterations, 3);
    assert_eq!(default_cfg.games_per_iteration, 120);
    assert_eq!(default_cfg.arena.eval_pairs, 15);
    assert_eq!(default_cfg.arena.max_eval_pairs, None);
    assert_eq!(default_cfg.arena.effective_max_eval_pairs(), 45);
    assert_eq!(default_cfg.arena.threads, 2);
    assert_eq!(default_cfg.arena.depth, 2);
    assert_eq!(default_cfg.arena.arena_depth, None);
    assert_eq!(default_cfg.arena.effective_arena_depth(), 2);
    assert_eq!(default_cfg.arena.arena_tt_mb, DEFAULT_ARENA_TT_MB);
    assert_eq!(default_cfg.arena.sprt_elo0, DEFAULT_SPRT_ELO0);
    assert_eq!(default_cfg.arena.sprt_elo1, DEFAULT_SPRT_ELO1);
    assert_eq!(default_cfg.arena.min_promotion_games, 20);
    assert_eq!(default_cfg.training.epochs, 3);
    assert!((default_cfg.training.lr - 0.001).abs() < 1e-7);
    assert_eq!(default_cfg.training.batch_size, 1024);
    assert_eq!(default_cfg.training.relabel_count, MAX_IIZ_RELABEL_PER_GEN);
    assert_eq!(default_cfg.training.relabel_depth, None);
    assert_eq!(default_cfg.training.effective_relabel_depth(2), 4);
    assert_eq!(
        default_cfg.training.relabel_max_nodes,
        DEFAULT_RELABEL_MAX_NODES
    );
    assert_eq!(
        default_cfg.training.max_dataset_samples,
        MAX_DATASET_SAMPLE_LIMIT
    );
    assert!((default_cfg.training.teacher_weight - DISTILLATION_TEACHER_WEIGHT).abs() < 1e-7);

    // 2. All 10 new knobs parse accurately
    let args: Vec<String> = [
        "--relabel-count",
        "1234",
        "--relabel-depth",
        "6",
        "--relabel-max-nodes",
        "50000",
        "--max-dataset-samples",
        "80000",
        "--teacher-weight",
        "0.75",
        "--arena-depth",
        "4",
        "--sprt-elo0",
        "-5.0",
        "--sprt-elo1",
        "35.0",
        "--max-eval-pairs",
        "250",
        "--arena-tt-mb",
        "32",
        "--eval-pairs",
        "30",
        "--depth",
        "3",
    ]
    .into_iter()
    .map(String::from)
    .collect();
    let LoopCliAction::Run(cfg) =
        parse_loop_cli_args(&args).expect("valid 10 knobs must parse cleanly")
    else {
        panic!("expected Run action");
    };
    assert_eq!(cfg.training.relabel_count, 1234);
    assert_eq!(cfg.training.relabel_depth, Some(6));
    assert_eq!(cfg.training.effective_relabel_depth(cfg.arena.depth), 6);
    assert_eq!(cfg.training.relabel_max_nodes, 50_000);
    assert_eq!(cfg.training.max_dataset_samples, 80_000);
    assert!((cfg.training.teacher_weight - 0.75).abs() < 1e-6);
    assert_eq!(cfg.arena.arena_depth, Some(4));
    assert_eq!(cfg.arena.effective_arena_depth(), 4);
    assert_eq!(cfg.arena.sprt_elo0, -5.0);
    assert_eq!(cfg.arena.sprt_elo1, 35.0);
    assert_eq!(cfg.arena.max_eval_pairs, Some(250));
    assert_eq!(cfg.arena.effective_max_eval_pairs(), 250);
    assert_eq!(cfg.arena.arena_tt_mb, 32);

    // 3. relabel_count == 0 allows relabel_max_nodes == 0
    let zero_relabel_args: Vec<String> = ["--relabel-count", "0", "--relabel-max-nodes", "0"]
        .into_iter()
        .map(String::from)
        .collect();
    assert!(parse_loop_cli_args(&zero_relabel_args).is_ok());
}

#[test]
fn test_loop_cli_binary_fails_closed_on_invalid_and_out_of_range_args() {
    use std::process::Command;

    let bin = env!("CARGO_BIN_EXE_tabula-shogi");
    let invalid_cases: &[(&str, &[&str])] = &[
        // Existing numeric flags: parse errors & out-of-range
        ("iterations non-numeric", &["--iterations", "abc"]),
        ("iterations zero", &["--iterations", "0"]),
        ("games zero", &["--games", "0"]),
        ("games non-numeric", &["--games", "-5"]),
        ("eval-pairs zero", &["--eval-pairs", "0"]),
        ("threads zero", &["--threads", "0"]),
        ("depth zero", &["--depth", "0"]),
        ("epochs zero", &["--epochs", "0"]),
        ("lr non-finite", &["--lr", "NaN"]),
        ("lr non-positive", &["--lr", "0.0"]),
        ("batch-size zero", &["--batch-size", "0"]),
        ("batch-size too large", &["--batch-size", "99999"]),
        ("min-games non-numeric", &["--min-games", "xyz"]),
        ("start-iter non-numeric", &["--start-iter", "nope"]),
        // 10 new knobs: parse errors & out-of-range
        ("relabel-count non-numeric", &["--relabel-count", "bad"]),
        ("relabel-depth zero", &["--relabel-depth", "0"]),
        ("relabel-depth non-numeric", &["--relabel-depth", "bad"]),
        (
            "relabel-max-nodes zero with relabel-count > 0",
            &["--relabel-count", "10", "--relabel-max-nodes", "0"],
        ),
        (
            "relabel-max-nodes non-numeric",
            &["--relabel-max-nodes", "bad"],
        ),
        ("max-dataset-samples zero", &["--max-dataset-samples", "0"]),
        ("teacher-weight > 1", &["--teacher-weight", "1.1"]),
        ("teacher-weight < 0", &["--teacher-weight", "-0.1"]),
        ("teacher-weight NaN", &["--teacher-weight", "NaN"]),
        ("teacher-weight inf", &["--teacher-weight", "inf"]),
        ("arena-depth zero", &["--arena-depth", "0"]),
        (
            "sprt-elo1 <= sprt-elo0 (equal)",
            &["--sprt-elo0", "10.0", "--sprt-elo1", "10.0"],
        ),
        (
            "sprt-elo1 < sprt-elo0",
            &["--sprt-elo0", "20.0", "--sprt-elo1", "5.0"],
        ),
        ("sprt-elo0 NaN", &["--sprt-elo0", "NaN"]),
        ("sprt-elo1 inf", &["--sprt-elo1", "inf"]),
        (
            "max-eval-pairs < eval-pairs",
            &["--eval-pairs", "20", "--max-eval-pairs", "10"],
        ),
        ("arena-tt-mb zero", &["--arena-tt-mb", "0"]),
        // Structural errors
        ("missing value", &["--arena-tt-mb"]),
        ("unknown flag", &["--does-not-exist", "1"]),
    ];

    for (label, extra_args) in invalid_cases {
        let output = Command::new(bin)
            .arg("loop")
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
}

#[test]
fn test_loop_cli_binary_end_to_end_outputs_breakdown_telemetry_and_14_col_csv() {
    use std::process::Command;

    let ws = TestTempDir::new("hkp_loop_cli_e2e");
    let data_path = ws.file_path("data.tsv");
    let deep_data_path = ws.file_path("deep.tsv");
    let best_path = ws.file_path("best.bin");
    let cand_path = ws.file_path("cand.bin");
    let cand_ckpt_path = ws.file_path("cand_ckpt.bin");
    let state_path = ws.file_path("state.txt");
    let summary_path = ws.file_path("summary.csv");

    let bin = env!("CARGO_BIN_EXE_tabula-shogi");
    let output = Command::new(bin)
        .args([
            "loop",
            "-i",
            "1",
            "-g",
            "2",
            "-p",
            "1",
            "-t",
            "2",
            "-d",
            "1",
            "-e",
            "1",
            "-b",
            "16",
            "--relabel-count",
            "8",
            "--relabel-depth",
            "2",
            "--relabel-max-nodes",
            "30000",
            "--max-dataset-samples",
            "64",
            "--teacher-weight",
            "0.75",
            "--arena-depth",
            "1",
            "--sprt-elo0",
            "0.0",
            "--sprt-elo1",
            "35.0",
            "--max-eval-pairs",
            "1",
            "--arena-tt-mb",
            "8",
            "--data",
            &data_path,
            "--deep-data",
            &deep_data_path,
            "--best",
            &best_path,
            "--candidate",
            &cand_path,
            "--candidate-ckpt",
            &cand_ckpt_path,
            "--state",
            &state_path,
            "--summary",
            &summary_path,
        ])
        .output()
        .expect("failed to execute tabula-shogi loop");

    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success(),
        "CLI loop must succeed, stdout:\n{stdout}\nstderr:\n{stderr}"
    );
    assert!(
        stdout.contains("full=")
            && stdout.contains("salvaged=")
            && stdout.contains("discarded=")
            && stdout.contains("min_accept_depth="),
        "stdout must report Deep Relabeling breakdown, got:\n{stdout}"
    );
    assert!(
        stdout.contains("HalfKP ClippedReLU Telemetry")
            && stdout.contains("dormant=")
            && stdout.contains("upper_saturated="),
        "stdout must report HalfKP ClippedReLU telemetry, got:\n{stdout}"
    );

    let csv = fs::read_to_string(&summary_path).expect("summary.csv must exist");
    let lines: Vec<&str> = csv.lines().collect();
    assert_eq!(lines.len(), 2, "summary.csv must have header + 1 row");
    assert_eq!(
        lines[0].split(',').count(),
        14,
        "summary.csv header must keep exact 14-column compatibility"
    );
    assert_eq!(
        lines[1].split(',').count(),
        14,
        "summary.csv data row must keep exact 14-column compatibility"
    );
}

#[test]
fn test_loop_cli_selfplay_nodes_parsing_validation_and_14_col_csv() {
    use std::process::Command;
    use tabula_shogi::arena::{LoopCliAction, loop_help_text, parse_loop_cli_args};

    let help = loop_help_text();
    assert!(
        help.contains("--selfplay-nodes"),
        "loop help must document --selfplay-nodes"
    );
    assert!(
        help.contains("temperature") && help.contains("--depth"),
        "loop help must document that opening temperature-sampling plies stay on --depth"
    );

    let LoopCliAction::Run(default_cfg) =
        parse_loop_cli_args(&[]).expect("default loop args must parse")
    else {
        panic!("expected Run action");
    };
    assert_eq!(default_cfg.arena.selfplay_nodes, None);

    let to_args = |xs: &[&str]| xs.iter().map(|s| (*s).to_string()).collect::<Vec<_>>();
    // Fail-closed guard (#48): --selfplay-nodes without explicit --relabel-depth must be rejected.
    let missing_depth_err = parse_loop_cli_args(&to_args(&["--selfplay-nodes", "5000"]))
        .expect_err("--selfplay-nodes without --relabel-depth must fail closed");
    assert!(
        missing_depth_err.contains("--relabel-depth"),
        "error must explain required --relabel-depth, got: {missing_depth_err}"
    );
    assert!(
        parse_loop_cli_args(&to_args(&["--selfplay-nodes=7500"])).is_err(),
        "inline --selfplay-nodes without --relabel-depth must fail closed"
    );

    let LoopCliAction::Run(space_cfg) = parse_loop_cli_args(&to_args(&[
        "--selfplay-nodes",
        "5000",
        "--relabel-depth",
        "4",
    ]))
    .expect("space-separated --selfplay-nodes with explicit --relabel-depth must parse") else {
        panic!("expected Run action");
    };
    assert_eq!(space_cfg.arena.selfplay_nodes, Some(5_000));
    assert_eq!(space_cfg.training.relabel_depth, Some(4));

    let LoopCliAction::Run(inline_cfg) =
        parse_loop_cli_args(&to_args(&["--selfplay-nodes=7500", "--relabel-depth=4"]))
            .expect("inline --selfplay-nodes=N with explicit --relabel-depth=D must parse")
    else {
        panic!("expected Run action");
    };
    assert_eq!(inline_cfg.arena.selfplay_nodes, Some(7_500));
    assert_eq!(inline_cfg.training.relabel_depth, Some(4));

    let bin = env!("CARGO_BIN_EXE_tabula-shogi");
    for (label, extra_args) in [
        ("selfplay-nodes zero", &["--selfplay-nodes", "0"][..]),
        ("selfplay-nodes inline zero", &["--selfplay-nodes=0"][..]),
        ("selfplay-nodes negative", &["--selfplay-nodes", "-1"][..]),
        (
            "selfplay-nodes non-numeric",
            &["--selfplay-nodes", "abc"][..],
        ),
        ("selfplay-nodes empty space", &["--selfplay-nodes", ""][..]),
        ("selfplay-nodes empty inline", &["--selfplay-nodes="][..]),
        ("selfplay-nodes missing value", &["--selfplay-nodes"][..]),
        (
            "selfplay-nodes without explicit relabel-depth",
            &["--selfplay-nodes", "5000"][..],
        ),
        (
            "selfplay-nodes inline without explicit relabel-depth",
            &["--selfplay-nodes=5000"][..],
        ),
    ] {
        let output = Command::new(bin)
            .arg("loop")
            .args(extra_args)
            .output()
            .unwrap_or_else(|e| panic!("failed to spawn binary for case '{label}': {e}"));
        assert!(
            !output.status.success(),
            "case '{label}' ({extra_args:?}) must fail closed with non-zero exit"
        );
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            !stderr.contains("Warning:"),
            "case '{label}' must not use warning fallback, got stderr: {stderr}"
        );
    }

    // End-to-end loop run with --selfplay-nodes preserves exact 14-column loop_summary.csv schema.
    let ws = TestTempDir::new("hkp_loop_selfplay_nodes_e2e");
    let data_path = ws.file_path("data.tsv");
    let deep_data_path = ws.file_path("deep.tsv");
    let best_path = ws.file_path("best.bin");
    let cand_path = ws.file_path("cand.bin");
    let cand_ckpt_path = ws.file_path("cand_ckpt.bin");
    let state_path = ws.file_path("state.txt");
    let summary_path = ws.file_path("summary.csv");

    let output = Command::new(bin)
        .args([
            "loop",
            "-i",
            "1",
            "-g",
            "2",
            "-p",
            "1",
            "-t",
            "2",
            "-d",
            "1",
            "--selfplay-nodes",
            "300",
            "-e",
            "1",
            "-b",
            "16",
            "--relabel-count",
            "4",
            "--relabel-depth",
            "2",
            "--relabel-max-nodes",
            "10000",
            "--max-dataset-samples",
            "64",
            "--arena-depth",
            "1",
            "--max-eval-pairs",
            "1",
            "--arena-tt-mb",
            "8",
            "--data",
            &data_path,
            "--deep-data",
            &deep_data_path,
            "--best",
            &best_path,
            "--candidate",
            &cand_path,
            "--candidate-ckpt",
            &cand_ckpt_path,
            "--state",
            &state_path,
            "--summary",
            &summary_path,
        ])
        .output()
        .expect("failed to execute tabula-shogi loop --selfplay-nodes");
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success(),
        "loop --selfplay-nodes must succeed, stdout:\n{stdout}\nstderr:\n{stderr}"
    );
    assert!(
        stdout.contains("SelfPlayNodes: 300"),
        "loop banner must report SelfPlayNodes: 300, got:\n{stdout}"
    );
    assert!(
        stdout.contains("FixedNodes(300"),
        "selfplay batch must run in FixedNodes(300) mode, got:\n{stdout}"
    );

    let csv = fs::read_to_string(&summary_path).expect("summary.csv must exist");
    let lines: Vec<&str> = csv.lines().collect();
    assert_eq!(lines.len(), 2, "summary.csv must have header + 1 row");
    assert_eq!(
        lines[0],
        "generation,timestamp,champion_mode,duration_secs,dataset_size,relabel_count,init_mse,final_mse,reduction_pct,match_games,win_rate,elo_diff,sprt_status,promoted",
        "summary.csv header must keep exact 14-column schema"
    );
    assert_eq!(
        lines[1].split(',').count(),
        14,
        "summary.csv data row must keep exact 14-column schema"
    );
}

#[test]
fn test_loop_cli_replay_window_e2e_preserves_files_and_14_col_csv() {
    use std::process::Command;
    use tabula_shogi::selfplay::dataset::DatasetHandler;

    let bin = env!("CARGO_BIN_EXE_tabula-shogi");

    // Invalid --replay-window inputs must fail closed without warning fallbacks.
    for (label, extra_args) in [
        ("replay-window negative", &["--replay-window", "-1"][..]),
        ("replay-window non-numeric", &["--replay-window", "abc"][..]),
        ("replay-window empty space", &["--replay-window", ""][..]),
        ("replay-window empty inline", &["--replay-window="][..]),
        ("replay-window missing value", &["--replay-window"][..]),
    ] {
        let output = Command::new(bin)
            .arg("loop")
            .args(extra_args)
            .output()
            .unwrap_or_else(|e| panic!("failed to spawn binary for case '{label}': {e}"));
        assert!(
            !output.status.success(),
            "case '{label}' ({extra_args:?}) must fail closed"
        );
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            !stderr.contains("Warning:"),
            "case '{label}' must not use warning fallback, got stderr: {stderr}"
        );
    }

    // Seed pre-existing main & deep TSV files with known head entries to verify
    // --replay-window never truncates or rewrites the underlying files.
    let ws = TestTempDir::new("hkp_loop_replay_window_e2e");
    let data_path = ws.file_path("data.tsv");
    let deep_data_path = ws.file_path("deep.tsv");
    let best_path = ws.file_path("best.bin");
    let cand_path = ws.file_path("cand.bin");
    let cand_ckpt_path = ws.file_path("cand_ckpt.bin");
    let state_path = ws.file_path("state.txt");
    let summary_path = ws.file_path("summary.csv");

    let startpos = "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1";
    let prior_main: Vec<DatasetEntry> = (1..=30)
        .map(|s| DatasetEntry {
            sfen: startpos.to_string(),
            score: s,
            result: 1.0,
            move_usi: "7g7f".to_string(),
        })
        .collect();
    let prior_deep: Vec<DatasetEntry> = (101..=130)
        .map(|s| DatasetEntry {
            sfen: startpos.to_string(),
            score: s,
            result: 0.0,
            move_usi: "2g2f".to_string(),
        })
        .collect();
    DatasetHandler::append_to_file(&data_path, &prior_main).unwrap();
    DatasetHandler::append_to_file(&deep_data_path, &prior_deep).unwrap();
    let prior_main_bytes = fs::read(&data_path).unwrap();
    let prior_deep_bytes = fs::read(&deep_data_path).unwrap();

    let output = Command::new(bin)
        .args([
            "loop",
            "-i",
            "1",
            "-g",
            "2",
            "-p",
            "1",
            "-t",
            "2",
            "-d",
            "1",
            "-e",
            "1",
            "-b",
            "16",
            "--relabel-count",
            "4",
            "--relabel-depth",
            "1",
            "--relabel-max-nodes",
            "5000",
            "--max-dataset-samples",
            "16",
            "--replay-window",
            "12",
            "--arena-depth",
            "1",
            "--max-eval-pairs",
            "1",
            "--arena-tt-mb",
            "8",
            "--data",
            &data_path,
            "--deep-data",
            &deep_data_path,
            "--best",
            &best_path,
            "--candidate",
            &cand_path,
            "--candidate-ckpt",
            &cand_ckpt_path,
            "--state",
            &state_path,
            "--summary",
            &summary_path,
        ])
        .output()
        .expect("failed to execute tabula-shogi loop --replay-window");
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success(),
        "loop --replay-window must succeed, stdout:\n{stdout}\nstderr:\n{stderr}"
    );
    assert!(
        stdout.contains("ReplayWindow: 12"),
        "loop banner must report ReplayWindow: 12, got:\n{stdout}"
    );

    // Underlying TSV files must remain append-only (prior prefix untouched, never truncated).
    let after_main_bytes = fs::read(&data_path).unwrap();
    let after_deep_bytes = fs::read(&deep_data_path).unwrap();
    assert!(
        after_main_bytes.starts_with(&prior_main_bytes),
        "data.tsv must retain all prior entries untouched (append-only)"
    );
    assert!(
        after_main_bytes.len() > prior_main_bytes.len(),
        "data.tsv must have new self-play entries appended"
    );
    assert!(
        after_deep_bytes.starts_with(&prior_deep_bytes),
        "deep.tsv must retain all prior entries untouched (append-only)"
    );
    assert!(
        after_deep_bytes.len() > prior_deep_bytes.len(),
        "deep.tsv must have new relabeled entries appended"
    );

    let csv = fs::read_to_string(&summary_path).expect("summary.csv must exist");
    let lines: Vec<&str> = csv.lines().collect();
    assert_eq!(lines.len(), 2);
    assert_eq!(lines[0].split(',').count(), 14);
    assert_eq!(lines[1].split(',').count(), 14);
}

#[test]
fn test_loop_cli_bootstrap_only_e2e_seeds_pools_without_touching_state_or_models() {
    use std::process::Command;
    use tabula_shogi::selfplay::dataset::DatasetHandler;

    let bin = env!("CARGO_BIN_EXE_tabula-shogi");

    // 1. Inline value on --bootstrap-only fails closed.
    let bad_boot = Command::new(bin)
        .args(["loop", "--bootstrap-only=true"])
        .output()
        .expect("failed to run --bootstrap-only=true");
    assert!(!bad_boot.status.success());

    // 2. --selfplay-nodes without --relabel-depth fails closed before starting self-play
    //    (must not create data.tsv).
    let guard_ws = TestTempDir::new("hkp_loop_nodes_guard_e2e");
    let guard_data = guard_ws.file_path("data.tsv");
    let guard_out = Command::new(bin)
        .args([
            "loop",
            "--bootstrap-only",
            "-g",
            "2",
            "-d",
            "1",
            "--selfplay-nodes",
            "200",
            "--data",
            &guard_data,
            "--deep-data",
            &guard_ws.file_path("deep.tsv"),
            "--best",
            &guard_ws.file_path("best.bin"),
            "--candidate",
            &guard_ws.file_path("cand.bin"),
            "--candidate-ckpt",
            &guard_ws.file_path("cand_ckpt.bin"),
            "--state",
            &guard_ws.file_path("state.txt"),
            "--summary",
            &guard_ws.file_path("summary.csv"),
        ])
        .output()
        .expect("failed to run guard test");
    assert!(
        !guard_out.status.success(),
        "--selfplay-nodes without --relabel-depth must fail closed"
    );
    let guard_stderr = String::from_utf8_lossy(&guard_out.stderr);
    assert!(
        guard_stderr.contains("--relabel-depth"),
        "diagnostic must mention --relabel-depth, got stderr:\n{guard_stderr}"
    );
    assert!(
        !std::path::Path::new(&guard_data).exists(),
        "data.tsv must not be created when CLI validation fails closed"
    );

    // 3. Fresh workspace --bootstrap-only run: populates data.tsv & deep.tsv, creates none of
    //    loop_state.txt, loop_summary.csv, best.bin, candidate.bin, candidate_ckpt.bin.
    let fresh_ws = TestTempDir::new("hkp_loop_bootstrap_fresh_e2e");
    let f_data = fresh_ws.file_path("data.tsv");
    let f_deep = fresh_ws.file_path("deep.tsv");
    let f_best = fresh_ws.file_path("best.bin");
    let f_cand = fresh_ws.file_path("cand.bin");
    let f_ckpt = fresh_ws.file_path("cand_ckpt.bin");
    let f_state = fresh_ws.file_path("state.txt");
    let f_summary = fresh_ws.file_path("summary.csv");

    let fresh_out = Command::new(bin)
        .args([
            "loop",
            "--bootstrap-only",
            "-g",
            "2",
            "-t",
            "2",
            "-d",
            "1",
            "--selfplay-nodes",
            "200",
            "--relabel-count",
            "4",
            "--relabel-depth",
            "2",
            "--relabel-max-nodes",
            "5000",
            "--data",
            &f_data,
            "--deep-data",
            &f_deep,
            "--best",
            &f_best,
            "--candidate",
            &f_cand,
            "--candidate-ckpt",
            &f_ckpt,
            "--state",
            &f_state,
            "--summary",
            &f_summary,
        ])
        .output()
        .expect("failed to execute fresh --bootstrap-only");
    let fresh_stdout = String::from_utf8_lossy(&fresh_out.stdout);
    let fresh_stderr = String::from_utf8_lossy(&fresh_out.stderr);
    assert!(
        fresh_out.status.success(),
        "fresh --bootstrap-only must succeed, stdout:\n{fresh_stdout}\nstderr:\n{fresh_stderr}"
    );
    assert!(
        fresh_stdout.contains("Mode: BootstrapOnly")
            && fresh_stdout.contains("Bootstrap-Only Session Completed!"),
        "stdout must clearly report BootstrapOnly mode and completion, got:\n{fresh_stdout}"
    );
    assert!(
        !DatasetHandler::load_from_file(&f_data).unwrap().is_empty(),
        "data.tsv must contain Champion self-play entries"
    );
    assert!(
        !DatasetHandler::load_from_file(&f_deep).unwrap().is_empty(),
        "deep.tsv must contain Champion Deep Relabeled entries"
    );
    for untouched in [&f_best, &f_cand, &f_ckpt, &f_state, &f_summary] {
        assert!(
            !std::path::Path::new(untouched).exists(),
            "--bootstrap-only must not create '{untouched}'"
        );
    }

    // 4. Pre-seeded workspace with existing Champion, state, summary, candidate, ckpt:
    //    all five files must remain byte-for-byte untouched while pools grow.
    let seeded_ws = TestTempDir::new("hkp_loop_bootstrap_seeded_e2e");
    let s_data = seeded_ws.file_path("data.tsv");
    let s_deep = seeded_ws.file_path("deep.tsv");
    let s_best = seeded_ws.file_path("best.bin");
    let s_cand = seeded_ws.file_path("cand.bin");
    let s_ckpt = seeded_ws.file_path("cand_ckpt.bin");
    let s_state = seeded_ws.file_path("state.txt");
    let s_summary = seeded_ws.file_path("summary.csv");

    HalfKPEvaluator::new().save_to_file(&s_best).unwrap();
    fs::write(&s_state, b"62").unwrap();
    fs::write(&s_summary, b"sentinel-summary-line\n").unwrap();
    fs::write(&s_cand, b"sentinel-cand-bytes").unwrap();
    fs::write(&s_ckpt, b"sentinel-ckpt-bytes").unwrap();
    let best_before = fs::read(&s_best).unwrap();

    let seeded_out = Command::new(bin)
        .args([
            "loop",
            "--bootstrap-only",
            "-g",
            "2",
            "-t",
            "2",
            "-d",
            "1",
            "--selfplay-nodes",
            "200",
            "--relabel-count",
            "4",
            "--relabel-depth",
            "2",
            "--relabel-max-nodes",
            "5000",
            "--data",
            &s_data,
            "--deep-data",
            &s_deep,
            "--best",
            &s_best,
            "--candidate",
            &s_cand,
            "--candidate-ckpt",
            &s_ckpt,
            "--state",
            &s_state,
            "--summary",
            &s_summary,
        ])
        .output()
        .expect("failed to execute seeded --bootstrap-only");
    let seeded_stdout = String::from_utf8_lossy(&seeded_out.stdout);
    let seeded_stderr = String::from_utf8_lossy(&seeded_out.stderr);
    assert!(
        seeded_out.status.success(),
        "seeded --bootstrap-only must succeed, stdout:\n{seeded_stdout}\nstderr:\n{seeded_stderr}"
    );
    assert!(!DatasetHandler::load_from_file(&s_data).unwrap().is_empty());
    assert!(!DatasetHandler::load_from_file(&s_deep).unwrap().is_empty());
    assert_eq!(fs::read(&s_best).unwrap(), best_before);
    assert_eq!(fs::read(&s_state).unwrap(), b"62");
    assert_eq!(fs::read(&s_summary).unwrap(), b"sentinel-summary-line\n");
    assert_eq!(fs::read(&s_cand).unwrap(), b"sentinel-cand-bytes");
    assert_eq!(fs::read(&s_ckpt).unwrap(), b"sentinel-ckpt-bytes");
}

#[test]
fn test_loop_cli_overtime_min_win_rate_validation_wiring_and_e2e() {
    use std::process::Command;
    use tabula_shogi::arena::{
        DEFAULT_OVERTIME_MIN_WIN_RATE, LoopCliAction, MatchConfig, MatchResult, MatchRunner, Sprt,
        SprtConfig, SprtStatus, elo_diff_from_win_rate, loop_help_text, parse_loop_cli_args,
        win_rate,
    };
    use tabula_shogi::eval::EvalMode;

    let help = loop_help_text();
    assert!(
        help.contains("--overtime-min-win-rate") && help.contains("0.52"),
        "loop help must document --overtime-min-win-rate with default 0.52"
    );

    let to_args = |xs: &[&str]| xs.iter().map(|s| (*s).to_string()).collect::<Vec<_>>();

    // 1. Default and valid CLI parsing (space-separated & inline)
    let LoopCliAction::Run(default_cfg) =
        parse_loop_cli_args(&[]).expect("default loop args must parse")
    else {
        panic!("expected Run action");
    };
    assert!(
        (default_cfg.arena.overtime_min_win_rate - DEFAULT_OVERTIME_MIN_WIN_RATE).abs() < 1e-12
    );
    assert!((default_cfg.arena.overtime_policy().min_win_rate - 0.52).abs() < 1e-12);

    let LoopCliAction::Run(space_cfg) =
        parse_loop_cli_args(&to_args(&["--overtime-min-win-rate", "0.50"]))
            .expect("space-separated --overtime-min-win-rate must parse")
    else {
        panic!("expected Run action");
    };
    assert!((space_cfg.arena.overtime_min_win_rate - 0.50).abs() < 1e-12);
    assert!((space_cfg.arena.overtime_policy().min_win_rate - 0.50).abs() < 1e-12);

    let LoopCliAction::Run(inline_cfg) =
        parse_loop_cli_args(&to_args(&["--overtime-min-win-rate=0.505"]))
            .expect("inline --overtime-min-win-rate=F must parse")
    else {
        panic!("expected Run action");
    };
    assert!((inline_cfg.arena.overtime_min_win_rate - 0.505).abs() < 1e-12);

    // 2. Candidate finishing with SPRT=Continue and win rate in (0.50, 0.52) triggers overtime
    //    under --overtime-min-win-rate 0.50 and does NOT trigger under default 0.52.
    let LoopCliAction::Run(default_50p) =
        parse_loop_cli_args(&to_args(&["--eval-pairs", "50"])).unwrap()
    else {
        panic!("expected Run action");
    };
    let LoopCliAction::Run(relaxed_50p) = parse_loop_cli_args(&to_args(&[
        "--eval-pairs",
        "50",
        "--overtime-min-win-rate",
        "0.50",
    ]))
    .unwrap() else {
        panic!("expected Run action");
    };

    let mut sprt = Sprt::new(SprtConfig {
        elo0: 0.0,
        elo1: 25.0,
        alpha: 0.05,
        beta: 0.05,
        min_games: 60,
    });
    sprt.record_batch(51, 49, 0);
    assert_eq!(sprt.status, SprtStatus::Continue);
    let wr = win_rate(51, 49, 0);
    assert!(wr > 0.50 && wr < 0.52);
    let borderline_result = MatchResult {
        wins_a: 51,
        wins_b: 49,
        draws: 0,
        total_games: 100,
        win_rate_a: wr,
        elo_diff_a: elo_diff_from_win_rate(wr),
        sprt: Some(sprt),
    };
    assert_eq!(
        default_50p
            .arena
            .overtime_policy()
            .next_target_pairs(&borderline_result, 50),
        None,
        "default 0.52 floor must not trigger overtime at 51% win rate"
    );
    assert_eq!(
        relaxed_50p
            .arena
            .overtime_policy()
            .next_target_pairs(&borderline_result, 50),
        Some(100),
        "--overtime-min-win-rate 0.50 must trigger overtime at 51% win rate"
    );

    // 3. Live MatchRunner::run_match_with_overtime wired from parsed CLI policy:
    //    symmetric HCE vs HCE yields exact 50.0% win rate -> extends at 0.50, stops at default 0.52.
    let LoopCliAction::Run(live_default) =
        parse_loop_cli_args(&to_args(&["--eval-pairs", "1", "--max-eval-pairs", "2"])).unwrap()
    else {
        panic!("expected Run action");
    };
    let LoopCliAction::Run(live_relaxed) = parse_loop_cli_args(&to_args(&[
        "--eval-pairs",
        "1",
        "--max-eval-pairs",
        "2",
        "--overtime-min-win-rate",
        "0.50",
    ]))
    .unwrap() else {
        panic!("expected Run action");
    };
    let sym_match = MatchConfig {
        name_a: "Candidate".to_string(),
        name_b: "Champion".to_string(),
        eval_a: EvalMode::Hce,
        eval_b: EvalMode::Hce,
        pairs: 1,
        depth: 1,
        threads: 1,
        generation: 1,
        random_opening: 2,
        max_plies: 12,
        tt_size_mb: 2,
        sprt_config: Some(SprtConfig {
            elo0: 0.0,
            elo1: 25.0,
            alpha: 0.05,
            beta: 0.05,
            min_games: 100,
        }),
    };
    let res_default = MatchRunner::run_match_with_overtime(
        &sym_match,
        Some(live_default.arena.overtime_policy()),
    );
    assert_eq!(res_default.total_games, 2);
    let res_relaxed = MatchRunner::run_match_with_overtime(
        &sym_match,
        Some(live_relaxed.arena.overtime_policy()),
    );
    assert_eq!(res_relaxed.total_games, 4);

    // 4. Fail-closed CLI binary rejection on invalid, out-of-range, non-finite, and empty values
    let bin = env!("CARGO_BIN_EXE_tabula-shogi");
    for (label, extra_args) in [
        ("zero", &["--overtime-min-win-rate", "0.0"][..]),
        ("negative zero", &["--overtime-min-win-rate", "-0.0"][..]),
        ("negative", &["--overtime-min-win-rate", "-0.1"][..]),
        ("one", &["--overtime-min-win-rate", "1.0"][..]),
        ("greater than one", &["--overtime-min-win-rate", "1.2"][..]),
        ("NaN", &["--overtime-min-win-rate", "NaN"][..]),
        ("inf", &["--overtime-min-win-rate", "inf"][..]),
        ("-inf", &["--overtime-min-win-rate", "-inf"][..]),
        ("non-numeric", &["--overtime-min-win-rate", "abc"][..]),
        ("empty space", &["--overtime-min-win-rate", ""][..]),
        ("empty inline", &["--overtime-min-win-rate="][..]),
        ("missing value", &["--overtime-min-win-rate"][..]),
    ] {
        let output = Command::new(bin)
            .arg("loop")
            .args(extra_args)
            .output()
            .unwrap_or_else(|e| panic!("failed to spawn binary for case '{label}': {e}"));
        assert!(
            !output.status.success(),
            "case '{label}' ({extra_args:?}) must fail closed with non-zero exit"
        );
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            !stderr.contains("Warning:"),
            "case '{label}' must fail closed without warning fallback, got stderr: {stderr}"
        );
    }

    // 5. End-to-end loop subprocess with --overtime-min-win-rate 0.50 keeps 14-column CSV
    let ws = TestTempDir::new("hkp_loop_overtime_floor_e2e");
    let data_path = ws.file_path("data.tsv");
    let deep_data_path = ws.file_path("deep.tsv");
    let best_path = ws.file_path("best.bin");
    let cand_path = ws.file_path("cand.bin");
    let cand_ckpt_path = ws.file_path("cand_ckpt.bin");
    let state_path = ws.file_path("state.txt");
    let summary_path = ws.file_path("summary.csv");

    let output = Command::new(bin)
        .args([
            "loop",
            "-i",
            "1",
            "-g",
            "2",
            "-p",
            "1",
            "-t",
            "2",
            "-d",
            "1",
            "-e",
            "1",
            "-b",
            "16",
            "--relabel-count",
            "4",
            "--relabel-depth",
            "2",
            "--relabel-max-nodes",
            "10000",
            "--max-dataset-samples",
            "64",
            "--arena-depth",
            "1",
            "--max-eval-pairs",
            "2",
            "--overtime-min-win-rate",
            "0.50",
            "--arena-tt-mb",
            "8",
            "--data",
            &data_path,
            "--deep-data",
            &deep_data_path,
            "--best",
            &best_path,
            "--candidate",
            &cand_path,
            "--candidate-ckpt",
            &cand_ckpt_path,
            "--state",
            &state_path,
            "--summary",
            &summary_path,
        ])
        .output()
        .expect("failed to execute tabula-shogi loop --overtime-min-win-rate");
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success(),
        "loop --overtime-min-win-rate 0.50 must succeed, stdout:\n{stdout}\nstderr:\n{stderr}"
    );
    assert!(
        stdout.contains("OvertimeMinWR: 0.50"),
        "loop banner must report configured OvertimeMinWR: 0.50, got:\n{stdout}"
    );
    let progress_lines: Vec<&str> = stdout
        .split_inclusive('\n')
        .filter(|l| l.contains("[Progress] Pair "))
        .collect();
    assert!(
        !progress_lines.is_empty(),
        "non-TTY loop arena must emit final-pair [Progress] line, got:\n{stdout}"
    );
    for line in &progress_lines {
        assert!(
            !line.contains('\r') && line.starts_with("[Progress] Pair ") && line.ends_with('\n'),
            "non-TTY loop arena progress line must be newline-terminated without CR: {line:?}"
        );
    }

    let csv = fs::read_to_string(&summary_path).expect("summary.csv must exist");
    let lines: Vec<&str> = csv.lines().collect();
    assert_eq!(lines.len(), 2, "summary.csv must have header + 1 row");
    assert_eq!(
        lines[0],
        "generation,timestamp,champion_mode,duration_secs,dataset_size,relabel_count,init_mse,final_mse,reduction_pct,match_games,win_rate,elo_diff,sprt_status,promoted",
        "summary.csv header must keep exact 14-column schema"
    );
    assert_eq!(
        lines[1].split(',').count(),
        14,
        "summary.csv data row must keep exact 14-column schema"
    );
}
