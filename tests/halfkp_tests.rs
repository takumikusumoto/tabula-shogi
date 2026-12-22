mod common;

use common::TestTempDir;
use tabula_shogi::board::Position;
use tabula_shogi::eval::halfkp::{
    HALFKP_ACTIVATION_MAX, HALFKP_BIAS_SCALE, HALFKP_FEATURE_SCALE, HALFKP_HIDDEN_SIZE,
    HALFKP_INPUT_SIZE, HALFKP_MAGIC, HALFKP_OUTPUT_DIVISOR, HALFKP_OUTPUT_SCALE, HalfKPEvaluator,
};
use tabula_shogi::movegen::MoveGenerator;
use tabula_shogi::selfplay::game::SimpleRng;
use tabula_shogi::types::Move;

#[test]
fn test_halfkp_initialization_and_dimensions() {
    let eval = HalfKPEvaluator::new();
    assert_eq!(eval.feature_weights.len(), HALFKP_INPUT_SIZE);
    assert_eq!(eval.feature_biases.len(), HALFKP_HIDDEN_SIZE);
    assert_eq!(eval.output_weights.len(), HALFKP_HIDDEN_SIZE * 2);

    for b in &eval.feature_biases {
        assert_eq!(
            *b, 0,
            "Initial hidden biases must be 0.0 (Q6 0) so ClippedReLU activates non-linearly around 0"
        );
    }

    // Verify startpos pre-activations straddle 0.0 (both positive and negative neurons present)
    // so the 128 hidden units do not collapse into a rank-1 linear model.
    let pos = Position::startpos();
    let acc = eval.compute_accumulator_full(&pos, tabula_shogi::types::Color::Black);
    let pos_count = acc.iter().filter(|&&a| a > 0).count();
    let neg_count = acc.iter().filter(|&&a| a < 0).count();
    assert!(
        pos_count >= 32 && neg_count >= 32,
        "Initial startpos accumulators should straddle 0 (~50/50 split), got pos={pos_count}, neg={neg_count}"
    );

    // Verify initial output weights are exact zero-sum on both halves, continuously spread in
    // [0.5, 4.0] Q9, and cover all 4 (mover_sign, opp_sign) quadrants to break neuron symmetry.
    let mover_sum: i64 = eval.output_weights[..HALFKP_HIDDEN_SIZE]
        .iter()
        .map(|&w| w as i64)
        .sum();
    let opp_sum: i64 = eval.output_weights[HALFKP_HIDDEN_SIZE..]
        .iter()
        .map(|&w| w as i64)
        .sum();
    assert_eq!(mover_sum, 0, "Mover initial output weights must sum to 0");
    assert_eq!(opp_sum, 0, "Opponent initial output weights must sum to 0");
    let min_q9 = (HALFKP_OUTPUT_SCALE / 2) as i16;
    let max_q9 = (HALFKP_OUTPUT_SCALE * 4) as i16;
    for &w in &eval.output_weights {
        assert!(
            w.abs() >= min_q9 && w.abs() <= max_q9,
            "Initial output weight {w} must lie in [{min_q9}, {max_q9}] in magnitude"
        );
    }
    let mut quadrants = [0usize; 4];
    for i in 0..HALFKP_HIDDEN_SIZE {
        let q = (usize::from(eval.output_weights[i] < 0) << 1)
            | usize::from(eval.output_weights[HALFKP_HIDDEN_SIZE + i] < 0);
        quadrants[q] += 1;
    }
    assert!(
        quadrants.iter().all(|&c| c >= 16),
        "Mover/opponent initial output signs must independently span all 4 quadrants, got {quadrants:?}"
    );
}

#[test]
fn test_halfkp_fixed_point_units_and_overflow_bounds() {
    assert_eq!(
        HALFKP_BIAS_SCALE,
        HALFKP_FEATURE_SCALE * HALFKP_OUTPUT_SCALE
    );
    assert_eq!(HALFKP_ACTIVATION_MAX, 64 * HALFKP_FEATURE_SCALE);
    assert_eq!(HALFKP_OUTPUT_DIVISOR, 128 * HALFKP_BIAS_SCALE as i64);

    // Even a structurally malformed position that fills all 81 squares and all 14 hand
    // categories to the extraction cap (18) cannot overflow the i32 accumulator.
    let maximum_extracted_features = 81i64 + 14 * 18;
    let maximum_accumulator = (maximum_extracted_features + 1) * i16::MAX as i64;
    assert!(maximum_accumulator < i32::MAX as i64);

    // The worst possible clipped 256-way dot product plus i32 bias fits comfortably in i64.
    let maximum_output =
        HALFKP_ACTIVATION_MAX as i64 * i16::MAX as i64 * (HALFKP_HIDDEN_SIZE * 2) as i64
            + i32::MAX as i64;
    assert!(maximum_output < i64::MAX);
}

#[test]
fn test_halfkp_accumulator_bit_exactness_on_legal_moves() {
    let eval = HalfKPEvaluator::new();
    let mut pos = Position::startpos();
    let mut diff_acc = eval.compute_accumulators_full(&pos);

    // 平手初期局面から 120 手のランダム合法手進行を行い、
    // 全局面において「差分更新結果」と「ゼロからの全再計算結果」が両視点で整数完全一致することを検証
    let mut rng = SimpleRng::new(0x123456789abcdef0);

    for ply in 0..120 {
        let legal_moves = MoveGenerator::generate_legal_moves(&mut pos);
        if legal_moves.is_empty() || pos.repetition_count() >= 4 {
            break;
        }

        let mv = legal_moves[rng.gen_range(legal_moves.len())];
        pos.do_move(mv);
        eval.update_accumulator_after_move(&mut diff_acc, &pos, mv);

        // ゼロからの全再計算アキュムレータ
        let full_acc = eval.compute_accumulators_full(&pos);

        // 先手視点の全 128 要素完全一致検証
        for i in 0..HALFKP_HIDDEN_SIZE {
            assert_eq!(
                diff_acc.accumulation[0][i],
                full_acc.accumulation[0][i],
                "Black accumulator mismatch at ply {ply}, move {}, hidden unit {i}: diff={}, full={}",
                mv.to_usi(),
                diff_acc.accumulation[0][i],
                full_acc.accumulation[0][i]
            );
        }

        // 後手視点の全 128 要素完全一致検証
        for i in 0..HALFKP_HIDDEN_SIZE {
            assert_eq!(
                diff_acc.accumulation[1][i],
                full_acc.accumulation[1][i],
                "White accumulator mismatch at ply {ply}, move {}, hidden unit {i}: diff={}, full={}",
                mv.to_usi(),
                diff_acc.accumulation[1][i],
                full_acc.accumulation[1][i]
            );
        }

        // 評価値の一致検証
        let score_diff = eval.evaluate_with_accumulator(&pos, &diff_acc);
        let score_full = eval.evaluate(&pos);
        assert_eq!(
            score_diff, score_full,
            "Evaluation score mismatch at ply {ply}: diff={score_diff}, full={score_full}"
        );
    }
}

#[test]
fn test_halfkp_accumulator_special_moves_exactness() {
    let eval = HalfKPEvaluator::new();

    // 1. 駒の捕獲・成り局面のテスト (角換わり進行)
    let moves_str = [
        "7g7f", "3c3d", "2g2f", "8c8d", "2f2e", "8d8e", "6i7h", "4a3b",
        "8h2b+", // 角成り & 捕獲
        "3a2b",  // 金で馬を取り返す (成駒捕獲)
        "B*4e",  // 持ち駒の角を打つ (Drop)
    ];

    let mut pos = Position::startpos();
    let mut diff_acc = eval.compute_accumulators_full(&pos);

    for mv_usi in moves_str {
        let mv = Move::from_usi(mv_usi).expect("Valid USI move");
        pos.do_move(mv);
        eval.update_accumulator_after_move(&mut diff_acc, &pos, mv);

        let full_acc = eval.compute_accumulators_full(&pos);
        assert_eq!(
            diff_acc.accumulation, full_acc.accumulation,
            "Accumulator mismatch after special move {mv_usi}"
        );
    }
}

#[test]
fn test_halfkp_roundtrip_serialization() {
    let eval = HalfKPEvaluator::new();
    let temp = TestTempDir::new("halfkp_roundtrip");
    let test_path = temp.file_path("test_halfkp_temp.bin");

    eval.save_to_file(&test_path)
        .expect("Failed to save HalfKP binary");

    let header = std::fs::read(&test_path).expect("read saved model header");
    assert_eq!(&header[..8], HALFKP_MAGIC);

    let loaded = HalfKPEvaluator::load_from_file(&test_path).expect("Failed to load HalfKP binary");

    assert_eq!(loaded.feature_biases, eval.feature_biases);
    assert_eq!(loaded.output_weights, eval.output_weights);
    assert_eq!(loaded.output_bias, eval.output_bias);

    // 重みの一部サンプリング一致検証
    assert_eq!(loaded.feature_weights[0], eval.feature_weights[0]);
    assert_eq!(
        loaded.feature_weights[100_000],
        eval.feature_weights[100_000]
    );
}

#[test]
fn test_halfkp_legacy_format_is_rejected_explicitly() {
    let temp = TestTempDir::new("halfkp_legacy");
    let legacy_path = temp.file_path("test_legacy_halfkp.bin");
    std::fs::write(&legacy_path, b"TABU_HKP").expect("write legacy header fixture");

    let error = HalfKPEvaluator::load_from_file(&legacy_path)
        .expect_err("legacy unscaled weights must never be interpreted as Q6/Q9 weights");

    assert!(error.contains("Legacy HalfKP format TABU_HKP"));
    assert!(error.contains("export-halfkp"));
}

#[test]
fn test_halfkp_accumulator_after_move_bit_exactness() {
    let eval = HalfKPEvaluator::new();
    let mut pos = Position::startpos();
    let mut diff_acc = eval.compute_accumulators_full(&pos);
    let mut rng = SimpleRng::new(0xDEADBEEFCAFE);

    for ply in 0..120 {
        let legal_moves = MoveGenerator::generate_legal_moves(&mut pos);
        if legal_moves.is_empty() {
            break;
        }

        let mv_idx = (rng.next_u64() as usize) % legal_moves.len();
        let mv = legal_moves[mv_idx];

        pos.do_move(mv);
        eval.update_accumulator_after_move(&mut diff_acc, &pos, mv);

        let full_acc = eval.compute_accumulators_full(&pos);

        // 先手視点・後手視点の完全一致検証
        assert_eq!(
            diff_acc.accumulation[0],
            full_acc.accumulation[0],
            "Black after_move accumulator mismatch at ply {ply}, move {}",
            mv.to_usi()
        );
        assert_eq!(
            diff_acc.accumulation[1],
            full_acc.accumulation[1],
            "White after_move accumulator mismatch at ply {ply}, move {}",
            mv.to_usi()
        );
    }
}

#[test]
fn test_halfkp_search_integration() {
    use std::sync::Arc;
    use tabula_shogi::eval::EvalMode;
    use tabula_shogi::search::SearchEngine;

    let eval = Arc::new(HalfKPEvaluator::new());
    let mut engine = SearchEngine::new(16).with_eval_mode(EvalMode::HalfKP(eval));
    engine.use_book = false;
    let mut pos = Position::startpos();

    // 深さ 3 の探索実行 (アキュムレータ差分更新の探索ツリー全走査)
    let (best_move, score) = engine.search_fixed_depth(&mut pos, 3);

    assert!(best_move.is_some(), "Search must return a best move");
    assert!(engine.nodes() > 10, "Search must visit nodes in tree");
    println!(
        "HalfKP Search returned best move: {:?}, score: {}, nodes: {}",
        best_move,
        score,
        engine.nodes()
    );
}

#[test]
fn test_halfkp_save_load_roundtrip_and_boundary_checks() {
    let mut eval = HalfKPEvaluator::new();
    // 非ゼロ重みの設定
    for row in eval.feature_weights.iter_mut().take(100) {
        row[0] = 42;
        row[127] = -99;
    }
    eval.feature_biases[0] = 15;
    eval.feature_biases[127] = -30;
    eval.output_weights[0] = 120;
    eval.output_weights[255] = -240;
    eval.output_bias = 777;

    let temp = TestTempDir::new("halfkp_boundary");
    let path = temp.file_path("test_halfkp_nonzero.bin");
    eval.save_to_file(&path)
        .expect("Failed to save HalfKP model");

    let loaded = HalfKPEvaluator::load_from_file(&path).expect("Failed to load HalfKP model");

    assert_eq!(eval.output_bias, loaded.output_bias);
    assert_eq!(eval.output_weights, loaded.output_weights);
    assert_eq!(eval.feature_biases, loaded.feature_biases);
    assert_eq!(eval.feature_weights[0], loaded.feature_weights[0]);
    assert_eq!(eval.feature_weights[99], loaded.feature_weights[99]);

    let pos = Position::startpos();
    assert_eq!(eval.evaluate(&pos), loaded.evaluate(&pos));

    // 境界検証テスト: 途中で切れたファイル (100バイト)
    let corrupted_path = temp.file_path("corrupted_halfkp.bin");
    std::fs::write(&corrupted_path, vec![0u8; 100]).unwrap();
    let res = HalfKPEvaluator::load_from_file(&corrupted_path);
    assert!(
        res.is_err(),
        "Truncated model file must return Err, not panic"
    );
}

#[test]
fn test_halfkp_search_legal_moves_across_game_progression() {
    use std::sync::Arc;
    use tabula_shogi::eval::EvalMode;
    use tabula_shogi::search::SearchEngine;

    let mut eval_inst = HalfKPEvaluator::new();
    // 非ゼロ重みを設定して評価値の差異を鋭敏に検出
    for row in eval_inst.feature_weights.iter_mut().take(500) {
        row[0] = 25;
        row[63] = -18;
    }
    eval_inst.output_weights[0] = 40;
    eval_inst.output_weights[128] = -35;
    eval_inst.output_bias = 100;

    let eval = Arc::new(eval_inst);
    let mut engine = SearchEngine::new(16).with_eval_mode(EvalMode::HalfKP(Arc::clone(&eval)));
    engine.use_book = false;

    let mut pos = Position::startpos();
    let mut rng = SimpleRng::new(0xABCDEF1234567890);

    // 30 手対局を進行しながら、各局面での静的評価と深さ1探索の整合性を公開 interface 経由で検証
    for ply in 1..=30 {
        let static_eval = engine.evaluate(&pos);
        assert_eq!(static_eval, eval.evaluate(&pos));

        let outcome = engine.search_fixed_depth_outcome(&mut pos, 1);
        let best_mv = outcome
            .best_move()
            .unwrap_or_else(|| panic!("Expected legal best move at ply {ply}"));
        let legal_moves = MoveGenerator::generate_legal_moves(&mut pos);
        assert!(
            legal_moves.contains(&best_mv),
            "HalfKP search returned illegal move at ply {ply}"
        );

        let mv = legal_moves[rng.gen_range(legal_moves.len())];
        pos.do_move(mv);
        if MoveGenerator::generate_legal_moves(&mut pos).is_empty() {
            break;
        }
    }
}

#[test]
fn test_halfkp_save_auto_creates_parent_directories() {
    let eval = HalfKPEvaluator::new();
    let temp = TestTempDir::new("halfkp_deep_dir");
    let deep_path = temp.file_path("sub/models/test_model.bin");

    // 親ディレクトリが存在しない状態から save_to_file が成功すること
    eval.save_to_file(&deep_path)
        .expect("save_to_file must automatically create parent directories");
    assert!(
        std::path::Path::new(&deep_path).exists(),
        "Saved model file must exist"
    );

    let loaded = HalfKPEvaluator::load_from_file(&deep_path)
        .expect("Must be able to load model from created path");
    assert_eq!(eval.output_bias, loaded.output_bias);
}

#[test]
fn test_halfkp_single_pass_load_with_sha256_and_strict_validation() {
    use std::io::Write;
    use tabula_shogi::eval::halfkp::HALFKP_EXPECTED_FILE_BYTES;
    use tabula_shogi::eval::sha256::{Sha256, format_hex, short_hex8};

    assert_eq!(HALFKP_EXPECTED_FILE_BYTES, 52_255_508);

    let mut eval = HalfKPEvaluator::new();
    eval.output_bias = -1234;
    eval.output_weights[0] = 55;
    eval.feature_weights[42][7] = -88;

    let temp = TestTempDir::new("halfkp_sha256");
    let valid_path = temp.file_path("best_halfkp.bin");
    eval.save_to_file(&valid_path)
        .expect("Failed to save valid HalfKP model");

    let file_len = std::fs::metadata(&valid_path).unwrap().len();
    assert_eq!(file_len, HALFKP_EXPECTED_FILE_BYTES);

    // Compute independent reference SHA-256 directly from disk in 64 KiB chunks.
    let expected_digest = {
        use std::io::Read;
        let mut f = std::fs::File::open(&valid_path).unwrap();
        let mut hasher = Sha256::new();
        let mut buf = vec![0u8; 64 * 1024];
        loop {
            let n = f.read(&mut buf).unwrap();
            if n == 0 {
                break;
            }
            hasher.update(&buf[..n]);
        }
        hasher.finalize()
    };

    let (loaded, digest) = HalfKPEvaluator::load_from_file_with_sha256(&valid_path)
        .expect("1-pass load_from_file_with_sha256 must succeed on valid TABU_HK2 model");
    assert_eq!(digest, expected_digest);
    assert_eq!(format_hex(&digest), format_hex(&expected_digest));
    assert_eq!(short_hex8(&digest).len(), 8);
    assert_eq!(loaded.output_bias, -1234);
    assert_eq!(loaded.output_weights[0], 55);
    assert_eq!(loaded.feature_weights[42][7], -88);

    // 1. Truncated by 1 byte (52,255,507 B) must fail closed.
    let truncated_path = temp.file_path("truncated.bin");
    std::fs::copy(&valid_path, &truncated_path).unwrap();
    std::fs::OpenOptions::new()
        .write(true)
        .open(&truncated_path)
        .unwrap()
        .set_len(HALFKP_EXPECTED_FILE_BYTES - 1)
        .unwrap();
    let trunc_err = HalfKPEvaluator::load_from_file_with_sha256(&truncated_path)
        .expect_err("1-byte truncated file must be rejected");
    assert!(trunc_err.contains("size mismatch"), "got: {trunc_err}");

    // 2. Oversized by 1 byte (52,255,509 B) must fail closed.
    let oversized_path = temp.file_path("oversized.bin");
    std::fs::copy(&valid_path, &oversized_path).unwrap();
    {
        let mut f = std::fs::OpenOptions::new()
            .append(true)
            .open(&oversized_path)
            .unwrap();
        f.write_all(&[0u8]).unwrap();
    }
    let over_err = HalfKPEvaluator::load_from_file_with_sha256(&oversized_path)
        .expect_err("1-byte oversized file must be rejected");
    assert!(over_err.contains("size mismatch"), "got: {over_err}");

    // 3. Exact byte length with wrong dimensions must fail closed.
    let bad_dims_path = temp.file_path("bad_dims.bin");
    std::fs::copy(&valid_path, &bad_dims_path).unwrap();
    {
        use std::io::{Seek, SeekFrom};
        let mut f = std::fs::OpenOptions::new()
            .write(true)
            .open(&bad_dims_path)
            .unwrap();
        f.seek(SeekFrom::Start(8)).unwrap();
        f.write_all(&123u32.to_le_bytes()).unwrap();
    }
    let dims_err = HalfKPEvaluator::load_from_file_with_sha256(&bad_dims_path)
        .expect_err("dimension mismatch must be rejected");
    assert!(dims_err.contains("size mismatch"), "got: {dims_err}");

    // 4. Exact byte length with invalid magic must fail closed.
    let bad_magic_path = temp.file_path("bad_magic.bin");
    std::fs::copy(&valid_path, &bad_magic_path).unwrap();
    {
        use std::io::{Seek, SeekFrom};
        let mut f = std::fs::OpenOptions::new()
            .write(true)
            .open(&bad_magic_path)
            .unwrap();
        f.seek(SeekFrom::Start(0)).unwrap();
        f.write_all(b"TABU_BAD").unwrap();
    }
    let magic_err = HalfKPEvaluator::load_from_file_with_sha256(&bad_magic_path)
        .expect_err("invalid magic header must be rejected");
    assert!(
        magic_err.contains("Invalid HalfKP magic"),
        "got: {magic_err}"
    );

    // 5. Directory path must fail closed.
    let dir_err = HalfKPEvaluator::load_from_file_with_sha256(temp.path())
        .expect_err("directory path must be rejected");
    assert!(!dir_err.is_empty());
}

#[test]
fn test_halfkp_lazy_accumulator_stack_multi_ply_king_moves_and_zero_copy_null_moves() {
    use tabula_shogi::eval::HalfKPAccumulatorStack;

    let eval = HalfKPEvaluator::new();
    let mut stack = HalfKPAccumulatorStack::new();
    let mut pos = Position::startpos();

    // Uninitialized stack must return None
    assert!(stack.ensure_computed(&eval, &pos, 0).is_none());

    // Initialize root
    stack.init_root(&eval, &pos);
    assert_eq!(stack.is_computed(0), [true, true]);
    assert_eq!(
        stack.ensure_computed(&eval, &pos, 0).unwrap().accumulation,
        eval.compute_accumulators_full(&pos).accumulation
    );

    // 1. Multi-ply lazy chain with capture, promotion, recapture, and drop — none evaluated until deep ply
    let chain = [
        "7g7f", "3c3d", "2g2f", "8c8d", "2f2e", "8d8e", "6i7h", "4a3b", "8h2b+", "3a2b", "B*4e",
    ];
    for (idx, mv_usi) in chain.iter().enumerate() {
        let next_ply = idx + 1;
        let mv = Move::from_usi(mv_usi).unwrap();
        pos.do_move(mv);
        stack.push_move(&pos, mv, next_ply);
        assert_eq!(
            stack.is_computed(next_ply),
            [false, false],
            "push_move must defer accumulator computation at ply {next_ply}"
        );
    }
    let deep_ply = chain.len();
    let expected_deep = eval.compute_accumulators_full(&pos);
    let materialized = stack.ensure_computed(&eval, &pos, deep_ply).unwrap();
    assert_eq!(materialized.accumulation, expected_deep.accumulation);
    assert_eq!(materialized.computed, [true, true]);
    // Intermediate plies along the non-king chain are cached
    assert_eq!(stack.is_computed(deep_ply - 1), [true, true]);

    // 2. Zero-copy null move shares parent slot (both computed and lazy parent)
    let parent_ply = deep_ply;
    let parent_slot = stack.slot_index_for_ply(parent_ply);
    assert_eq!(parent_slot, Some(parent_ply));
    assert_eq!(stack.slot_index_for_ply(999), None);
    pos.do_null_move();
    stack.push_null_move(parent_ply + 1);
    assert_eq!(
        stack.slot_index_for_ply(parent_ply + 1),
        parent_slot,
        "null move must share parent accumulator slot zero-copy"
    );
    assert_eq!(
        stack
            .ensure_computed(&eval, &pos, parent_ply + 1)
            .unwrap()
            .accumulation,
        eval.compute_accumulators_full(&pos).accumulation
    );
    pos.undo_null_move();

    // 3. Lazy parent -> White king move -> null move -> child move -> evaluate -> verify exactness & king-ply backfill
    let quiet_w = Move::from_usi("5a4b").unwrap(); // White king move!
    pos.do_move(quiet_w);
    let expected_at_king_ply = eval.compute_accumulators_full(&pos);
    let king_ply = parent_ply + 1;
    stack.push_move(&pos, quiet_w, king_ply);
    assert_eq!(stack.is_computed(king_ply), [false, false]);

    // Null move immediately after uncomputed White king move
    pos.do_null_move();
    let null_after_king_ply = king_ply + 1;
    stack.push_null_move(null_after_king_ply);
    assert_eq!(
        stack.slot_index_for_ply(null_after_king_ply),
        stack.slot_index_for_ply(king_ply)
    );
    // Child move after null move (White moves a pawn because null flipped turn back to White)
    let after_null_mv = Move::from_usi("7c7d").unwrap();
    pos.do_move(after_null_mv);
    let child_after_null_ply = null_after_king_ply + 1;
    stack.push_move(&pos, after_null_mv, child_after_null_ply);

    let child_acc = stack
        .ensure_computed(&eval, &pos, child_after_null_ply)
        .unwrap();
    assert_eq!(
        child_acc.accumulation,
        eval.compute_accumulators_full(&pos).accumulation
    );
    // Both perspectives at `king_ply` are cached: Black incrementally, White via inverse-delta
    // backfill from `child_after_null_ply` so siblings of `king_ply` never repeat full refreshes.
    assert_eq!(stack.is_computed(king_ply), [true, true]);

    // Unwind child + null and verify `king_ply` cached accumulator is bit-exact
    pos.undo_move();
    pos.undo_null_move();
    assert_eq!(
        stack
            .ensure_computed(&eval, &pos, king_ply)
            .unwrap()
            .accumulation,
        expected_at_king_ply.accumulation
    );

    // Unwind king move and verify parent slot is still intact
    pos.undo_move();
    assert_eq!(
        stack
            .ensure_computed(&eval, &pos, parent_ply)
            .unwrap()
            .accumulation,
        expected_deep.accumulation
    );

    // 4. King capture move + second king move by same side in one un-evaluated chain + drop
    let mut kcap_pos = Position::from_sfen("4k4/9/9/9/9/9/9/4p4/4K4 b - 1").unwrap();
    stack.init_root(&eval, &kcap_pos);
    let kcap = Move::from_usi("5i5h").unwrap(); // Black king captures White pawn
    kcap_pos.do_move(kcap);
    stack.push_move(&kcap_pos, kcap, 1);
    let w_reply = Move::from_usi("5a4b").unwrap(); // White king also moves
    kcap_pos.do_move(w_reply);
    stack.push_move(&kcap_pos, w_reply, 2);
    let b_king2 = Move::from_usi("5h4h").unwrap(); // Second Black king move before any evaluation
    kcap_pos.do_move(b_king2);
    let expected_after_b_king2 = eval.compute_accumulators_full(&kcap_pos);
    stack.push_move(&kcap_pos, b_king2, 3);
    let w_reply2 = Move::from_usi("4b3b").unwrap(); // Second White king move
    kcap_pos.do_move(w_reply2);
    stack.push_move(&kcap_pos, w_reply2, 4);
    let b_drop = Move::from_usi("P*5e").unwrap(); // Black drops captured pawn
    kcap_pos.do_move(b_drop);
    stack.push_move(&kcap_pos, b_drop, 5);
    assert_eq!(
        stack
            .ensure_computed(&eval, &kcap_pos, 5)
            .unwrap()
            .accumulation,
        eval.compute_accumulators_full(&kcap_pos).accumulation
    );
    // Backfill must stop at each side's most recent king move (ply 3 for Black, ply 4 for White)
    assert_eq!(stack.is_computed(4), [true, true]);
    assert_eq!(stack.is_computed(3), [true, false]);
    assert_eq!(stack.is_computed(1), [false, false]);

    // Unwind to ply 3 and verify exactness after partial backfill
    kcap_pos.undo_move();
    kcap_pos.undo_move();
    assert_eq!(
        stack
            .ensure_computed(&eval, &kcap_pos, 3)
            .unwrap()
            .accumulation,
        expected_after_b_king2.accumulation
    );

    // 5. clear() resets root initialization
    stack.clear();
    assert!(stack.ensure_computed(&eval, &kcap_pos, 0).is_none());
}

#[test]
fn test_halfkp_lazy_accumulator_stack_randomized_tree_with_null_moves_and_backtracking() {
    use tabula_shogi::eval::HalfKPAccumulatorStack;

    let eval = HalfKPEvaluator::new();
    let mut stack = HalfKPAccumulatorStack::new();
    let mut rng = SimpleRng::new(0x5A17_C0DE_1234_5678);

    // Positions rich in king moves, captures, drops, promotions, and pins
    let fixtures = [
        "lnsg3nl/1r2gk1b1/p2pppp2/2p3s1p/1p5P1/2P3P2/PP1SPPN1P/1BG1K2R1/LNS2G2L b Pp 35",
        "ln1gk1snl/1r4gb1/p1pPpp1pp/1p4p2/9/2P4P1/PP2PP2P/1B5R1/LNSGKGSNL b Pps 41",
        "4k4/9/4P4/9/4r4/9/4G4/4K4/9 b Gp 1",
    ];

    const MAX_PLY: usize = 5;

    fn walk_tree(
        eval: &HalfKPEvaluator,
        stack: &mut HalfKPAccumulatorStack,
        pos: &mut Position,
        ply: usize,
        allow_null: bool,
        rng: &mut SimpleRng,
        eval_count: &mut usize,
    ) {
        // Lazily evaluate only ~35% of visited nodes so multi-ply dirty chains and
        // un-evaluated king moves + null moves are heavily exercised.
        if (rng.next_u64() % 100) < 35 {
            let acc = stack
                .ensure_computed(eval, pos, ply)
                .expect("initialized stack must materialize");
            let full = eval.compute_accumulators_full(pos);
            assert_eq!(
                acc.accumulation,
                full.accumulation,
                "lazy accumulator diverged at ply {ply} (sfen={})",
                pos.to_sfen()
            );
            *eval_count += 1;
        }
        if ply >= MAX_PLY {
            return;
        }

        // Occasionally inject a zero-copy null move (even when parent ply is uncomputed)
        if allow_null
            && ply > 0
            && !pos.is_in_check(pos.side_to_move)
            && rng.next_u64().is_multiple_of(3)
        {
            let parent_slot = stack.slot_index_for_ply(ply);
            pos.do_null_move();
            stack.push_null_move(ply + 1);
            assert_eq!(stack.slot_index_for_ply(ply + 1), parent_slot);
            walk_tree(eval, stack, pos, ply + 1, false, rng, eval_count);
            pos.undo_null_move();
        }

        let moves = MoveGenerator::generate_legal_moves(pos);
        if moves.is_empty() {
            return;
        }
        // Sample 2 siblings per node (preferring king moves / captures / drops when available)
        let branches = moves.len().min(2);
        for b in 0..branches {
            let mv = if b == 0 {
                moves
                    .iter()
                    .copied()
                    .find(|m| {
                        m.from().is_some_and(|f| {
                            pos.board[f.index()].is_some_and(|p| {
                                p.piece_type == tabula_shogi::types::PieceType::King
                            })
                        })
                    })
                    .unwrap_or_else(|| moves[rng.gen_range(moves.len())])
            } else {
                moves[rng.gen_range(moves.len())]
            };
            pos.do_move(mv);
            stack.push_move(pos, mv, ply + 1);
            walk_tree(eval, stack, pos, ply + 1, true, rng, eval_count);
            pos.undo_move();
        }
    }

    let mut total_evals = 0usize;
    for sfen in fixtures {
        let mut pos = Position::from_sfen(sfen).unwrap();
        let orig_sfen = pos.to_sfen();
        stack.init_root(&eval, &pos);
        walk_tree(
            &eval,
            &mut stack,
            &mut pos,
            0,
            true,
            &mut rng,
            &mut total_evals,
        );
        assert_eq!(pos.to_sfen(), orig_sfen);
    }
    assert!(
        total_evals >= 30,
        "expected >=30 lazy evaluations, got {total_evals}"
    );
}

#[test]
fn test_halfkp_search_debug_parity_across_king_moves_pins_and_null_moves() {
    use std::sync::Arc;
    use tabula_shogi::eval::EvalMode;
    use tabula_shogi::search::SearchEngine;

    let eval = Arc::new(HalfKPEvaluator::new());
    let mut engine = SearchEngine::new(8)
        .with_eval_mode(EvalMode::HalfKP(Arc::clone(&eval)))
        .with_use_book(false);

    let fixtures = [
        // Active midgame with hand pieces, captures, drops, and null-move opportunities
        "lnsg3nl/1r2gk1b1/p2pppp2/2p3s1p/1p5P1/2P3P2/PP1SPPN1P/1BG1K2R1/LNS2G2L b Pp 35",
        // Pinned pieces (exercises rejected pseudo-legal moves) + active kings
        "4k4/4r4/9/9/4G4/4K4/9/9/9 b Pp 1",
        // Tactical promotion + capture + checks
        "ln1gk1snl/1r4gb1/p1pPpp1pp/1p4p2/9/2P4P1/PP2PP2P/1B5R1/LNSGKGSNL b Psp 41",
    ];

    for sfen in fixtures {
        engine.clear();
        let mut pos = Position::from_sfen(sfen).unwrap();
        let orig_sfen = pos.to_sfen();
        // Depth 4 exercises NMP (depth>=3), LMR, PVS, RFP, Futility, qsearch, and debug_verify_halfkp_accumulator
        let outcome = engine.search_fixed_depth_outcome(&mut pos, 4);
        assert!(outcome.best_move().is_some());
        assert_eq!(pos.to_sfen(), orig_sfen);
    }

    // Also verify search_with_temperature initializes root and stays bit-exact under debug verification
    let mut temp_pos = Position::from_sfen(fixtures[0]).unwrap();
    let orig_temp_sfen = temp_pos.to_sfen();
    let (mv, _) = engine.search_with_temperature(&mut temp_pos, 3, 1.0, 0x1234_5678);
    assert!(mv.is_some());
    assert_eq!(temp_pos.to_sfen(), orig_temp_sfen);
}

#[test]
fn test_halfkp_32byte_alignment_for_accumulators_and_weight_rows() {
    use tabula_shogi::eval::{HalfKPAccumulator, HalfKPAccumulatorStack};

    assert_eq!(
        std::mem::align_of::<HalfKPAccumulator>(),
        32,
        "HalfKPAccumulator must be 32-byte aligned"
    );
    assert_eq!(
        std::mem::align_of::<HalfKPEvaluator>(),
        32,
        "HalfKPEvaluator must be 32-byte aligned"
    );

    let eval = HalfKPEvaluator::new();
    assert_eq!(
        eval.output_weights.as_ptr() as usize % 32,
        0,
        "output_weights must be 32-byte aligned"
    );
    assert_eq!(
        eval.feature_biases.as_ptr() as usize % 32,
        0,
        "feature_biases must be 32-byte aligned"
    );
    assert_eq!(
        std::mem::size_of_val(&eval.feature_weights[0]),
        HALFKP_HIDDEN_SIZE * std::mem::size_of::<i16>(),
        "feature weight rows must remain 256 B with zero padding"
    );
    for idx in [0, 1, 7, 128, HALFKP_INPUT_SIZE - 1] {
        assert_eq!(
            eval.feature_weights[idx].as_ptr() as usize % 32,
            0,
            "feature_weights[{idx}] must be 32-byte aligned"
        );
    }

    let mut stack = HalfKPAccumulatorStack::new();
    let pos = Position::startpos();
    stack.init_root(&eval, &pos);
    let root_acc = stack.ensure_computed(&eval, &pos, 0).unwrap();
    assert_eq!(
        root_acc.accumulation[0].as_ptr() as usize % 32,
        0,
        "Black accumulator array must be 32-byte aligned"
    );
    assert_eq!(
        root_acc.accumulation[1].as_ptr() as usize % 32,
        0,
        "White accumulator array must be 32-byte aligned"
    );
}

#[test]
fn test_halfkp_simd_parity_on_trained_random_and_boundary_tabu_hk2_models() {
    use tabula_shogi::eval::halfkp_simd;
    use tabula_shogi::eval::{
        HalfKPAccumulatorStack, HalfKPInitPolicy, HalfKPTargetPolicy, HalfKPTrainSessionConfig,
        HalfKPTrainSource, train_halfkp_session,
    };
    use tabula_shogi::selfplay::dataset::DatasetEntry;
    use tabula_shogi::types::{Color, Piece, PieceType};

    let fixtures = [
        Position::startpos().to_sfen(),
        "lnsg3nl/1r2gk1b1/p2pppp2/2p3s1p/1p5P1/2P3P2/PP1SPPN1P/1BG1K2R1/LNS2G2L b Pp 35"
            .to_string(),
        "ln1gk1snl/1r4gb1/p1pPpp1pp/1p4p2/9/2P4P1/PP2PP2P/1B5R1/LNSGKGSNL w Pps 41".to_string(),
        "4k4/9/4P4/9/4r4/9/4G4/4K4/9 b Gp 1".to_string(),
    ];

    let compute_scalar_acc = |eval: &HalfKPEvaluator, pos: &Position| {
        let mut scalar_acc = [[0i32; HALFKP_HIDDEN_SIZE]; 2];
        for color in [Color::Black, Color::White] {
            let c_idx = color.index();
            for (dst, &b) in scalar_acc[c_idx].iter_mut().zip(eval.feature_biases.iter()) {
                *dst = b as i32;
            }
            for feat in HalfKPEvaluator::extract_halfkp_features(pos, color) {
                for (dst, &w) in scalar_acc[c_idx]
                    .iter_mut()
                    .zip(eval.feature_weights[feat].iter())
                {
                    *dst += w as i32;
                }
            }
        }
        scalar_acc
    };

    let verify_model_parity = |label: &str, eval: &HalfKPEvaluator| {
        let mut stack = HalfKPAccumulatorStack::new();
        for sfen in &fixtures {
            let mut pos = Position::from_sfen(sfen).unwrap();
            let simd_full = eval.compute_accumulators_full(&pos);
            let scalar_acc = compute_scalar_acc(eval, &pos);
            assert_eq!(
                simd_full.accumulation, scalar_acc,
                "{label}: full refresh diverged from scalar on sfen={sfen}"
            );

            let (m_scalar, o_scalar) = match pos.side_to_move {
                Color::Black => (&scalar_acc[0], &scalar_acc[1]),
                Color::White => (&scalar_acc[1], &scalar_acc[0]),
            };
            let expected_cp = halfkp_simd::evaluate_output_layer_scalar(
                m_scalar,
                o_scalar,
                &eval.output_weights,
                eval.output_bias,
            );
            assert_eq!(
                eval.evaluate_with_accumulator(&pos, &simd_full),
                expected_cp,
                "{label}: evaluate_with_accumulator diverged from scalar on sfen={sfen}"
            );

            // Exercise lazy fused delta updates and in-place updates on legal moves
            stack.init_root(eval, &pos);
            let mut in_place_acc = simd_full;
            let legal_moves = MoveGenerator::generate_legal_moves(&mut pos);
            for &mv in legal_moves.iter().take(6) {
                pos.do_move(mv);
                stack.push_move(&pos, mv, 1);
                let lazy = stack.ensure_computed(eval, &pos, 1).unwrap();
                eval.update_accumulator_after_move(&mut in_place_acc, &pos, mv);

                let child_scalar = compute_scalar_acc(eval, &pos);
                assert_eq!(
                    lazy.accumulation, child_scalar,
                    "{label}: lazy delta diverged on move {mv:?}"
                );
                assert_eq!(
                    in_place_acc.accumulation, child_scalar,
                    "{label}: in-place delta diverged on move {mv:?}"
                );

                let (cm, co) = match pos.side_to_move {
                    Color::Black => (&child_scalar[0], &child_scalar[1]),
                    Color::White => (&child_scalar[1], &child_scalar[0]),
                };
                assert_eq!(
                    eval.evaluate_with_accumulator(&pos, lazy),
                    halfkp_simd::evaluate_output_layer_scalar(
                        cm,
                        co,
                        &eval.output_weights,
                        eval.output_bias,
                    ),
                    "{label}: child output eval diverged on move {mv:?}"
                );

                pos.undo_move();
                in_place_acc = simd_full;
            }
        }
    };

    let temp = TestTempDir::new("halfkp_simd_parity");

    // 1. Trained TABU_HK2 model (saved & reloaded via TABU_HK2 format)
    let trained_path = temp.file_path("trained.bin");
    let mut entries: Vec<DatasetEntry> = fixtures
        .iter()
        .enumerate()
        .map(|(idx, sfen)| DatasetEntry {
            sfen: sfen.clone(),
            score: if idx % 2 == 0 { 350 } else { -275 },
            result: if idx % 2 == 0 { 1.0 } else { 0.0 },
            move_usi: "7g7f".to_string(),
        })
        .collect();
    let outcome = train_halfkp_session(
        HalfKPTrainSessionConfig {
            init: HalfKPInitPolicy::Fresh,
            target: HalfKPTargetPolicy::OutcomeOnly,
            epochs: 2,
            batch_size: 2,
            lr: 0.05,
            k: 600.0,
            model_output_path: Some(trained_path.clone()),
            checkpoint_output_path: None,
            checkpoint_interval_batches: 0,
            persist_each_epoch: false,
        },
        HalfKPTrainSource::InMemory {
            entries: &mut entries,
            shuffle_seed: 36,
        },
    )
    .expect("training small TABU_HK2 model must succeed");
    assert!(outcome.final_loss.total_loss.is_finite());
    let trained_loaded = HalfKPEvaluator::load_from_file(&trained_path).expect("load trained HK2");
    verify_model_parity("trained_TABU_HK2", &trained_loaded);

    // 2. Random TABU_HK2 model
    let mut rng = SimpleRng::new(0x51AD_51AD_2026_0036);
    let mut random_eval = HalfKPEvaluator::new();
    for b in &mut random_eval.feature_biases {
        *b = (rng.next_u64() >> 48) as i16;
    }
    for w in &mut random_eval.output_weights {
        *w = (rng.next_u64() >> 48) as i16;
    }
    random_eval.output_bias = (rng.next_u64() >> 32) as i32;
    for sfen in &fixtures {
        let pos = Position::from_sfen(sfen).unwrap();
        for color in [Color::Black, Color::White] {
            for feat in HalfKPEvaluator::extract_halfkp_features(&pos, color) {
                for w in &mut random_eval.feature_weights[feat] {
                    *w = (rng.next_u64() >> 48) as i16;
                }
            }
        }
    }
    let random_path = temp.file_path("random.bin");
    random_eval.save_to_file(&random_path).unwrap();
    let random_loaded = HalfKPEvaluator::load_from_file(&random_path).unwrap();
    verify_model_parity("random_TABU_HK2", &random_loaded);

    // 3. Extreme boundary TABU_HK2 model (±32767, i16::MIN, negative half-tie bias)
    let mut boundary_eval = HalfKPEvaluator::new();
    for (i, b) in boundary_eval.feature_biases.iter_mut().enumerate() {
        *b = match i % 4 {
            0 => i16::MAX,
            1 => -i16::MAX,
            2 => i16::MIN,
            _ => 0,
        };
    }
    for (i, w) in boundary_eval.output_weights.iter_mut().enumerate() {
        *w = if i % 3 == 0 {
            i16::MAX
        } else if i % 3 == 1 {
            -i16::MAX
        } else {
            i16::MIN
        };
    }
    boundary_eval.output_bias = -(HALFKP_OUTPUT_DIVISOR / 2) as i32;
    for sfen in &fixtures {
        let pos = Position::from_sfen(sfen).unwrap();
        for color in [Color::Black, Color::White] {
            for feat in HalfKPEvaluator::extract_halfkp_features(&pos, color) {
                for (i, w) in boundary_eval.feature_weights[feat].iter_mut().enumerate() {
                    *w = if (feat + i) % 2 == 0 {
                        i16::MAX
                    } else {
                        -i16::MAX
                    };
                }
            }
        }
    }
    let boundary_path = temp.file_path("boundary.bin");
    boundary_eval.save_to_file(&boundary_path).unwrap();
    let boundary_loaded = HalfKPEvaluator::load_from_file(&boundary_path).unwrap();
    verify_model_parity("boundary_TABU_HK2", &boundary_loaded);

    // 4. Malformed >64-feature position exercises multi-flush batching in compute_accumulator_full_into
    let mut crowded = Position::startpos();
    for sq_idx in 0..81 {
        if crowded.board[sq_idx].is_none() {
            crowded.board[sq_idx] = Some(Piece::new(PieceType::Pawn, Color::Black));
        }
    }
    for side in 0..2 {
        for h_idx in 0..7 {
            crowded.hand[side][h_idx] = 18;
        }
    }
    let feats_b = HalfKPEvaluator::extract_halfkp_features(&crowded, Color::Black);
    assert!(
        feats_b.len() > 200,
        "crowded fixture must exercise multiple 64-row flushes"
    );
    let expected_crowded = compute_scalar_acc(&boundary_loaded, &crowded)[Color::Black.index()];
    assert_eq!(
        boundary_loaded.compute_accumulator_full(&crowded, Color::Black),
        expected_crowded
    );
}

#[test]
fn test_halfkp_finny_table_bit_exact_parity_across_king_chases_fallbacks_and_eval_switch() {
    use tabula_shogi::eval::HalfKPAccumulatorStack;
    use tabula_shogi::types::{Color, Piece, PieceType};

    let mut stack = HalfKPAccumulatorStack::new();
    // 2 perspectives * 81 king squares * 608 B (512B align(32) acc + 81B board + 14B hand + 1B valid)
    let finny_bytes = stack.finny_heap_bytes();
    assert!(
        (2 * 81 * 512..=110 * 1024).contains(&finny_bytes),
        "unexpected Finny Table heap footprint: {finny_bytes} B"
    );
    assert!(
        stack.heap_bytes() >= finny_bytes,
        "HalfKPAccumulatorStack::heap_bytes must include Finny Table bytes"
    );

    // Build an extreme boundary TABU_HK2 evaluator (±32767 / i16::MIN)
    let mut eval_a = HalfKPEvaluator::new();
    for (i, b) in eval_a.feature_biases.iter_mut().enumerate() {
        *b = match i % 4 {
            0 => i16::MAX,
            1 => -i16::MAX,
            2 => i16::MIN,
            _ => 0,
        };
    }
    for (i, w) in eval_a.output_weights.iter_mut().enumerate() {
        *w = match i % 3 {
            0 => i16::MAX,
            1 => -i16::MAX,
            _ => i16::MIN,
        };
    }
    // Give non-zero extreme weights across all 128 lanes on sampled feature rows
    let mut pos = fixture_king_chase_pos();
    for row_idx in (0..eval_a.feature_weights.len()).step_by(7) {
        for (lane, w) in eval_a.feature_weights[row_idx].iter_mut().enumerate() {
            *w = match (row_idx + lane) % 3 {
                0 => i16::MAX,
                1 => -i16::MAX,
                _ => i16::MIN,
            };
        }
    }

    let is_king_move = |p: &Position, m: Move| {
        !m.is_drop()
            && m.from()
                .and_then(|f| p.board[f.index()])
                .is_some_and(|pc| pc.piece_type == PieceType::King)
    };

    let assert_exact =
        |eval: &HalfKPEvaluator, st: &mut HalfKPAccumulatorStack, p: &Position, ply: usize| {
            let acc = st
                .ensure_computed(eval, p, ply)
                .expect("initialized stack must compute");
            let full = eval.compute_accumulators_full(p);
            assert_eq!(
                acc.accumulation,
                full.accumulation,
                "Finny-backed accumulator diverged at ply {ply} (sfen={})",
                p.to_sfen()
            );
            assert_eq!(
                eval.evaluate_with_accumulator(p, acc),
                eval.evaluate(p),
                "Finny-backed eval diverged at ply {ply} (sfen={})",
                p.to_sfen()
            );
        };

    // 1. Multi-king-move sequence with captures, drops, promotions, null moves, and king returns
    stack.init_root(&eval_a, &pos);
    assert_exact(&eval_a, &mut stack, &pos, 0);

    let mut saw_king_move = false;
    let mut saw_king_return = false;
    let mut saw_null_move = false;
    let mut saw_capture = false;
    let mut saw_drop = false;
    let mut saw_promote = false;
    let mut visited_king_sqs: Vec<tabula_shogi::types::Square> = Vec::new();
    let mut rng = SimpleRng::new(0xF1AA_C0DE_BEEF_9999);
    let mut depth_stack: Vec<Move> = Vec::new();
    let target_plies = 18usize;
    for ply in 1..=target_plies {
        if ply > 1 && ply % 5 == 0 && !pos.is_in_check(pos.side_to_move) {
            pos.do_null_move();
            stack.push_null_move(ply);
            assert_exact(&eval_a, &mut stack, &pos, ply);
            saw_null_move = true;
            pos.undo_null_move();
        }

        let legals = MoveGenerator::generate_legal_moves(&mut pos);
        if legals.is_empty() {
            break;
        }
        // Deterministically hit every move class while prioritizing king returns onto cached squares
        let mv = if !saw_king_move {
            legals.iter().copied().find(|&m| is_king_move(&pos, m))
        } else if !saw_capture {
            legals
                .iter()
                .copied()
                .find(|&m| !m.is_drop() && pos.board[m.to().index()].is_some())
        } else if !saw_drop {
            legals.iter().copied().find(|m| m.is_drop())
        } else if !saw_promote {
            legals.iter().copied().find(|m| m.is_promote())
        } else {
            legals
                .iter()
                .copied()
                .find(|&m| is_king_move(&pos, m) && visited_king_sqs.contains(&m.to()))
                .or_else(|| legals.iter().copied().find(|&m| is_king_move(&pos, m)))
        }
        .unwrap_or_else(|| legals[(rng.next_u64() as usize) % legals.len()]);

        assert!(legals.contains(&mv));
        if is_king_move(&pos, mv) {
            saw_king_move = true;
            if visited_king_sqs.contains(&mv.to()) {
                saw_king_return = true;
            }
            visited_king_sqs.push(mv.to());
        }
        if !mv.is_drop() && pos.board[mv.to().index()].is_some() {
            saw_capture = true;
        }
        if mv.is_drop() {
            saw_drop = true;
        }
        if mv.is_promote() {
            saw_promote = true;
        }
        pos.do_move(mv);
        stack.push_move(&pos, mv, ply);
        depth_stack.push(mv);
        assert_exact(&eval_a, &mut stack, &pos, ply);
    }
    for _ in depth_stack {
        pos.undo_move();
    }
    assert!(
        saw_king_move && saw_king_return && saw_null_move && saw_capture && saw_drop && saw_promote,
        "expected sequence to cover all move classes (king={saw_king_move}, return={saw_king_return}, null={saw_null_move}, cap={saw_capture}, drop={saw_drop}, promo={saw_promote})"
    );

    // 2. Same king square with completely different board/hand (exercises delta_count > active_count fallback)
    let sparse_a = Position::from_sfen("4k4/9/9/9/9/9/9/9/4K4 b - 1").unwrap();
    let sparse_b = Position::from_sfen("4k4/9/9/9/9/9/9/9/4K4 b 18P4L4N4S4G2B2R 1").unwrap();
    let sparse_c = Position::from_sfen("4k4/9/9/9/9/9/9/9/4K4 w 18p4l4n4s4g2b2r 1").unwrap();
    stack.init_root(&eval_a, &sparse_a);
    assert_exact(&eval_a, &mut stack, &sparse_a, 0);
    // Reuse Finny cache across drastically different boards sharing identical king squares
    stack.init_root(&eval_a, &sparse_b);
    assert_exact(&eval_a, &mut stack, &sparse_b, 0);
    stack.init_root(&eval_a, &sparse_c);
    assert_exact(&eval_a, &mut stack, &sparse_c, 0);
    stack.init_root(&eval_a, &sparse_a);
    assert_exact(&eval_a, &mut stack, &sparse_a, 0);

    // 3. Crowded malformed >64-feature / >18-hand clamping parity against Finny-populated entry
    let mut crowded = Position::from_sfen("4k4/9/9/9/9/9/9/9/4K4 b - 1").unwrap();
    for sq_idx in 0..81 {
        if crowded.board[sq_idx].is_none() {
            crowded.board[sq_idx] = Some(Piece::new(PieceType::Pawn, Color::Black));
        }
    }
    for side in 0..2 {
        for h_idx in 0..7 {
            crowded.hand[side][h_idx] = 25;
        }
    }
    stack.init_root(&eval_a, &crowded);
    assert_exact(&eval_a, &mut stack, &crowded, 0);

    // 4. Switching evaluators on the same stack (without explicit clear) must reset cached Finny entries
    let mut eval_b = HalfKPEvaluator::new();
    eval_b.feature_biases = [123i16; tabula_shogi::eval::HALFKP_HIDDEN_SIZE];
    eval_b.output_bias = 42_000_000;
    stack.init_root(&eval_b, &sparse_a);
    assert_exact(&eval_b, &mut stack, &sparse_a, 0);
    assert_ne!(eval_a.evaluate(&sparse_a), eval_b.evaluate(&sparse_a));

    // 5. clear() resets both accumulator stack and Finny Table
    stack.clear();
    assert!(stack.ensure_computed(&eval_b, &sparse_a, 0).is_none());
    stack.init_root(&eval_b, &fixture_king_chase_pos());
    assert_exact(&eval_b, &mut stack, &fixture_king_chase_pos(), 0);
}

fn fixture_king_chase_pos() -> Position {
    Position::from_sfen("4k4/9/4P4/9/4r4/9/4G4/4K4/9 b Gp 1").unwrap()
}
