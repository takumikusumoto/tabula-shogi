mod common;

use common::{
    SFEN_MATE_1PLY, SFEN_MATE_3PLY, SFEN_TSUKIFUZUME, SFEN_UCHIFUZUME, SFEN_UCHIFUZUME_WITH_SILVER,
};
use tabula_shogi::board::Position;
use tabula_shogi::movegen::MoveGenerator;
use tabula_shogi::search::{NodeType, SearchEngine};

#[test]
fn fixed_depth_detects_attack_with_safe_own_king() {
    let mut pos = Position::from_sfen(SFEN_MATE_1PLY).unwrap();
    let before = pos.to_sfen();
    let mut engine = SearchEngine::new(1);
    engine.max_nodes = Some(1);
    let (mv, score) = engine.search_fixed_depth(&mut pos, 1);
    assert_eq!(mv.unwrap().to_usi(), "G*5b");
    assert_eq!(score, 27_999);
    assert_eq!(pos.to_sfen(), before);
}

#[test]
fn fixed_depth_abort_preserves_completed_iteration() {
    let mut pos =
        Position::from_sfen("lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 30")
            .unwrap();
    let before = pos.to_sfen();
    let mut reference = SearchEngine::new(1);
    let expected = reference.search_fixed_depth(&mut pos, 1);
    let budget = reference.nodes() + 1;
    let mut engine = SearchEngine::new(1);
    engine.max_nodes = Some(budget);
    assert_eq!(engine.search_fixed_depth(&mut pos, 3), expected);
    let entry = engine.tt.probe(pos.hash).unwrap();
    assert_eq!(entry.depth, 1);
    assert_eq!(entry.node_type, NodeType::Exact);
    assert_eq!(entry.score, expected.1);
    assert_eq!(entry.best_move, expected.0);
    assert_eq!(pos.to_sfen(), before);
}

#[test]
fn fixed_depth_abort_before_depth_one_uses_static_score() {
    let mut pos = Position::from_sfen("4k4/9/9/9/9/9/4P4/9/4K4 b - 30").unwrap();
    let before = pos.to_sfen();
    let mut engine = SearchEngine::new(1);
    engine.max_nodes = Some(1);
    let expected = engine.evaluate(&pos);
    let (mv, score) = engine.search_fixed_depth(&mut pos, 3);
    assert_eq!(score, expected);
    assert!(MoveGenerator::generate_legal_moves(&mut pos).contains(&mv.unwrap()));
    assert!(engine.tt.probe(pos.hash).is_none());
    assert_eq!(pos.to_sfen(), before);
}

#[test]
fn fixed_depth_outcome_tracks_completed_depth_accurately() {
    let mut pos = Position::from_sfen("4k4/9/9/9/9/9/4P4/9/4K4 b - 30").unwrap();
    let mut engine = SearchEngine::new(1);

    // 1. 中断なしで深さ2を完了
    let res = engine.search_fixed_depth_outcome(&mut pos, 2);
    assert_eq!(res.completed_depth(), 2);
    assert!(res.best_move().is_some());

    // 2. 深さ1の途中で即時中断
    let mut abort_engine = SearchEngine::new(1);
    abort_engine.max_nodes = Some(1);
    let abort_res = abort_engine.search_fixed_depth_outcome(&mut pos, 2);
    assert_eq!(abort_res.completed_depth(), 0);

    // 3. 深さ1を完了し、深さ2の途中で中断
    let mut ref_engine = SearchEngine::new(1);
    let ref_res = ref_engine.search_fixed_depth_outcome(&mut pos, 1);
    assert_eq!(ref_res.completed_depth(), 1);
    let budget = ref_engine.nodes() + 1;

    let mut partial_engine = SearchEngine::new(1);
    partial_engine.max_nodes = Some(budget);
    let partial_res = partial_engine.search_fixed_depth_outcome(&mut pos, 3);
    assert_eq!(partial_res.completed_depth(), 1);
    assert_eq!(partial_res.best_move(), ref_res.best_move());
    assert_eq!(partial_res.score(), ref_res.score());
}

#[test]
fn search_outcome_prevents_book_zero_overwrite_and_tracks_abort() {
    use tabula_shogi::search::SearchOutcome;
    use tabula_shogi::selfplay::DatasetEntry;

    // 平手初期局面 (定跡OpeningBookが確実にヒットする局面)
    let mut start_pos =
        Position::from_sfen("lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1")
            .unwrap();
    let mut engine = SearchEngine::new(1);

    // 1. use_book: true の場合、定跡ヒット時は SearchOutcome::Book が返り、reliable_score_for_relabel は None を返す
    let outcome = engine.search_fixed_depth_outcome(&mut start_pos, 4);
    match outcome {
        SearchOutcome::Book { best_move } => {
            assert_eq!(best_move.to_usi(), "7g7f");
            assert_eq!(outcome.reliable_score_for_relabel(2), None);
        }
        _ => panic!(
            "Expected SearchOutcome::Book on startpos, got {:?}",
            outcome
        ),
    }

    // 2. 定跡無効の直接探索期待値を算出
    let mut direct_engine = SearchEngine::new(1);
    direct_engine.use_book = false;
    let direct_outcome = direct_engine.search_fixed_depth_outcome(&mut start_pos, 1);
    let expected_direct_score = match direct_outcome {
        SearchOutcome::Completed { score, .. } => score,
        _ => panic!("Expected Completed outcome for direct search"),
    };

    // 3. relabel_deep では engine.use_book = false により定跡手をスキップし、
    //    直接探索期待値と完全に一致する実値で再評価される (0 への誤更新ではないことを厳密検証)
    let mut entries = vec![DatasetEntry {
        sfen: start_pos.to_sfen(),
        score: 9999,
        result: 1.0,
        move_usi: "7g7f".to_string(),
    }];
    tabula_shogi::selfplay::relabel_deep(&mut entries, 1, 1, 1, &tabula_shogi::eval::EvalMode::Hce);
    assert_eq!(
        entries[0].score, expected_direct_score,
        "relabel_deep must exactly match direct search score without book zero contamination"
    );

    // 4. depth: 0 で再評価を実行した場合はガードによりスコアが維持される
    let cur_score = entries[0].score;
    tabula_shogi::selfplay::relabel_deep(&mut entries, 1, 0, 1, &tabula_shogi::eval::EvalMode::Hce);
    assert_eq!(
        entries[0].score, cur_score,
        "depth=0 must NOT overwrite label!"
    );

    // 5. SearchOutcome::Aborted (ノード上限による中断) では reliable_score_for_relabel が None を返し、
    //    深読み再評価でラベルが破壊されないことを直接検証
    let mut abort_engine = SearchEngine::new(1);
    abort_engine.use_book = false;
    abort_engine.max_nodes = Some(1); // 深さ1の最初で即座に打ち切り
    let abort_outcome = abort_engine.search_fixed_depth_outcome(&mut start_pos, 2);
    match abort_outcome {
        SearchOutcome::Aborted {
            completed_depth, ..
        } => {
            assert_eq!(completed_depth, 0);
            assert_eq!(abort_outcome.reliable_score_for_relabel(2), None);
        }
        _ => panic!(
            "Expected SearchOutcome::Aborted on max_nodes=1, got {:?}",
            abort_outcome
        ),
    }
}

#[test]
fn go_nodes_disables_dfpn_precheck_clamps_zero_and_does_not_leak() {
    use std::sync::Arc;
    use std::sync::atomic::AtomicBool;
    use tabula_shogi::search::{SearchEvent, SearchOutcome, TimeControl};

    // 1手詰め局面: 通常 byoyomi では dfpn_precheck がヒットし MateProven となる
    let mut mate_pos = Position::from_sfen(SFEN_MATE_1PLY).unwrap();
    let mut engine = SearchEngine::new(1).with_use_book(false);

    let mut saw_mate_event = false;
    let normal_out = engine.search_with_events(
        &mut mate_pos,
        &TimeControl {
            byoyomi: Some(1_000),
            ..Default::default()
        },
        Arc::new(AtomicBool::new(false)),
        |ev| {
            if matches!(ev, SearchEvent::MateFound { .. }) {
                saw_mate_event = true;
            }
        },
    );
    assert!(matches!(normal_out, SearchOutcome::MateProven { .. }));
    assert!(saw_mate_event);
    assert_eq!(engine.nodes(), 0);

    // go nodes 1: dfpn_precheck は無効化され、αβ探索が 1 ノードで打ち切られる
    let mut saw_mate_on_nodes = false;
    let nodes1_out = engine.search_with_events(
        &mut mate_pos,
        &TimeControl {
            nodes: Some(1),
            ..Default::default()
        },
        Arc::new(AtomicBool::new(false)),
        |ev| {
            if matches!(ev, SearchEvent::MateFound { .. }) {
                saw_mate_on_nodes = true;
            }
        },
    );
    assert!(
        !matches!(nodes1_out, SearchOutcome::MateProven { .. }),
        "go nodes must bypass dfpn_precheck"
    );
    assert!(!saw_mate_on_nodes);
    assert_eq!(engine.nodes(), 1);
    let legal_mate_moves = MoveGenerator::generate_legal_moves(&mut mate_pos);
    assert!(legal_mate_moves.contains(&nodes1_out.best_move().unwrap()));

    // go nodes 0: 下限 1 にクランプされ合法手を返す
    let nodes0_out = engine.search_with_events(
        &mut mate_pos,
        &TimeControl {
            nodes: Some(0),
            ..Default::default()
        },
        Arc::new(AtomicBool::new(false)),
        |_| {},
    );
    assert_eq!(engine.nodes(), 1);
    assert!(legal_mate_moves.contains(&nodes0_out.best_move().unwrap()));

    // 平手初期局面: go nodes 15 の後に通常 go を実行してもノード上限が漏洩しない
    let mut start_pos = Position::startpos();
    let legal_start = MoveGenerator::generate_legal_moves(&mut start_pos);
    let limited_out = engine.search_with_events(
        &mut start_pos,
        &TimeControl {
            nodes: Some(15),
            ..Default::default()
        },
        Arc::new(AtomicBool::new(false)),
        |_| {},
    );
    assert!(engine.nodes() <= 15);
    assert!(legal_start.contains(&limited_out.best_move().unwrap()));
    assert_eq!(engine.max_nodes, None);

    let follow_up_out = engine.search_with_events(
        &mut start_pos,
        &TimeControl {
            depth: Some(2),
            ..Default::default()
        },
        Arc::new(AtomicBool::new(false)),
        |_| {},
    );
    assert!(
        matches!(follow_up_out, SearchOutcome::Completed { depth: 2, .. }),
        "follow-up search must not inherit previous tc.nodes limit: got {:?}",
        follow_up_out
    );
    assert!(
        engine.nodes() > 15,
        "follow-up search must exceed previous 15-node limit (got {})",
        engine.nodes()
    );
}

#[test]
fn go_depth_disables_dfpn_precheck_clamps_bounds_and_bounds_helpers() {
    use std::sync::Arc;
    use std::sync::atomic::AtomicBool;
    use tabula_shogi::search::{SearchEvent, SearchOutcome, TimeControl};

    // 1手詰め局面: go depth 1 では dfpn_precheck ではなく αβ探索で完了する
    let mut mate_pos = Position::from_sfen(SFEN_MATE_1PLY).unwrap();
    let mut engine = SearchEngine::new(1).with_use_book(false);
    let mut saw_mate_event = false;
    let depth1_mate_out = engine.search_with_events(
        &mut mate_pos,
        &TimeControl {
            depth: Some(1),
            ..Default::default()
        },
        Arc::new(AtomicBool::new(false)),
        |ev| {
            if matches!(ev, SearchEvent::MateFound { .. }) {
                saw_mate_event = true;
            }
        },
    );
    assert!(!saw_mate_event, "go depth must bypass dfpn_precheck");
    assert!(matches!(
        depth1_mate_out,
        SearchOutcome::Completed { depth: 1, .. }
    ));
    assert!(engine.nodes() > 0);

    // depth = 0 は下限 1 へクランプ、depth = 2 は深さ 2 で完了
    let mut start_pos = Position::startpos();
    let legal_start = MoveGenerator::generate_legal_moves(&mut start_pos);

    let depth0_out = engine.search_with_events(
        &mut start_pos,
        &TimeControl {
            depth: Some(0),
            ..Default::default()
        },
        Arc::new(AtomicBool::new(false)),
        |_| {},
    );
    assert!(matches!(
        depth0_out,
        SearchOutcome::Completed { depth: 1, .. }
    ));
    assert!(legal_start.contains(&depth0_out.best_move().unwrap()));

    let depth2_out = engine.search_with_events(
        &mut start_pos,
        &TimeControl {
            depth: Some(2),
            ..Default::default()
        },
        Arc::new(AtomicBool::new(false)),
        |_| {},
    );
    assert!(matches!(
        depth2_out,
        SearchOutcome::Completed { depth: 2, .. }
    ));
    assert!(legal_start.contains(&depth2_out.best_move().unwrap()));

    // depth = 255 (上限超) は最大探索深さへクランプされ、nodes 併用でも安全に動作する
    let clamped_high_out = engine.search_with_events(
        &mut start_pos,
        &TimeControl {
            depth: Some(255),
            nodes: Some(20),
            ..Default::default()
        },
        Arc::new(AtomicBool::new(false)),
        |_| {},
    );
    assert!(legal_start.contains(&clamped_high_out.best_move().unwrap()));
    assert!(engine.nodes() <= 20);

    // Threads > 1 のヘルパースレッドでも depth = 1 指定時に開始深さが上限 1 を超えない
    let mut helper = SearchEngine::new(1).with_use_book(false);
    let tc_depth1 = TimeControl {
        depth: Some(1),
        ..Default::default()
    };
    for thread_id in 1..=3 {
        helper.clear();
        helper.search_helper(
            &mut start_pos,
            &tc_depth1,
            Arc::new(AtomicBool::new(false)),
            thread_id,
        );
        let entry = helper
            .tt
            .probe(start_pos.hash)
            .expect("helper must store root TT entry at depth 1");
        assert_eq!(
            entry.depth, 1,
            "helper thread {thread_id} must not exceed depth limit 1"
        );
    }

    // ヘルパースレッド直接呼び出しでも tc.nodes 上限が適用され永続状態へ漏洩しない
    helper.clear();
    helper.search_helper(
        &mut start_pos,
        &TimeControl {
            nodes: Some(10),
            ..Default::default()
        },
        Arc::new(AtomicBool::new(false)),
        1,
    );
    assert!(helper.nodes() <= 10);
    assert_eq!(helper.max_nodes, None);
}

const SFEN_MIDGAME_HAND: &str =
    "lnsg3nl/1r2gk1b1/p2pppp2/2p3s1p/1p5P1/2P3P2/PP1SPPN1P/1BG1K2R1/LNS2G2L b Pp 35";
const SFEN_TACTICAL_PROMO: &str =
    "ln1gk1snl/1r4gb1/p1pPpp1pp/1p4p2/9/2P4P1/PP2PP2P/1B5R1/LNSGKGSNL b Pps 41";
const SFEN_PINNED_AND_CHECKS: &str = "4k4/4r4/3g1g3/9/2B1G1R2/4K4/9/9/9 b PGs 31";
const SFEN_UCHIFUDZUME_PLY1: &str = "7lk/6G2/7S1/9/9/9/8p/9/4K4 w P 1";
const SFEN_CHECK_CHAIN: &str = "3gkg3/9/4+B4/4r4/4+R4/9/4G4/3GKG3/9 b GSNL2Pgsnl2p 60";
const SFEN_DEEP_QSEARCH: &str = "4r3k/7b1/9/4gs3/4p4/3SPS3/4G4/1B7/K3R4 b - 40";

fn search_depth(
    engine: &mut SearchEngine,
    pos: &mut Position,
    depth: u8,
) -> tabula_shogi::search::SearchOutcome {
    use std::sync::Arc;
    use std::sync::atomic::AtomicBool;
    use tabula_shogi::search::TimeControl;

    engine.search_with_events(
        pos,
        &TimeControl {
            depth: Some(depth),
            ..Default::default()
        },
        Arc::new(AtomicBool::new(false)),
        |_| {},
    )
}

fn search_depth_bounded(
    engine: &mut SearchEngine,
    pos: &mut Position,
    depth: u8,
    max_nodes: u64,
) -> tabula_shogi::search::SearchOutcome {
    use std::sync::Arc;
    use std::sync::atomic::AtomicBool;
    use tabula_shogi::search::TimeControl;

    engine.search_with_events(
        pos,
        &TimeControl {
            depth: Some(depth),
            nodes: Some(max_nodes),
            ..Default::default()
        },
        Arc::new(AtomicBool::new(false)),
        |_| {},
    )
}

#[test]
fn halfkp_real_search_tree_maintains_bit_exact_incremental_accumulator() {
    use std::sync::Arc;
    use tabula_shogi::eval::{EvalMode, HalfKPEvaluator};
    use tabula_shogi::search::SearchOutcome;
    use tabula_shogi::types::{Color, Move};

    // 非ゼロの多様な出力重み・バイアスを設定し、全隠れ層・両視点の微小差分を評価値へ反映させる
    let mut eval_inst = HalfKPEvaluator::new();
    for (i, w) in eval_inst.output_weights.iter_mut().enumerate() {
        let v = ((i as i32 * 37 + 19) % 101) - 50;
        *w = if v == 0 { 17 } else { (v * 8) as i16 };
    }
    eval_inst.output_bias = 1234;
    let eval = Arc::new(eval_inst);

    // ピン非合法手・打ち歩詰め非合法手が negamax 内（with_pseudo_legal_move）で棄却される前提を検証
    let mut pinned_check = Position::from_sfen(SFEN_PINNED_AND_CHECKS).unwrap();
    assert!(!pinned_check.is_in_check(Color::Black) && !pinned_check.is_in_check(Color::White));
    let mut pseudo_moves = Vec::new();
    MoveGenerator::generate_pseudo_legal_moves_into(&pinned_check, &mut pseudo_moves);
    let pinned_illegal = Move::from_usi("5e4e").unwrap();
    assert!(pseudo_moves.contains(&pinned_illegal));
    assert!(
        !MoveGenerator::generate_legal_moves(&mut pinned_check).contains(&pinned_illegal),
        "5e4e must be rejected as a pinned-piece illegal move"
    );

    // 後手番で無関係な待機手 1g1h を指した ply=1 局面で P*1b が疑似合法かつ打ち歩詰め棄却されること
    let mut uchifudzume_check = Position::from_sfen(SFEN_UCHIFUDZUME_PLY1).unwrap();
    assert!(
        !uchifudzume_check.is_in_check(Color::Black)
            && !uchifudzume_check.is_in_check(Color::White)
    );
    uchifudzume_check.do_move(Move::from_usi("1g1h").unwrap());
    MoveGenerator::generate_pseudo_legal_moves_into(&uchifudzume_check, &mut pseudo_moves);
    let uchifudzume_mv = Move::from_usi("P*1b").unwrap();
    assert!(
        pseudo_moves.contains(&uchifudzume_mv),
        "P*1b must be generated as pseudo-legal at ply 1 so negamax exercises rejection"
    );
    assert!(
        !MoveGenerator::generate_legal_moves(&mut uchifudzume_check).contains(&uchifudzume_mv),
        "P*1b must be rejected as uchifudzume at ply 1"
    );

    // 通常手・駒打ち・駒取り・成り・玉移動・ピン非合法手棄却・打ち歩詰め棄却・NMP (ply>=1, depth>=3)・PVS/LMR・静止探索を網羅
    let cases = [
        ("midgame-hand", SFEN_MIDGAME_HAND, 4u8, true),
        ("tactical-promo", SFEN_TACTICAL_PROMO, 4u8, true),
        ("pinned-and-checks", SFEN_PINNED_AND_CHECKS, 4u8, true),
        ("uchifudzume-ply1", SFEN_UCHIFUDZUME_PLY1, 3u8, false),
    ];

    let mut engine = SearchEngine::new(8)
        .with_eval_mode(EvalMode::HalfKP(Arc::clone(&eval)))
        .with_use_book(false);

    for (label, sfen, depth, require_full_depth) in cases {
        engine.clear();
        let mut pos = Position::from_sfen(sfen).unwrap_or_else(|e| panic!("{label}: {e}"));
        let before = pos.to_sfen();

        // go depth 経由で dfpn_precheck をバイパスし、αβ 探索ツリーを走査させる
        let outcome = search_depth(&mut engine, &mut pos, depth);

        assert_eq!(pos.to_sfen(), before, "{label}: position must be restored");
        if require_full_depth {
            assert!(
                matches!(outcome, SearchOutcome::Completed { depth: d, .. } if d == depth),
                "{label}: expected full depth {depth} completion so NMP/LMR/PVS execute, got {outcome:?}"
            );
            assert!(
                engine.nodes() >= 200,
                "{label}: expected real search tree traversal, got {} nodes",
                engine.nodes()
            );
        } else {
            assert!(
                matches!(outcome, SearchOutcome::Completed { .. }),
                "{label}: expected completed alpha-beta search, got {outcome:?}"
            );
            assert!(
                engine.nodes() >= 20,
                "{label}: expected search tree traversal, got {} nodes",
                engine.nodes()
            );
        }
        let best_mv = outcome
            .best_move()
            .unwrap_or_else(|| panic!("{label}: search must return a legal move"));
        let legal_moves = MoveGenerator::generate_legal_moves(&mut pos);
        assert!(
            legal_moves.contains(&best_mv),
            "{label}: returned move {} is illegal",
            best_mv.to_usi()
        );
    }
}

#[test]
fn search_completes_within_1mib_thread_stack_on_complex_and_check_chain_positions() {
    use std::sync::Arc;
    use tabula_shogi::eval::{EvalMode, HalfKPEvaluator};

    // Windows 既定スレッドスタック上限（1 MiB = 1,048,576 B）を Linux 上で機械検証する
    const WINDOWS_STACK_BYTES: usize = 1024 * 1024;

    let handle = std::thread::Builder::new()
        .name("stage-b-stack-1mib".to_string())
        .stack_size(WINDOWS_STACK_BYTES)
        .spawn(|| {
            let cases = [
                ("midgame-complex", SFEN_MIDGAME_HAND, 5u8, 30_000u64),
                ("tactical-promo", SFEN_TACTICAL_PROMO, 5u8, 30_000u64),
                ("check-chain-stress", SFEN_CHECK_CHAIN, 6u8, 30_000u64),
                ("deep-qsearch-exchange", SFEN_DEEP_QSEARCH, 5u8, 30_000u64),
            ];

            let mut engine = SearchEngine::new(16).with_use_book(false);
            for (label, sfen, depth, max_nodes) in cases {
                engine.clear();
                let mut pos = Position::from_sfen(sfen).unwrap_or_else(|e| panic!("{label}: {e}"));
                let before = pos.to_sfen();
                let outcome = search_depth_bounded(&mut engine, &mut pos, depth, max_nodes);
                assert_eq!(pos.to_sfen(), before, "{label}: position must be restored");
                assert!(engine.nodes() > 0, "{label}: search must visit nodes");
                let bm = outcome
                    .best_move()
                    .unwrap_or_else(|| panic!("{label}: must return a move"));
                let legal = MoveGenerator::generate_legal_moves(&mut pos);
                assert!(legal.contains(&bm), "{label}: returned move must be legal");
            }

            // HalfKP モード（デバッグビルドのアウトライン検証含む）でも 1 MiB スタック内で完走すること
            let eval = Arc::new(HalfKPEvaluator::new());
            let mut hkp_engine = SearchEngine::new(4)
                .with_eval_mode(EvalMode::HalfKP(eval))
                .with_use_book(false);
            let mut pos = Position::from_sfen(SFEN_CHECK_CHAIN).unwrap();
            let outcome = search_depth_bounded(&mut hkp_engine, &mut pos, 4, 1_000);
            assert!(outcome.best_move().is_some());
        })
        .expect("Failed to spawn 1 MiB stack verification thread");

    handle
        .join()
        .expect("1 MiB stack thread must finish without stack overflow or panic");
}

#[test]
fn no_legal_moves_without_check_is_loss_not_stalemate_draw() {
    use tabula_shogi::search::SearchOutcome;
    use tabula_shogi::types::{Color, Move};

    const EXPECTED_MATE_SCORE: i32 = 28_000;

    // 1. ply = 0: 王手がかかっていない合法手 0 局面（ステイルメイト相当）は引き分けではなく負け
    let mut stalemate_root = Position::from_sfen("8k/R8/9/9/9/9/9/9/4K2R1 w - 1").unwrap();
    assert!(
        !stalemate_root.is_in_check(Color::White),
        "Fixture must NOT be in check"
    );
    assert!(
        MoveGenerator::generate_legal_moves(&mut stalemate_root).is_empty(),
        "Fixture must have 0 legal moves"
    );

    let mut engine = SearchEngine::new(1).with_use_book(false);
    let root_out = engine.search_fixed_depth_outcome(&mut stalemate_root, 2);
    assert_eq!(root_out, SearchOutcome::NoLegalMoves);
    assert_eq!(root_out.score(), -EXPECTED_MATE_SCORE);
    assert!(root_out.best_move().is_none());

    let timed_out = search_depth(&mut engine, &mut stalemate_root, 2);
    assert_eq!(timed_out, SearchOutcome::NoLegalMoves);
    assert_eq!(timed_out.score(), -EXPECTED_MATE_SCORE);

    // 2. ply = 1 (negamax 内部ノード): 非王手手で相手を合法手 0 に追い込むと +MATE_SCORE - 1 を返す
    // 1d 金が 1c 歩を取る唯一の駒取り手（PV 最優先）は王手をかけずに後手玉の合法手を 0 にする
    let mut stalemate_in_1 = Position::from_sfen("8k/6G2/8p/8G/9/9/9/9/4K4 b - 1").unwrap();
    engine.clear();
    let ply1_out = search_depth(&mut engine, &mut stalemate_in_1, 2);
    let winning_mv = ply1_out
        .best_move()
        .expect("Black must find stalemate-in-1 winning move");
    assert_eq!(
        ply1_out.score(),
        EXPECTED_MATE_SCORE - 1,
        "Stalemate at ply 1 must score MATE_SCORE - 1, got {ply1_out:?}"
    );
    stalemate_in_1.do_move(winning_mv);
    assert!(
        !stalemate_in_1.is_in_check(Color::White),
        "Winning move {} should win via non-check 0-legal-moves",
        winning_mv.to_usi()
    );
    assert!(
        MoveGenerator::generate_legal_moves(&mut stalemate_in_1).is_empty(),
        "Opponent must have 0 legal moves after {}",
        winning_mv.to_usi()
    );

    // 3. ply = 2 (negamax 内部ノード): 唯一の合法手を指すと次手で非王手合法手 0 に追い込まれる -> -MATE_SCORE + 2
    let mut stalemate_in_2 = Position::from_sfen("8k/R8/9/9/9/9/9/1p7/2G1K2R1 w - 1").unwrap();
    assert!(!stalemate_in_2.is_in_check(Color::White));
    let white_legal = MoveGenerator::generate_legal_moves(&mut stalemate_in_2);
    assert_eq!(white_legal, vec![Move::from_usi("8h8i+").unwrap()]);

    engine.clear();
    let ply2_out = search_depth(&mut engine, &mut stalemate_in_2, 3);
    assert_eq!(
        ply2_out.score(),
        -EXPECTED_MATE_SCORE + 2,
        "Forced non-check 0-legal-moves at ply 2 must score -MATE_SCORE + 2, got {ply2_out:?}"
    );
}

#[test]
fn fourfold_repetition_returns_draw_score_in_search() {
    use tabula_shogi::types::Move;

    // 先手が大駒・金 2 枚損（静的評価が大きくマイナス）の局面で、4 回目の同一局面へ戻す手だけが 0 点になる
    let mut pos = Position::from_sfen("4k4/1r1r1gg2/9/9/9/9/9/7R1/4K4 w - 1").unwrap();
    let m1 = Move::from_usi("8b7b").unwrap();
    let m2 = Move::from_usi("2h3h").unwrap();
    let m3 = Move::from_usi("7b8b").unwrap();
    let m4 = Move::from_usi("3h2h").unwrap();

    // 2 周半＋1 手進め、次に先手が m4 (3h2h) を指すと初期局面が 4 回目出現になる状態を作る
    for _ in 0..2 {
        pos.do_move(m1);
        pos.do_move(m2);
        pos.do_move(m3);
        pos.do_move(m4);
    }
    pos.do_move(m1);
    pos.do_move(m2);
    pos.do_move(m3);
    assert_eq!(pos.repetition_count(), 3);

    let before = pos.to_sfen();
    let mut engine = SearchEngine::new(1).with_use_book(false);
    assert!(
        engine.evaluate(&pos) < -500,
        "Black must be clearly worse statically so repetition draw (0) is uniquely optimal (got {})",
        engine.evaluate(&pos)
    );

    let outcome = search_depth(&mut engine, &mut pos, 1);
    assert_eq!(pos.to_sfen(), before);
    assert_eq!(
        outcome.best_move(),
        Some(m4),
        "Losing side must choose the 4th-repetition move"
    );
    assert_eq!(
        outcome.score(),
        0,
        "4th repetition must evaluate to draw score 0, got {outcome:?}"
    );
}

#[test]
fn perpetual_check_repetition_is_scored_as_loss_and_avoided_in_search() {
    use tabula_shogi::types::Move;

    // 1. 1-ply 連続王手千日手回避:
    // 先手は大駒損（静的評価が大きくマイナス）だが、飛車による王手往復（5筋・4筋が空）で 4 回目出現を作れる。
    // 通常千日手なら 0 点を狙って 4 回目を指すが、連続王手千日手は反則負け (-MATE_SCORE) のため回避しなければならない。
    let mut pos = Position::from_sfen("4k4/1rr3gg1/9/9/5R3/9/9/9/4K4 b - 1").unwrap();
    let check_m1 = Move::from_usi("4e5e").unwrap(); // 5e へ王手 (5a 玉へ直射)
    let evade_m1 = Move::from_usi("5a4a").unwrap(); // 玉が 4a へ逃げる
    let check_m2 = Move::from_usi("5e4e").unwrap(); // 4e へ王手 (4a 玉へ直射)
    let evade_m2 = Move::from_usi("4a5a").unwrap(); // 玉が 5a へ戻る
    // 最初の check_m1 の直後から 2 周 + 3 手進め、次に check_m1 を指すと 4 回目出現（先手の連続王手千日手）になる状態を作る
    pos.do_move(check_m1);
    assert!(pos.is_in_check(tabula_shogi::types::Color::White));
    for _ in 0..2 {
        pos.do_move(evade_m1);
        pos.do_move(check_m2);
        assert!(pos.is_in_check(tabula_shogi::types::Color::White));
        pos.do_move(evade_m2);
        pos.do_move(check_m1);
        assert!(pos.is_in_check(tabula_shogi::types::Color::White));
    }
    pos.do_move(evade_m1);
    pos.do_move(check_m2);
    assert!(pos.is_in_check(tabula_shogi::types::Color::White));
    pos.do_move(evade_m2);
    // ここで check_m1 (4e5e) はすでに 3 回出現した局面（後手番・王手中）へ 4 回目の遷移を行う
    let mut probe_pos = pos.clone();
    probe_pos.do_move(check_m1);
    assert_eq!(probe_pos.repetition_count(), 4);

    let mut engine = SearchEngine::new(2).with_use_book(false);
    assert!(
        engine.evaluate(&pos) < -500,
        "Black must be statically losing so a bogus 0-score draw would tempt perpetual check (got {})",
        engine.evaluate(&pos)
    );
    let out = search_depth(&mut engine, &mut pos, 2);
    assert_ne!(
        out.best_move(),
        Some(check_m1),
        "Search must avoid 4th-repetition perpetual check move 4e5e (forfeit loss, not draw)"
    );

    // 2. 実対局 (STC pair=104) の再現: 109 手目 6a5a -> 4a5a で先手連続王手千日手反則負けとなる局面
    let moves_before_109 = [
        "9i9h", "9c9d", "5i6h", "7c7d", "6i5i", "8b7b", "7g7f", "5a4b", "7i7h", "6a5b", "6h7i",
        "7a8b", "5i6i", "3c3d", "8h2b", "3a2b", "2g2f", "B*6e", "B*2e", "2b3c", "4g4f", "6e7f",
        "2e3f", "7d7e", "4f4e", "7b7a", "9g9f", "5c5d", "5g5f", "7f6e", "2h5h", "5d5e", "3f4g",
        "4c4d", "4e4d", "3c4d", "4i4h", "P*4f", "4g3h", "5e5f", "3h5f", "6e5f", "5h5f", "B*2g",
        "4h5g", "2g4e+", "5f4f", "4e4f", "5g4f", "P*4e", "4f3f", "3d3e", "3f2e", "5b5c", "B*6h",
        "R*3b", "B*3d", "3b3c", "P*7b", "7a7b", "3d6a+", "7b5b", "6a5b", "4a5b", "R*6a", "3c3a",
        "6a3a+", "4b3a", "R*6a", "R*4a", "6a4a", "3a4a", "R*6a", "R*5a", "6a5a", "4a5a", "R*3a",
        "R*4a", "3a4a", "5a4a", "R*6a", "R*5a", "6a5a", "4a5a", "P*5d", "5c5d", "R*3a", "R*4a",
        "3a4a", "5a4a", "R*6a", "R*5a", "6a5a", "4a5a", "R*3a", "R*4a", "3a4a", "5a4a", "R*6a",
        "R*5a", "6a5a", "4a5a", "R*3a", "R*4a", "3a4a", "5a4a", "R*6a", "R*5a",
    ];
    let mut game_pos = Position::startpos();
    for mv_str in moves_before_109 {
        game_pos.do_move(Move::from_usi(mv_str).unwrap());
    }
    engine.clear();
    let out_game = search_depth(&mut engine, &mut game_pos, 3);
    assert_ne!(
        out_game.best_move(),
        Some(Move::from_usi("6a5a").unwrap()),
        "Black must avoid 6a5a which lets White reply 4a5a for Black's perpetual check forfeit"
    );
}

#[test]
fn short_mate_and_dfpn_consistency() {
    use tabula_shogi::search::{DfpnSolver, SearchOutcome};
    use tabula_shogi::types::Move;

    const MATE_THRESHOLD: i32 = 27_900;

    fn assert_mate_three_way(
        label: &str,
        sfen: &str,
        search_depth_val: u8,
        dfpn: &mut DfpnSolver,
        engine: &mut SearchEngine,
        verify_mate: impl Fn(&mut Position, Move),
    ) {
        let mut pos = Position::from_sfen(sfen).unwrap();
        let (dfpn_ok, dfpn_mv) = dfpn.solve(&mut pos);
        assert!(dfpn_ok, "{label}: df-pn must prove mate");
        verify_mate(&mut pos, dfpn_mv.unwrap());

        engine.clear();
        let precheck_out = engine.search_fixed_depth_outcome(&mut pos, search_depth_val);
        assert!(
            matches!(precheck_out, SearchOutcome::MateProven { .. }),
            "{label}: fixed-depth precheck must return MateProven, got {precheck_out:?}"
        );
        assert!(precheck_out.score() >= MATE_THRESHOLD);
        verify_mate(&mut pos, precheck_out.best_move().unwrap());

        engine.clear();
        let ab_out = search_depth(engine, &mut pos, search_depth_val);
        assert!(
            ab_out.score() >= MATE_THRESHOLD,
            "{label}: pure alpha-beta must detect mate, got {ab_out:?}"
        );
        verify_mate(&mut pos, ab_out.best_move().unwrap());
    }

    let verify_1ply_mate = |pos: &mut Position, mv: Move| {
        let legal = MoveGenerator::generate_legal_moves(pos);
        assert!(
            legal.contains(&mv),
            "Mate move {} must be legal",
            mv.to_usi()
        );
        pos.do_move(mv);
        let opp = pos.side_to_move;
        let is_check = pos.is_in_check(opp);
        let evasions = MoveGenerator::generate_legal_moves(pos);
        pos.undo_move();
        assert!(is_check, "1-ply mate move {} must give check", mv.to_usi());
        assert!(
            evasions.is_empty(),
            "1-ply mate move {} must leave opponent with 0 legal moves",
            mv.to_usi()
        );
    };

    let verify_3ply_mate = |pos: &mut Position, mv: Move| {
        let legal = MoveGenerator::generate_legal_moves(pos);
        assert!(
            legal.contains(&mv),
            "3-ply mate move {} must be legal",
            mv.to_usi()
        );
        pos.do_move(mv);
        let opp = pos.side_to_move;
        assert!(
            pos.is_in_check(opp),
            "First move of 3-ply mate must give check"
        );
        let evasions = MoveGenerator::generate_legal_moves(pos);
        assert!(
            !evasions.is_empty(),
            "3-ply mate fixture should have evasions"
        );
        for ev in evasions {
            pos.do_move(ev);
            let replies = MoveGenerator::generate_legal_moves(pos);
            let has_immediate_mate = replies.into_iter().any(|r| {
                pos.do_move(r);
                let mated = pos.is_in_check(pos.side_to_move)
                    && MoveGenerator::generate_legal_moves(pos).is_empty();
                pos.undo_move();
                mated
            });
            pos.undo_move();
            assert!(
                has_immediate_mate,
                "After {} -> {}, attacker must have an immediate checkmate",
                mv.to_usi(),
                ev.to_usi()
            );
        }
        pos.undo_move();
    };

    let mut dfpn = DfpnSolver::new(20_000);
    let mut engine = SearchEngine::new(4).with_use_book(false);

    // 1. 1 手詰め: df-pn・dfpn_precheck 付き固定深さ・dfpn バイパス純 αβ 探索の三者整合
    assert_mate_three_way(
        "1-ply mate",
        SFEN_MATE_1PLY,
        2,
        &mut dfpn,
        &mut engine,
        verify_1ply_mate,
    );

    // 2. 3 手詰め（1 手詰めなし、2a 銀を釣り出して頭金）: df-pn・dfpn_precheck 付き固定深さ・純 αβ 探索の三者整合
    assert_mate_three_way(
        "3-ply mate",
        SFEN_MATE_3PLY,
        4,
        &mut dfpn,
        &mut engine,
        verify_3ply_mate,
    );

    // 3. 非詰み局面（平手初期局面）では df-pn・αβ とも詰みを誤検出しない
    let mut quiet_pos = Position::startpos();
    let (dfpn_quiet, dfpn_quiet_mv) = dfpn.solve(&mut quiet_pos);
    assert!(!dfpn_quiet && dfpn_quiet_mv.is_none());
    engine.clear();
    let quiet_out = search_depth(&mut engine, &mut quiet_pos, 2);
    assert!(quiet_out.score().abs() < MATE_THRESHOLD);
}

#[test]
fn stop_flag_and_time_abort_preserve_completed_depth_without_tt_pollution() {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};
    use tabula_shogi::search::{SearchEvent, SearchOutcome, TimeControl};

    let mut pos = Position::from_sfen(SFEN_MIDGAME_HAND).unwrap();
    let before = pos.to_sfen();
    let legal_moves = MoveGenerator::generate_legal_moves(&mut pos);

    // 1. 深さ 1 完了前に外部 stop_flag で中断 -> completed_depth == 0 かつルート TT 非汚染
    let mut engine = SearchEngine::new(4).with_use_book(false);
    let pre_stopped = Arc::new(AtomicBool::new(true));
    let out_pre = engine.search_with_events(
        &mut pos,
        &TimeControl {
            depth: Some(4),
            ..Default::default()
        },
        pre_stopped,
        |_| {},
    );
    assert!(matches!(
        out_pre,
        SearchOutcome::Aborted {
            completed_depth: 0,
            ..
        }
    ));
    assert!(legal_moves.contains(&out_pre.best_move().unwrap()));
    assert!(engine.tt.probe(pos.hash).is_none());
    assert_eq!(pos.to_sfen(), before);

    // 2. 深さ 1 完了直後のイベントで stop_flag 発火 -> 深さ 1 の結果と TT を完全保持
    let mut ref_engine = SearchEngine::new(4).with_use_book(false);
    let ref_d1 = search_depth(&mut ref_engine, &mut pos, 1);
    let d1_nodes = ref_engine.nodes();

    engine.clear();
    let stop_after_d1 = Arc::new(AtomicBool::new(false));
    let stop_trigger = Arc::clone(&stop_after_d1);
    let out_d1_stop = engine.search_with_events(
        &mut pos,
        &TimeControl {
            depth: Some(5),
            ..Default::default()
        },
        stop_after_d1,
        |ev| {
            if let SearchEvent::Iteration(info) = ev
                && info.depth == 1
            {
                stop_trigger.store(true, Ordering::Relaxed);
            }
        },
    );
    assert_eq!(out_d1_stop.completed_depth(), 1);
    assert_eq!(out_d1_stop.best_move(), ref_d1.best_move());
    assert_eq!(out_d1_stop.score(), ref_d1.score());
    let tt_after_d1 = engine
        .tt
        .probe(pos.hash)
        .expect("depth 1 TT entry must exist");
    assert_eq!(tt_after_d1.depth, 1);
    assert_eq!(tt_after_d1.node_type, NodeType::Exact);
    assert_eq!(tt_after_d1.score, ref_d1.score());
    assert_eq!(tt_after_d1.best_move, ref_d1.best_move());

    // 3. 深さ 2 探索途中のノード上限中断 -> 深さ 1 を保持し未完了の深さ 2 でルート TT を上書きしない
    engine.clear();
    let out_mid_d2 = search_depth_bounded(&mut engine, &mut pos, 6, d1_nodes + 5);
    assert!(matches!(
        out_mid_d2,
        SearchOutcome::Aborted {
            completed_depth: 1,
            ..
        }
    ));
    assert_eq!(out_mid_d2.best_move(), ref_d1.best_move());
    assert_eq!(out_mid_d2.score(), ref_d1.score());
    let tt_mid_d2 = engine
        .tt
        .probe(pos.hash)
        .expect("completed depth 1 TT entry must remain");
    assert_eq!(tt_mid_d2.depth, 1);
    assert_eq!(tt_mid_d2.node_type, NodeType::Exact);
    assert_eq!(tt_mid_d2.score, ref_d1.score());
    assert_eq!(tt_mid_d2.best_move, ref_d1.best_move());

    // 4. 短秒読み（時間制限・時間中断）でも合法手を返し、完了深さ・スコア・ルート TT が完全一致する
    engine.clear();
    let out_timed = engine.search_with_events(
        &mut pos,
        &TimeControl {
            byoyomi: Some(30),
            ..Default::default()
        },
        Arc::new(AtomicBool::new(false)),
        |_| {},
    );
    assert_eq!(pos.to_sfen(), before);
    assert!(legal_moves.contains(&out_timed.best_move().unwrap()));
    assert!(
        out_timed.completed_depth() < 32,
        "30ms byoyomi must stop before MAX_TIMED_DEPTH"
    );
    if out_timed.completed_depth() == 0 {
        assert!(engine.tt.probe(pos.hash).is_none());
    } else {
        let tt_timed = engine
            .tt
            .probe(pos.hash)
            .expect("completed depth >= 1 must populate root TT");
        assert_eq!(tt_timed.depth, out_timed.completed_depth());
        assert_eq!(tt_timed.node_type, NodeType::Exact);
        assert_eq!(tt_timed.score, out_timed.score());
        assert_eq!(tt_timed.best_move, out_timed.best_move());
    }
}

#[test]
fn timed_search_dfpn_precheck_respects_fischer_time_budget_and_stop_flag() {
    use std::sync::Arc;
    use std::sync::atomic::AtomicBool;
    use std::time::{Duration, Instant};
    use tabula_shogi::search::{DfpnSolver, TimeControl};

    // 実際に STC 10s+0.1s 対局で dfpn_precheck 単独 ~500ms 消費により時間切れを引き起こしていた終盤局面
    const SFEN_DFPN_TIMEOUT_REPRO: &str =
        "ln6+P/1rgs2k2/p1ppp2p1/1p3p2+L/3P5/P1P6/1P1KP1P+b1/1B4R2/LNSG4+p b GSNgsnl3p 71";
    let mut pos = Position::from_sfen(SFEN_DFPN_TIMEOUT_REPRO).unwrap();
    let before = pos.to_sfen();
    let legal = MoveGenerator::generate_legal_moves(&mut pos);

    // 1. DfpnSolver::solve_with_limit は stop_flag / deadline で即座に打ち切られる
    let mut solver = DfpnSolver::new(50_000);
    let stopped = AtomicBool::new(true);
    let t_stop = Instant::now();
    let (mated_stop, mv_stop) = solver.solve_with_limit(&mut pos, Some(&stopped), None);
    assert!(!mated_stop && mv_stop.is_none());
    assert!(t_stop.elapsed() < Duration::from_millis(50));

    let t_dl = Instant::now();
    let (mated_dl, mv_dl) = solver.solve_with_limit(
        &mut pos,
        None,
        Some(Instant::now() + Duration::from_millis(15)),
    );
    assert!(!mated_dl && mv_dl.is_none());
    assert!(
        t_dl.elapsed() < Duration::from_millis(150),
        "dfpn solve_with_limit exceeded deadline significantly: {:?}",
        t_dl.elapsed()
    );
    assert_eq!(pos.to_sfen(), before);

    // 2. 低残り時間フィッシャー (btime=250ms, binc=100ms) でも時間予算内で安全に合法手を返す
    let mut engine = SearchEngine::new(4).with_use_book(false);
    let t_search = Instant::now();
    let out = engine.search_with_events(
        &mut pos,
        &TimeControl {
            btime: Some(250),
            wtime: Some(500),
            binc: Some(100),
            winc: Some(100),
            ..Default::default()
        },
        Arc::new(AtomicBool::new(false)),
        |_| {},
    );
    let elapsed = t_search.elapsed();
    assert!(
        elapsed < Duration::from_millis(250),
        "timed search must finish within remaining btime (250ms), took {:?}",
        elapsed
    );
    assert_eq!(pos.to_sfen(), before);
    assert!(legal.contains(&out.best_move().expect("must return legal move")));
}

#[test]
fn tt_generation_replacement_and_upper_bound_best_move_preservation() {
    use tabula_shogi::search::TranspositionTable;
    use tabula_shogi::types::Move;

    let tt = TranspositionTable::new(1);
    let m1 = Move::from_usi("7g7f").unwrap();
    let m2 = Move::from_usi("2g2f").unwrap();

    // 同一バケット（下位 14bit 共通）へ衝突する 5 つのハッシュを生成
    let bucket_hashes = [
        0x0000_0001_0000_1234u64,
        0x0000_0002_0000_1234u64,
        0x0000_0003_0000_1234u64,
        0x0000_0004_0000_1234u64,
        0x0000_0005_0000_1234u64,
    ];

    // 1. 同一世代で 4 スロットバケットを埋めたとき、5 つ目の挿入は最も優先度の低い（浅い非 Exact）スロットを追い出し、
    //    深い Exact エントリは保護される
    tt.store(
        bucket_hashes[0],
        10,
        120,
        Some(100),
        NodeType::Exact,
        Some(m1),
    );
    tt.store(
        bucket_hashes[1],
        8,
        90,
        Some(80),
        NodeType::LowerBound,
        Some(m1),
    );
    tt.store(
        bucket_hashes[2],
        3,
        -20,
        Some(-10),
        NodeType::UpperBound,
        None,
    );
    tt.store(
        bucket_hashes[3],
        6,
        40,
        Some(30),
        NodeType::LowerBound,
        Some(m2),
    );

    tt.store(
        bucket_hashes[4],
        2,
        10,
        Some(5),
        NodeType::LowerBound,
        Some(m2),
    );
    assert!(
        tt.probe(bucket_hashes[2]).is_none(),
        "weakest slot in same-generation bucket must be evicted"
    );
    assert_eq!(tt.probe(bucket_hashes[0]).unwrap().depth, 10);
    assert_eq!(tt.probe(bucket_hashes[1]).unwrap().depth, 8);
    assert_eq!(tt.probe(bucket_hashes[3]).unwrap().depth, 6);
    assert_eq!(tt.probe(bucket_hashes[4]).unwrap().depth, 2);

    // 2. 世代更新後は古い世代の最高深度 Exact エントリであっても、新世代の浅いエントリより優先して追い出される
    tt.clear();
    tt.store(
        bucket_hashes[0],
        20,
        300,
        Some(250),
        NodeType::Exact,
        Some(m1),
    ); // gen 0 (stale)
    let next_gen = tt.new_search(); // gen 1
    tt.store(
        bucket_hashes[1],
        1,
        10,
        Some(10),
        NodeType::UpperBound,
        None,
    );
    tt.store(
        bucket_hashes[2],
        1,
        20,
        Some(20),
        NodeType::UpperBound,
        None,
    );
    tt.store(
        bucket_hashes[3],
        1,
        30,
        Some(30),
        NodeType::UpperBound,
        None,
    );
    // 4 スロットが埋まった状態で gen 1 の 4 つ目の新局面を保存 -> gen 0 の depth=20 Exact が追い出される
    tt.store(bucket_hashes[4], 1, -10, None, NodeType::UpperBound, None);
    assert!(
        tt.probe(bucket_hashes[0]).is_none(),
        "stale-generation entry must be evicted regardless of depth"
    );
    let fresh = tt
        .probe(bucket_hashes[4])
        .expect("new-generation shallow entry must win");
    assert_eq!(fresh.depth, 1);
    assert_eq!(fresh.generation, next_gen);
    assert_eq!(fresh.node_type, NodeType::UpperBound);
    assert_eq!(fresh.best_move, None);
    assert_eq!(fresh.static_eval, None);

    // 3. 同一ハッシュへの UpperBound (best_move == None) 保存時に既存 best_move を保持
    let h3 = 0xABCD_EF01_2345_6789u64;
    tt.store(h3, 4, 90, Some(75), NodeType::LowerBound, Some(m1));
    tt.store(h3, 5, 40, None, NodeType::UpperBound, None);
    let preserved = tt
        .probe(h3)
        .expect("same-hash UpperBound update must succeed");
    assert_eq!(preserved.depth, 5);
    assert_eq!(preserved.score, 40);
    assert_eq!(preserved.node_type, NodeType::UpperBound);
    assert_eq!(
        preserved.best_move,
        Some(m1),
        "UpperBound with None best_move must preserve existing best_move for same hash"
    );
    assert_eq!(
        preserved.static_eval,
        Some(75),
        "None static_eval update on same hash must preserve cached static_eval"
    );

    // 世代更新後の同一ハッシュ UpperBound でも既存 best_move を引き継ぎ、より深い既存エントリは世代リフレッシュで保護
    let gen_after = tt.new_search();
    tt.store(h3, 2, 15, Some(70), NodeType::UpperBound, None);
    let preserved_across_gen = tt.probe(h3).unwrap();
    assert_eq!(preserved_across_gen.depth, 5);
    assert_eq!(preserved_across_gen.generation, gen_after);
    assert_eq!(preserved_across_gen.node_type, NodeType::UpperBound);
    assert_eq!(preserved_across_gen.best_move, Some(m1));
    assert_eq!(preserved_across_gen.static_eval, Some(75));

    // 同等以上の深さであれば世代更新後の同一ハッシュ UpperBound がスコア・深さを更新しつつ best_move を保持
    tt.store(h3, 6, 15, Some(70), NodeType::UpperBound, None);
    let updated_across_gen = tt.probe(h3).unwrap();
    assert_eq!(updated_across_gen.depth, 6);
    assert_eq!(updated_across_gen.score, 15);
    assert_eq!(updated_across_gen.generation, gen_after);
    assert_eq!(updated_across_gen.node_type, NodeType::UpperBound);
    assert_eq!(updated_across_gen.best_move, Some(m1));
    assert_eq!(updated_across_gen.static_eval, Some(70));
}

#[test]
fn main_search_advances_tt_generation_once_and_helpers_do_not() {
    use std::sync::Arc;
    use std::sync::atomic::AtomicBool;
    use tabula_shogi::search::{TimeControl, TranspositionTable};

    let shared_tt = Arc::new(TranspositionTable::new(4));
    assert_eq!(shared_tt.generation(), 0);

    let mut pos = Position::from_sfen(SFEN_MIDGAME_HAND).unwrap();
    let mut main_engine = SearchEngine::with_shared_tt(Arc::clone(&shared_tt)).with_use_book(false);

    // メイン固定深さ探索で世代が 1 だけ進む
    let _ = main_engine.search_fixed_depth_outcome(&mut pos, 2);
    assert_eq!(shared_tt.generation(), 1);
    assert_eq!(
        shared_tt.probe(pos.hash).unwrap().generation,
        1,
        "root TT entry must record the incremented generation"
    );

    // メイン時間制御探索で世代がさらに 1 だけ進む
    let _ = search_depth(&mut main_engine, &mut pos, 2);
    assert_eq!(shared_tt.generation(), 2);

    // Lazy SMP ヘルパースレッド (Threads > 1) は世代を進めない
    let tc = TimeControl {
        depth: Some(2),
        ..Default::default()
    };
    for thread_id in 1..=3 {
        let mut helper = SearchEngine::with_shared_tt(Arc::clone(&shared_tt)).with_use_book(false);
        helper.search_helper(&mut pos, &tc, Arc::new(AtomicBool::new(false)), thread_id);
        assert_eq!(
            shared_tt.generation(),
            2,
            "search_helper (thread {thread_id}) must not advance TT generation"
        );
    }

    // clear() で世代も 0 へリセットされる
    main_engine.clear();
    assert_eq!(shared_tt.generation(), 0);
}

#[test]
fn pv_node_suppresses_tt_cutoff_and_halfkp_stays_bit_exact_with_static_eval_cache() {
    use std::sync::Arc;
    use tabula_shogi::eval::{EvalMode, HalfKPEvaluator};

    // 1. PV ノードでの TT カットオフ抑制を検証:
    //    後手番 1 手のみ合法な局面の子局面へ極端な偽 Exact スコア (+9999, depth=20) を事前注入しても、
    //    PV 経路では TT カットオフせず実探索スコアを返すこと。
    let mut pos = Position::from_sfen("4k4/9/9/9/9/9/4P4/9/4K4 b - 30").unwrap();
    let legal = MoveGenerator::generate_legal_moves(&mut pos);
    assert!(!legal.is_empty());

    let mut engine = SearchEngine::new(4).with_use_book(false);
    let baseline = search_depth(&mut engine, &mut pos, 2);
    let pv_mv = baseline.best_move().expect("must find baseline best move");
    let baseline_score = baseline.score();

    // PV 第 1 手後の局面ハッシュへ偽の超高深度 Exact スコアを注入
    pos.do_move(pv_mv);
    let child_hash = pos.hash;
    pos.undo_move();

    engine.clear();
    // ルートの TT に pv_mv をセットして最優先探索させつつ、子局面へ偽の Exact スコア (-9999 -> ルート視点 +9999) を注入
    engine
        .tt
        .store(pos.hash, 1, 0, None, NodeType::LowerBound, Some(pv_mv));
    engine
        .tt
        .store(child_hash, 20, -9999, None, NodeType::Exact, None);

    let after_seeded = search_depth(&mut engine, &mut pos, 2);
    assert_eq!(
        after_seeded.score(),
        baseline_score,
        "PV node must suppress TT cutoff and not return bogus seeded score +9999 (baseline={baseline_score}, got={})",
        after_seeded.score()
    );
    // 非王手のルートおよび子局面に静的評価キャッシュが格納されていること
    assert!(
        engine
            .tt
            .probe(pos.hash)
            .and_then(|e| e.static_eval)
            .is_some(),
        "non-check root must cache static_eval in TT"
    );
    assert!(
        engine
            .tt
            .probe(child_hash)
            .and_then(|e| e.static_eval)
            .is_some(),
        "non-check PV child must cache static_eval in TT"
    );

    // 2. 共有 TT で連続探索して static_eval キャッシュヒットを発生させても、
    //    HalfKP 差分アキュムレータの debug_assertions bit-exact 整合が崩れないこと
    let mut eval_inst = HalfKPEvaluator::new();
    for (i, w) in eval_inst.output_weights.iter_mut().enumerate() {
        let v = ((i as i32 * 29 + 11) % 89) - 44;
        *w = if v == 0 { 13 } else { (v * 6) as i16 };
    }
    eval_inst.output_bias = -321;
    let eval = Arc::new(eval_inst);

    let mut hkp_engine = SearchEngine::new(8)
        .with_eval_mode(EvalMode::HalfKP(eval))
        .with_use_book(false);
    let mut mid = Position::from_sfen(SFEN_MIDGAME_HAND).unwrap();
    let out1 = search_depth(&mut hkp_engine, &mut mid, 3);
    assert!(out1.best_move().is_some());
    // TT をクリアせずに再探索し、キャッシュ済み static_eval ヒット経路を通したうえで bit-exact 検証
    let out2 = search_depth(&mut hkp_engine, &mut mid, 4);
    assert!(out2.best_move().is_some());
    assert!(
        hkp_engine
            .tt
            .probe(mid.hash)
            .and_then(|e| e.static_eval)
            .is_some()
    );
}

#[test]
fn move_orderer_supports_color_separated_drop_heuristics_gravity_and_strict_hierarchy() {
    use tabula_shogi::search::ordering::{
        COUNTER_MOVE_BONUS, FROM_OR_DROP_COUNT, HISTORY_MAX, HistoryTable, KILLER_1_BONUS,
        KILLER_2_BONUS, MoveOrderer, apply_history_gravity, move_from_or_drop_index,
    };
    use tabula_shogi::types::{Color, Move, PieceType};

    // 1. 起点インデックス写像: 盤上移動 0..81、持ち駒打ち 7 駒種 81..88、Move::NONE は None
    let board_mv = Move::from_usi("7g7f").unwrap();
    let board_idx = move_from_or_drop_index(board_mv).expect("board move must map to 0..81");
    assert!(board_idx < 81);
    let mut drop_indices = Vec::new();
    for pt in PieceType::HAND_PIECES {
        let drop_mv = Move::drop(tabula_shogi::types::Square::from_usi("5e").unwrap(), pt);
        let idx = move_from_or_drop_index(drop_mv).expect("hand piece drop must map to 81..88");
        assert!((81..FROM_OR_DROP_COUNT).contains(&idx));
        drop_indices.push(idx);
    }
    drop_indices.sort_unstable();
    drop_indices.dedup();
    assert_eq!(drop_indices.len(), 7);
    assert_eq!(move_from_or_drop_index(Move::NONE), None);

    // 2. Stockfish 式 Gravity 飽和更新: 極端な連続更新や i32::MAX / i32::MIN でもオーバーフローしない
    let mut slot = 0i16;
    for _ in 0..5_000 {
        apply_history_gravity(&mut slot, 2_000);
    }
    assert!(i32::from(slot) <= HISTORY_MAX);
    assert!(i32::from(slot) > HISTORY_MAX - 100);

    apply_history_gravity(&mut slot, i32::MAX);
    assert_eq!(i32::from(slot), HISTORY_MAX);

    for _ in 0..5_000 {
        apply_history_gravity(&mut slot, -2_000);
    }
    assert!(i32::from(slot) >= -HISTORY_MAX);
    assert!(i32::from(slot) < -HISTORY_MAX + 100);

    apply_history_gravity(&mut slot, i32::MIN);
    assert_eq!(i32::from(slot), -HISTORY_MAX);

    // 3. オーダリング階層の厳密検証:
    //    TT > Good Capture > Promotion > Killer 1 (駒打ち含む) > Killer 2 > Countermove (駒打ち含む)
    //    > Quiet History (盤上静手・駒打ち静手・敵陣駒打ち最大履歴・Malus 負履歴) > Bad Capture
    // 局面:
    // - 5e の先手歩は 5d の浮いた後手銀を取れる (Good Capture: 5e5d)
    // - 9e の先手飛車は 9c の紐付き後手歩を取ると 9b の香に取られて大損 (Bad Capture: 9e9c)
    // - 3d の先手銀は 3c へ非捕獲で成れる (Promotion: 3d3c+)
    // - 持ち駒に金・銀・歩があり、敵陣(5b)や中段(5f)へ駒打ち静手が可能
    let pos = Position::from_sfen("4k4/l8/p8/4s1S2/R3P4/9/9/9/4K4 b GSP 1").unwrap();

    let tt_mv = Move::from_usi("5i4h").unwrap();
    let good_cap = Move::from_usi("5e5d").unwrap();
    let promotion = Move::from_usi("3d3c+").unwrap();
    let killer1_drop = Move::from_usi("G*5b").unwrap(); // 敵陣への駒打ち Killer 1
    let killer2_quiet = Move::from_usi("5i6h").unwrap();
    let counter_drop = Move::from_usi("S*5f").unwrap(); // 駒打ち Countermove
    let high_hist_enemy_drop = Move::from_usi("P*4b").unwrap(); // 敵陣打ち + 最大正履歴でも Countermove 未満
    let high_hist_drop = Move::from_usi("P*5f").unwrap(); // 中段打ち + 正履歴
    let mid_hist_board = Move::from_usi("9e8e").unwrap(); // 盤上静手 + 中履歴
    let malus_drop = Move::from_usi("G*6f").unwrap(); // 駒打ち + 最大負履歴 (Malus)
    let bad_cap = Move::from_usi("9e9c").unwrap(); // SEE < 0 の悪い駒取り

    let mut history: HistoryTable = [[[0; 81]; FROM_OR_DROP_COUNT]; 2];
    let set_h = |h: &mut HistoryTable, c: Color, mv: Move, val: i16| {
        let from_idx = move_from_or_drop_index(mv).unwrap();
        h[c.index()][from_idx][mv.to().index()] = val;
    };

    // 先手の履歴を設定（敵陣打ちは最大値、Malus は最小値）
    set_h(
        &mut history,
        Color::Black,
        high_hist_enemy_drop,
        HISTORY_MAX as i16,
    );
    set_h(&mut history, Color::Black, high_hist_drop, 6_000);
    set_h(&mut history, Color::Black, mid_hist_board, 2_000);
    set_h(
        &mut history,
        Color::Black,
        malus_drop,
        -(HISTORY_MAX as i16),
    );
    // Killer/Countermove に負履歴が入っていても階層が崩れないことを確認
    set_h(
        &mut history,
        Color::Black,
        killer1_drop,
        -(HISTORY_MAX as i16),
    );
    set_h(
        &mut history,
        Color::Black,
        counter_drop,
        -(HISTORY_MAX as i16),
    );
    // 後手側の履歴に逆転する極端値を入れても先手オーダリングへ一切混線しないこと
    set_h(&mut history, Color::White, malus_drop, HISTORY_MAX as i16);
    set_h(
        &mut history,
        Color::White,
        high_hist_drop,
        -(HISTORY_MAX as i16),
    );

    let mut moves = vec![
        bad_cap,
        malus_drop,
        mid_hist_board,
        high_hist_drop,
        high_hist_enemy_drop,
        counter_drop,
        killer2_quiet,
        killer1_drop,
        promotion,
        good_cap,
        tt_mv,
    ];
    let mut scored = Vec::new();
    MoveOrderer::score_into(
        &moves,
        &mut scored,
        &pos,
        Some(tt_mv),
        &[Some(killer1_drop), Some(killer2_quiet)],
        Some(counter_drop),
        Some(&history),
    );
    let score_of = |mv: Move| scored.iter().find(|s| s.mv == mv).unwrap().score;
    assert_eq!(score_of(killer1_drop), KILLER_1_BONUS);
    assert_eq!(score_of(killer2_quiet), KILLER_2_BONUS);
    assert_eq!(score_of(counter_drop), COUNTER_MOVE_BONUS);
    assert!(
        score_of(high_hist_enemy_drop) < score_of(counter_drop),
        "even max-history enemy-zone drop ({}) must stay below countermove ({})",
        score_of(high_hist_enemy_drop),
        score_of(counter_drop)
    );
    assert!(
        score_of(malus_drop) > score_of(bad_cap),
        "even max-malus quiet drop ({}) must stay above bad capture ({})",
        score_of(malus_drop),
        score_of(bad_cap)
    );

    MoveOrderer::order_moves(
        &mut moves,
        &pos,
        Some(tt_mv),
        &[Some(killer1_drop), Some(killer2_quiet)],
        Some(counter_drop),
        Some(&history),
    );
    assert_eq!(
        moves,
        vec![
            tt_mv,
            good_cap,
            promotion,
            killer1_drop,
            killer2_quiet,
            counter_drop,
            high_hist_enemy_drop,
            high_hist_drop,
            mid_hist_board,
            malus_drop,
            bad_cap,
        ]
    );
}

#[test]
fn lmr_deep_search_preserves_halfkp_bit_exact_1mib_stack_and_mid_depth_abort_tt_integrity() {
    use std::sync::Arc;
    use tabula_shogi::eval::{EvalMode, HalfKPEvaluator};
    use tabula_shogi::search::SearchOutcome;

    // 1. depth 5（子ノードで depth >= 4 の対数 LMR・駒打ち静手 LMR・2 段階再探索が確実に発火）を
    //    HalfKP 評価かつ Linux 1 MiB スタック制限スレッド上で完走し、debug_assertions の bit-exact を全通過
    let mut eval_inst = HalfKPEvaluator::new();
    for (i, w) in eval_inst.output_weights.iter_mut().enumerate() {
        let v = ((i as i32 * 37 + 13) % 97) - 48;
        *w = if v == 0 { 11 } else { (v * 5) as i16 };
    }
    eval_inst.output_bias = 123;
    let eval = Arc::new(eval_inst);

    let eval_clone = Arc::clone(&eval);
    let handle = std::thread::Builder::new()
        .name("lmr-1mib-stack".to_string())
        .stack_size(1024 * 1024)
        .spawn(move || {
            let mut pos = Position::from_sfen(SFEN_MIDGAME_HAND).unwrap();
            let before = pos.to_sfen();
            let legal = MoveGenerator::generate_legal_moves(&mut pos);
            let mut engine = SearchEngine::new(8)
                .with_eval_mode(EvalMode::HalfKP(eval_clone))
                .with_use_book(false);

            let out = search_depth(&mut engine, &mut pos, 5);
            assert_eq!(pos.to_sfen(), before);
            assert!(matches!(out, SearchOutcome::Completed { depth: 5, .. }));
            assert!(legal.contains(&out.best_move().expect("depth 5 must return legal move")));
        })
        .expect("must spawn 1 MiB stack thread");
    handle
        .join()
        .expect("LMR depth 5 HalfKP search must complete cleanly on 1 MiB stack");

    // 2. 深さ 4 完了後・深さ 5（LMR 削減＋再探索が多数発火する深さ）途中でノード上限中断しても、
    //    完了済み深さ 4 の最善手・スコア・ルート TT が完全保持され、未完了深さで汚染されないこと
    let mut pos = Position::from_sfen(SFEN_MIDGAME_HAND).unwrap();
    let before = pos.to_sfen();
    let mut ref_engine = SearchEngine::new(4).with_use_book(false);
    let ref_d4 = search_depth(&mut ref_engine, &mut pos, 4);
    assert!(matches!(ref_d4, SearchOutcome::Completed { depth: 4, .. }));
    let d4_nodes = ref_engine.nodes();

    let mut abort_engine = SearchEngine::new(4).with_use_book(false);
    // 深さ 5 の PV 第 1 手を超えて LMR 削減・再探索帯へ突入した途中でノード上限中断を発生させる
    let aborted = search_depth_bounded(&mut abort_engine, &mut pos, 6, d4_nodes + d4_nodes / 2);
    assert_eq!(pos.to_sfen(), before);
    assert!(matches!(
        aborted,
        SearchOutcome::Aborted {
            completed_depth: 4,
            ..
        }
    ));
    assert_eq!(aborted.best_move(), ref_d4.best_move());
    assert_eq!(aborted.score(), ref_d4.score());
    let tt_entry = abort_engine
        .tt
        .probe(pos.hash)
        .expect("completed depth 4 TT entry must remain intact");
    assert_eq!(tt_entry.depth, 4);
    assert_eq!(tt_entry.node_type, NodeType::Exact);
    assert_eq!(tt_entry.score, ref_d4.score());
    assert_eq!(tt_entry.best_move, ref_d4.best_move());
}

#[test]
fn forward_pruning_and_lmp_preserve_halfkp_bit_exact_1mib_stack_and_tactical_safety() {
    use std::sync::Arc;
    use tabula_shogi::eval::{EvalMode, HalfKPEvaluator};
    use tabula_shogi::search::SearchOutcome;

    // 1. 駒打ち静手が多数発生し RFP / Futility / SEE / LMP (depth <= 3) が全面稼働する局面群で、
    //    HalfKP 差分アキュムレータ bit-exact（debug_assertions）と Linux 1 MiB スタック完走を検証
    let mut eval_inst = HalfKPEvaluator::new();
    for (i, w) in eval_inst.output_weights.iter_mut().enumerate() {
        let v = ((i as i32 * 41 + 17) % 101) - 50;
        *w = if v == 0 { 9 } else { (v * 5) as i16 };
    }
    eval_inst.output_bias = -77;
    let eval = Arc::new(eval_inst);

    let eval_clone = Arc::clone(&eval);
    let handle = std::thread::Builder::new()
        .name("lmp-pruning-1mib-stack".to_string())
        .stack_size(1024 * 1024)
        .spawn(move || {
            let mut engine = SearchEngine::new(8)
                .with_eval_mode(EvalMode::HalfKP(eval_clone))
                .with_use_book(false);
            for (sfen, depth) in [
                (SFEN_MIDGAME_HAND, 5u8),
                (
                    "lnsgk1snl/9/ppppppppp/9/9/9/PPPPPPPPP/9/LN1GKGSNL b RBgs 1",
                    4u8,
                ),
            ] {
                let mut pos = Position::from_sfen(sfen).unwrap();
                let before = pos.to_sfen();
                let legal = MoveGenerator::generate_legal_moves(&mut pos);
                let out = search_depth(&mut engine, &mut pos, depth);
                assert_eq!(pos.to_sfen(), before);
                assert!(
                    matches!(out, SearchOutcome::Completed { depth: d, .. } if d == depth),
                    "expected Completed depth={depth}, got {out:?}"
                );
                assert!(legal.contains(&out.best_move().expect("must return legal move")));
            }
        })
        .expect("must spawn 1 MiB stack thread");
    handle
        .join()
        .expect("forward pruning + LMP HalfKP search must complete cleanly on 1 MiB stack");

    // 2. df-pn 無効の αβ 公開 API（go depth）で、劣勢局面でも王手静手詰め・大損駒取り王手詰めを見落とさない
    let mut engine = SearchEngine::new(4).with_use_book(false);
    let mut quiet_check_pos =
        Position::from_sfen("4k4/3p1p3/4GG3/9/9/9/r1r1g1g2/9/4K4 b - 1").unwrap();
    let quiet_out = search_depth(&mut engine, &mut quiet_check_pos, 3);
    let quiet_usi = quiet_out.best_move().unwrap().to_usi();
    assert!(
        quiet_usi == "4c5b" || quiet_usi == "5c5b",
        "alpha-beta depth search must find quiet checking mate 4c5b/5c5b (got {quiet_usi})"
    );
    assert!(
        quiet_out.score() >= 27_800,
        "quiet checking mate must return mate score (got {})",
        quiet_out.score()
    );

    engine.clear();
    let mut sac_check_pos =
        Position::from_sfen("3lkg3/3pppG2/4R4/2B6/9/9/r2g1s1s1/1b7/4K4 b G 1").unwrap();
    let sac_out = search_depth(&mut engine, &mut sac_check_pos, 4);
    let sac_mv = sac_out.best_move().unwrap();
    let sac_usi = sac_mv.to_usi();
    assert!(
        matches!(sac_usi.as_str(), "5c5b" | "5c5b+" | "7d5b" | "7d5b+"),
        "alpha-beta depth search must find checking sacrifice capture on 5b (got {sac_usi})"
    );
    assert!(
        tabula_shogi::search::SEE::evaluate(&sac_check_pos, sac_mv) < -240,
        "chosen mating capture {sac_usi} must be a negative-SEE sacrifice (< -240)"
    );
    assert!(
        sac_out.score() >= 27_800,
        "checking sacrifice mate must return mate score (got {})",
        sac_out.score()
    );
}

#[test]
fn extension_cleanup_preserves_check_chain_1mib_stack_halfkp_and_exact_short_mates() {
    use std::sync::Arc;
    use tabula_shogi::eval::{EvalMode, HalfKPEvaluator};
    use tabula_shogi::search::SearchOutcome;

    // 1. 王手連鎖局面・深い駒取り合い局面を Linux 1 MiB スタック制限 + HalfKP bit-exact で完走
    let mut eval_inst = HalfKPEvaluator::new();
    for (i, w) in eval_inst.output_weights.iter_mut().enumerate() {
        let v = ((i as i32 * 43 + 19) % 103) - 51;
        *w = if v == 0 { 7 } else { (v * 5) as i16 };
    }
    eval_inst.output_bias = 55;
    let eval = Arc::new(eval_inst);

    let handle = std::thread::Builder::new()
        .name("extension-cleanup-1mib-stack".to_string())
        .stack_size(1024 * 1024)
        .spawn(move || {
            let mut engine = SearchEngine::new(8)
                .with_eval_mode(EvalMode::HalfKP(eval))
                .with_use_book(false);
            for (label, sfen, depth, max_nodes) in [
                ("check-chain", SFEN_CHECK_CHAIN, 6u8, 15_000u64),
                ("deep-qsearch-recapture", SFEN_DEEP_QSEARCH, 5u8, 15_000u64),
                ("tactical-promo", SFEN_TACTICAL_PROMO, 4u8, 15_000u64),
            ] {
                engine.clear();
                let mut pos = Position::from_sfen(sfen).unwrap_or_else(|e| panic!("{label}: {e}"));
                let before = pos.to_sfen();
                let legal = MoveGenerator::generate_legal_moves(&mut pos);
                let out = search_depth_bounded(&mut engine, &mut pos, depth, max_nodes);
                assert_eq!(pos.to_sfen(), before, "{label}: position must be restored");
                assert!(engine.nodes() > 0, "{label}: search must visit nodes");
                let bm = out
                    .best_move()
                    .unwrap_or_else(|| panic!("{label}: must return a move"));
                assert!(
                    legal.contains(&bm),
                    "{label}: returned move {} is illegal",
                    bm.to_usi()
                );
            }
        })
        .expect("must spawn 1 MiB stack thread");
    handle
        .join()
        .expect("check-chain and recapture HalfKP search must complete cleanly on 1 MiB stack");

    // 2. Recapture Extension 撤廃後かつ Check Extension 維持のもとで、
    //    df-pn バイパス純 αβ 公開 API が 1 手詰め (27_999)・3 手詰め (27_997) の厳密手数スコアを返すこと
    let mut engine = SearchEngine::new(4).with_use_book(false);
    let mut mate1_pos = Position::from_sfen(SFEN_MATE_1PLY).unwrap();
    let mate1_out = search_depth(&mut engine, &mut mate1_pos, 1);
    assert_eq!(mate1_out.best_move().unwrap().to_usi(), "G*5b");
    assert_eq!(
        mate1_out.score(),
        27_999,
        "1-ply mate must score exact MATE_SCORE - 1 (27_999), got {mate1_out:?}"
    );

    engine.clear();
    // 3 手詰め（G*1b -> 2a1b -> G*2b）は Check Extension により depth=2 でも厳密 27_997 として発見される
    let mut mate3_pos = Position::from_sfen(SFEN_MATE_3PLY).unwrap();
    let mate3_out = search_depth(&mut engine, &mut mate3_pos, 2);
    assert_eq!(
        mate3_out.score(),
        27_997,
        "3-ply checking mate must score exact MATE_SCORE - 3 (27_997) at depth=2 via Check Extension, got {mate3_out:?}"
    );

    // 3. 取り合い・王手を含む中盤局面の途中中断でも完了深さ・最善手・スコア・ルート TT が無傷保持されること
    let mut ex_pos = Position::from_sfen(SFEN_DEEP_QSEARCH).unwrap();
    let ex_before = ex_pos.to_sfen();
    let mut ref_engine = SearchEngine::new(4).with_use_book(false);
    let ref_d3 = search_depth(&mut ref_engine, &mut ex_pos, 3);
    assert!(matches!(ref_d3, SearchOutcome::Completed { depth: 3, .. }));
    let d3_nodes = ref_engine.nodes();

    let mut abort_engine = SearchEngine::new(4).with_use_book(false);
    let aborted = search_depth_bounded(&mut abort_engine, &mut ex_pos, 6, d3_nodes + 64);
    assert_eq!(ex_pos.to_sfen(), ex_before);
    assert!(matches!(
        aborted,
        SearchOutcome::Aborted {
            completed_depth: 3,
            ..
        }
    ));
    assert_eq!(aborted.best_move(), ref_d3.best_move());
    assert_eq!(aborted.score(), ref_d3.score());
    let root_tt = abort_engine
        .tt
        .probe(ex_pos.hash)
        .expect("completed depth 3 TT entry must stay intact on exchange search abort");
    assert_eq!(root_tt.depth, 3);
    assert_eq!(root_tt.node_type, NodeType::Exact);
    assert_eq!(root_tt.score, ref_d3.score());
    assert_eq!(root_tt.best_move, ref_d3.best_move());
}

#[test]
fn search_fixed_nodes_bounds_budget_overrides_cap_and_stops_early() {
    use tabula_shogi::search::SearchOutcome;
    let mut engine = SearchEngine::new(4).with_use_book(false);

    // 1. Fixed-nodes search overrides a lower engine.max_nodes safety cap, stays within budget,
    //    and leaves engine.max_nodes untouched afterwards.
    engine.max_nodes = Some(50);
    let mut start = Position::startpos();
    let start_before = start.to_sfen();
    let start_legal = MoveGenerator::generate_legal_moves(&mut start);
    let out = engine.search_fixed_nodes_outcome(&mut start, 600);
    assert_eq!(start.to_sfen(), start_before);
    assert_eq!(
        engine.max_nodes,
        Some(50),
        "search_fixed_nodes_outcome must preserve caller engine.max_nodes"
    );
    assert!(
        engine.nodes() > 50 && engine.nodes() <= 600,
        "fixed-nodes budget (600) must override engine.max_nodes (50) and stay <= 600, got {}",
        engine.nodes()
    );
    let best = out.best_move().expect("startpos must yield a legal move");
    assert!(start_legal.contains(&best));
    assert!(out.completed_depth() >= 1);

    // 2. Stops early on proven mate (1-ply and 3-ply) well below a large node budget.
    engine.clear();
    let mut mate1 = Position::from_sfen(SFEN_MATE_1PLY).unwrap();
    let mate1_out = engine.search_fixed_nodes_outcome(&mut mate1, 50_000);
    assert_eq!(mate1_out.best_move().unwrap().to_usi(), "G*5b");
    assert_eq!(mate1_out.score(), 27_999);
    assert!(
        engine.nodes() < 5_000,
        "1-ply mate must stop early well below 50_000 nodes, got {}",
        engine.nodes()
    );

    engine.clear();
    let mut mate3 = Position::from_sfen(SFEN_MATE_3PLY).unwrap();
    let mate3_out = engine.search_fixed_nodes_outcome(&mut mate3, 50_000);
    assert_eq!(mate3_out.score(), 27_997);
    assert!(
        engine.nodes() < 20_000,
        "3-ply mate must stop early well below 50_000 nodes, got {}",
        engine.nodes()
    );

    // 3. Stops early on single legal move (depth 1) without exhausting a large node budget.
    engine.clear();
    let mut single_pos = Position::from_sfen("4k4/9/9/9/9/9/8r/7p1/8K b - 1").unwrap();
    assert!(!single_pos.is_in_check(single_pos.side_to_move.opposite()));
    let single_legal = MoveGenerator::generate_legal_moves(&mut single_pos);
    assert_eq!(
        single_legal.len(),
        1,
        "fixture must have exactly one legal move, got {single_legal:?}"
    );
    let single_out = engine.search_fixed_nodes_outcome(&mut single_pos, 50_000);
    assert_eq!(single_out.best_move(), Some(single_legal[0]));
    assert!(
        matches!(single_out, SearchOutcome::Completed { depth: 1, .. }),
        "single legal move must stop early after depth 1, got {single_out:?}"
    );
    assert!(
        engine.nodes() < 1_000,
        "single legal move must stop early well below 50_000 nodes, got {}",
        engine.nodes()
    );

    // 4. Returns NoLegalMoves cleanly when mated.
    engine.clear();
    let mut mated_pos = Position::from_sfen("4k4/9/9/9/9/9/4r4/4g4/4K4 b - 1").unwrap();
    assert!(!mated_pos.is_in_check(mated_pos.side_to_move.opposite()));
    assert!(MoveGenerator::generate_legal_moves(&mut mated_pos).is_empty());
    assert_eq!(
        engine.search_fixed_nodes_outcome(&mut mated_pos, 500),
        SearchOutcome::NoLegalMoves
    );
}

#[test]
fn structured_nmp_preserves_halfkp_bit_exact_1mib_stack_mates_and_stop_abort() {
    use std::sync::Arc;
    use std::sync::atomic::AtomicBool;
    use tabula_shogi::eval::{EvalMode, HalfKPEvaluator};
    use tabula_shogi::search::{SearchOutcome, TimeControl};

    // 1. HalfKP 差分アキュムレータ bit-exact（debug_assertions）+ Linux 1 MiB スタック完走 +
    //    連続探索（Warm TT 経由での TT 静的評価キャッシュ再利用・境界精緻化＋深さ 5〜6 NMP 稼働）
    let mut eval_inst = HalfKPEvaluator::new();
    for (i, w) in eval_inst.output_weights.iter_mut().enumerate() {
        let v = ((i as i32 * 53 + 29) % 101) - 50;
        *w = if v == 0 { 11 } else { (v * 6) as i16 };
    }
    eval_inst.output_bias = 140;
    let eval = Arc::new(eval_inst);

    let handle = std::thread::Builder::new()
        .name("structured-nmp-1mib-stack".to_string())
        .stack_size(1024 * 1024)
        .spawn(move || {
            let mut engine = SearchEngine::new(8)
                .with_eval_mode(EvalMode::HalfKP(eval))
                .with_use_book(false);
            for (label, sfen, depth) in [
                ("midgame-hand", SFEN_MIDGAME_HAND, 5u8),
                ("tactical-promo", SFEN_TACTICAL_PROMO, 5u8),
            ] {
                let mut pos = Position::from_sfen(sfen).unwrap_or_else(|e| panic!("{label}: {e}"));
                let before = pos.to_sfen();
                let legal = MoveGenerator::generate_legal_moves(&mut pos);
                // 2 回連続探索で Warm TT（TT static_eval キャッシュ＋TT 境界精緻化）も通す
                let first = search_depth_bounded(&mut engine, &mut pos, depth, 20_000);
                let second = search_depth_bounded(&mut engine, &mut pos, depth, 20_000);
                assert_eq!(pos.to_sfen(), before, "{label}: position must be restored");
                assert!(engine.nodes() > 0, "{label}: search must visit nodes");
                for out in [first, second] {
                    let bm = out
                        .best_move()
                        .unwrap_or_else(|| panic!("{label}: must return a legal move"));
                    assert!(
                        legal.contains(&bm),
                        "{label}: returned move {} is illegal",
                        bm.to_usi()
                    );
                }
            }
        })
        .expect("must spawn 1 MiB stack thread");
    handle
        .join()
        .expect("structured NMP HalfKP search must complete cleanly on 1 MiB stack");

    // 2. 深さ 5（ply >= 1 で R = 3 + depth / 6 NMP が稼働）での途中中断でも完了深さ・最善手・ルート TT が無傷
    let mut pos = Position::from_sfen(SFEN_MIDGAME_HAND).unwrap();
    let before = pos.to_sfen();
    let mut ref_engine = SearchEngine::new(8).with_use_book(false);
    let ref_d4 = search_depth(&mut ref_engine, &mut pos, 4);
    assert!(matches!(ref_d4, SearchOutcome::Completed { depth: 4, .. }));
    let d4_nodes = ref_engine.nodes();

    let mut abort_engine = SearchEngine::new(8).with_use_book(false);
    let aborted = search_depth_bounded(&mut abort_engine, &mut pos, 6, d4_nodes + 32);
    assert_eq!(pos.to_sfen(), before);
    assert!(matches!(
        aborted,
        SearchOutcome::Aborted {
            completed_depth: 4,
            ..
        }
    ));
    assert_eq!(aborted.best_move(), ref_d4.best_move());
    assert_eq!(aborted.score(), ref_d4.score());
    let root_tt = abort_engine
        .tt
        .probe(pos.hash)
        .expect("completed depth 4 TT entry must stay intact on depth 5 abort");
    assert_eq!(root_tt.depth, 4);
    assert_eq!(root_tt.node_type, NodeType::Exact);
    assert_eq!(root_tt.score, ref_d4.score());
    assert_eq!(root_tt.best_move, ref_d4.best_move());

    // 3. pre-set stop_flag は即座に中断し盤面・TT を汚染しない
    let mut stop_engine = SearchEngine::new(2).with_use_book(false);
    let pre_stopped = Arc::new(AtomicBool::new(true));
    let stop_out = stop_engine.search_with_events(
        &mut pos,
        &TimeControl {
            depth: Some(6),
            ..Default::default()
        },
        pre_stopped,
        |_| {},
    );
    assert!(matches!(
        stop_out,
        SearchOutcome::Aborted {
            completed_depth: 0,
            ..
        }
    ));
    assert_eq!(pos.to_sfen(), before);
    assert!(stop_engine.tt.probe(pos.hash).is_none());

    // 4. 構造化 NMP 稼働深さ (depth >= 4) の純 αβ でも短手数詰み（1 手詰め 27_999・3 手詰め 27_997）を厳密手数で発見
    let mut mate_engine = SearchEngine::new(4).with_use_book(false);
    let mut mate1_pos = Position::from_sfen(SFEN_MATE_1PLY).unwrap();
    let mate1_out = search_depth(&mut mate_engine, &mut mate1_pos, 4);
    assert_eq!(mate1_out.best_move().unwrap().to_usi(), "G*5b");
    assert_eq!(
        mate1_out.score(),
        27_999,
        "1-ply mate must score exact 27_999 under structured NMP, got {mate1_out:?}"
    );

    mate_engine.clear();
    let mut mate3_pos = Position::from_sfen(SFEN_MATE_3PLY).unwrap();
    let mate3_out = search_depth(&mut mate_engine, &mut mate3_pos, 4);
    assert_eq!(
        mate3_out.score(),
        27_997,
        "3-ply mate must score exact 27_997 under structured NMP, got {mate3_out:?}"
    );
}

#[test]
fn geometric_aspiration_preserves_abort_tt_pv_fischer_mates_halfkp_and_1mib_stack() {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};
    use tabula_shogi::eval::{EvalMode, HalfKPEvaluator};
    use tabula_shogi::search::{SearchEvent, SearchOutcome, TimeControl};

    // 1. depth >= 4 Aspiration 再探索途中のノード上限中断で完了深さ・最善手・スコア・ルート TT が無傷、
    //    かつ SearchEvent::Iteration が完了深さごとに重複なく 1 回ずつ通知されること
    let mut pos = Position::from_sfen(SFEN_TACTICAL_PROMO).unwrap();
    let before = pos.to_sfen();
    let mut ref_engine = SearchEngine::new(8).with_use_book(false);
    let mut ref_depths = Vec::new();
    let ref_d4 = ref_engine.search_with_events(
        &mut pos,
        &TimeControl {
            depth: Some(4),
            ..Default::default()
        },
        Arc::new(AtomicBool::new(false)),
        |ev| {
            if let SearchEvent::Iteration(info) = ev {
                ref_depths.push(info.depth);
            }
        },
    );
    assert!(matches!(ref_d4, SearchOutcome::Completed { depth: 4, .. }));
    assert_eq!(ref_depths, vec![1, 2, 3, 4]);
    let d4_nodes = ref_engine.nodes();

    let mut abort_engine = SearchEngine::new(8).with_use_book(false);
    let mut abort_depths = Vec::new();
    let aborted = abort_engine.search_with_events(
        &mut pos,
        &TimeControl {
            depth: Some(6),
            nodes: Some(d4_nodes + 48),
            ..Default::default()
        },
        Arc::new(AtomicBool::new(false)),
        |ev| {
            if let SearchEvent::Iteration(info) = ev {
                abort_depths.push(info.depth);
            }
        },
    );
    assert_eq!(pos.to_sfen(), before);
    assert!(matches!(
        aborted,
        SearchOutcome::Aborted {
            completed_depth: 4,
            ..
        }
    ));
    assert_eq!(abort_depths, vec![1, 2, 3, 4]);
    assert_eq!(aborted.best_move(), ref_d4.best_move());
    assert_eq!(aborted.score(), ref_d4.score());
    let root_tt = abort_engine
        .tt
        .probe(pos.hash)
        .expect("completed depth 4 TT entry must stay intact on depth 5 aspiration abort");
    assert_eq!(root_tt.depth, 4);
    assert_eq!(root_tt.node_type, NodeType::Exact);
    assert_eq!(root_tt.score, ref_d4.score());
    assert_eq!(root_tt.best_move, ref_d4.best_move());

    // 2. depth=4 完了直後に stop_flag が立った場合は depth=5 に進まず完了済み depth=4 を保持すること
    let mut stop_engine = SearchEngine::new(8).with_use_book(false);
    let stop_flag = Arc::new(AtomicBool::new(false));
    let stop_cb = Arc::clone(&stop_flag);
    let mut stop_depths = Vec::new();
    let stopped = stop_engine.search_with_events(
        &mut pos,
        &TimeControl {
            depth: Some(6),
            ..Default::default()
        },
        stop_flag,
        |ev| {
            if let SearchEvent::Iteration(info) = ev {
                stop_depths.push(info.depth);
                if info.depth == 4 {
                    stop_cb.store(true, Ordering::Relaxed);
                }
            }
        },
    );
    assert_eq!(pos.to_sfen(), before);
    assert_eq!(stop_depths, vec![1, 2, 3, 4]);
    assert!(matches!(stopped, SearchOutcome::Completed { depth: 4, .. }));
    assert_eq!(stopped.best_move(), ref_d4.best_move());
    assert_eq!(stopped.score(), ref_d4.score());

    // 3. 短時間 Fischer（大きな加算付き残り極小時間）および短秒読みで再探索が時間予算を超過せず、
    //    PV 単調出力・合法手・ルート TT 整合性を維持すること
    let legal = MoveGenerator::generate_legal_moves(&mut pos);
    for (label, tc) in [
        (
            "tight-fischer",
            TimeControl {
                btime: Some(30),
                wtime: Some(5_000),
                binc: Some(500),
                winc: Some(500),
                ..Default::default()
            },
        ),
        (
            "tight-byoyomi",
            TimeControl {
                byoyomi: Some(30),
                ..Default::default()
            },
        ),
    ] {
        let mut timed_engine = SearchEngine::new(4).with_use_book(false);
        let mut depths = Vec::new();
        let out = timed_engine.search_with_events(
            &mut pos,
            &tc,
            Arc::new(AtomicBool::new(false)),
            |ev| {
                if let SearchEvent::Iteration(info) = ev {
                    depths.push(info.depth);
                }
            },
        );
        assert_eq!(pos.to_sfen(), before, "{label}: position must be restored");
        let bm = out
            .best_move()
            .unwrap_or_else(|| panic!("{label}: must return a legal move"));
        assert!(legal.contains(&bm), "{label}: returned illegal move");
        let expected_depths: Vec<u8> = (1..=out.completed_depth()).collect();
        assert_eq!(
            depths, expected_depths,
            "{label}: PV events must be emitted once per completed depth without duplicates"
        );
        if out.completed_depth() > 0 {
            let tt = timed_engine
                .tt
                .probe(pos.hash)
                .unwrap_or_else(|| panic!("{label}: root TT must contain completed depth"));
            assert_eq!(tt.depth, out.completed_depth());
            assert_eq!(tt.node_type, NodeType::Exact);
            assert_eq!(tt.best_move, out.best_move());
        }
    }

    // 4. 詰み域遷移（depth >= 4 で非詰み→詰みへ入るケースを含む）で無限ループせず厳密詰みスコアを返すこと
    let mut mate_engine = SearchEngine::new(4).with_use_book(false);
    let mut mate1_pos = Position::from_sfen(SFEN_MATE_1PLY).unwrap();
    let mate1_out = search_depth(&mut mate_engine, &mut mate1_pos, 5);
    assert_eq!(mate1_out.best_move().unwrap().to_usi(), "G*5b");
    assert_eq!(mate1_out.score(), 27_999);

    mate_engine.clear();
    let mut mate3_pos = Position::from_sfen(SFEN_MATE_3PLY).unwrap();
    let mate3_out = search_depth(&mut mate_engine, &mut mate3_pos, 5);
    assert_eq!(mate3_out.score(), 27_997);

    // 6 手必敗（depth 1..4 は通常評価→depth 5 の Aspiration Window から詰み域 -27_994 へ遷移し即座に全開収束）
    mate_engine.clear();
    let mut forced_loss_pos = Position::from_sfen("4k4/9/9/9/9/9/4P1ppp/9/7GK b g 1").unwrap();
    assert!(!forced_loss_pos.is_in_check(forced_loss_pos.side_to_move.opposite()));
    let forced_loss_legal = MoveGenerator::generate_legal_moves(&mut forced_loss_pos);
    assert!(!forced_loss_legal.is_empty());
    let mut loss_scores = Vec::new();
    let loss_out = mate_engine.search_with_events(
        &mut forced_loss_pos,
        &TimeControl {
            depth: Some(5),
            ..Default::default()
        },
        Arc::new(AtomicBool::new(false)),
        |ev| {
            if let SearchEvent::Iteration(info) = ev {
                loss_scores.push((info.depth, info.score));
            }
        },
    );
    assert_eq!(loss_out.score(), -27_994);
    let mate_depth = loss_scores
        .iter()
        .find_map(|&(d, s)| (s == -27_994).then_some(d))
        .unwrap_or_else(|| panic!("must reach exact -27_994 within depth 5: {loss_scores:?}"));
    assert!(
        mate_depth >= 4,
        "forced loss must transition into mate at aspiration depth >= 4: {loss_scores:?}"
    );
    let pre_mate_depth = mate_depth - 1;
    assert!(
        loss_scores
            .iter()
            .any(|&(d, s)| d == pre_mate_depth && s.abs() < 27_800),
        "depth {pre_mate_depth} must still be non-mate before depth {mate_depth} aspiration mate transition: {loss_scores:?}"
    );
    assert!(forced_loss_legal.contains(&loss_out.best_move().unwrap()));

    // 4b. mate_depth (>= 4) の Aspiration fail-low → 段階拡張再探索の中盤でノード上限中断した場合も
    //     完了済み pre_mate_depth の結果・ルート TT・PV 単調性が保持されること
    let loss_before = forced_loss_pos.to_sfen();
    let mut loss_ref_pre = SearchEngine::new(4).with_use_book(false);
    let loss_pre = search_depth(&mut loss_ref_pre, &mut forced_loss_pos, pre_mate_depth);
    assert!(matches!(loss_pre, SearchOutcome::Completed { depth, .. } if depth == pre_mate_depth));
    let loss_pre_nodes = loss_ref_pre.nodes();
    let mut loss_ref_mate = SearchEngine::new(4).with_use_book(false);
    let loss_mate = search_depth(&mut loss_ref_mate, &mut forced_loss_pos, mate_depth);
    assert_eq!(loss_mate.score(), -27_994);
    let loss_mate_nodes = loss_ref_mate.nodes();
    assert!(loss_mate_nodes > loss_pre_nodes + 100);

    // mate_depth の初回狭窓失敗後の再探索途中で中断
    let mid_research_budget = loss_pre_nodes + (loss_mate_nodes - loss_pre_nodes) * 3 / 4;
    let mut loss_abort_engine = SearchEngine::new(4).with_use_book(false);
    let mut loss_abort_depths = Vec::new();
    let loss_aborted = loss_abort_engine.search_with_events(
        &mut forced_loss_pos,
        &TimeControl {
            depth: Some(mate_depth + 1),
            nodes: Some(mid_research_budget),
            ..Default::default()
        },
        Arc::new(AtomicBool::new(false)),
        |ev| {
            if let SearchEvent::Iteration(info) = ev {
                loss_abort_depths.push(info.depth);
            }
        },
    );
    assert_eq!(forced_loss_pos.to_sfen(), loss_before);
    assert!(matches!(
        loss_aborted,
        SearchOutcome::Aborted {
            completed_depth,
            ..
        } if completed_depth == pre_mate_depth
    ));
    let expected_pre_depths: Vec<u8> = (1..=pre_mate_depth).collect();
    assert_eq!(loss_abort_depths, expected_pre_depths);
    assert_eq!(loss_aborted.best_move(), loss_pre.best_move());
    assert_eq!(loss_aborted.score(), loss_pre.score());
    let loss_tt = loss_abort_engine
        .tt
        .probe(forced_loss_pos.hash)
        .expect("completed pre-mate TT entry must remain intact during aspiration re-search abort");
    assert_eq!(loss_tt.depth, pre_mate_depth);
    assert_eq!(loss_tt.node_type, NodeType::Exact);
    assert_eq!(loss_tt.score, loss_pre.score());
    assert_eq!(loss_tt.best_move, loss_pre.best_move());

    // 5. HalfKP 差分アキュムレータ bit-exact（debug_assertions）+ Linux 1 MiB スタック完走（depth >= 5 幾何倍拡 Aspiration 稼働）
    let mut eval_inst = HalfKPEvaluator::new();
    for (i, w) in eval_inst.output_weights.iter_mut().enumerate() {
        let v = ((i as i32 * 59 + 31) % 101) - 50;
        *w = if v == 0 { 13 } else { (v * 6) as i16 };
    }
    eval_inst.output_bias = -95;
    let eval = Arc::new(eval_inst);

    let handle = std::thread::Builder::new()
        .name("aspiration-1mib-stack".to_string())
        .stack_size(1024 * 1024)
        .spawn(move || {
            let mut engine = SearchEngine::new(8)
                .with_eval_mode(EvalMode::HalfKP(eval))
                .with_use_book(false);
            for (label, sfen, depth) in [
                ("midgame-hand", SFEN_MIDGAME_HAND, 5u8),
                ("tactical-promo", SFEN_TACTICAL_PROMO, 5u8),
            ] {
                let mut p = Position::from_sfen(sfen).unwrap_or_else(|e| panic!("{label}: {e}"));
                let sfen_before = p.to_sfen();
                let legal_moves = MoveGenerator::generate_legal_moves(&mut p);
                let out = search_depth_bounded(&mut engine, &mut p, depth, 25_000);
                assert_eq!(
                    p.to_sfen(),
                    sfen_before,
                    "{label}: position must be restored"
                );
                assert!(engine.nodes() > 0, "{label}: search must visit nodes");
                let bm = out
                    .best_move()
                    .unwrap_or_else(|| panic!("{label}: must return a legal move"));
                assert!(legal_moves.contains(&bm), "{label}: illegal move returned");
            }
        })
        .expect("must spawn 1 MiB stack thread");
    handle
        .join()
        .expect("geometric aspiration HalfKP search must complete cleanly on 1 MiB stack");
}

#[test]
fn entering_king_root_declaration_precedes_book_dfpn_and_movegen() {
    use std::sync::Arc;
    use std::sync::atomic::AtomicBool;
    use tabula_shogi::Color;
    use tabula_shogi::search::{DfpnSolver, SearchEvent, SearchOutcome, TimeControl};

    // 1. Declaration-win position that ALSO has a unique 1-ply checkmate (G*5h).
    // Root search must return DeclarationWin immediately (before book & dfpn_precheck),
    // while DfpnSolver (`go mate`) still finds the checkmate G*5h.
    let sfen_decl_with_mate = "KRRBBPPPP/NNNNLLLPP/9/9/9/3ppp3/3pkp3/3p1p3/4P4 b G 1";
    let mut pos = Position::from_sfen(sfen_decl_with_mate).unwrap();
    assert!(pos.can_declare_win());
    assert!(!pos.is_in_check(Color::White));

    let mut solver = DfpnSolver::new(100_000);
    let (is_mate, mate_mv) = solver.solve(&mut pos);
    assert!(is_mate, "df-pn must still solve checkmate on fixture");
    assert_eq!(mate_mv.map(|m| m.to_usi()).as_deref(), Some("G*5h"));

    let mut engine = SearchEngine::new(16).with_use_book(true);
    let tc = TimeControl {
        btime: Some(10_000),
        wtime: Some(10_000),
        ..TimeControl::default()
    };
    let mut events = Vec::new();
    let outcome =
        engine.search_with_events(&mut pos, &tc, Arc::new(AtomicBool::new(false)), |ev| {
            events.push(ev);
        });

    assert_eq!(outcome, SearchOutcome::DeclarationWin);
    assert_eq!(outcome.best_move(), None);
    assert_eq!(outcome.score(), 28_000);
    assert_eq!(outcome.completed_depth(), 0);
    assert_eq!(outcome.reliable_score_for_relabel(1), None);
    assert_eq!(engine.nodes(), 0);
    assert_eq!(events.len(), 1);
    assert!(matches!(events[0], SearchEvent::DeclarationWin));

    // Fixed-depth and fixed-nodes entrypoints also return DeclarationWin immediately
    assert_eq!(
        engine.search_fixed_depth_outcome(&mut pos, 2),
        SearchOutcome::DeclarationWin
    );
    assert_eq!(
        engine.search_fixed_nodes_outcome(&mut pos, 100),
        SearchOutcome::DeclarationWin
    );

    // 2. Declaration-win position with ZERO legal moves:
    // Root search must return DeclarationWin (before movegen), NOT NoLegalMoves.
    let mut no_moves_pos = Position::from_sfen("KRRBBPPPP/NNNNLLLLP/9/9/9/9/9/9/8k b - 1").unwrap();
    assert!(no_moves_pos.can_declare_win());
    assert!(MoveGenerator::generate_legal_moves(&mut no_moves_pos).is_empty());

    let mut no_move_events = Vec::new();
    let no_move_outcome = engine.search_with_events(
        &mut no_moves_pos,
        &tc,
        Arc::new(AtomicBool::new(false)),
        |ev| no_move_events.push(ev),
    );
    assert_eq!(no_move_outcome, SearchOutcome::DeclarationWin);
    assert_eq!(no_move_events.len(), 1);
    assert!(matches!(no_move_events[0], SearchEvent::DeclarationWin));

    // 3. Declaration-win position with NO checkmate (and legal moves available): df-pn must report no mate.
    //    (Replaces the earlier `2R1B3P` hand fixture where `B*3g` is actually a forced mate!)
    let mut decl_only_pos =
        Position::from_sfen("KRRBBGGGG/PPPPPPPPP/SS7/9/9/9/9/9/8k b - 1").unwrap();
    assert!(decl_only_pos.can_declare_win());
    assert!(!MoveGenerator::generate_legal_moves(&mut decl_only_pos).is_empty());
    let (decl_is_mate, decl_mate_mv) = solver.solve(&mut decl_only_pos);
    assert!(
        !decl_is_mate && decl_mate_mv.is_none(),
        "df-pn must not treat entering-king declaration as checkmate (got is_mate={decl_is_mate}, mv={:?})",
        decl_mate_mv.map(|m| m.to_usi())
    );
}

#[test]
fn entering_king_negamax_achieves_declaration_win_by_king_entry_tenth_piece_and_capture() {
    use tabula_shogi::Color;
    use tabula_shogi::search::{DfpnSolver, SearchOutcome};

    let mut engine = SearchEngine::new(16).with_use_book(false);

    // 1. Move king into enemy zone (rank 4 -> rank 3), rejecting tempting capture 5d5e outside zone.
    // Black has 10 zone pcs (2R, 2B, 4G, 2S = 26 pts) + 2P in hand = 28 pts, King on 5d.
    let mut king_entry_pos =
        Position::from_sfen("RRBBGGGG1/SS7/9/4K4/4l4/9/9/9/8k b 2P 1").unwrap();
    assert!(!king_entry_pos.is_in_check(Color::White));
    assert!(!king_entry_pos.can_declare_win());

    // `go mate` (df-pn) must NOT report a 1-move-to-declaration position as checkmate.
    let mut solver = DfpnSolver::new(100_000);
    let (is_mate, mate_mv) = solver.solve(&mut king_entry_pos);
    assert!(
        !is_mate && mate_mv.is_none(),
        "df-pn must not treat 1-move-to-declaration position as checkmate"
    );

    let out = engine.search_fixed_depth_outcome(&mut king_entry_pos, 2);
    let SearchOutcome::Completed {
        score,
        best_move: Some(bm),
        ..
    } = out
    else {
        panic!("expected Completed outcome, got {out:?}");
    };
    assert_eq!(
        score, 27_998,
        "2-ply declaration win must score MATE_SCORE - 2"
    );
    assert_eq!(
        bm.from().map(|s| s.to_usi()).as_deref(),
        Some("5d"),
        "expected king move from 5d, got {}",
        bm.to_usi()
    );
    assert!(
        bm.to().is_promoted_zone(Color::Black),
        "king must step into enemy 3-rank zone, got {}",
        bm.to_usi()
    );

    // 2a. Drop 10th piece into enemy zone (K already in zone, 9 zone pcs = 25 pts + 3P hand = 28 pts).
    let mut drop_10th_pos = Position::from_sfen("RRBBGGGGK/S8/9/9/9/9/9/9/8k b 3P 1").unwrap();
    assert!(!drop_10th_pos.is_in_check(Color::White));
    assert!(!drop_10th_pos.can_declare_win());

    let out = engine.search_fixed_depth_outcome(&mut drop_10th_pos, 2);
    let SearchOutcome::Completed {
        score,
        best_move: Some(bm),
        ..
    } = out
    else {
        panic!("expected Completed outcome, got {out:?}");
    };
    assert_eq!(score, 27_998);
    assert!(
        bm.is_drop() && bm.to().is_promoted_zone(Color::Black),
        "must drop 10th piece into enemy zone, got {}",
        bm.to_usi()
    );

    // 2b. Move 10th piece from rank 4 into rank 3 (9 zone pcs = 25 pts + 2P hand = 27 pts:
    // dropping P* leaves 27 pts < 28, capturing 5d5e leaves 9 zone pcs; only moving S 5d into rank 3 wins).
    let mut move_10th_pos = Position::from_sfen("RRBBGGGGK/S8/9/4S4/4l4/9/9/9/8k b 2P 1").unwrap();
    assert!(!move_10th_pos.is_in_check(Color::White));
    assert!(!move_10th_pos.can_declare_win());

    let out = engine.search_fixed_depth_outcome(&mut move_10th_pos, 2);
    let SearchOutcome::Completed {
        score,
        best_move: Some(bm),
        ..
    } = out
    else {
        panic!("expected Completed outcome, got {out:?}");
    };
    assert_eq!(score, 27_998);
    assert_eq!(bm.from().map(|s| s.to_usi()).as_deref(), Some("5d"));
    assert!(
        bm.to().is_promoted_zone(Color::Black),
        "must move 10th piece (S) into enemy zone, got {}",
        bm.to_usi()
    );

    // 3a. Capture final point for Black (27 -> 28 points): 10 zone pcs = 26 pts + 1P hand = 27 pts.
    let mut black_cap_pos = Position::from_sfen("RRBBGGGGK/SS2p4/9/9/9/9/9/9/8k b P 1").unwrap();
    assert!(!black_cap_pos.is_in_check(Color::White));
    assert!(!black_cap_pos.can_declare_win());

    let out = engine.search_fixed_depth_outcome(&mut black_cap_pos, 2);
    let SearchOutcome::Completed {
        score,
        best_move: Some(bm),
        ..
    } = out
    else {
        panic!("expected Completed outcome, got {out:?}");
    };
    assert_eq!(score, 27_998);
    assert_eq!(
        bm.to().to_usi(),
        "5b",
        "Black must capture 5b to reach 28 points, got {}",
        bm.to_usi()
    );

    // 3b. Capture final point for White (26 -> 27 points): 10 zone pcs = 26 pts + empty hand.
    let mut white_cap_pos = Position::from_sfen("K8/9/9/9/9/9/9/4P2ss/kggggbbrr w - 1").unwrap();
    assert!(!white_cap_pos.is_in_check(Color::Black));
    assert!(!white_cap_pos.can_declare_win());

    let out = engine.search_fixed_depth_outcome(&mut white_cap_pos, 2);
    let SearchOutcome::Completed {
        score,
        best_move: Some(bm),
        ..
    } = out
    else {
        panic!("expected Completed outcome, got {out:?}");
    };
    assert_eq!(score, 27_998);
    assert_eq!(
        bm.to().to_usi(),
        "5h",
        "White must capture 5h to reach 27 points, got {}",
        bm.to_usi()
    );
}

#[test]
fn entering_king_negamax_prevents_opponent_declaration_win() {
    use tabula_shogi::Color;
    use tabula_shogi::search::SearchOutcome;

    let mut engine = SearchEngine::new(16).with_use_book(false);

    // 1. Prevent opponent's immediate declaration win by giving check that drives White king out of enemy zone,
    // rejecting a tempting undefended Rook capture outside the enemy zone (6a5b).
    // White has k(9g) + 10 zone pcs (l8g,l9h,l8h, 3g, 2b, 1r, 1s = 22 pts) + 5p hand = 27 pts.
    // Only S*8f (protected by G7f) checks k(9g) and forces 9g9f out of White's enemy zone.
    let mut check_defense_pos =
        Position::from_sfen("3K5/4r4/9/9/9/2G6/kl7/ll7/2gggbbrs b S5p 1").unwrap();
    assert!(!check_defense_pos.is_in_check(Color::White));
    assert!(!check_defense_pos.can_declare_win());

    let out = engine.search_fixed_depth_outcome(&mut check_defense_pos, 2);
    let SearchOutcome::Completed {
        score,
        best_move: Some(bm),
        ..
    } = out
    else {
        panic!("expected Completed outcome, got {out:?}");
    };
    assert_eq!(
        bm.to_usi(),
        "S*8f",
        "Black must play S*8f check to prevent White declaration win rather than free 6a5b"
    );
    assert!(
        score > -27_800,
        "saving check must avoid declaration loss score, got {score}"
    );

    // 2. Prevent opponent's immediate declaration win by capturing an enemy-zone piece (6f6g,
    // sacrificing Gold for protected Silver), rejecting a free Rook capture outside the enemy zone (9a8b).
    let mut cap_defense_pos =
        Position::from_sfen("K8/1r7/9/9/9/3G5/3s5/2g1g1sss/k3gbbr1 b 5p 1").unwrap();
    assert!(!cap_defense_pos.is_in_check(Color::White));
    assert!(!cap_defense_pos.can_declare_win());

    let out = engine.search_fixed_depth_outcome(&mut cap_defense_pos, 2);
    let SearchOutcome::Completed {
        score,
        best_move: Some(bm),
        ..
    } = out
    else {
        panic!("expected Completed outcome, got {out:?}");
    };
    assert_eq!(
        bm.to_usi(),
        "6f6g",
        "Black must capture s(6g) in enemy zone rather than free r(8b) outside zone"
    );
    assert!(
        score > -27_800,
        "capturing White enemy-zone silver must avoid declaration loss, got {score}"
    );
}

#[test]
fn entering_king_shortest_win_preference_tt_and_aspiration_widening() {
    use std::sync::Arc;
    use std::sync::atomic::AtomicBool;
    use tabula_shogi::Color;
    use tabula_shogi::eval::{EvalMode, HalfKPEvaluator};
    use tabula_shogi::search::{SearchEvent, SearchOutcome, TimeControl};

    // Black King on 5e (rank 5) captures p(4d) then steps into rank 3 (4-ply declaration win: 27_996),
    // while Black already has 12 zone pcs (28 pts).
    // At depth 1..3, score is non-mate; at depth 4 (where AspirationWindow activates!),
    // search discovers the 4-ply declaration win (MATE_SCORE - 4 = 27_996) and widens cleanly.
    let mut two_step_pos =
        Position::from_sfen("+R+R+B+BGGGG1/+S+S+P+P5/9/5p3/4K4/9/9/9/4k4 b - 1").unwrap();
    assert!(!two_step_pos.is_in_check(Color::White));
    assert!(!two_step_pos.can_declare_win());

    let mut engine = SearchEngine::new(16).with_use_book(false);
    let mut iter_scores = Vec::new();
    let out = engine.search_with_events(
        &mut two_step_pos,
        &TimeControl {
            depth: Some(5),
            ..Default::default()
        },
        Arc::new(AtomicBool::new(false)),
        |ev| {
            if let SearchEvent::Iteration(info) = ev {
                iter_scores.push((info.depth, info.score));
            }
        },
    );
    let SearchOutcome::Completed {
        score,
        best_move: Some(bm),
        ..
    } = out
    else {
        panic!("expected Completed outcome, got {out:?}");
    };
    assert!(
        iter_scores.iter().any(|&(d, s)| d == 3 && s.abs() < 27_800),
        "depth 3 must still be non-mate before depth 4 aspiration widening: {iter_scores:?}"
    );
    assert!(
        iter_scores.iter().any(|&(d, s)| d == 4 && s == 27_996),
        "depth 4 must transition cleanly through AspirationWindow to exact 27_996: {iter_scores:?}"
    );
    assert_eq!(score, 27_996);
    assert_eq!(bm.from().map(|s| s.to_usi()).as_deref(), Some("5e"));
    assert_eq!(
        bm.to().rank(),
        3,
        "king must step from rank 5 (4) to rank 4 (3): {}",
        bm.to_usi()
    );

    // Shortest-win preference + TT mate-distance consistency:
    // Black King on 5d can enter rank 3 immediately (2-ply win: 27_998) OR wait a tempo and enter later (4-ply win: 27_996).
    // Searching to depth 4 (reusing TT across iterations) must strictly prefer the 2-ply win (27_998).
    let mut shortest_pos = Position::from_sfen("RRBBGGGG1/SS7/9/4K4/9/9/9/9/8k b 2P 1").unwrap();
    let out_d4 = engine.search_fixed_depth_outcome(&mut shortest_pos, 4);
    let SearchOutcome::Completed {
        score: d4_score,
        best_move: Some(d4_bm),
        ..
    } = out_d4
    else {
        panic!("expected Completed outcome, got {out_d4:?}");
    };
    assert_eq!(
        d4_score, 27_998,
        "must prefer 2-ply win (27_998) over slower 4-ply wins"
    );
    assert!(
        d4_bm.to().is_promoted_zone(Color::Black),
        "must choose immediate king entry, got {}",
        d4_bm.to_usi()
    );
    let root_tt = engine
        .tt
        .probe(shortest_pos.hash)
        .expect("root TT entry must be stored after completed entering-king search");
    assert_eq!(root_tt.score, 27_998);
    assert_eq!(root_tt.node_type, NodeType::Exact);
    assert_eq!(root_tt.best_move, Some(d4_bm));

    // HalfKP incremental accumulator lockstep during entering-king negamax/qsearch early returns:
    let mut halfkp_eval = HalfKPEvaluator::new();
    for (i, w) in halfkp_eval.output_weights.iter_mut().enumerate() {
        let v = ((i as i32 * 37 + 17) % 89) - 44;
        *w = if v == 0 { 11 } else { (v * 5) as i16 };
    }
    let mut halfkp_engine = SearchEngine::new(8)
        .with_eval_mode(EvalMode::HalfKP(Arc::new(halfkp_eval)))
        .with_use_book(false);
    let mut halfkp_pos = Position::from_sfen("RRBBGGGG1/SS7/9/4K4/4l4/9/9/9/8k b 2P 1").unwrap();
    let sfen_before = halfkp_pos.to_sfen();
    let halfkp_out = halfkp_engine.search_fixed_depth_outcome(&mut halfkp_pos, 3);
    assert_eq!(halfkp_pos.to_sfen(), sfen_before);
    assert!(matches!(
        halfkp_out,
        SearchOutcome::Completed {
            score: 27_998,
            best_move: Some(bm),
            ..
        } if bm.to().is_promoted_zone(Color::Black)
    ));
}

#[test]
fn entering_king_qsearch_achieves_and_prevents_declaration_win_at_horizon() {
    use tabula_shogi::search::{DfpnSolver, SearchOutcome};
    use tabula_shogi::{Color, Move};

    let mut engine = SearchEngine::new(16).with_use_book(false);

    // 1. Achieving declaration win via leaf capture chain in qsearch (depth == 2):
    // Black has 10 zone pcs (R,B,3G,2L,2S,N = 18 pts) + 9P hand = 27 pts (1 short of 28), King on 2d.
    // Moving King into rank 3 (ply 0->1) -> White forced to move s(6i/4i) (ply 1->2, enters qsearch)
    // -> Black captures 5g5h (G x b with check, SEE > 0, ply 2->3) -> White evades in quiescence_in_check (ply 3->4)
    // -> Black reaches 32 pts in qsearch at ply 4 (qply 2) -> exact MATE_SCORE - 4 = 27_996.
    let mut q_win_pos =
        Position::from_sfen("R1BGGG3/LLSS5/N8/7K1/9/9/3lGl3/3pbp3/3sks3 b 9P 1").unwrap();
    assert!(!q_win_pos.is_in_check(Color::White));
    assert!(!q_win_pos.can_declare_win());

    let mut solver = DfpnSolver::new(100_000);
    let (is_mate, mate_mv) = solver.solve(&mut q_win_pos);
    assert!(
        !is_mate && mate_mv.is_none(),
        "qsearch declaration horizon fixture must not be a checkmate"
    );

    let out_win = engine.search_fixed_depth_outcome(&mut q_win_pos, 2);
    let SearchOutcome::Completed {
        score: win_score,
        best_move: Some(win_bm),
        ..
    } = out_win
    else {
        panic!("expected Completed outcome, got {out_win:?}");
    };
    assert_eq!(
        win_score, 27_996,
        "qsearch leaf capture-with-check declaration win at ply 4 must score MATE_SCORE - 4"
    );
    assert_eq!(win_bm.from().map(|s| s.to_usi()).as_deref(), Some("2d"));
    assert!(
        win_bm.to().is_promoted_zone(Color::Black),
        "Black must step King from 2d into enemy zone to unlock qsearch declaration win, got {}",
        win_bm.to_usi()
    );

    // 2. Preventing opponent's leaf capture-with-check declaration win in qsearch (depth == 1):
    // White has k(8g) + 10 zone pcs (18 pts) + 8p hand = 26 pts (1 short of 27).
    // If Black greedily captures the undefended Rook 8e9d, White enters qsearch at ply 1 (qply 0),
    // plays 5c5b (g x B with check, SEE > 0) -> Black evades 5a5b -> White declares at ply 3 (qply 2) (-27_997).
    // Black must capture g(5c) via 6d5c instead of taking the free Rook 8e9d.
    let mut q_def_pos =
        Position::from_sfen("3SKS3/3PBP3/3LgL3/r2G5/1S7/9/1k4nnn/5sll1/3gg1b1r b 8p 1").unwrap();
    assert!(!q_def_pos.is_in_check(Color::White));
    assert!(!q_def_pos.can_declare_win());

    let out_def = engine.search_fixed_depth_outcome(&mut q_def_pos, 1);
    let SearchOutcome::Completed {
        score: def_score,
        best_move: Some(def_bm),
        ..
    } = out_def
    else {
        panic!("expected Completed outcome, got {out_def:?}");
    };
    assert_eq!(
        def_bm.to_usi(),
        "6d5c",
        "at depth 1, Black must see White's qsearch declaration threat and play 6d5c instead of free Rook 8e9d"
    );
    assert!(
        def_score > -27_800,
        "preventing White's qsearch declaration must avoid mate-loss score, got {def_score}"
    );

    // Independently verify that the greedy decoy capture 8e9d is legal and hands White a 2-ply declaration win.
    let sfen_before_decoy = q_def_pos.to_sfen();
    let decoy_mv = Move::from_usi("8e9d").unwrap();
    assert!(MoveGenerator::generate_legal_moves(&mut q_def_pos).contains(&decoy_mv));
    q_def_pos.do_move(decoy_mv);
    let after_decoy_out = engine.search_fixed_depth_outcome(&mut q_def_pos, 2);
    q_def_pos.undo_move();
    assert_eq!(q_def_pos.to_sfen(), sfen_before_decoy);
    assert!(matches!(
        after_decoy_out,
        SearchOutcome::Completed {
            score: 27_998,
            best_move: Some(bm),
            ..
        } if bm.to_usi() == "5c5b"
    ));
}

#[test]
fn entering_king_rfp_guard_at_non_pv_ply1_prevents_missing_declaration_win() {
    use tabula_shogi::search::SearchOutcome;
    use tabula_shogi::{Color, Move};

    // Black has 10 zone pcs (2R, 2B, 3G, 2S, 1L = 26 pts) + 2P hand = 28 pts, King on 1d (1 step from zone).
    // Black Silver on 8i can capture a hanging White Gold on 8h (~+1100 cp swing, high-SEE good capture), while
    // White's Gold on 8h and King on 1i cannot check K(1c) or capture any enemy-zone piece.
    // At depth 1, 8i8h wins and is stored as TT move; at depth 2 and 3, 8i8h is searched first (move_idx = 0)
    // setting current_alpha well above static eval. When Black's quiet king entry 1d1c is then probed at
    // ply = 1 (White to move, is_pv = false, depth = 1 or 2), White's static_eval (still holding the Gold)
    // exceeds beta = -current_alpha by > 800 cp. Without the opp_king_in_enemy_zone guard in
    // can_reverse_futility_prune, RFP would cut off at ply = 1 and Black would miss the 2-ply declaration win.
    let mut pos = Position::from_sfen("RRBBGGGL1/SS7/9/8K/9/9/9/1g7/1S6k b 2P 1").unwrap();
    assert!(!pos.is_in_check(Color::Black));
    assert!(!pos.is_in_check(Color::White));
    assert!(!pos.can_declare_win());

    let decoy_cap = Move::from_usi("8i8h").unwrap();
    let king_entry = Move::from_usi("1d1c").unwrap();
    let legal = MoveGenerator::generate_legal_moves(&mut pos);
    assert!(legal.contains(&decoy_cap));
    assert!(legal.contains(&king_entry));

    // Verify independently that the ply = 1 non-PV node after 1d1c satisfies the RFP margin condition
    // against the score obtained by the greedy decoy capture 8i8h.
    let engine = SearchEngine::new(16).with_use_book(false);
    let mut after_cap = pos.clone();
    after_cap.do_move(decoy_cap);
    let cap_score_black = -engine.evaluate(&after_cap);
    let mut after_entry = pos.clone();
    after_entry.do_move(king_entry);
    let entry_static_white = engine.evaluate(&after_entry);
    let ply1_beta = -cap_score_black;
    assert!(
        entry_static_white - 2 * 120 >= ply1_beta,
        "fixture must satisfy RFP margin at ply=1 depth=1..=2 (white_eval={entry_static_white}, beta={ply1_beta})"
    );

    // Depth 2 exercises ply=1 depth=1 non-PV RFP guard; Depth 3 exercises ply=1 depth=2 non-PV RFP guard.
    for depth in [2u8, 3u8] {
        let mut eng = SearchEngine::new(16).with_use_book(false);
        let out = eng.search_fixed_depth_outcome(&mut pos, depth);
        let SearchOutcome::Completed {
            score,
            best_move: Some(bm),
            ..
        } = out
        else {
            panic!("depth={depth}: expected Completed outcome, got {out:?}");
        };
        assert_eq!(
            score, 27_998,
            "depth={depth}: RFP guard at non-PV ply=1 must preserve 2-ply declaration win"
        );
        assert_eq!(bm.from().map(|s| s.to_usi()).as_deref(), Some("1d"));
        assert!(
            bm.to().is_promoted_zone(Color::Black),
            "depth={depth}: Black must enter enemy zone rather than capture hanging Gold 8i8h, got {}",
            bm.to_usi()
        );
    }
}

#[test]
fn entering_king_forward_pruning_guards_preserve_see_lmp_and_qsearch_declaration_wins() {
    use tabula_shogi::search::SearchOutcome;
    use tabula_shogi::{Color, Move};

    // 1. Negative-SEE non-checking capture at non-PV ply=2 (depth=2) in negamax:
    // Black King is in enemy zone (1a) with 10 zone pcs (2B, 2R, G, 2S, 3+P = 26 pts) + 1P hand = 27 pts.
    // Non-capture promotion decoy (e.g. R(7a) -> 7b+ Dragon, +300 cp, PROMOTION_BONUS) adds 0 declaration points
    // and wins depths 1..=3, setting a high current_alpha at depth 4.
    // Quiet setup 5f5g (searched with null window at ply=1 -> non-PV ply=2 depth=2) prepares the non-checking
    // negative-SEE sacrifice 5g5h (G x immobile p defended by g(5i) & g(4i), SEE = -500 < -240) to reach 28 pts.
    let mut see_pos =
        Position::from_sfen("BBRRG1SSK/4+P4/2+P+P5/9/9/4G4/9/4p4/k3gg3 b P 1").unwrap();
    assert!(!see_pos.is_in_check(Color::Black));
    assert!(!see_pos.is_in_check(Color::White));
    assert!(!see_pos.can_declare_win());

    let mut eng_see = SearchEngine::new(16).with_use_book(false);
    let out_see = eng_see.search_fixed_depth_outcome(&mut see_pos, 4);
    let SearchOutcome::Completed {
        score: see_score,
        best_move: Some(see_bm),
        ..
    } = out_see
    else {
        panic!("expected Completed outcome for negamax SEE guard fixture, got {out_see:?}");
    };
    assert_eq!(
        see_score, 27_996,
        "negative-SEE capture at non-PV ply=2 must not be SEE-pruned when leading to declaration win"
    );
    assert_eq!(
        see_bm.to_usi(),
        "5f5g",
        "Black must prepare 5g5h negative-SEE declaration capture instead of promotion decoy, got {}",
        see_bm.to_usi()
    );

    // 2. Late quiet 10th-piece entry at non-PV ply=2 (depth=2, LMP limit=7) with us_king_in_enemy_zone == true:
    // Black King on 1a (in enemy zone), 9 zone pcs (R, 2B, G, 2S, 3+P = 21 pts) + 2P hand = 23 pts.
    // Dropping a hand pawn yields 10 zone pcs but only 23 pts (< 28). Black Dragon (+R) on 8e is blocked
    // on file 8 by P(8d), so it must step quietly 8e9e (ply 0) -> 9e9c (ply 2, non-checking quiet 10th-piece
    // entry on file 9 = generated past depth=2 LMP limit=7 -> 28 pts). Decoy 2c2d takes immobilized White l(2d).
    let mut lmp_10th_pos =
        Position::from_sfen("1RBBGSS+PK/2+P6/7+P1/1P5l1/1+R5p1/9/9/9/5k3 b 2P 1").unwrap();
    assert!(!lmp_10th_pos.is_in_check(Color::Black));
    assert!(!lmp_10th_pos.is_in_check(Color::White));
    assert!(!lmp_10th_pos.can_declare_win());

    // Confirm >= 7 legal moves precede 9e9c at ply=2 (verifying LMP would fire without us_king_in_enemy_zone guard).
    let mut probe_10th = lmp_10th_pos.clone();
    let d_step1 = Move::from_usi("8e9e").unwrap();
    let w_step = Move::from_usi("4i3i").unwrap();
    let d_step2 = Move::from_usi("9e9c").unwrap();
    assert!(MoveGenerator::generate_legal_moves(&mut probe_10th).contains(&d_step1));
    probe_10th.do_move(d_step1);
    assert!(MoveGenerator::generate_legal_moves(&mut probe_10th).contains(&w_step));
    probe_10th.do_move(w_step);
    let ply2_10th_moves = MoveGenerator::generate_legal_moves(&mut probe_10th);
    let tenth_entry_idx = ply2_10th_moves
        .iter()
        .position(|&m| m == d_step2)
        .expect("9e9c must be legal at ply=2");
    assert!(
        tenth_entry_idx >= 7,
        "9e9c must appear past depth=2 LMP limit (7), got idx={tenth_entry_idx}"
    );

    let mut eng_lmp_10th = SearchEngine::new(16).with_use_book(false);
    let out_lmp_10th = eng_lmp_10th.search_fixed_depth_outcome(&mut lmp_10th_pos, 4);
    let SearchOutcome::Completed {
        score: tenth_score,
        best_move: Some(tenth_bm),
        ..
    } = out_lmp_10th
    else {
        panic!("expected Completed outcome for LMP 10th-piece fixture, got {out_lmp_10th:?}");
    };
    assert_eq!(
        tenth_score, 27_996,
        "late quiet 10th-piece entry 9e9c at non-PV ply=2 must not be LMP-pruned"
    );
    assert_eq!(
        tenth_bm.from().map(|s| s.to_usi()).as_deref(),
        Some("8e"),
        "Black must reposition Dragon from 8e to enter enemy zone instead of decoy 2c2d, got {}",
        tenth_bm.to_usi()
    );

    // 3. Late quiet King entry at non-PV ply=2 (depth=2, LMP limit=7) with us_king_in_enemy_zone == false:
    // Black has 12 zone pcs (2R, 2B, 4G, 4S = 28 pts, empty hand) and King on 9e (file 9 = generated LAST,
    // well past depth=2 LMP limit=7). Decoy capture 2c2d captures immobilized White Lance on 2d (+350 cp)
    // and wins depths 1..=3. At depth 4, quiet 9e9d (ply 0) -> quiet king entry 9d9c (ply 2, non-PV depth=2)
    // must be preserved by !is_king_entering_enemy_zone(pos, mv).
    let mut lmp_king_pos =
        Position::from_sfen("RRBBGGGG1/SSSS5/7+P1/7l1/K6p1/9/9/9/k8 b - 1").unwrap();
    assert!(!lmp_king_pos.is_in_check(Color::Black));
    assert!(!lmp_king_pos.is_in_check(Color::White));
    assert!(!lmp_king_pos.can_declare_win());

    // Confirm >= 7 other legal moves exist before 9d9c at ply=2 (verifying LMP would fire without the guard).
    let mut probe_king = lmp_king_pos.clone();
    let step1 = Move::from_usi("9e9d").unwrap();
    let white_wait = Move::from_usi("9i8i").unwrap();
    let step2 = Move::from_usi("9d9c").unwrap();
    assert!(MoveGenerator::generate_legal_moves(&mut probe_king).contains(&step1));
    probe_king.do_move(step1);
    assert!(MoveGenerator::generate_legal_moves(&mut probe_king).contains(&white_wait));
    probe_king.do_move(white_wait);
    let ply2_moves = MoveGenerator::generate_legal_moves(&mut probe_king);
    let king_entry_idx = ply2_moves
        .iter()
        .position(|&m| m == step2)
        .expect("9d9c must be legal at ply=2");
    assert!(
        king_entry_idx >= 7,
        "9d9c must appear past depth=2 LMP limit (7), got idx={king_entry_idx}"
    );

    let mut eng_lmp_king = SearchEngine::new(16).with_use_book(false);
    let out_lmp_king = eng_lmp_king.search_fixed_depth_outcome(&mut lmp_king_pos, 4);
    let SearchOutcome::Completed {
        score: king_score,
        best_move: Some(king_bm),
        ..
    } = out_lmp_king
    else {
        panic!("expected Completed outcome for LMP king-entry fixture, got {out_lmp_king:?}");
    };
    assert_eq!(
        king_score, 27_996,
        "late quiet king entry 9d9c at non-PV ply=2 must not be LMP-pruned"
    );
    assert_eq!(
        king_bm.from().map(|s| s.to_usi()).as_deref(),
        Some("9e"),
        "Black must advance King from 9e toward enemy zone instead of decoy 2c2d, got {}",
        king_bm.to_usi()
    );
    assert_eq!(king_bm.to().rank(), 3);

    // 4. Negative-SEE capture-with-check in qsearch at horizon (depth=2):
    // Black King on 2d steps into enemy zone (2c) -> White forced to move -> at ply=2 (qsearch),
    // Black sacrifices Rook 5f5h (SEE < 0, checking k(5i) defended by g(6i,4i)) to capture the 28th point
    // and declare win at ply=4 (qply=2) -> exact MATE_SCORE - 4 = 27_996.
    let mut q_neg_see_pos =
        Position::from_sfen("RBBGGLSS1/SS7/9/7K1/9/4R4/9/4p4/3gkg3 b 5P 1").unwrap();
    assert!(!q_neg_see_pos.is_in_check(Color::Black));
    assert!(!q_neg_see_pos.is_in_check(Color::White));
    assert!(!q_neg_see_pos.can_declare_win());

    let mut eng_q = SearchEngine::new(16).with_use_book(false);
    let out_q = eng_q.search_fixed_depth_outcome(&mut q_neg_see_pos, 2);
    let SearchOutcome::Completed {
        score: q_score,
        best_move: Some(q_bm),
        ..
    } = out_q
    else {
        panic!("expected Completed outcome for qsearch negative-SEE fixture, got {out_q:?}");
    };
    assert_eq!(
        q_score, 27_996,
        "qsearch negative-SEE checking capture supplying 28th point must score MATE_SCORE - 4"
    );
    assert_eq!(q_bm.from().map(|s| s.to_usi()).as_deref(), Some("2d"));
    assert!(
        q_bm.to().is_promoted_zone(Color::Black),
        "Black must step King into enemy zone to unlock negative-SEE qsearch declaration win, got {}",
        q_bm.to_usi()
    );
}

#[test]
fn dfpn_flat_table_exact_pv_anti_false_mate_and_reuse() {
    use tabula_shogi::search::{DfpnSolver, SearchEvent, SearchOutcome, TimeControl};
    use tabula_shogi::types::Move;

    fn verify_pv_reaches_checkmate(label: &str, pos: &Position, pv: &[Move]) {
        assert!(!pv.is_empty(), "{label}: PV must be non-empty");
        assert_eq!(
            pv.len() % 2,
            1,
            "{label}: mating PV length must be odd, got {}: {:?}",
            pv.len(),
            pv.iter().map(|m| m.to_usi()).collect::<Vec<_>>()
        );
        let mut scratch = pos.clone();
        let mut seen_hashes = vec![scratch.hash];
        for (i, &mv) in pv.iter().enumerate() {
            let legal = MoveGenerator::generate_legal_moves(&mut scratch);
            assert!(
                legal.contains(&mv),
                "{label}: PV ply {i} move {} is illegal in {}",
                mv.to_usi(),
                scratch.to_sfen()
            );
            scratch.do_move(mv);
            assert!(
                !seen_hashes.contains(&scratch.hash),
                "{label}: PV contains cycle at ply {i}"
            );
            seen_hashes.push(scratch.hash);
            if i % 2 == 0 {
                assert!(
                    scratch.is_in_check(scratch.side_to_move),
                    "{label}: attacker PV ply {i} ({}) must give check",
                    mv.to_usi()
                );
            }
        }
        assert!(
            scratch.is_in_check(scratch.side_to_move)
                && MoveGenerator::generate_legal_moves(&mut scratch).is_empty(),
            "{label}: PV end must be genuine checkmate (0 legal evasions)"
        );
    }

    let mut solver = DfpnSolver::new(100_000);
    assert!(
        (8 * 1024 * 1024..=16 * 1024 * 1024).contains(&solver.table_bytes()),
        "flat table must stay within 8–16 MiB"
    );

    // 1. 1-ply mate: exact ply length 1 and single-move PV.
    let mut mate1 = Position::from_sfen(SFEN_MATE_1PLY).unwrap();
    let before1 = mate1.to_sfen();
    let res1 = solver.solve_full(&mut mate1, None, None);
    assert_eq!(mate1.to_sfen(), before1);
    assert!(res1.is_mate && !res1.aborted);
    assert_eq!(res1.mate_plies, 1);
    assert_eq!(
        res1.pv.iter().map(|m| m.to_usi()).collect::<Vec<_>>(),
        vec!["G*5b"]
    );
    verify_pv_reaches_checkmate("1-ply mate", &mate1, &res1.pv);

    // 2. 3-ply mate: exact ply length 3 and cycle-safe full PV.
    let mut mate3 = Position::from_sfen(SFEN_MATE_3PLY).unwrap();
    let before3 = mate3.to_sfen();
    let res3 = solver.solve_full(&mut mate3, None, None);
    assert_eq!(mate3.to_sfen(), before3);
    assert!(res3.is_mate && !res3.aborted);
    assert_eq!(res3.mate_plies, 3);
    assert_eq!(res3.pv.len(), 3);
    verify_pv_reaches_checkmate("3-ply mate", &mate3, &res3.pv);

    // 3. Timed SearchEngine emits exact MateFound { plies: 3, pv } and score 27_997.
    let mut engine = SearchEngine::new(4).with_use_book(false);
    let mut mate_events = Vec::new();
    let out3 = engine.search_with_events(
        &mut mate3,
        &TimeControl {
            byoyomi: Some(1_000),
            ..Default::default()
        },
        std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false)),
        |ev| {
            if let SearchEvent::MateFound {
                best_move,
                plies,
                pv,
            } = ev
            {
                mate_events.push((best_move, plies, pv));
            }
        },
    );
    assert_eq!(
        out3,
        SearchOutcome::MateProven {
            score: 27_997,
            best_move: res3.best_move
        }
    );
    assert_eq!(mate_events.len(), 1);
    assert_eq!(mate_events[0].1, 3);
    verify_pv_reaches_checkmate("SearchEngine 3-ply mate", &mate3, &mate_events[0].2);

    // 4. Pawn-drop mate prohibition (打ち歩詰め): must NOT report false checkmate.
    let mut uchifuzume = Position::from_sfen(SFEN_UCHIFUZUME).unwrap();
    assert!(!uchifuzume.is_in_check(tabula_shogi::Color::White));
    assert!(
        !MoveGenerator::generate_legal_moves(&mut uchifuzume)
            .contains(&Move::from_usi("P*5b").unwrap()),
        "fixture must forbid P*5b as uchifuzume"
    );
    // Explicitly verify every remaining legal check leaves >= 1 legal evasion (no hidden mate).
    for ck in MoveGenerator::generate_checks(&mut uchifuzume) {
        uchifuzume.do_move(ck);
        let evasions = MoveGenerator::generate_legal_moves(&mut uchifuzume);
        uchifuzume.undo_move();
        assert!(
            !evasions.is_empty(),
            "uchifuzume fixture check {} unexpectedly left 0 evasions",
            ck.to_usi()
        );
    }
    let res_uchi = solver.solve_full(&mut uchifuzume, None, None);
    assert!(
        !res_uchi.is_mate && res_uchi.best_move.is_none(),
        "df-pn must reject uchifuzume (got {res_uchi:?})"
    );

    // 5. Pawn-drop mate forbidden, but non-pawn drop mate (S*5b) IS legal and proven without P*5b.
    let mut uchi_with_silver = Position::from_sfen(SFEN_UCHIFUZUME_WITH_SILVER).unwrap();
    let res_silver = solver.solve_full(&mut uchi_with_silver, None, None);
    assert!(res_silver.is_mate);
    assert_eq!(res_silver.mate_plies, 1);
    assert_eq!(
        res_silver.best_move.map(|m| m.to_usi()).as_deref(),
        Some("S*5b")
    );
    verify_pv_reaches_checkmate(
        "S*5b bypassing uchifuzume",
        &uchi_with_silver,
        &res_silver.pv,
    );

    // 6. Push-pawn mate (突き歩詰め) IS legal and MUST be proven.
    let mut tsukifuzume = Position::from_sfen(SFEN_TSUKIFUZUME).unwrap();
    let res_tsuki = solver.solve_full(&mut tsukifuzume, None, None);
    assert!(res_tsuki.is_mate, "push-pawn mate must be proven");
    assert_eq!(res_tsuki.mate_plies, 1);
    verify_pv_reaches_checkmate("push-pawn mate", &tsukifuzume, &res_tsuki.pv);

    // 7. 4-fold / perpetual-check repetition: root primed with 3 prior occurrences -> no mate.
    let mut rep_root = Position::from_sfen(SFEN_MATE_1PLY).unwrap();
    let h = rep_root.hash;
    rep_root.hash_history.push(h);
    rep_root.hash_history.push(h);
    rep_root.hash_history.push(h);
    assert!(rep_root.repetition_count() >= 4);
    let res_rep_root = solver.solve_full(&mut rep_root, None, None);
    assert!(
        !res_rep_root.is_mate && res_rep_root.best_move.is_none(),
        "4-fold repetition at root must not report checkmate"
    );

    // 8. Perpetual-check loop where the ONLY check leads to 4-fold repetition -> no mate.
    let mut perp = Position::from_sfen("3lkl3/9/4G4/9/9/9/9/9/4K4 b - 1").unwrap();
    let legal_perp = MoveGenerator::generate_legal_moves(&mut perp);
    let check_mv = Move::from_usi("5c5b").unwrap();
    assert!(legal_perp.contains(&check_mv));
    perp.do_move(check_mv);
    let perp_check_hash = perp.hash;
    perp.undo_move();
    // Prime prior history so playing 5c5b reaches the 4th occurrence (forfeit perpetual check).
    perp.hash_history.push(perp_check_hash);
    perp.hash_history.push(perp_check_hash);
    perp.hash_history.push(perp_check_hash);
    let res_perp = solver.solve_full(&mut perp, None, None);
    assert!(
        !res_perp.is_mate && res_perp.best_move.is_none(),
        "perpetual check leading to 4-fold repetition must not report checkmate (got {res_perp:?})"
    );

    // 8b. Un-primed multi-ply perpetual-check loop inside the proof tree (rook chases king in
    //     cycles with fresh hash_history): must terminate cleanly and report no mate.
    let mut unprimed_loop = Position::from_sfen("4k4/9/9/9/4R4/9/9/9/4K4 b - 1").unwrap();
    assert_eq!(unprimed_loop.hash_history.len(), 1);
    assert!(!MoveGenerator::generate_checks(&mut unprimed_loop).is_empty());
    let mut loop_solver = DfpnSolver::new(20_000);
    let res_loop = loop_solver.solve_full(&mut unprimed_loop, None, None);
    assert!(
        !res_loop.is_mate && res_loop.best_move.is_none(),
        "un-primed perpetual-check loop must not report checkmate (got {res_loop:?})"
    );
    // Verify the same solver stays clean right after the loop search.
    let res_loop_follow = loop_solver.solve_full(&mut mate3, None, None);
    assert!(res_loop_follow.is_mate);
    assert_eq!(res_loop_follow.mate_plies, 3);
    verify_pv_reaches_checkmate(
        "3-ply mate after perpetual loop",
        &mate3,
        &res_loop_follow.pv,
    );

    // 9. Explicit clear() + consecutive reuse of the same flat table still solves 3-ply mate cleanly
    //    and rejects startpos without stale entries.
    solver.clear();
    let res3_after_clear = solver.solve_full(&mut mate3, None, None);
    assert!(res3_after_clear.is_mate);
    assert_eq!(res3_after_clear.mate_plies, 3);
    verify_pv_reaches_checkmate("3-ply mate after clear", &mate3, &res3_after_clear.pv);

    let mut start = Position::startpos();
    let res_start = solver.solve_full(&mut start, None, None);
    assert!(!res_start.is_mate && res_start.best_move.is_none());

    // 10. SearchEngine clear() clears its reused df-pn solver safely across consecutive calls.
    engine.clear();
    let out_uchi = engine.search_with_events(
        &mut uchifuzume,
        &TimeControl {
            byoyomi: Some(1_000),
            ..Default::default()
        },
        std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false)),
        |ev| {
            assert!(
                !matches!(ev, SearchEvent::MateFound { .. }),
                "SearchEngine must never emit MateFound on uchifuzume"
            );
        },
    );
    assert!(
        !matches!(out_uchi, SearchOutcome::MateProven { .. }),
        "SearchEngine must not return MateProven on uchifuzume"
    );
}
