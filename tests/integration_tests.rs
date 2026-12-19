mod common;

#[cfg(test)]
mod tests {
    use super::common::TestTempDir;
    use tabula_shogi::types::{Color, Move, PieceType, Square};
    use tabula_shogi::{MoveGenerator, Position};

    #[test]
    fn test_startpos_legal_moves() {
        let mut pos = Position::startpos();
        let moves = MoveGenerator::generate_legal_moves(&mut pos);
        // 将棋の平手初期局面における合法手は30手
        assert_eq!(moves.len(), 30);
    }

    #[test]
    fn test_do_undo_move() {
        let mut pos = Position::startpos();
        let initial_hash = pos.hash;
        let mv = Move::from_usi("7g7f").expect("Valid USI move 7g7f");

        pos.do_move(mv);
        assert_eq!(pos.side_to_move, Color::White);
        assert_ne!(pos.hash, initial_hash);
        assert_eq!(pos.ply, 2);

        pos.undo_move();
        assert_eq!(pos.side_to_move, Color::Black);
        assert_eq!(pos.hash, initial_hash);
        assert_eq!(pos.ply, 1);
    }

    #[test]
    fn test_nifu_prohibition() {
        // 5筋に既に先手の歩がある状態で、5筋に歩を打つ手は非合法
        let mut pos = Position::startpos();
        // 持ち駒に歩を1枚追加
        let pawn_idx = PieceType::Pawn.hand_index().expect("Pawn has hand index");
        pos.hand[Color::Black.index()][pawn_idx] = 1;
        let moves = MoveGenerator::generate_legal_moves(&mut pos);

        // 5筋への歩打ちは存在しないはず（5gに歩があるため）
        for mv in moves {
            if mv.is_drop() && mv.drop_piece() == Some(PieceType::Pawn) {
                assert_ne!(
                    mv.to().file(),
                    Square::from_usi("5e").expect("Valid square 5e").file()
                );
            }
        }
    }

    #[test]
    fn test_check_evasion() {
        // 先手玉に王手がかかっている局面
        // 相手の飛車が先手玉の直前にいる局面など
        let sfen = "4k4/9/9/9/9/9/9/4r4/4K4 b - 1";
        let mut pos = Position::from_sfen(sfen).expect("Valid test SFEN");
        assert!(pos.is_in_check(Color::Black));

        let moves = MoveGenerator::generate_legal_moves(&mut pos);
        for mv in moves {
            pos.do_move(mv);
            assert!(
                !pos.is_in_check(Color::Black),
                "Escape move must not leave king in check: {:?}",
                mv
            );
            pos.undo_move();
        }
    }

    #[test]
    fn test_uchifudzume_prohibition() {
        // 後手玉が1a(file=0, rank=0)
        // 2a(file=1, rank=0)に金、3a(file=2, rank=0)に金（これで2aの金が紐付きになる）
        // 1c(file=0, rank=2)に香（1bを取れないようにする）
        // 1bに歩を打つと完全な詰みとなる
        let sfen = "6GGk/9/8L/9/9/9/9/9/4K4 b P 1";
        let mut pos = Position::from_sfen(sfen).expect("Valid uchifudzume SFEN");

        let moves = MoveGenerator::generate_legal_moves(&mut pos);
        for mv in moves {
            if mv.is_drop() && mv.drop_piece() == Some(PieceType::Pawn) {
                assert_ne!(
                    mv.to(),
                    Square::from_usi("1b").expect("Valid square 1b"),
                    "P*1b must be prohibited by uchifudzume rule"
                );
            }
        }
    }

    #[test]
    fn test_usi_parser() {
        use tabula_shogi::usi::UsiCommand;

        let cmd = UsiCommand::parse("position startpos moves 7g7f 3c3d");
        match cmd {
            UsiCommand::Position { sfen, moves } => {
                assert!(sfen.is_none());
                assert_eq!(moves.len(), 2);
                assert_eq!(moves[0], Move::from_usi("7g7f").expect("Valid move 7g7f"));
                assert_eq!(moves[1], Move::from_usi("3c3d").expect("Valid move 3c3d"));
            }
            _ => panic!("Expected Position command"),
        }

        let cmd_go = UsiCommand::parse("go btime 10000 wtime 12000 byoyomi 5000");
        match cmd_go {
            UsiCommand::Go(tc) => {
                assert_eq!(tc.btime, Some(10000));
                assert_eq!(tc.wtime, Some(12000));
                assert_eq!(tc.byoyomi, Some(5000));
            }
            _ => panic!("Expected Go command"),
        }
    }

    #[test]
    fn test_search_finds_bestmove() {
        use std::sync::Arc;
        use std::sync::atomic::AtomicBool;
        use tabula_shogi::search::{SearchEngine, TimeControl};

        // 定跡ツリーに存在しない手（例: ▲3六歩 3g3f）を適用して定跡を外す
        let mut pos = Position::startpos();
        let non_book_move = Move::from_usi("3g3f").expect("Valid move 3g3f");
        pos.do_move(non_book_move);

        let mut engine = SearchEngine::new(4);
        let tc = TimeControl {
            byoyomi: Some(100), // 100ms
            ..Default::default()
        };
        let stop_flag = Arc::new(AtomicBool::new(false));
        let best_move = engine.search(&mut pos, &tc, stop_flag);

        assert!(
            best_move.is_some(),
            "Search should find a legal move from non-book position"
        );
        let bm = best_move.expect("Search should return a move");
        let legal_moves = MoveGenerator::generate_legal_moves(&mut pos);
        assert!(
            legal_moves.contains(&bm),
            "Returned move must be legal: {:?}",
            bm
        );
        // 定跡の即時応答ではなく、実際にαβ探索木を走査したことを検証
        assert!(
            engine.nodes() > 0,
            "Engine must have searched nodes via alpha-beta (nodes: {})",
            engine.nodes()
        );
    }

    #[test]
    fn test_repetition() {
        let mut pos = Position::startpos();
        assert_eq!(pos.repetition_count(), 1);

        // 飛車を行ったり来たり動かす
        // 1. 2h3h, 2. 8b7b, 3. 3h2h, 4. 7b8b (これで初期配置に戻る)
        let m1 = Move::from_usi("2h3h").expect("Valid move 2h3h");
        let m2 = Move::from_usi("8b7b").expect("Valid move 8b7b");
        let m3 = Move::from_usi("3h2h").expect("Valid move 3h2h");
        let m4 = Move::from_usi("7b8b").expect("Valid move 7b8b");

        for _ in 0..3 {
            pos.do_move(m1);
            pos.do_move(m2);
            pos.do_move(m3);
            pos.do_move(m4);
        }

        // 3周繰り返したので初期局面のハッシュは 1 + 3 = 4 回出現（千日手）
        assert_eq!(pos.repetition_count(), 4);
    }

    #[test]
    fn test_opening_book() {
        use tabula_shogi::book::OpeningBook;

        let mut pos = Position::startpos();
        // 初手は定跡手 7g7f
        let m1 = OpeningBook::probe(&pos);
        assert_eq!(m1, Some(Move::from_usi("7g7f").expect("Valid move 7g7f")));

        // 7g7f を指す
        pos.do_move(m1.expect("m1 should be Some"));
        // 2手目 (後手) は定跡手 3c3d
        let m2 = OpeningBook::probe(&pos);
        assert_eq!(m2, Some(Move::from_usi("3c3d").expect("Valid move 3c3d")));
    }

    #[test]
    fn test_bug_reported_position() {
        use tabula_shogi::book::OpeningBook;

        // ユーザーから報告されたエラー局面:
        // 1. 7g7f, 2. 8c8d, 3. 2g2f, 4. 8d8e, 5. 6i7h, 6. 4a3b
        let moves_str = ["7g7f", "8c8d", "2g2f", "8d8e", "6i7h", "4a3b"];
        let mut pos = Position::startpos();
        for m_str in moves_str {
            let m = Move::from_usi(m_str).expect("Valid test move sequence");
            pos.do_move(m);
        }

        // 7手目の定跡手
        let next_move = OpeningBook::probe(&pos);
        assert!(next_move.is_some());
        let mv = next_move.expect("Opening book should have move");

        // 2e2d ではなく 2f2e でなければならない！
        assert_eq!(mv, Move::from_usi("2f2e").expect("Valid move 2f2e"));

        // 現在の局面で合法手であることを検証
        let legal_moves = MoveGenerator::generate_legal_moves(&mut pos);
        assert!(
            legal_moves.contains(&mv),
            "Book move must be strictly legal"
        );
    }

    #[test]
    fn test_dfpn_1_ply_mate() {
        use tabula_shogi::search::DfpnSolver;

        let sfen = "4k4/3p1p3/4G4/9/9/9/9/9/4K4 b G 1";
        let mut pos = Position::from_sfen(sfen).expect("Valid 1-ply mate SFEN");

        let mut solver = DfpnSolver::new(10000);
        let (is_mate, mate_move) = solver.solve(&mut pos);

        assert!(is_mate, "df-pn should detect 1-ply mate");
        assert_eq!(
            mate_move,
            Some(Move::from_usi("G*5b").expect("Valid drop move G*5b"))
        );
    }

    #[test]
    fn test_dfpn_3_ply_mate() {
        use tabula_shogi::search::DfpnSolver;

        let sfen = "8k/9/6Gpp/9/9/9/9/9/4K4 b GS 1";
        let mut pos = Position::from_sfen(sfen).expect("Valid 3-ply mate SFEN");

        let mut solver = DfpnSolver::new(20000);
        let (is_mate, mate_move) = solver.solve(&mut pos);

        assert!(is_mate, "df-pn should detect mate");
        assert!(mate_move.is_some(), "df-pn should return a mating move");
    }

    #[test]
    fn test_see_bad_capture_negative() {
        use tabula_shogi::search::SEE;
        // 設計レビュー 13.2 局面:
        // SFEN: k8/9/4g4/4p4/4R4/9/9/9/8K b - 1
        // 5eの飛車で5dの歩を取ると、5cの金で取り返されて大損する
        let sfen = "k8/9/4g4/4p4/4R4/9/9/9/8K b - 1";
        let pos = Position::from_sfen(sfen).expect("Valid SEE test SFEN");
        let mv = Move::from_usi("5e5d").expect("Valid move 5e5d");
        let val = SEE::evaluate(&pos, mv);
        assert!(
            val < 0,
            "SEE for taking a protected pawn with a rook must be negative, got: {}",
            val
        );
    }

    #[test]
    fn test_evasions_filter_uchifudzume() {
        // 設計レビュー 13.3 局面:
        // 王手回避として打つ歩が相手玉への打ち歩詰めになる場合、王手回避手としても非合法
        let sfen = "4k4/K4r3/3GN1B2/9/9/9/9/9/9 b P 1";
        let mut pos = Position::from_sfen(sfen).expect("Valid evasions test SFEN");
        let evasions = MoveGenerator::generate_evasions(&mut pos);
        let illegal_drop = Move::from_usi("P*5b").expect("Valid drop move P*5b");
        assert!(
            !evasions.contains(&illegal_drop),
            "Evasions must not contain an uchifudzume pawn drop!"
        );
    }

    #[test]
    fn test_hce_evaluation_breakdown() {
        use tabula_shogi::eval::Evaluator;
        let pos = Position::startpos();
        let breakdown = Evaluator::evaluate_detailed(&pos);
        // 初期局面は左右対称なので駒得・PST・囲いなどは先後同等で0、手番ボーナス25点のみ
        assert_eq!(breakdown.material_board, 0);
        assert_eq!(breakdown.material_hand, 0);
        assert_eq!(breakdown.piece_square, 0);
        assert_eq!(breakdown.tempo, 25);
        assert_eq!(breakdown.total, Evaluator::evaluate(&pos));
    }

    #[test]
    fn test_hce_hanging_piece_penalty() {
        use tabula_shogi::eval::Evaluator;
        // 先手の飛車が5五で相手の金(5四)に直接睨まれ、味方の利き（紐）が一切ない浮き駒の局面
        // 先手飛車 5e, 後手金 5d (5eに利いている), 先手玉 9i, 後手玉 1a
        let sfen_hanging = "k8/9/9/4g4/4R4/9/9/9/8K b - 1";
        let pos_hanging = Position::from_sfen(sfen_hanging).expect("Valid hanging piece test SFEN");
        let bd_hanging = Evaluator::evaluate_detailed(&pos_hanging);

        // 浮き駒ペナルティが入るため coordination がマイナスになる
        assert!(
            bd_hanging.coordination < 0,
            "Hanging rook under attack should receive a coordination penalty, got: {}",
            bd_hanging.coordination
        );
    }

    #[test]
    fn test_kif_book_parsing_and_branching() {
        use tabula_shogi::book::KifBook;

        let kif_sample = r#"
手合割：平手
先手：Sente
後手：Gote

手数----指手---------消費時間--
   1 ７六歩(77)   ( 0:01/00:00:01)
   2 ３四歩(33)   ( 0:01/00:00:01)
   3 ２六歩(27)   ( 0:01/00:00:01)
   4 ８四歩(83)   ( 0:01/00:00:01)
まで4手で中断

変化：2手
   2 ８四歩(83)   ( 0:01/00:00:01)
   3 ６八銀(79)   ( 0:01/00:00:01)
まで3手で中断
"#;

        let book = KifBook::from_kif_string(kif_sample).expect("Valid KIF parse");
        let mut pos = Position::startpos();

        // 初期局面: 7g7f
        let m1 = book.probe_best(&pos);
        assert_eq!(m1, Some(Move::from_usi("7g7f").unwrap()));

        // 1手進める
        pos.do_move(m1.unwrap());

        // 2手目の候補手: 本線 3c3d と 変化 8c8d の2つが登録されていること
        let moves = book.probe_moves(&pos).expect("Should have moves at ply 1");
        assert_eq!(moves.len(), 2);
        let move_strings: Vec<String> = moves.iter().map(|(m, _)| m.to_usi()).collect();
        assert!(move_strings.contains(&"3c3d".to_string()));
        assert!(move_strings.contains(&"8c8d".to_string()));
    }

    #[test]
    fn test_real_openings_kif_file() {
        use tabula_shogi::book::KifBook;
        let book =
            KifBook::load_from_file("book/openings.kif").expect("Must parse real openings.kif");
        assert!(!book.book_moves.is_empty(), "Book should have moves");
        // 全9戦型（横歩取り、角換わり、四間飛車、三間飛車、中飛車、矢倉、相掛かり、等）から多数の局面が登録されていること
        assert!(
            book.book_moves.len() >= 50,
            "Expected at least 50 positions, got {}",
            book.book_moves.len()
        );

        // 初期局面で 7g7f, 2g2f, 5g5f (先手中飛車) の3手が登録されていること
        let startpos = Position::startpos();
        let moves = book
            .probe_moves(&startpos)
            .expect("Must have moves for startpos");
        assert_eq!(
            moves.len(),
            3,
            "Startpos should have 3 book moves (7g7f, 2g2f, 5g5f)"
        );
        assert_eq!(
            book.probe_best(&startpos),
            Some(Move::from_usi("7g7f").unwrap())
        );
    }

    #[test]
    fn test_usi_halfkp_options_and_switching() {
        use tabula_shogi::UsiHandler;
        use tabula_shogi::usi::UsiCommand;

        let mut handler = UsiHandler::new();
        // 初期状態の確認
        assert!(matches!(
            handler.eval_mode(),
            tabula_shogi::eval::EvalMode::Hce | tabula_shogi::eval::EvalMode::HalfKP(_)
        ));

        // SetOption eval_type HalfKP
        handler.process_command(UsiCommand::SetOption {
            name: "eval_type".to_string(),
            value: "HalfKP".to_string(),
        });
        assert!(matches!(
            handler.eval_mode(),
            tabula_shogi::eval::EvalMode::HalfKP(_)
        ));

        // SetOption eval_type HCE
        handler.process_command(UsiCommand::SetOption {
            name: "eval_type".to_string(),
            value: "HCE".to_string(),
        });
        assert!(matches!(
            handler.eval_mode(),
            tabula_shogi::eval::EvalMode::Hce
        ));

        // SetOption eval_type NNUE
        handler.process_command(UsiCommand::SetOption {
            name: "eval_type".to_string(),
            value: "NNUE".to_string(),
        });
        assert!(matches!(
            handler.eval_mode(),
            tabula_shogi::eval::EvalMode::Nnue(_)
        ));
    }

    #[test]
    fn test_usi_halfkp_search_e2e() {
        use tabula_shogi::UsiHandler;
        use tabula_shogi::search::TimeControl;
        use tabula_shogi::usi::UsiCommand;

        let mut handler = UsiHandler::new();

        // 1. HalfKP モードへ明示的に切り替え
        handler.process_command(UsiCommand::SetOption {
            name: "eval_type".to_string(),
            value: "HalfKP".to_string(),
        });
        assert!(matches!(
            handler.eval_mode(),
            tabula_shogi::eval::EvalMode::HalfKP(_)
        ));

        // 2. 対局準備コマンド群の送信
        handler.process_command(UsiCommand::UsiNewGame);
        handler.process_command(UsiCommand::Position {
            sfen: None,
            moves: vec![],
        });

        // 3. 探索コマンドの送信 (秒読み 150ms で実際の HalfKP 探索を実行)
        handler.process_command(UsiCommand::Go(TimeControl {
            byoyomi: Some(150),
            ..Default::default()
        }));

        // 探索スレッドが完了するのを待機
        std::thread::sleep(std::time::Duration::from_millis(300));

        // 4. 正常終了コマンドの送信
        assert!(!handler.process_command(UsiCommand::Quit));
    }

    #[test]
    fn test_see_capture_promotion_value() {
        use tabula_shogi::search::see::{PROMOTION_SEE_VALUE, SEE};
        // 5四の歩が 5三の金(成る位置) を取る手
        // SFEN: k8/9/4g4/4P4/9/9/9/9/8K b - 1
        let sfen = "k8/9/4g4/4P4/9/9/9/9/8K b - 1";
        let pos = Position::from_sfen(sfen).expect("Valid test SFEN");

        let mv_promote = Move::from_usi("5d5c+").expect("Valid move 5d5c+");
        let mv_unpromote = Move::from_usi("5d5c").expect("Valid move 5d5c");

        let val_promote = SEE::evaluate(&pos, mv_promote);
        let val_unpromote = SEE::evaluate(&pos, mv_unpromote);

        assert_eq!(
            val_promote - val_unpromote,
            PROMOTION_SEE_VALUE,
            "Capture with promotion must include PROMOTION_SEE_VALUE in SEE evaluation"
        );
        assert!(val_promote > 0);

        // 非捕獲成り（空きマスへの成り）には固定ボーナスを付与しない (0)
        let quiet_promo_pos =
            Position::from_sfen("k8/9/9/4P4/9/9/9/9/8K b - 1").expect("Valid test SFEN");
        assert_eq!(SEE::evaluate(&quiet_promo_pos, mv_promote), 0);
    }

    #[test]
    fn test_usi_eval_type_respects_custom_halfkp_file() {
        use tabula_shogi::eval::HalfKPEvaluator;
        use tabula_shogi::usi::UsiCommand;
        use tabula_shogi::usi::protocol::UsiHandler;

        let temp_dir = std::env::temp_dir();
        let custom_model_path = temp_dir
            .join(format!("test_custom_halfkp_{}.bin", std::process::id()))
            .to_string_lossy()
            .to_string();

        let mut custom_eval = HalfKPEvaluator::new();
        custom_eval.output_bias = 777;
        custom_eval
            .save_to_file(&custom_model_path)
            .expect("Save custom model");

        let mut handler = UsiHandler::new();

        // 1. halfkp_file オプションでカスタムパスを設定
        handler.process_command(UsiCommand::SetOption {
            name: "halfkp_file".to_string(),
            value: custom_model_path.clone(),
        });

        // 2. 一度 HCE に切り替え
        handler.process_command(UsiCommand::SetOption {
            name: "eval_type".to_string(),
            value: "HCE".to_string(),
        });

        // 3. 再度 eval_type: halfkp に切り替え (ここで custom_model_path が使われるべき)
        handler.process_command(UsiCommand::SetOption {
            name: "eval_type".to_string(),
            value: "halfkp".to_string(),
        });

        // 4. 正しくカスタムモデルがロードされているか検証
        if let tabula_shogi::eval::EvalMode::HalfKP(loaded_eval) = handler.eval_mode() {
            assert_eq!(
                loaded_eval.output_bias, 777,
                "Should load custom model weights"
            );
        } else {
            panic!("EvalMode should be HalfKP");
        }

        let _ = std::fs::remove_file(&custom_model_path);
        let _ = std::fs::remove_file(format!("{custom_model_path}.bak"));
    }

    #[test]
    fn test_usi_rejects_legacy_halfkp_without_changing_mode() {
        use tabula_shogi::usi::UsiCommand;
        use tabula_shogi::usi::protocol::UsiHandler;

        let legacy_path = std::env::temp_dir()
            .join(format!("test_legacy_halfkp_{}.bin", std::process::id()))
            .to_string_lossy()
            .to_string();
        std::fs::write(&legacy_path, b"TABU_HKP").expect("write legacy model fixture");

        let mut handler = UsiHandler::new();
        handler.process_command(UsiCommand::SetOption {
            name: "eval_type".to_string(),
            value: "HCE".to_string(),
        });
        handler.process_command(UsiCommand::SetOption {
            name: "halfkp_file".to_string(),
            value: legacy_path.clone(),
        });
        handler.process_command(UsiCommand::SetOption {
            name: "eval_type".to_string(),
            value: "HalfKP".to_string(),
        });

        assert!(
            matches!(handler.eval_mode(), tabula_shogi::eval::EvalMode::Hce),
            "invalid legacy model must not be replaced with a fresh HalfKP evaluator"
        );
        let _ = std::fs::remove_file(legacy_path);
    }

    #[test]
    fn test_usi_rejects_corrupt_nnue_without_changing_mode() {
        use tabula_shogi::usi::UsiCommand;
        use tabula_shogi::usi::protocol::UsiHandler;

        let corrupt_path = std::env::temp_dir()
            .join(format!("test_corrupt_nnue_{}.bin", std::process::id()))
            .to_string_lossy()
            .to_string();
        std::fs::write(&corrupt_path, b"CORRUPT_NNUE").expect("write corrupt nnue fixture");

        let mut handler = UsiHandler::new();
        handler.process_command(UsiCommand::SetOption {
            name: "eval_type".to_string(),
            value: "HCE".to_string(),
        });
        handler.process_command(UsiCommand::SetOption {
            name: "nnue_file".to_string(),
            value: corrupt_path.clone(),
        });
        handler.process_command(UsiCommand::SetOption {
            name: "eval_type".to_string(),
            value: "NNUE".to_string(),
        });

        assert!(
            matches!(handler.eval_mode(), tabula_shogi::eval::EvalMode::Hce),
            "corrupt NNUE model must fail closed instead of silently switching to fresh NNUE weights"
        );
        let _ = std::fs::remove_file(corrupt_path);
    }

    #[test]
    fn test_usi_parser_nodes_depth_and_ownbook() {
        use tabula_shogi::search::TimeControl;
        use tabula_shogi::usi::UsiCommand;

        match UsiCommand::parse("go nodes 100000") {
            UsiCommand::Go(tc) => {
                assert_eq!(tc.nodes, Some(100_000));
                assert_eq!(tc.depth, None);
                assert!(!tc.infinite);
            }
            other => panic!("Expected Go command, got {:?}", other),
        }

        match UsiCommand::parse("go depth 6") {
            UsiCommand::Go(tc) => {
                assert_eq!(tc.depth, Some(6));
                assert_eq!(tc.nodes, None);
                assert!(!tc.infinite);
            }
            other => panic!("Expected Go command, got {:?}", other),
        }

        match UsiCommand::parse("go depth 300 nodes 500 btime 1000 wtime 2000 binc 100 winc 100") {
            UsiCommand::Go(tc) => {
                assert_eq!(tc.depth, Some(u8::MAX));
                assert_eq!(tc.nodes, Some(500));
                assert_eq!(tc.btime, Some(1000));
                assert_eq!(tc.wtime, Some(2000));
                assert_eq!(tc.binc, Some(100));
                assert_eq!(tc.winc, Some(100));
            }
            other => panic!("Expected Go command, got {:?}", other),
        }

        // movetime is intentionally unsupported (byoyomi is used for fixed per-move time)
        match UsiCommand::parse("go movetime 1000") {
            UsiCommand::Go(tc) => {
                assert_eq!(tc, TimeControl::default());
            }
            other => panic!("Expected Go command, got {:?}", other),
        }

        assert_eq!(
            UsiCommand::parse("setoption name OwnBook value false"),
            UsiCommand::SetOption {
                name: "OwnBook".to_string(),
                value: "false".to_string(),
            }
        );
    }

    #[test]
    fn test_usi_handler_ownbook_persists_across_hash_resize() {
        use tabula_shogi::UsiHandler;
        use tabula_shogi::usi::UsiCommand;

        let mut handler = UsiHandler::new();
        assert!(handler.use_book(), "OwnBook default must be true");

        handler.process_command(UsiCommand::SetOption {
            name: "ownbook".to_string(),
            value: "FALSE".to_string(),
        });
        assert!(!handler.use_book());

        // USI_Hash 変更による SearchEngine 再生成後も OwnBook=false が維持される
        handler.process_command(UsiCommand::SetOption {
            name: "USI_Hash".to_string(),
            value: "16".to_string(),
        });
        assert!(
            !handler.use_book(),
            "OwnBook=false must persist across USI_Hash engine recreation"
        );

        // 不正値では現在値が変化しない
        handler.process_command(UsiCommand::SetOption {
            name: "OwnBook".to_string(),
            value: "maybe".to_string(),
        });
        assert!(!handler.use_book());

        handler.process_command(UsiCommand::SetOption {
            name: "OWNBOOK".to_string(),
            value: "True".to_string(),
        });
        assert!(handler.use_book());
    }

    #[test]
    fn test_usi_binary_pipe_protocol_ownbook_nodes_depth_and_flush() {
        use std::io::{BufRead, BufReader, Write};
        use std::process::{Child, ChildStdin, Command, Stdio};
        use std::sync::mpsc::{self, Receiver};
        use std::time::{Duration, Instant};

        struct UsiProcessGuard {
            child: Child,
            stdin: Option<ChildStdin>,
            rx: Receiver<String>,
        }

        impl UsiProcessGuard {
            fn spawn() -> Self {
                let mut child = Command::new(env!("CARGO_BIN_EXE_tabula-shogi"))
                    .stdin(Stdio::piped())
                    .stdout(Stdio::piped())
                    .stderr(Stdio::null())
                    .spawn()
                    .expect("failed to spawn tabula-shogi binary");
                let stdin = child.stdin.take().expect("child stdin must be piped");
                let stdout = child.stdout.take().expect("child stdout must be piped");
                let (tx, rx) = mpsc::channel();
                std::thread::spawn(move || {
                    let reader = BufReader::new(stdout);
                    for line in reader.lines().map_while(Result::ok) {
                        if tx.send(line).is_err() {
                            break;
                        }
                    }
                });
                Self {
                    child,
                    stdin: Some(stdin),
                    rx,
                }
            }

            fn send(&mut self, cmd: &str) {
                let stdin = self.stdin.as_mut().expect("stdin already closed");
                writeln!(stdin, "{cmd}").expect("failed to write USI command");
                stdin.flush().expect("failed to flush USI stdin");
            }

            fn read_until(
                &self,
                predicate: impl Fn(&str) -> bool,
                timeout: Duration,
            ) -> Vec<String> {
                let deadline = Instant::now() + timeout;
                let mut lines = Vec::new();
                loop {
                    let remaining = deadline.checked_duration_since(Instant::now()).expect(
                        "timed out waiting for USI response (possible missing stdout flush)",
                    );
                    let line = self
                        .rx
                        .recv_timeout(remaining)
                        .expect("timed out or EOF waiting for USI response");
                    let matched = predicate(&line);
                    lines.push(line);
                    if matched {
                        return lines;
                    }
                }
            }
        }

        impl Drop for UsiProcessGuard {
            fn drop(&mut self) {
                self.stdin.take();
                let _ = self.child.kill();
                let _ = self.child.wait();
            }
        }

        let timeout = Duration::from_secs(10);
        let mut proc = UsiProcessGuard::spawn();

        // 1. usi -> OwnBook オプション宣言と usiok 即時受信
        proc.send("usi");
        let usi_lines = proc.read_until(|l| l == "usiok", timeout);
        assert!(
            usi_lines
                .iter()
                .any(|l| l == "option name OwnBook type check default true"),
            "usi output must declare OwnBook option, got: {:?}",
            usi_lines
        );

        // 2. isready -> readyok 即時受信
        proc.send("isready");
        let ready_lines = proc.read_until(|l| l == "readyok", timeout);
        assert_eq!(ready_lines.last().map(String::as_str), Some("readyok"));

        // 3. 既定 (OwnBook=true) では平手初期局面で定跡手を返す GUI 互換挙動を維持
        proc.send("setoption name Eval_Type value HCE");
        proc.send("usinewgame");
        proc.send("position startpos");
        proc.send("go depth 1");
        let book_lines = proc.read_until(|l| l.starts_with("bestmove "), timeout);
        assert!(
            book_lines
                .iter()
                .any(|l| l.contains("info string book move found: 7g7f")),
            "default OwnBook=true must return opening book move on startpos, got: {:?}",
            book_lines
        );
        assert_eq!(book_lines.last().map(String::as_str), Some("bestmove 7g7f"));

        // 4. setoption name OwnBook value false の直後に USI_Hash 変更を挟んでも OwnBook=false を維持
        proc.send("setoption name ownbook value FALSE");
        proc.send("setoption name USI_Hash value 16");
        proc.send("isready");
        proc.read_until(|l| l == "readyok", timeout);

        proc.send("position startpos");
        proc.send("go depth 2");
        let depth2_lines = proc.read_until(|l| l.starts_with("bestmove "), timeout);
        assert!(
            !depth2_lines.iter().any(|l| l.contains("book move found")),
            "OwnBook=false must suppress opening book after USI_Hash resize, got: {:?}",
            depth2_lines
        );
        assert!(
            depth2_lines.iter().any(|l| l.starts_with("info depth 2 ")),
            "go depth 2 must reach depth 2, got: {:?}",
            depth2_lines
        );
        assert!(
            !depth2_lines.iter().any(|l| l.starts_with("info depth 3 ")),
            "go depth 2 must not exceed depth 2, got: {:?}",
            depth2_lines
        );
        let start_legal = MoveGenerator::generate_legal_moves(&mut Position::startpos());
        let bm_depth2 = depth2_lines
            .last()
            .unwrap()
            .strip_prefix("bestmove ")
            .unwrap();
        assert!(
            start_legal.contains(&Move::from_usi(bm_depth2).expect("valid USI move")),
            "bestmove from go depth 2 must be legal: {bm_depth2}"
        );

        fn extract_info_nodes(line: &str) -> u64 {
            line.split_whitespace()
                .skip_while(|&t| t != "nodes")
                .nth(1)
                .expect("info line must have nodes field")
                .parse()
                .expect("nodes must be integer")
        }

        // 5. go nodes 20 -> ノード上限内で合法手を返し、後続の go depth 2 へ漏洩しない
        proc.send("position startpos");
        proc.send("go nodes 20");
        let nodes_lines = proc.read_until(|l| l.starts_with("bestmove "), timeout);
        for line in &nodes_lines {
            if line.starts_with("info depth ") {
                let nodes_val = extract_info_nodes(line);
                assert!(
                    nodes_val <= 20,
                    "go nodes 20 must not report nodes > 20, got {nodes_val}"
                );
            }
        }
        let bm_nodes = nodes_lines
            .last()
            .unwrap()
            .strip_prefix("bestmove ")
            .unwrap();
        assert!(
            start_legal.contains(&Move::from_usi(bm_nodes).expect("valid USI move")),
            "bestmove from go nodes 20 must be legal: {bm_nodes}"
        );

        proc.send("position startpos");
        proc.send("go depth 2");
        let post_nodes_lines = proc.read_until(|l| l.starts_with("bestmove "), timeout);
        let depth2_info = post_nodes_lines
            .iter()
            .find(|l| l.starts_with("info depth 2 "))
            .expect("follow-up go depth 2 must reach depth 2 without leaked node cap");
        let post_nodes_val = extract_info_nodes(depth2_info);
        assert!(
            post_nodes_val > 20,
            "follow-up go depth 2 must search beyond prior 20-node limit (got {post_nodes_val})"
        );

        // 6. Threads > 1 でも go depth 1 が上限超過せず完了し、go nodes も厳密に予算内で完了する
        proc.send("setoption name Threads value 2");
        proc.send("isready");
        proc.read_until(|l| l == "readyok", timeout);
        proc.send("position startpos");
        proc.send("go depth 1");
        let threaded_lines = proc.read_until(|l| l.starts_with("bestmove "), timeout);
        assert!(
            threaded_lines
                .iter()
                .any(|l| l.starts_with("info depth 1 ")),
            "Threads=2 go depth 1 must complete depth 1, got: {:?}",
            threaded_lines
        );
        assert!(
            !threaded_lines
                .iter()
                .any(|l| l.starts_with("info depth 2 ")),
            "Threads=2 go depth 1 must not exceed depth 1, got: {:?}",
            threaded_lines
        );

        proc.send("position startpos");
        proc.send("go nodes 20");
        let threaded_nodes_lines = proc.read_until(|l| l.starts_with("bestmove "), timeout);
        for line in &threaded_nodes_lines {
            if line.starts_with("info depth ") {
                let nodes_val = extract_info_nodes(line);
                assert!(
                    nodes_val <= 20,
                    "Threads=2 go nodes 20 must not report nodes > 20, got {nodes_val}"
                );
            }
        }
        let bm_threaded_nodes = threaded_nodes_lines
            .last()
            .unwrap()
            .strip_prefix("bestmove ")
            .unwrap();
        assert!(
            start_legal.contains(&Move::from_usi(bm_threaded_nodes).expect("valid USI move")),
            "Threads=2 go nodes 20 must return legal move: {bm_threaded_nodes}"
        );

        // 7. 1手詰め局面: Threads=2 でも go nodes 1 は dfpn_precheck を経由せず、go mate は checkmate を即座に返す
        proc.send("position sfen 4k4/3p1p3/4G4/9/9/9/9/9/4K4 b G 1");
        proc.send("go nodes 1");
        let mate_nodes_lines = proc.read_until(|l| l.starts_with("bestmove "), timeout);
        assert!(
            !mate_nodes_lines
                .iter()
                .any(|l| l.starts_with("info score mate 1 pv ")),
            "go nodes 1 must bypass dfpn_precheck, got: {:?}",
            mate_nodes_lines
        );
        let mate_legal = MoveGenerator::generate_legal_moves(
            &mut Position::from_sfen("4k4/3p1p3/4G4/9/9/9/9/9/4K4 b G 1").unwrap(),
        );
        let bm_mate_nodes = mate_nodes_lines
            .last()
            .unwrap()
            .strip_prefix("bestmove ")
            .unwrap();
        assert!(
            mate_legal.contains(&Move::from_usi(bm_mate_nodes).expect("valid USI move")),
            "go nodes 1 on mate position must return legal move: {bm_mate_nodes}"
        );

        proc.send("go mate");
        let checkmate_lines = proc.read_until(|l| l.starts_with("checkmate "), timeout);
        assert_eq!(
            checkmate_lines.last().map(String::as_str),
            Some("checkmate G*5b")
        );

        // 8. 詰みなし局面でも checkmate nomate がフラッシュ受信できる
        proc.send("position sfen 4k4/9/9/9/9/9/9/9/4K4 b - 1");
        proc.send("go mate");
        let nomate_lines = proc.read_until(|l| l.starts_with("checkmate "), timeout);
        assert_eq!(
            nomate_lines.last().map(String::as_str),
            Some("checkmate nomate")
        );

        // 9. quit で正常終了
        proc.send("quit");
        proc.stdin.take();
        let status = proc.child.wait().expect("failed to wait for child exit");
        assert!(status.success(), "engine must exit cleanly on quit");
    }

    fn run_usi_script(
        bin: &std::path::Path,
        cwd: &std::path::Path,
        commands: &[&str],
    ) -> std::process::Output {
        use std::io::Write;
        use std::process::{Command, Stdio};

        let mut child = Command::new(bin)
            .current_dir(cwd)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("failed to spawn tabula-shogi");

        {
            let stdin = child.stdin.as_mut().expect("piped stdin");
            for cmd in commands {
                writeln!(stdin, "{cmd}").expect("failed to write USI command");
            }
            stdin.flush().expect("failed to flush USI stdin");
        }
        child.wait_with_output().expect("failed waiting for child")
    }

    fn file_sha256_hash8(path: &std::path::Path) -> String {
        use std::io::Read;
        use tabula_shogi::eval::sha256::{Sha256, short_hex8};

        let mut f = std::fs::File::open(path).expect("open file for sha256");
        let mut hasher = Sha256::new();
        let mut buf = vec![0u8; 64 * 1024];
        loop {
            let n = f.read(&mut buf).expect("read file for sha256");
            if n == 0 {
                break;
            }
            hasher.update(&buf[..n]);
        }
        short_hex8(&hasher.finalize())
    }

    fn assert_usi_loaded_halfkp_ordering(stdout_lines: &[&str], expected_loaded_line: &str) {
        let last_option_idx = stdout_lines
            .iter()
            .rposition(|l| l.starts_with("option name "))
            .expect("usi output must contain option lines");
        let loaded_idx = stdout_lines
            .iter()
            .position(|l| *l == expected_loaded_line)
            .unwrap_or_else(|| {
                panic!(
                    "expected '{}' in usi output, got:\n{}",
                    expected_loaded_line,
                    stdout_lines.join("\n")
                )
            });
        let usiok_idx = stdout_lines
            .iter()
            .position(|l| *l == "usiok")
            .expect("usi output must contain usiok");

        assert!(
            last_option_idx < loaded_idx && loaded_idx < usiok_idx,
            "Loaded HalfKP line must appear right after option lines and before usiok (last_option={last_option_idx}, loaded={loaded_idx}, usiok={usiok_idx}):\n{}",
            stdout_lines.join("\n")
        );
    }

    #[test]
    fn test_usi_two_stage_model_resolution_and_hash8_logging() {
        use std::fs;
        use std::path::Path;
        use tabula_shogi::eval::HalfKPEvaluator;

        let temp = TestTempDir::new("usi_two_stage");
        let exe_src = Path::new(env!("CARGO_BIN_EXE_tabula-shogi"));

        let bin_dir = temp.path().join("bin_home");
        let cwd_with_model = temp.path().join("cwd_with_model");
        let empty_cwd = temp.path().join("empty_cwd");
        fs::create_dir_all(bin_dir.join("models")).unwrap();
        fs::create_dir_all(cwd_with_model.join("models")).unwrap();
        fs::create_dir_all(&empty_cwd).unwrap();

        let copied_bin = bin_dir.join(
            exe_src
                .file_name()
                .expect("compiled test binary must have filename"),
        );
        fs::copy(exe_src, &copied_bin).expect("copy engine binary into temp dir");

        // Model A (placed in CWD) and Model B (placed next to executable) have distinct hashes.
        let mut eval_a = HalfKPEvaluator::new();
        eval_a.output_bias = 1111;
        let model_a_path = cwd_with_model.join("models").join("best_halfkp.bin");
        eval_a
            .save_to_file(&model_a_path.to_string_lossy())
            .unwrap();
        let hash8_a = file_sha256_hash8(&model_a_path);

        let mut eval_b = HalfKPEvaluator::new();
        eval_b.output_bias = 2222;
        let model_b_path = bin_dir.join("models").join("best_halfkp.bin");
        eval_b
            .save_to_file(&model_b_path.to_string_lossy())
            .unwrap();
        let hash8_b = file_sha256_hash8(&model_b_path);
        assert_ne!(hash8_a, hash8_b);

        // 1. Stage 2: Launched from empty CWD -> resolves exe_dir/models/best_halfkp.bin
        let out_stage2 = run_usi_script(&copied_bin, &empty_cwd, &["usi", "quit"]);
        assert!(out_stage2.status.success());
        let stderr2 = String::from_utf8_lossy(&out_stage2.stderr);
        assert!(stderr2.is_empty(), "unexpected stderr: {stderr2}");
        let stdout2 = String::from_utf8_lossy(&out_stage2.stdout);
        let lines2: Vec<&str> = stdout2.lines().collect();
        assert!(lines2.contains(
            &"option name Eval_Type type combo default HalfKP var HalfKP var HCE var NNUE"
        ));
        let expected_stage2_line = format!(
            "info string Loaded HalfKP: {} ({hash8_b})",
            model_b_path.display()
        );
        assert_usi_loaded_halfkp_ordering(&lines2, &expected_stage2_line);

        // 2. Stage 1 precedence: Launched from cwd_with_model -> loads CWD model A over exe_dir model B
        let out_stage1 = run_usi_script(&copied_bin, &cwd_with_model, &["usi", "quit"]);
        assert!(out_stage1.status.success());
        let stderr1 = String::from_utf8_lossy(&out_stage1.stderr);
        assert!(stderr1.is_empty(), "unexpected stderr: {stderr1}");
        let stdout1 = String::from_utf8_lossy(&out_stage1.stdout);
        let lines1: Vec<&str> = stdout1.lines().collect();
        let expected_stage1_line =
            format!("info string Loaded HalfKP: models/best_halfkp.bin ({hash8_a})");
        assert_usi_loaded_halfkp_ordering(&lines1, &expected_stage1_line);

        // 2b. GUI re-sending default HalfKP_File value from empty CWD still resolves Stage 2 cleanly
        let out_default_resend = run_usi_script(
            &copied_bin,
            &empty_cwd,
            &[
                "setoption name HalfKP_File value models/best_halfkp.bin",
                "quit",
            ],
        );
        assert!(out_default_resend.status.success());
        assert!(String::from_utf8_lossy(&out_default_resend.stderr).is_empty());
        assert!(
            String::from_utf8_lossy(&out_default_resend.stdout)
                .lines()
                .any(|l| l == expected_stage2_line),
            "default HalfKP_File re-send from empty CWD must resolve Stage 2"
        );

        // 3. setoption name HalfKP_File and setoption name Eval_Type emit the same format immediately
        let set_file_cmd = format!(
            "setoption name HalfKP_File value {}",
            model_a_path.display()
        );
        let out_switch = run_usi_script(
            exe_src,
            &empty_cwd,
            &[
                "usi",
                &set_file_cmd,
                "setoption name Eval_Type value HCE",
                "setoption name Eval_Type value HalfKP",
                "quit",
            ],
        );
        assert!(out_switch.status.success());
        let stderr_sw = String::from_utf8_lossy(&out_switch.stderr);
        assert!(stderr_sw.is_empty(), "unexpected stderr: {stderr_sw}");
        let stdout_sw = String::from_utf8_lossy(&out_switch.stdout);
        let lines_sw: Vec<&str> = stdout_sw.lines().collect();
        let expected_sw_line = format!(
            "info string Loaded HalfKP: {} ({hash8_a})",
            model_a_path.display()
        );
        // Must not appear before usiok (started in HCE), and must appear twice after usiok (HalfKP_File + Eval_Type)
        let usiok_idx = lines_sw.iter().position(|l| *l == "usiok").unwrap();
        assert!(
            !lines_sw[..usiok_idx]
                .iter()
                .any(|l| l.starts_with("info string Loaded HalfKP:")),
            "no startup model in empty CWD + cargo target bin dir"
        );
        let post_matches: Vec<usize> = lines_sw[usiok_idx + 1..]
            .iter()
            .enumerate()
            .filter_map(|(i, l)| (*l == expected_sw_line).then_some(i))
            .collect();
        assert_eq!(
            post_matches.len(),
            2,
            "both setoption HalfKP_File and Eval_Type=HalfKP must emit '{expected_sw_line}', got:\n{stdout_sw}"
        );

        // 4. current_exe() failure (None) in an empty CWD must not panic and must start in HCE
        let handler_no_exe = tabula_shogi::UsiHandler::new_with_paths(Some(&empty_cwd), None);
        assert!(
            matches!(
                handler_no_exe.eval_mode(),
                tabula_shogi::eval::EvalMode::Hce
            ),
            "current_exe() failure with no CWD model must fall back cleanly to HCE"
        );
    }

    #[test]
    fn test_usi_and_cli_fail_closed_on_corrupt_truncated_legacy_and_size_mismatch_models() {
        use std::fs;
        use std::io::Write;
        use std::path::Path;
        use std::process::Command;
        use tabula_shogi::eval::HalfKPEvaluator;

        let temp = TestTempDir::new("usi_cli_fail_closed");
        let exe_src = Path::new(env!("CARGO_BIN_EXE_tabula-shogi"));

        let bin_dir = temp.path().join("bin_home");
        let empty_cwd = temp.path().join("empty_cwd");
        let fixtures_dir = temp.path().join("fixtures");
        fs::create_dir_all(bin_dir.join("models")).unwrap();
        fs::create_dir_all(&empty_cwd).unwrap();
        fs::create_dir_all(&fixtures_dir).unwrap();

        let copied_bin = bin_dir.join(
            exe_src
                .file_name()
                .expect("compiled test binary must have filename"),
        );
        fs::copy(exe_src, &copied_bin).unwrap();

        // Save a valid model as both Stage 2 backup and baseline for creating broken fixtures.
        let mut valid_eval = HalfKPEvaluator::new();
        valid_eval.output_bias = 500;
        let valid_stage2 = bin_dir.join("models").join("best_halfkp.bin");
        valid_eval
            .save_to_file(&valid_stage2.to_string_lossy())
            .unwrap();

        let corrupt_path = fixtures_dir.join("corrupt.bin");
        fs::write(&corrupt_path, b"CORRUPT_NOT_HALFKP_DATA").unwrap();

        let truncated_path = fixtures_dir.join("truncated.bin");
        fs::copy(&valid_stage2, &truncated_path).unwrap();
        fs::OpenOptions::new()
            .write(true)
            .open(&truncated_path)
            .unwrap()
            .set_len(1024)
            .unwrap();

        let legacy_path = fixtures_dir.join("legacy.bin");
        fs::write(&legacy_path, b"TABU_HKP_LEGACY_WEIGHTS").unwrap();

        let size_mismatch_path = fixtures_dir.join("size_mismatch.bin");
        fs::copy(&valid_stage2, &size_mismatch_path).unwrap();
        {
            let mut f = fs::OpenOptions::new()
                .append(true)
                .open(&size_mismatch_path)
                .unwrap();
            f.write_all(&[0x42]).unwrap();
        }

        let bad_cases: &[(&str, &Path)] = &[
            ("corrupt", &corrupt_path),
            ("truncated", &truncated_path),
            ("legacy", &legacy_path),
            ("size_mismatch", &size_mismatch_path),
        ];

        // 1. Startup auto-discovery (Stage 1 CWD corrupt/truncated/legacy/size_mismatch):
        //    Must emit stderr error and stay in HCE (never random HalfKP, never fall through to Stage 2).
        for &(label, fixture) in bad_cases {
            let cwd = temp.path().join(format!("cwd_bad_{label}"));
            fs::create_dir_all(cwd.join("models")).unwrap();
            fs::copy(fixture, cwd.join("models").join("best_halfkp.bin")).unwrap();

            let out = run_usi_script(&copied_bin, &cwd, &["usi", "eval", "quit"]);
            assert!(
                out.status.success(),
                "startup auto-discovery fail-closed must continue cleanly in HCE for {label}"
            );
            let stderr = String::from_utf8_lossy(&out.stderr);
            let stdout = String::from_utf8_lossy(&out.stdout);
            assert!(
                stderr.contains("Error loading default HalfKP file")
                    && stderr.contains("fail-closed"),
                "expected fail-closed stderr for startup {label}, got: {stderr}"
            );
            assert!(
                stdout.contains(
                    "option name Eval_Type type combo default HCE var HalfKP var HCE var NNUE"
                ),
                "startup {label} must keep Eval_Type default HCE, got:\n{stdout}"
            );
            assert!(
                !stdout.contains("info string Loaded HalfKP:"),
                "startup {label} must not emit Loaded HalfKP, got:\n{stdout}"
            );
            assert!(
                stdout.contains("--- HCE Evaluation Breakdown ---"),
                "startup {label} must actively evaluate in HCE mode, got:\n{stdout}"
            );
        }

        // 2. Startup auto-discovery (Stage 2 exe_dir corrupt when CWD has no model), plus
        //    follow-up setoption HalfKP_File=models/best_halfkp.bin -> Eval_Type=HalfKP must keep
        //    reporting the Stage 2 corruption error and stay in HCE.
        fs::copy(&corrupt_path, &valid_stage2).unwrap();
        let out_stage2_bad = run_usi_script(
            &copied_bin,
            &empty_cwd,
            &[
                "usi",
                "setoption name HalfKP_File value models/best_halfkp.bin",
                "setoption name Eval_Type value HalfKP",
                "eval",
                "quit",
            ],
        );
        assert!(out_stage2_bad.status.success());
        let stderr_s2 = String::from_utf8_lossy(&out_stage2_bad.stderr);
        let stdout_s2 = String::from_utf8_lossy(&out_stage2_bad.stdout);
        assert!(
            stderr_s2.contains("Error loading default HalfKP file")
                && stderr_s2.contains("fail-closed"),
            "Stage 2 corrupt model must report fail-closed stderr, got: {stderr_s2}"
        );
        let stage2_path_str = valid_stage2.display().to_string();
        assert!(
            stderr_s2.matches(&stage2_path_str).count() >= 3,
            "startup, HalfKP_File default, and follow-up Eval_Type=HalfKP must all report Stage 2 path '{stage2_path_str}', got: {stderr_s2}"
        );
        assert!(stdout_s2.contains("--- HCE Evaluation Breakdown ---"));

        // 3. Explicit USI setoption name HalfKP_File & Eval_Type must emit stderr error and keep current mode.
        for &(label, fixture) in bad_cases {
            let cmd = format!("setoption name HalfKP_File value {}", fixture.display());
            let out = run_usi_script(
                exe_src,
                &empty_cwd,
                &[
                    "setoption name Eval_Type value HCE",
                    &cmd,
                    "setoption name Eval_Type value HalfKP",
                    "eval",
                    "quit",
                ],
            );
            assert!(out.status.success());
            let stderr = String::from_utf8_lossy(&out.stderr);
            let stdout = String::from_utf8_lossy(&out.stdout);
            assert!(
                stderr.contains("Error loading HalfKP file"),
                "setoption {label} must emit stderr error, got: {stderr}"
            );
            assert!(
                stdout.contains("--- HCE Evaluation Breakdown ---"),
                "setoption {label} must preserve prior HCE mode, got:\n{stdout}"
            );
            assert!(
                !stdout.contains("info string Loaded HalfKP:"),
                "setoption {label} must not claim Loaded HalfKP, got:\n{stdout}"
            );
        }

        // 3b. Explicit setoption failure while already in valid HalfKP mode must keep prior HalfKP mode.
        let valid_standalone = fixtures_dir.join("valid_standalone.bin");
        valid_eval
            .save_to_file(&valid_standalone.to_string_lossy())
            .unwrap();
        let out_keep_halfkp = run_usi_script(
            exe_src,
            &empty_cwd,
            &[
                &format!(
                    "setoption name HalfKP_File value {}",
                    valid_standalone.display()
                ),
                &format!(
                    "setoption name HalfKP_File value {}",
                    corrupt_path.display()
                ),
                "eval",
                "quit",
            ],
        );
        assert!(out_keep_halfkp.status.success());
        assert!(
            String::from_utf8_lossy(&out_keep_halfkp.stderr).contains("Error loading HalfKP file")
        );
        let keep_stdout = String::from_utf8_lossy(&out_keep_halfkp.stdout);
        assert!(
            keep_stdout.contains("--- HalfKP Evaluation ---"),
            "failed setoption HalfKP_File must preserve active HalfKP mode, got:\n{keep_stdout}"
        );

        // 4. CLI `bench --eval <bad>` must exit non-zero for all invalid models and empty/missing values.
        for &(label, fixture) in bad_cases {
            let out = Command::new(exe_src)
                .current_dir(&empty_cwd)
                .args(["bench", "--depth", "1", "--eval"])
                .arg(fixture)
                .output()
                .expect("spawn bench --eval");
            assert!(
                !out.status.success(),
                "CLI bench --eval must exit non-zero for {label}"
            );
            let stderr = String::from_utf8_lossy(&out.stderr);
            assert!(
                !stderr.trim().is_empty(),
                "CLI bench --eval must print error to stderr for {label}"
            );
        }

        for cli_args in [
            vec!["bench", "--depth", "1", "--eval"],
            vec!["bench", "--depth", "1", "--eval", ""],
            vec!["bench", "--depth", "1", "--eval="],
            vec!["bench", "--eval", "--depth", "1"],
            vec!["bench", "--depth", "1", "--eval", "HCE", "--eval="],
        ] {
            let out = Command::new(exe_src)
                .current_dir(&empty_cwd)
                .args(&cli_args)
                .output()
                .expect("spawn bench invalid --eval");
            assert!(
                !out.status.success(),
                "CLI {:?} must fail closed with non-zero exit",
                cli_args
            );
        }
    }

    #[test]
    fn test_entering_king_27_point_declaration_boundary_matrix() {
        // Helper to assert that non-moving king is not in check (reachable fixture sanity)
        // and that `can_declare_win` / `can_declare_win_not_in_check` match expectation.
        let assert_decl = |label: &str, sfen: &str, expected: bool| {
            let pos = Position::from_sfen(sfen)
                .unwrap_or_else(|e| panic!("invalid SFEN for '{label}': {e}"));
            let opp = pos.side_to_move.opposite();
            assert!(
                !pos.is_in_check(opp),
                "fixture '{label}' must not leave non-moving side in check: {sfen}"
            );
            assert_eq!(
                pos.can_declare_win(),
                expected,
                "can_declare_win mismatch for '{label}' ({sfen})"
            );
            if !pos.is_in_check(pos.side_to_move) {
                assert_eq!(
                    pos.can_declare_win_not_in_check(),
                    expected,
                    "can_declare_win_not_in_check mismatch for '{label}' ({sfen})"
                );
            }
        };

        // 1. Black 28 pts (exact pass) vs 27 pts (fail)
        // Enemy zone: K@9a, +P@4a,+L@3a,+N@2a,+S@1a (4), 2G+2S on rank b (4), 2P on rank c (2) = 10 pieces, 10 pts
        // Hand: 2R1B3P = 18 pts -> 28 pts total; 2R1B2P = 17 pts -> 27 pts total
        assert_decl(
            "black exact 28 pts passes",
            "K4+P+L+N+S/3GGSS2/4PP3/9/9/9/9/9/8k b 2R1B3P 1",
            true,
        );
        assert_decl(
            "black 27 pts fails",
            "K4+P+L+N+S/3GGSS2/4PP3/9/9/9/9/9/8k b 2R1B2P 1",
            false,
        );

        // 2. White 27 pts (exact pass) vs 26 pts (fail)
        // Enemy zone (ranks 7-9): 2p on rank g, 2s+2g on rank h, +s+n+l+p + k on rank i = 10 pieces, 10 pts
        // Hand: 2r1b2p = 17 pts -> 27 pts total; 2r1b1p = 16 pts -> 26 pts total
        assert_decl(
            "white exact 27 pts passes",
            "K8/9/9/9/9/9/3pp4/2ssgg3/+s+n+l+p4k w 2r1b2p 1",
            true,
        );
        assert_decl(
            "white 26 pts fails",
            "K8/9/9/9/9/9/3pp4/2ssgg3/+s+n+l+p4k w 2r1b1p 1",
            false,
        );

        // 3. Piece count boundary: 9 non-king pieces (+ King = 10) fails even with >= 28 pts
        assert_decl(
            "black 9 non-king zone pieces with 29 pts fails (king excluded from count)",
            "K4+P+L+N+S/3GGSS2/4P4/9/9/9/9/9/8k b 2R2B 1",
            false,
        );
        // White 9 non-king pieces with 29 pts fails
        assert_decl(
            "white 9 non-king zone pieces with 29 pts fails",
            "K8/9/9/9/9/9/4p4/2ssgg3/+s+n+l+p4k w 2r2b 1",
            false,
        );

        // 4. Major pieces (Rook, Bishop, Dragon, Horse = 5 pts) & all minor/promoted pieces (= 1 pt)
        // Zone: K@9a, +P@8a (1), +R@9b, R@8b, +B@7b, B@6b (20), P@9c, L@8c, N@7c, S@6c, G@5c (5) = 10 pieces, 26 pts
        assert_decl(
            "all 4 major piece types (R/B/+R/+B=5) + 6 minors (=1) + 2P hand = 28 pts passes",
            "K+P7/+RR+BB5/PLNSG4/9/9/9/9/9/8k b 2P 1",
            true,
        );
        assert_decl(
            "all 4 major piece types + 6 minors + 1P hand = 27 pts fails",
            "K+P7/+RR+BB5/PLNSG4/9/9/9/9/9/8k b P 1",
            false,
        );

        // 5. Own king rank boundary (Black rank 3 pass vs rank 4 fail; White rank 7 pass vs rank 6 fail)
        assert_decl(
            "black king on rank 3 (c) passes",
            "5+P+L+N+S/3GGSS2/K3PP3/9/9/9/9/9/8k b 2R1B3P 1",
            true,
        );
        assert_decl(
            "black king on rank 4 (d) fails",
            "5+P+L+N+S/3GGSS2/4PP3/K8/9/9/9/9/8k b 2R1B3P 1",
            false,
        );
        assert_decl(
            "white king on rank 7 (g) passes",
            "K8/9/9/9/9/9/3pp3k/2ssgg3/+s+n+l+p5 w 2r1b2p 1",
            true,
        );
        assert_decl(
            "white king on rank 6 (f) fails",
            "K8/9/9/9/9/8k/3pp4/2ssgg3/+s+n+l+p5 w 2r1b2p 1",
            false,
        );

        // 6. Own pieces outside enemy zone excluded from both count and points
        assert_decl(
            "own piece outside enemy zone excluded from 10-piece count",
            "K4+P+L+N+S/3GGSS2/4P4/R8/9/9/9/9/8k b R2B 1",
            false,
        );
        assert_decl(
            "own major piece outside enemy zone excluded from points (27 + outside B != 28)",
            "K4+P+L+N+S/3GGSS2/4PP3/4B4/9/9/9/9/8k b 2R1B2P 1",
            false,
        );

        // 7. Hand pieces included in points, excluded from 10-piece zone count
        assert_decl(
            "hand pieces cannot satisfy 10-piece enemy-zone minimum",
            "K4+P+L+N+S/3GGSS2/4P4/9/9/9/9/9/8k b 2R2B10P 1",
            false,
        );

        // 8. In-check rejection (Black and White)
        let black_in_check =
            Position::from_sfen("Kr3+P+L+N+S/3GGSS2/4PP3/9/9/9/9/9/8k b 2R1B3P 1").unwrap();
        assert!(black_in_check.is_in_check(Color::Black));
        assert!(
            !black_in_check.can_declare_win(),
            "black in check must not be allowed to declare win"
        );

        let white_in_check =
            Position::from_sfen("K8/9/9/9/9/9/3pp4/2ssgg3/+s+n+l+p3Rk w 2r1b2p 1").unwrap();
        assert!(white_in_check.is_in_check(Color::White));
        assert!(
            !white_in_check.can_declare_win(),
            "white in check must not be allowed to declare win"
        );

        // 9. Opponent king location independence (home camp, center, enemy camp)
        assert_decl(
            "opponent king in center (5e)",
            "K4+P+L+N+S/3GGSS2/4PP3/9/4k4/9/9/9/9 b 2R1B3P 1",
            true,
        );
        assert_decl(
            "opponent king in black enemy zone (9c)",
            "K4+P+L+N+S/3GGSS2/k3PP3/9/9/9/9/9/9 b 2R1B3P 1",
            true,
        );

        // 10. Missing-king malformed SFEN fails closed
        let missing_black_king =
            Position::from_sfen("5+P+L+N+S/3GGSS2/4PP3/9/9/9/9/9/8k b 2R1B3P 1").unwrap();
        assert!(!missing_black_king.can_declare_win());
        assert!(!missing_black_king.can_declare_win_not_in_check());

        // 11. Side-to-move inversion
        assert_decl(
            "side-to-move inversion: black qualifies, but white to move fails",
            "K4+P+L+N+S/3GGSS2/4PP3/9/9/9/9/9/8k w 2R1B3P 1",
            false,
        );

        // 12. Legal moves not required under CSA 27-point rule
        let mut no_legal_moves_pos =
            Position::from_sfen("KRRBBPPPP/NNNNLLLLP/9/9/9/9/9/9/8k b - 1").unwrap();
        assert!(!no_legal_moves_pos.is_in_check(Color::Black));
        assert!(
            MoveGenerator::generate_legal_moves(&mut no_legal_moves_pos).is_empty(),
            "fixture must have zero legal moves"
        );
        assert!(
            no_legal_moves_pos.can_declare_win(),
            "27-point rule must not require legal moves"
        );
        assert!(no_legal_moves_pos.can_declare_win_not_in_check());
    }

    #[test]
    fn test_usi_entering_king_declaration_win_and_go_mate_non_interference() {
        use std::io::{BufRead, BufReader, Write};
        use std::process::{Child, ChildStdin, Command, Stdio};
        use std::sync::mpsc::{self, Receiver};
        use std::time::{Duration, Instant};

        struct UsiProc {
            child: Child,
            stdin: Option<ChildStdin>,
            rx: Receiver<String>,
        }

        impl UsiProc {
            fn spawn() -> Self {
                let mut child = Command::new(env!("CARGO_BIN_EXE_tabula-shogi"))
                    .stdin(Stdio::piped())
                    .stdout(Stdio::piped())
                    .stderr(Stdio::null())
                    .spawn()
                    .expect("failed to spawn tabula-shogi binary");
                let stdin = child.stdin.take().expect("child stdin must be piped");
                let stdout = child.stdout.take().expect("child stdout must be piped");
                let (tx, rx) = mpsc::channel();
                std::thread::spawn(move || {
                    let reader = BufReader::new(stdout);
                    for line in reader.lines().map_while(Result::ok) {
                        if tx.send(line).is_err() {
                            break;
                        }
                    }
                });
                Self {
                    child,
                    stdin: Some(stdin),
                    rx,
                }
            }

            fn send(&mut self, cmd: &str) {
                let stdin = self.stdin.as_mut().expect("stdin already closed");
                writeln!(stdin, "{cmd}").expect("failed to write USI command");
                stdin.flush().expect("failed to flush USI stdin");
            }

            fn read_until(
                &self,
                predicate: impl Fn(&str) -> bool,
                timeout: Duration,
            ) -> Vec<String> {
                let deadline = Instant::now() + timeout;
                let mut lines = Vec::new();
                loop {
                    let remaining = deadline
                        .checked_duration_since(Instant::now())
                        .expect("timed out waiting for USI response");
                    let line = self
                        .rx
                        .recv_timeout(remaining)
                        .expect("timed out or EOF waiting for USI response");
                    let matched = predicate(&line);
                    lines.push(line);
                    if matched {
                        return lines;
                    }
                }
            }
        }

        impl Drop for UsiProc {
            fn drop(&mut self) {
                self.stdin.take();
                let _ = self.child.kill();
                let _ = self.child.wait();
            }
        }

        let timeout = Duration::from_secs(10);
        let mut proc = UsiProc::spawn();

        // 1. Standard 27-point rule works out of the box (no EnteringKingRule option advertised)
        proc.send("usi");
        let usi_lines = proc.read_until(|l| l == "usiok", timeout);
        assert!(
            !usi_lines.iter().any(|l| l.contains("EnteringKingRule")),
            "27-point rule must be always active without an EnteringKingRule USI option: {:?}",
            usi_lines
        );

        proc.send("setoption name Eval_Type value HCE");
        proc.send("setoption name OwnBook value true");
        proc.send("isready");
        proc.read_until(|l| l == "readyok", timeout);
        proc.send("usinewgame");

        let assert_decl_response = |lines: &[String], label: &str| {
            let info_idx = lines
                .iter()
                .position(|l| l == "info score mate +")
                .unwrap_or_else(|| {
                    panic!("{label}: missing 'info score mate +', got: {:?}", lines)
                });
            let bm_idx = lines
                .iter()
                .position(|l| l == "bestmove win")
                .unwrap_or_else(|| panic!("{label}: missing 'bestmove win', got: {:?}", lines));
            assert!(
                info_idx < bm_idx,
                "{label}: 'info score mate +' must precede 'bestmove win', got: {:?}",
                lines
            );
            assert_eq!(
                lines.last().map(String::as_str),
                Some("bestmove win"),
                "{label}: final line must be 'bestmove win', got: {:?}",
                lines
            );
        };

        // 2. Black declaration win with OwnBook=true & unique 1-ply mate present -> immediate bestmove win
        let black_decl_with_mate = "KRRBBPPPP/NNNNLLLPP/9/9/9/3ppp3/3pkp3/3p1p3/4P4 b G 1";
        proc.send(&format!("position sfen {black_decl_with_mate}"));
        proc.send("go btime 10000 wtime 10000");
        let lines = proc.read_until(|l| l.starts_with("bestmove "), timeout);
        assert_decl_response(&lines, "black decl with book+mate");

        // 3. `go mate` on the same position still finds the checkmate G*5h
        proc.send("go mate");
        let mate_lines = proc.read_until(|l| l.starts_with("checkmate "), timeout);
        assert_eq!(
            mate_lines.last().map(String::as_str),
            Some("checkmate G*5h")
        );

        // 4. `go mate` on a pure declaration-win position (no checkmate) returns checkmate nomate
        let black_decl_only = "K4+P+L+N+S/3GGSS2/4PP3/9/9/9/9/9/8k b 2R1B3P 1";
        proc.send(&format!("position sfen {black_decl_only}"));
        proc.send("go mate");
        let nomate_lines = proc.read_until(|l| l.starts_with("checkmate "), timeout);
        assert_eq!(
            nomate_lines.last().map(String::as_str),
            Some("checkmate nomate")
        );

        // 5. White declaration win with Threads=2 (Lazy SMP helpers must shut down cleanly)
        proc.send("setoption name OwnBook value false");
        proc.send("setoption name Threads value 2");
        proc.send("isready");
        proc.read_until(|l| l == "readyok", timeout);

        let white_decl = "K8/9/9/9/9/9/3pp4/2ssgg3/+s+n+l+p4k w 2r1b2p 1";
        proc.send(&format!("position sfen {white_decl}"));
        proc.send("go btime 10000 wtime 10000");
        let smp_lines = proc.read_until(|l| l.starts_with("bestmove "), timeout);
        assert_decl_response(&smp_lines, "white decl with Threads=2");

        // 6. Subsequent normal search after Threads=2 declaration win still works cleanly
        proc.send("position startpos");
        proc.send("go depth 1");
        let follow_lines = proc.read_until(|l| l.starts_with("bestmove "), timeout);
        assert!(
            follow_lines.iter().any(|l| l.starts_with("info depth ")),
            "subsequent startpos search with OwnBook=false must emit info depth output, got: {:?}",
            follow_lines
        );
        assert!(
            follow_lines
                .last()
                .is_some_and(|l| l.starts_with("bestmove ") && l != "bestmove win"),
            "subsequent startpos search must return normal move, got: {:?}",
            follow_lines
        );

        proc.send("quit");
        proc.stdin.take();
        let status = proc.child.wait().expect("failed to wait for child exit");
        assert!(status.success(), "engine must exit cleanly on quit");
    }
}
