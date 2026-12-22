use super::engine::{MATE_SCORE, SearchContext, SearchEngine};
use super::ordering::MoveOrderer;
use super::pruning::{is_king_at_enemy_zone_border, is_king_entering_enemy_zone, mate_1ply_mode};
use crate::board::Position;
use crate::movegen::MoveGenerator;
use std::sync::atomic::Ordering;

/// 静止探索の相対深さ安全上限（王手回避からの合駒打ち・再捕獲連鎖による最悪ケース爆発を防ぐ）
const MAX_QSEARCH_PLY: usize = 20;

/// 静止探索 (Quiescence Search) + SEE Pruning
/// 通常探索の末端ノードで駒の取り合いが落ち着くまで捕獲手のみを再帰探索し、地平線効果を抑制する。
pub(super) fn quiescence(
    engine: &mut SearchEngine,
    pos: &mut Position,
    alpha: i32,
    beta: i32,
    ply: usize,
    ctx: &SearchContext,
) -> i32 {
    quiescence_inner(engine, pos, alpha, beta, ply, 0, ctx)
}

fn quiescence_inner(
    engine: &mut SearchEngine,
    pos: &mut Position,
    mut alpha: i32,
    beta: i32,
    ply: usize,
    qply: usize,
    ctx: &SearchContext,
) -> i32 {
    if let Some(early_score) = engine.check_node_and_time(pos, ply, ctx) {
        return early_score;
    }

    // 千日手判定（通常千日手は 0、連続王手の千日手は王手側の反則負け）
    if pos.repetition_count() >= 4 {
        return engine.evaluate_repetition(pos, ply);
    }

    if pos.is_in_check(pos.side_to_move) {
        return quiescence_in_check(engine, pos, alpha, beta, ply, qply, ctx);
    }

    // 入玉宣言勝ち（27 点法）: 非王手時に自玉が敵陣 3 段目以内かを 1 分岐で検査し成立時は勝ちスコア返却
    if pos.can_declare_win_not_in_check() {
        return MATE_SCORE - (ply as i32);
    }

    // 末端 1 手詰め検出（非王手・qply == 0・stand_pat / SEE 枝刈り前）: 玉近傍/包囲ガード付きの高速 1 手詰め判定
    if qply == 0
        && let Some(check_distant) = mate_1ply_mode(pos)
        && MoveGenerator::has_mate_1ply(pos, check_distant)
    {
        return MATE_SCORE - (ply as i32 + 1);
    }

    // 王手されていない通常局面: 静的評価（立合いスコア）
    let stand_pat = engine.evaluate_at_ply(pos, ply);
    if stand_pat >= beta {
        return beta;
    }
    if stand_pat > alpha {
        alpha = stand_pat;
    }
    if qply >= MAX_QSEARCH_PLY {
        return alpha;
    }

    // 取り合い（捕獲手のみ、非捕獲成り・駒打ちなし）を ply 別再利用バッファへ直接生成
    let move_len = {
        let scratch = &mut engine.ply_move_scratch[ply];
        MoveGenerator::generate_capture_pseudo_legal_moves_into(pos, &mut scratch.raw);
        MoveOrderer::score_tactical_into(&scratch.raw, &mut scratch.scored, pos);
        scratch.scored.len()
    };

    let us = pos.side_to_move;
    let us_king_in_enemy_zone = pos.is_king_in_enemy_zone(us);
    let us_king_at_zone_border = !us_king_in_enemy_zone && is_king_at_enemy_zone_border(pos, us);

    for idx in 0..move_len {
        let scored = MoveOrderer::pick_best(&mut engine.ply_move_scratch[ply].scored, idx);
        // SEE Pruning: score_tactical_into は SEE < 0 の駒取りに必ず負スコアを割り当てる
        // pick_best は降順で返すため、最初の負スコア到達時点で残りの全手も SEE < 0。
        // ただし自玉が入玉済み（27/28 点目の捨て駒捕獲あり）または自玉入玉捕獲時は抑止する。
        if scored.score < 0 && !us_king_in_enemy_zone {
            if !us_king_at_zone_border {
                break;
            }
            if !is_king_entering_enemy_zone(pos, scored.mv) {
                continue;
            }
        }

        let Some(score) = engine.with_pseudo_legal_move(pos, scored.mv, ply + 1, |eng, p| {
            -quiescence_inner(eng, p, -beta, -alpha, ply + 1, qply + 1, ctx)
        }) else {
            continue;
        };

        if ctx.stop_flag.load(Ordering::Relaxed) {
            return 0;
        }

        if score >= beta {
            return beta;
        }
        if score > alpha {
            alpha = score;
        }
    }

    alpha
}

/// 王手中の静止探索（非王手フレームからアウトライン化）: stand-pat 禁止、専用合法回避手生成で全回避手を探索
#[inline(never)]
fn quiescence_in_check(
    engine: &mut SearchEngine,
    pos: &mut Position,
    mut alpha: i32,
    beta: i32,
    ply: usize,
    qply: usize,
    ctx: &SearchContext,
) -> i32 {
    let move_len = {
        let scratch = &mut engine.ply_move_scratch[ply];
        MoveGenerator::generate_evasions_into(pos, &mut scratch.raw);
        if scratch.raw.is_empty() {
            return -MATE_SCORE + (ply as i32);
        }
        MoveOrderer::score_into(
            &scratch.raw,
            &mut scratch.scored,
            pos,
            None,
            &[None, None],
            None,
            Some(&engine.history),
        );
        scratch.scored.len()
    };

    let mut best_score = -MATE_SCORE + (ply as i32);

    for idx in 0..move_len {
        let scored = MoveOrderer::pick_best(&mut engine.ply_move_scratch[ply].scored, idx);
        let score = engine.with_move(pos, scored.mv, ply + 1, |eng, p| {
            -quiescence_inner(eng, p, -beta, -alpha, ply + 1, qply + 1, ctx)
        });

        if ctx.stop_flag.load(Ordering::Relaxed) {
            return 0;
        }

        if score > best_score {
            best_score = score;
        }
        if score >= beta {
            return beta;
        }
        if score > alpha {
            alpha = score;
        }
    }

    best_score
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::search::engine::INF;
    use crate::search::time_mgr::{TimeControl, TimeManager};
    use crate::types::Move;
    use std::sync::Arc;
    use std::sync::atomic::AtomicBool;

    fn run_qsearch_at(
        engine: &mut SearchEngine,
        pos: &mut Position,
        alpha: i32,
        beta: i32,
        ply: usize,
        qply: usize,
    ) -> i32 {
        let tc = TimeControl {
            infinite: true,
            ..Default::default()
        };
        let time_mgr = TimeManager::new(&tc, pos.side_to_move);
        let stop_flag = Arc::new(AtomicBool::new(false));
        let ctx = SearchContext {
            time_mgr: &time_mgr,
            stop_flag: &stop_flag,
            max_nodes: None,
        };
        quiescence_inner(engine, pos, alpha, beta, ply, qply, &ctx)
    }

    #[test]
    fn quiescence_stops_at_max_qsearch_ply_when_not_in_check() {
        // 先手飛車 5e が後手金 5c を取れる局面（通常 qply=0 なら捕獲へ再帰する）
        let mut pos = Position::from_sfen("4k4/9/4g4/9/4R4/9/9/9/4K4 b - 1").unwrap();
        let mut eng = SearchEngine::new(2).with_use_book(false);
        let stand_pat = eng.evaluate(&pos);

        // qply == MAX_QSEARCH_PLY では捕獲を展開せず 1 ノードで立合い評価を返す
        let score_capped = run_qsearch_at(&mut eng, &mut pos, -INF, INF, 4, MAX_QSEARCH_PLY);
        assert_eq!(score_capped, stand_pat);
        assert_eq!(eng.nodes(), 1);

        // qply == 0 では 5e5c+ で金を取るため立合い評価より明確に上昇する
        let mut eng_uncapped = SearchEngine::new(2).with_use_book(false);
        let score_uncapped = run_qsearch_at(&mut eng_uncapped, &mut pos, -INF, INF, 4, 0);
        assert!(score_uncapped > stand_pat + 300);
        assert!(eng_uncapped.nodes() > 1);
    }

    #[test]
    fn quiescence_evaluates_fourfold_repetition_without_recursing() {
        // 4 回同一局面（通常千日手）を履歴付きで構築し、qsearch が即 0 を返すことを検証
        let mut pos = Position::from_sfen("4k4/9/9/9/9/9/9/9/4K4 b - 1").unwrap();
        let cycle = [
            Move::from_usi("5i4i").unwrap(),
            Move::from_usi("5a4a").unwrap(),
            Move::from_usi("4i5i").unwrap(),
            Move::from_usi("4a5a").unwrap(),
        ];
        for _ in 0..3 {
            for mv in cycle {
                pos.do_move(mv);
            }
        }
        assert!(pos.repetition_count() >= 4);

        let mut eng = SearchEngine::new(2).with_use_book(false);
        let score = run_qsearch_at(&mut eng, &mut pos, -INF, INF, 6, 0);
        assert_eq!(score, 0);
        assert_eq!(eng.nodes(), 1);
    }

    #[test]
    fn quiescence_ignores_non_capture_promotions() {
        // 先手歩 5d が空きマス 5c へ成れる局面（捕獲手なし）
        let mut pos = Position::from_sfen("4k4/9/9/4P4/9/9/9/9/4K4 b - 1").unwrap();
        let mut eng = SearchEngine::new(2).with_use_book(false);
        let stand_pat = eng.evaluate(&pos);
        let score = run_qsearch_at(&mut eng, &mut pos, -INF, INF, 2, 0);
        assert_eq!(score, stand_pat);
        assert_eq!(eng.nodes(), 1);
    }

    #[test]
    fn quiescence_returns_declaration_win_score_before_stand_pat_and_respects_in_check() {
        // 1. 非王手で入玉宣言条件を満たす局面は MAX_QSEARCH_PLY 到達時でも 1 ノードで MATE_SCORE - ply を返す
        let mut decl_pos = Position::from_sfen("RRBBGGGGK/SS7/9/9/9/9/9/9/8k b 2P 1").unwrap();
        assert!(decl_pos.can_declare_win());
        let mut eng = SearchEngine::new(2).with_use_book(false);
        let score = run_qsearch_at(&mut eng, &mut decl_pos, -INF, INF, 5, MAX_QSEARCH_PLY);
        assert_eq!(score, MATE_SCORE - 5);
        assert_eq!(eng.nodes(), 1);

        // 2. 駒数・点数を満たしていても王手中は宣言不可（quiescence_in_check へ入り即 1 ノード勝利にはならない）
        let mut checked_pos = Position::from_sfen("RRBBGGGGK/SS6r/9/9/9/9/9/9/8k b 2P 1").unwrap();
        assert!(checked_pos.is_in_check(crate::types::Color::Black));
        assert!(!checked_pos.can_declare_win());
        let mut eng_checked = SearchEngine::new(2).with_use_book(false);
        let checked_score = run_qsearch_at(&mut eng_checked, &mut checked_pos, -INF, INF, 4, 0);
        assert_ne!(checked_score, MATE_SCORE - 4);
        assert!(
            eng_checked.nodes() > 1,
            "in-check position must enter quiescence_in_check rather than declaring in 1 node"
        );
    }

    #[test]
    fn quiescence_does_not_see_prune_negative_see_capture_supplying_declaration_win() {
        // 先手玉 1a 入玉済み・敵陣 10 枚 (R,2B,2G,L,4S = 22 点) + 持ち駒 5P = 27 点（あと 1 点で 28 点）。
        // 敵陣外の飛車 5f で後手の紐付き歩 5h を王手で取る手 (5f5h) は SEE < 0 だが、
        // 王手回避後の次手で 28 点入玉宣言勝ちが成立するため SEE 枝刈りされずに MATE_SCORE - (ply + 2) を返す。
        let mut pos = Position::from_sfen("RBBGGLSSK/SS7/9/9/9/4R4/9/4p4/3gkg3 b 5P 1").unwrap();
        assert!(!pos.is_in_check(crate::types::Color::Black));
        assert!(!pos.is_in_check(crate::types::Color::White));
        assert!(!pos.can_declare_win());

        let sac_mv = Move::from_usi("5f5h").unwrap();
        assert!(MoveGenerator::generate_legal_moves(&mut pos).contains(&sac_mv));
        assert!(
            super::super::see::SEE::evaluate(&pos, sac_mv) < 0,
            "5f5h must have strictly negative SEE so it exercises the qsearch SEE-pruning guard"
        );

        let mut eng = SearchEngine::new(2).with_use_book(false);
        let score = run_qsearch_at(&mut eng, &mut pos, -INF, INF, 4, 0);
        assert_eq!(
            score,
            MATE_SCORE - 6,
            "negative-SEE checking capture supplying 28th point must not be SEE-pruned in qsearch"
        );
    }

    #[test]
    fn quiescence_detects_1ply_mate_at_qply0_before_stand_pat_and_enforces_shogi_rules() {
        // 1. 持ち駒打ち 1 手詰め (G*5b): stand_pat >= beta でも qply == 0 なら正確な MATE_SCORE - (ply + 1) を返す
        let drop_mate_sfen = "4k4/3p1p3/4G4/9/9/9/9/9/4K4 b G 1";
        let mut pos = Position::from_sfen(drop_mate_sfen).unwrap();
        let mut eng = SearchEngine::new(2).with_use_book(false);
        let stand_pat = eng.evaluate(&pos);
        assert!(stand_pat > 100);
        let score = run_qsearch_at(&mut eng, &mut pos, 50, 100, 4, 0);
        assert_eq!(
            score,
            MATE_SCORE - 5,
            "G*5b 1-ply drop mate at ply=4, qply=0 must return exact 27_995 even when stand_pat >= beta"
        );

        // 2. qply > 0 では 1 手詰め検出を行わず stand_pat (beta カット) を返す
        let mut pos_q1 = Position::from_sfen(drop_mate_sfen).unwrap();
        let mut eng_q1 = SearchEngine::new(2).with_use_book(false);
        let score_q1 = run_qsearch_at(&mut eng_q1, &mut pos_q1, 50, 100, 4, 1);
        assert_eq!(
            score_q1, 100,
            "qply > 0 must not invoke mate_1ply and must fall through to stand_pat cutoff"
        );

        // 3. 盤上静手 1 手詰め (4c5b): 捕獲なしで stand_pat < alpha でも正確に検出する
        let quiet_mate_sfen = "4k4/3p1p3/4GG3/9/9/9/r1r1g1g2/9/4K4 b - 1";
        let mut pos_quiet = Position::from_sfen(quiet_mate_sfen).unwrap();
        let mut eng_quiet = SearchEngine::new(2).with_use_book(false);
        assert!(eng_quiet.evaluate(&pos_quiet) < 0);
        let quiet_score = run_qsearch_at(&mut eng_quiet, &mut pos_quiet, -INF, INF, 3, 0);
        assert_eq!(quiet_score, MATE_SCORE - 4);

        // 4. 打ち歩詰め（P*5b）は反則のため 1 手詰めとして検出しない
        let uchifuzume_sfen = "3lkl3/3p1p3/4G4/9/9/9/9/9/4K4 b P 1";
        let mut pos_uchi = Position::from_sfen(uchifuzume_sfen).unwrap();
        let mut eng_uchi = SearchEngine::new(2).with_use_book(false);
        let uchi_eval = eng_uchi.evaluate(&pos_uchi);
        let uchi_score = run_qsearch_at(&mut eng_uchi, &mut pos_uchi, -INF, INF, 2, 0);
        assert_eq!(
            uchi_score, uchi_eval,
            "illegal pawn-drop mate (uchifuzume) must NOT be scored as 1-ply mate"
        );

        // 5. ピンされた攻撃駒による見かけの 1 手詰め（非合法）は検出しない
        //    4h 桂は 5f に紐づくが成れないため 4h5f は王手にならない。
        //    8g 先手玉を 7i へ外せば 4g5f は 1 手詰めだが、8g 先手玉では 3g 後手飛に横ピンされ非合法。
        let pinned_sfen = "9/9/9/3lnl3/3pkp3/3s1s3/1K3Gr2/5N3/9 b - 1";
        let mut pos_pin = Position::from_sfen(pinned_sfen).unwrap();
        assert!(!pos_pin.is_in_check(crate::types::Color::Black));
        assert!(!pos_pin.is_in_check(crate::types::Color::White));
        let mate_mv = Move::from_usi("4g5f").unwrap();
        assert!(
            !MoveGenerator::generate_legal_moves(&mut pos_pin).contains(&mate_mv),
            "4g5f must be illegal due to horizontal pin by 3g rook"
        );
        // 4g3g（飛車取り）のみ展開され、ピンされた 4g5f は 1 手詰めとして検出されない
        assert!(
            !MoveGenerator::has_mate_1ply(&mut pos_pin, true),
            "pinned Gold 4g5f must NOT be detected as a legal 1-ply mate"
        );
        let mut eng_pin = SearchEngine::new(2).with_use_book(false);
        let pin_eval = eng_pin.evaluate(&pos_pin);
        assert_eq!(
            run_qsearch_at(&mut eng_pin, &mut pos_pin, -INF, INF, 2, MAX_QSEARCH_PLY),
            pin_eval,
            "pinned position with qply=MAX_QSEARCH_PLY must return exact stand_pat"
        );
        // Sanity check: actual qply=0 capture (4g3g) returns -1524 (non-mate), never MATE_SCORE - 3
        let mut eng_pin_q0 = SearchEngine::new(2).with_use_book(false);
        assert_eq!(
            run_qsearch_at(&mut eng_pin_q0, &mut pos_pin, -INF, INF, 2, 0),
            -1524,
            "qply=0 on pinned fixture must resolve 4g3g capture cleanly instead of reporting mate"
        );
        // Sanity check: moving the Black king out of the pin makes 4g5f an exact 1-ply mate
        let unpinned_sfen = "9/9/9/3lnl3/3pkp3/3s1s3/5Gr2/5N3/2K6 b - 1";
        let mut pos_unpin = Position::from_sfen(unpinned_sfen).unwrap();
        assert!(MoveGenerator::generate_legal_moves(&mut pos_unpin).contains(&mate_mv));
        let mut eng_unpin = SearchEngine::new(2).with_use_book(false);
        assert_eq!(
            run_qsearch_at(&mut eng_unpin, &mut pos_unpin, -INF, INF, 2, 0),
            MATE_SCORE - 3
        );

        // 6. 入玉宣言勝ち (MATE_SCORE - ply) は 1 手詰め (MATE_SCORE - (ply + 1)) より優先される
        let mut decl_mate_pos =
            Position::from_sfen("RRBBGGGGK/SS7/9/9/9/9/3p1p3/4k4/9 b G2P 1").unwrap();
        assert!(!decl_mate_pos.is_in_check(crate::types::Color::Black));
        assert!(!decl_mate_pos.is_in_check(crate::types::Color::White));
        assert!(decl_mate_pos.can_declare_win());
        let mut eng_decl = SearchEngine::new(2).with_use_book(false);
        assert_eq!(
            run_qsearch_at(&mut eng_decl, &mut decl_mate_pos, -INF, INF, 5, 0),
            MATE_SCORE - 5,
            "27-point entering-king declaration win must take precedence over mate_1ply"
        );

        // 7. 4 回同一局面（通常千日手 = 0）は 1 手詰め検出より優先される
        let mut rep_pos = Position::from_sfen("4k4/3p1p3/4G4/9/9/9/9/9/4K4 b G 1").unwrap();
        let cycle = [
            Move::from_usi("5i4i").unwrap(),
            Move::from_usi("5a4a").unwrap(),
            Move::from_usi("4i5i").unwrap(),
            Move::from_usi("4a5a").unwrap(),
        ];
        for _ in 0..3 {
            for mv in cycle {
                assert!(
                    MoveGenerator::generate_legal_moves(&mut rep_pos).contains(&mv),
                    "repetition cycle move {} must be legal",
                    mv.to_usi()
                );
                rep_pos.do_move(mv);
            }
        }
        assert!(rep_pos.repetition_count() >= 4);
        let mut eng_rep = SearchEngine::new(2).with_use_book(false);
        assert_eq!(
            run_qsearch_at(&mut eng_rep, &mut rep_pos, -INF, INF, 4, 0),
            0,
            "fourfold repetition must take precedence over mate_1ply"
        );
    }
}
