use super::engine::{MATE_SCORE, SearchContext, SearchEngine};
use super::ordering::MoveOrderer;
use super::pruning::{is_king_at_enemy_zone_border, is_king_entering_enemy_zone};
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

/// 王手中の静止探索（非王手フレームからアウトライン化）: stand-pat 禁止、遅延合法性チェック付きで全回避手を探索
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
        MoveGenerator::generate_pseudo_legal_moves_into(pos, &mut scratch.raw);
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
    let mut legal_moves = 0usize;

    for idx in 0..move_len {
        let scored = MoveOrderer::pick_best(&mut engine.ply_move_scratch[ply].scored, idx);
        let Some(score) = engine.with_pseudo_legal_move(pos, scored.mv, ply + 1, |eng, p| {
            -quiescence_inner(eng, p, -beta, -alpha, ply + 1, qply + 1, ctx)
        }) else {
            continue;
        };
        legal_moves += 1;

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

    if legal_moves == 0 {
        return -MATE_SCORE + (ply as i32);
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
}
