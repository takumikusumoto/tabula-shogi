use super::engine::{MATE_SCORE, SearchContext, SearchEngine};
use super::ordering::MoveOrderer;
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

    for idx in 0..move_len {
        let scored = MoveOrderer::pick_best(&mut engine.ply_move_scratch[ply].scored, idx);
        // SEE Pruning: score_tactical_into は SEE < 0 の駒取りに必ず負スコアを割り当てる
        // pick_best は降順で返すため、最初の負スコア到達時点で残りの全手も SEE < 0
        if scored.score < 0 {
            break;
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
}
