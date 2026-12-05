use super::engine::{MATE_SCORE, SearchContext, SearchEngine};
use super::ordering::MoveOrderer;
use crate::board::Position;
use crate::movegen::MoveGenerator;
use std::sync::atomic::Ordering;

/// 静止探索 (Quiescence Search) + SEE Pruning
/// 通常探索の末端ノードで駒の取り合いが落ち着くまでキャプチャ手・成り手のみを再帰探索し、地平線効果を抑制する。
pub(super) fn quiescence(
    engine: &mut SearchEngine,
    pos: &mut Position,
    mut alpha: i32,
    beta: i32,
    ply: usize,
    ctx: &SearchContext,
) -> i32 {
    if let Some(early_score) = engine.check_node_and_time(pos, ply, ctx) {
        return early_score;
    }

    if pos.is_in_check(pos.side_to_move) {
        return quiescence_in_check(engine, pos, alpha, beta, ply, ctx);
    }

    // 王手されていない通常局面: 静的評価（立合いスコア）
    let stand_pat = engine.evaluate_at_ply(pos, ply);
    if stand_pat >= beta {
        return beta;
    }
    if stand_pat > alpha {
        alpha = stand_pat;
    }

    // 取り合い（捕獲手および成り手）のみを駒打ち抜きで ply 別再利用バッファへ直接生成
    MoveGenerator::generate_tactical_pseudo_legal_moves_into(pos, &mut engine.ply_raw_moves[ply]);
    MoveOrderer::score_tactical_into(
        &engine.ply_raw_moves[ply],
        &mut engine.ply_scored_moves[ply],
        pos,
    );
    let move_len = engine.ply_scored_moves[ply].len();

    for idx in 0..move_len {
        let scored = MoveOrderer::pick_best(&mut engine.ply_scored_moves[ply], idx);
        // SEE Pruning: score_tactical_into は SEE < 0 の駒取りに必ず負スコアを割り当てる
        // pick_best は降順で返すため、最初の負スコア到達時点で残りの全手も SEE < 0
        if scored.score < 0 {
            break;
        }

        let Some(score) = engine.with_pseudo_legal_move(pos, scored.mv, ply + 1, |eng, p| {
            -quiescence(eng, p, -beta, -alpha, ply + 1, ctx)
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
    ctx: &SearchContext,
) -> i32 {
    MoveGenerator::generate_pseudo_legal_moves_into(pos, &mut engine.ply_raw_moves[ply]);
    MoveOrderer::score_into(
        &engine.ply_raw_moves[ply],
        &mut engine.ply_scored_moves[ply],
        pos,
        None,
        &[None, None],
        None,
        Some(&engine.history),
    );
    let move_len = engine.ply_scored_moves[ply].len();

    let mut best_score = -MATE_SCORE + (ply as i32);
    let mut legal_moves = 0usize;

    for idx in 0..move_len {
        let scored = MoveOrderer::pick_best(&mut engine.ply_scored_moves[ply], idx);
        let Some(score) = engine.with_pseudo_legal_move(pos, scored.mv, ply + 1, |eng, p| {
            -quiescence(eng, p, -beta, -alpha, ply + 1, ctx)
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
