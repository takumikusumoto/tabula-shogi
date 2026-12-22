use super::dataset::{DatasetEntry, is_tactical_move};
use crate::board::Position;
use crate::eval::EvalMode;
use crate::search::{SearchEngine, SearchOutcome};
use crate::types::Move;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Default per-position node limit for Deep Relabeling searches.
pub const DEFAULT_RELABEL_MAX_NODES: u64 = 30_000;

/// Maximum absolute centipawn evaluation accepted into the Deep Relabeling teacher pool.
/// Mate scores and saturated/extreme tactical evaluations (`|eval| > 3000 cp`) are discarded.
pub const RELABEL_MAX_ABS_EVAL_CP: i32 = 3_000;

/// Configuration for Deep Relabeling with dynamic work distribution, aborted-search salvage,
/// and position hygiene filtering.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RelabelConfig {
    pub depth: u8,
    pub selfplay_depth: u8,
    pub max_nodes: u64,
    pub threads: usize,
    pub max_abs_eval_cp: i32,
}

impl RelabelConfig {
    pub fn new(depth: u8, selfplay_depth: u8, max_nodes: u64, threads: usize) -> Self {
        Self {
            depth,
            selfplay_depth,
            max_nodes,
            threads,
            max_abs_eval_cp: RELABEL_MAX_ABS_EVAL_CP,
        }
    }
}

/// Structured outcome of a Deep Relabeling pass.
#[derive(Debug, Clone)]
pub struct RelabelReport {
    pub entries: Vec<DatasetEntry>,
    pub attempted: usize,
    pub full: usize,
    pub salvaged: usize,
    pub discarded: usize,
    pub discarded_in_check: usize,
    pub discarded_non_quiet: usize,
    pub discarded_extreme_eval: usize,
    pub discarded_incomplete: usize,
    pub discarded_invalid_sfen: usize,
    pub min_accept_depth: u8,
}

impl RelabelReport {
    fn empty(min_accept_depth: u8) -> Self {
        Self {
            entries: Vec::new(),
            attempted: 0,
            full: 0,
            salvaged: 0,
            discarded: 0,
            discarded_in_check: 0,
            discarded_non_quiet: 0,
            discarded_extreme_eval: 0,
            discarded_incomplete: 0,
            discarded_invalid_sfen: 0,
            min_accept_depth,
        }
    }

    pub fn accepted_count(&self) -> usize {
        self.entries.len()
    }
}

/// Computes the minimum completed search depth required to salvage an `Aborted` relabeling search.
///
/// - When `relabel_depth > selfplay_depth`: `(selfplay_depth + 1).min(relabel_depth)`
///   so salvaged evaluations are strictly deeper than self-play.
/// - Otherwise: `relabel_depth.max(1)`.
#[inline]
pub fn compute_relabel_min_accept_depth(relabel_depth: u8, selfplay_depth: u8) -> u8 {
    if relabel_depth > selfplay_depth {
        selfplay_depth.saturating_add(1).min(relabel_depth)
    } else {
        relabel_depth.max(1)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum OutcomeDecision {
    Full(i32),
    Salvaged(i32),
    DiscardNonQuiet,
    DiscardExtremeEval,
    DiscardIncomplete,
}

#[inline]
fn classify_outcome(
    pos: &Position,
    outcome: SearchOutcome,
    relabel_depth: u8,
    min_accept_depth: u8,
    max_abs_eval_cp: i32,
) -> OutcomeDecision {
    let eval_limit = max_abs_eval_cp.max(0);
    let (score, best_move, is_full) = match outcome {
        SearchOutcome::Completed {
            depth,
            score,
            best_move,
        } if depth >= min_accept_depth => (score, best_move, depth >= relabel_depth),
        SearchOutcome::Aborted {
            completed_depth,
            fallback_score,
            best_move,
        } if completed_depth >= min_accept_depth => (fallback_score, best_move, false),
        // MateProven and DeclarationWin are terminal winning evaluations and intentionally
        // excluded by hygiene filtering.
        SearchOutcome::MateProven { .. } | SearchOutcome::DeclarationWin => {
            return OutcomeDecision::DiscardExtremeEval;
        }
        SearchOutcome::Completed { .. }
        | SearchOutcome::Aborted { .. }
        | SearchOutcome::Book { .. }
        | SearchOutcome::NoLegalMoves => return OutcomeDecision::DiscardIncomplete,
    };

    if score.saturating_abs() > eval_limit {
        return OutcomeDecision::DiscardExtremeEval;
    }
    if let Some(bm) = best_move
        && is_tactical_move(pos, bm)
    {
        return OutcomeDecision::DiscardNonQuiet;
    }
    if is_full {
        OutcomeDecision::Full(score)
    } else {
        OutcomeDecision::Salvaged(score)
    }
}

#[derive(Clone, Copy)]
struct AcceptedRelabel {
    index: usize,
    score: i32,
    salvaged: bool,
}

#[derive(Default)]
struct DiscardCounts {
    in_check: usize,
    non_quiet: usize,
    extreme_eval: usize,
    incomplete: usize,
    invalid_sfen: usize,
}

impl DiscardCounts {
    fn merge(&mut self, other: &Self) {
        self.in_check += other.in_check;
        self.non_quiet += other.non_quiet;
        self.extreme_eval += other.extreme_eval;
        self.incomplete += other.incomplete;
        self.invalid_sfen += other.invalid_sfen;
    }

    fn total(&self) -> usize {
        self.in_check + self.non_quiet + self.extreme_eval + self.incomplete + self.invalid_sfen
    }
}

#[derive(Default)]
struct WorkerOutput {
    accepted: Vec<AcceptedRelabel>,
    discards: DiscardCounts,
}

/// Re-evaluates up to `count` entries using `AtomicUsize` dynamic work distribution,
/// completed-iteration salvage for `Aborted` searches (`min_accept_depth`), and position
/// hygiene filtering (`is_in_check`, mate scores, and `|eval| > max_abs_eval_cp`).
pub fn relabel_deep_with_config(
    entries: &mut [DatasetEntry],
    count: usize,
    config: &RelabelConfig,
    eval_mode: &EvalMode,
) -> RelabelReport {
    let min_accept_depth = compute_relabel_min_accept_depth(config.depth, config.selfplay_depth);
    // Reject depth == 0 or max_nodes == 0 to avoid meaningless/corrupt overwrites.
    if config.depth == 0 || config.max_nodes == 0 {
        return RelabelReport::empty(min_accept_depth);
    }

    let target_len = count.min(entries.len());
    if target_len == 0 {
        return RelabelReport::empty(min_accept_depth);
    }

    let num_threads = config.threads.clamp(1, 64).min(target_len);
    let next_idx = AtomicUsize::new(0);
    let max_abs_eval_cp = config.max_abs_eval_cp.max(0);
    let relabel_depth = config.depth;
    let max_nodes = config.max_nodes;

    let mut worker_outputs: Vec<WorkerOutput> = Vec::with_capacity(num_threads);
    {
        let slice_ref: &[DatasetEntry] = &entries[..target_len];
        let next_idx_ref = &next_idx;
        std::thread::scope(|s| {
            let handles: Vec<_> = (0..num_threads)
                .map(|_| {
                    s.spawn(move || {
                        let mut engine = SearchEngine::new(4);
                        engine.set_eval_mode(eval_mode.clone());
                        engine.max_nodes = Some(max_nodes);
                        engine.use_book = false;

                        let mut out = WorkerOutput::default();
                        loop {
                            let idx = next_idx_ref.fetch_add(1, Ordering::Relaxed);
                            if idx >= target_len {
                                break;
                            }
                            let entry = &slice_ref[idx];
                            let mut pos = match Position::from_sfen(&entry.sfen) {
                                Ok(pos) => pos,
                                Err(_) => {
                                    out.discards.invalid_sfen += 1;
                                    continue;
                                }
                            };

                            // Hygiene filter: exclude positions where either king is in check.
                            if pos.is_in_check(pos.side_to_move)
                                || pos.is_in_check(pos.side_to_move.opposite())
                            {
                                out.discards.in_check += 1;
                                continue;
                            }

                            // Quiet pre-filter: skip positions whose recorded move is already a
                            // capture or promotion before spending Deep Relabeling search nodes.
                            if let Some(mv) = Move::from_usi(&entry.move_usi)
                                && is_tactical_move(&pos, mv)
                            {
                                out.discards.non_quiet += 1;
                                continue;
                            }

                            let outcome =
                                engine.search_fixed_depth_outcome(&mut pos, relabel_depth);
                            match classify_outcome(
                                &pos,
                                outcome,
                                relabel_depth,
                                min_accept_depth,
                                max_abs_eval_cp,
                            ) {
                                OutcomeDecision::Full(score) => {
                                    out.accepted.push(AcceptedRelabel {
                                        index: idx,
                                        score,
                                        salvaged: false,
                                    });
                                }
                                OutcomeDecision::Salvaged(score) => {
                                    out.accepted.push(AcceptedRelabel {
                                        index: idx,
                                        score,
                                        salvaged: true,
                                    });
                                }
                                OutcomeDecision::DiscardNonQuiet => {
                                    out.discards.non_quiet += 1;
                                }
                                OutcomeDecision::DiscardExtremeEval => {
                                    out.discards.extreme_eval += 1;
                                }
                                OutcomeDecision::DiscardIncomplete => {
                                    out.discards.incomplete += 1;
                                }
                            }
                        }
                        out
                    })
                })
                .collect();

            for handle in handles {
                if let Ok(out) = handle.join() {
                    worker_outputs.push(out);
                }
            }
        });
    }

    let mut report = RelabelReport::empty(min_accept_depth);
    report.attempted = target_len;

    let mut discards = DiscardCounts::default();
    let mut all_accepted: Vec<AcceptedRelabel> = Vec::new();
    for out in worker_outputs {
        discards.merge(&out.discards);
        all_accepted.extend(out.accepted);
    }

    // Preserve deterministic entry order independent of thread scheduling.
    all_accepted.sort_unstable_by_key(|item| item.index);
    report.entries.reserve(all_accepted.len());
    for item in all_accepted {
        entries[item.index].score = item.score;
        report.entries.push(entries[item.index].clone());
        if item.salvaged {
            report.salvaged += 1;
        } else {
            report.full += 1;
        }
    }

    report.discarded_in_check = discards.in_check;
    report.discarded_non_quiet = discards.non_quiet;
    report.discarded_extreme_eval = discards.extreme_eval;
    report.discarded_incomplete = discards.incomplete;
    report.discarded_invalid_sfen = discards.invalid_sfen;
    report.discarded = discards.total();

    report
}

/// サンプリングされたデータセットのうち指定件数をマルチスレッドで深い探索により再評価する (Deep Relabeling)
/// 戻り値: 深読み再評価で採用（完走または `min_accept_depth` 以上の中断救済）された衛生済みエントリのリスト
pub fn relabel_deep(
    entries: &mut [DatasetEntry],
    count: usize,
    depth: u8,
    threads: usize,
    eval_mode: &EvalMode,
) -> Vec<DatasetEntry> {
    let config = RelabelConfig::new(
        depth,
        depth.saturating_sub(2),
        DEFAULT_RELABEL_MAX_NODES,
        threads,
    );
    relabel_deep_with_config(entries, count, &config, eval_mode).entries
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::search::engine::MATE_SCORE;
    use crate::types::Move;

    #[test]
    fn classify_outcome_enforces_depth_and_eval_hygiene_boundaries() {
        let pos = Position::startpos();
        let mv = Move::from_usi("7g7f");
        // Exact boundary +/-3000 cp is accepted for quiet moves
        assert_eq!(
            classify_outcome(
                &pos,
                SearchOutcome::Completed {
                    depth: 4,
                    score: 3000,
                    best_move: mv,
                },
                4,
                3,
                RELABEL_MAX_ABS_EVAL_CP,
            ),
            OutcomeDecision::Full(3000)
        );
        assert_eq!(
            classify_outcome(
                &pos,
                SearchOutcome::Completed {
                    depth: 4,
                    score: -3000,
                    best_move: mv,
                },
                4,
                3,
                RELABEL_MAX_ABS_EVAL_CP,
            ),
            OutcomeDecision::Full(-3000)
        );

        // Tactical capture and promotion best moves are discarded as non-quiet
        let cap_pos = Position::from_sfen(
            "lnsgkgsnl/1r5b1/pppppp1pp/9/6p2/6P2/PPPPPP1PP/1B5R1/LNSGKGSNL b - 1",
        )
        .unwrap();
        let cap_mv = Move::from_usi("3f3e");
        assert_eq!(
            classify_outcome(
                &cap_pos,
                SearchOutcome::Completed {
                    depth: 4,
                    score: 120,
                    best_move: cap_mv,
                },
                4,
                3,
                RELABEL_MAX_ABS_EVAL_CP,
            ),
            OutcomeDecision::DiscardNonQuiet
        );
        let prom_mv = Move::from_usi("7g7f+");
        assert_eq!(
            classify_outcome(
                &pos,
                SearchOutcome::Completed {
                    depth: 4,
                    score: 120,
                    best_move: prom_mv,
                },
                4,
                3,
                RELABEL_MAX_ABS_EVAL_CP,
            ),
            OutcomeDecision::DiscardNonQuiet
        );

        // +/-3001 cp and i32::MIN are excluded without overflow
        assert_eq!(
            classify_outcome(
                &pos,
                SearchOutcome::Completed {
                    depth: 4,
                    score: i32::MIN,
                    best_move: mv,
                },
                4,
                3,
                RELABEL_MAX_ABS_EVAL_CP,
            ),
            OutcomeDecision::DiscardExtremeEval
        );
        assert_eq!(
            classify_outcome(
                &pos,
                SearchOutcome::Completed {
                    depth: 4,
                    score: 3001,
                    best_move: mv,
                },
                4,
                3,
                RELABEL_MAX_ABS_EVAL_CP,
            ),
            OutcomeDecision::DiscardExtremeEval
        );
        assert_eq!(
            classify_outcome(
                &pos,
                SearchOutcome::Completed {
                    depth: 4,
                    score: -3001,
                    best_move: mv,
                },
                4,
                3,
                RELABEL_MAX_ABS_EVAL_CP,
            ),
            OutcomeDecision::DiscardExtremeEval
        );

        // Aborted at completed_depth >= min_accept_depth is salvaged if within eval bound
        assert_eq!(
            classify_outcome(
                &pos,
                SearchOutcome::Aborted {
                    completed_depth: 3,
                    fallback_score: -450,
                    best_move: mv,
                },
                4,
                3,
                RELABEL_MAX_ABS_EVAL_CP,
            ),
            OutcomeDecision::Salvaged(-450)
        );
        // Aborted at completed_depth >= min_accept_depth with extreme eval is excluded
        assert_eq!(
            classify_outcome(
                &pos,
                SearchOutcome::Aborted {
                    completed_depth: 3,
                    fallback_score: 3500,
                    best_move: mv,
                },
                4,
                3,
                RELABEL_MAX_ABS_EVAL_CP,
            ),
            OutcomeDecision::DiscardExtremeEval
        );
        // Aborted below min_accept_depth is discarded as incomplete
        assert_eq!(
            classify_outcome(
                &pos,
                SearchOutcome::Aborted {
                    completed_depth: 2,
                    fallback_score: 50,
                    best_move: mv,
                },
                4,
                3,
                RELABEL_MAX_ABS_EVAL_CP,
            ),
            OutcomeDecision::DiscardIncomplete
        );

        // MateProven and DeclarationWin are excluded as extreme terminal evaluations;
        // Book and NoLegalMoves are excluded as incomplete.
        assert_eq!(
            classify_outcome(
                &pos,
                SearchOutcome::MateProven {
                    score: MATE_SCORE - 1,
                    best_move: mv,
                },
                4,
                3,
                RELABEL_MAX_ABS_EVAL_CP,
            ),
            OutcomeDecision::DiscardExtremeEval
        );
        assert_eq!(
            classify_outcome(
                &pos,
                SearchOutcome::DeclarationWin,
                4,
                3,
                RELABEL_MAX_ABS_EVAL_CP,
            ),
            OutcomeDecision::DiscardExtremeEval
        );
        assert_eq!(
            classify_outcome(
                &pos,
                SearchOutcome::Book {
                    best_move: mv.unwrap(),
                },
                4,
                3,
                RELABEL_MAX_ABS_EVAL_CP,
            ),
            OutcomeDecision::DiscardIncomplete
        );
        assert_eq!(
            classify_outcome(
                &pos,
                SearchOutcome::NoLegalMoves,
                4,
                3,
                RELABEL_MAX_ABS_EVAL_CP,
            ),
            OutcomeDecision::DiscardIncomplete
        );
    }

    #[test]
    fn relabel_deep_with_config_discards_declaration_win_as_extreme_eval() {
        use crate::movegen::MoveGenerator;

        let black_decl_sfen = "K4+P+L+N+S/3GGSS2/4PP3/9/9/9/9/9/8k b 2R1B3P 1";
        let white_decl_sfen = "K8/9/9/9/9/9/3pp4/2ssgg3/+s+n+l+p4k w 2r1b2p 1";
        let startpos_sfen = Position::startpos().to_sfen();

        let mut black_decl_pos = Position::from_sfen(black_decl_sfen).unwrap();
        assert!(black_decl_pos.can_declare_win());
        assert!(!black_decl_pos.is_in_check(black_decl_pos.side_to_move));
        assert!(!black_decl_pos.is_in_check(black_decl_pos.side_to_move.opposite()));
        let black_quiet_mv = Move::from_usi("9a8a").unwrap();
        assert!(MoveGenerator::generate_legal_moves(&mut black_decl_pos).contains(&black_quiet_mv));
        assert!(!is_tactical_move(&black_decl_pos, black_quiet_mv));

        let mut white_decl_pos = Position::from_sfen(white_decl_sfen).unwrap();
        assert!(white_decl_pos.can_declare_win());
        assert!(!white_decl_pos.is_in_check(white_decl_pos.side_to_move));
        assert!(!white_decl_pos.is_in_check(white_decl_pos.side_to_move.opposite()));
        let white_quiet_mv = Move::from_usi("1i2i").unwrap();
        assert!(MoveGenerator::generate_legal_moves(&mut white_decl_pos).contains(&white_quiet_mv));
        assert!(!is_tactical_move(&white_decl_pos, white_quiet_mv));

        let mut entries = vec![
            DatasetEntry {
                sfen: black_decl_sfen.to_string(),
                score: 0,
                result: 1.0,
                move_usi: black_quiet_mv.to_usi(),
            },
            DatasetEntry {
                sfen: startpos_sfen.clone(),
                score: 0,
                result: 0.5,
                move_usi: "7g7f".to_string(),
            },
            DatasetEntry {
                sfen: white_decl_sfen.to_string(),
                score: 0,
                result: 1.0,
                move_usi: white_quiet_mv.to_usi(),
            },
        ];

        let cfg = RelabelConfig::new(2, 1, DEFAULT_RELABEL_MAX_NODES, 1);
        let report = relabel_deep_with_config(&mut entries, 3, &cfg, &EvalMode::Hce);

        assert_eq!(report.attempted, 3);
        assert_eq!(report.entries.len(), 1);
        assert_eq!(report.entries[0].sfen, startpos_sfen);
        assert_eq!(report.discarded_extreme_eval, 2);
        assert_eq!(report.discarded_incomplete, 0);
        assert_eq!(report.discarded_in_check, 0);
        assert_eq!(report.discarded_non_quiet, 0);
        assert_eq!(report.discarded, 2);
    }
}
