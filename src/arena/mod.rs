pub mod loop_pipeline;
pub mod match_runner;
pub mod sprt;
pub mod usi_match;
pub mod workspace;

pub use loop_pipeline::{
    DEFAULT_ARENA_TT_MB, DEFAULT_SPRT_ELO0, DEFAULT_SPRT_ELO1, DISTILLATION_TEACHER_WEIGHT,
    LoopArenaParams, LoopCliAction, LoopConfig, LoopTrainingParams, MAX_DATASET_SAMPLE_LIMIT,
    MAX_IIZ_RELABEL_PER_GEN, SelfImprovementLoop, loop_help_text, parse_loop_cli_args,
};
pub use match_runner::{
    DEFAULT_ARENA_MAX_NODES, DEFAULT_OVERTIME_MIN_WIN_RATE, MatchConfig, MatchResult, MatchRunner,
    OvertimePolicy,
};
pub use sprt::{
    PromotionVerdict, Sprt, SprtConfig, SprtMode, SprtStatus, elo_diff_from_win_rate,
    evaluate_promotion_verdict, win_rate,
};
pub use workspace::{GenerationMetrics, GenerationSummaryRow, LoopStoragePaths, LoopWorkspace};
