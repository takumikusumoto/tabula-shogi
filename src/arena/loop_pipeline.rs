use super::match_runner::{
    DEFAULT_OVERTIME_MIN_WIN_RATE, MatchConfig, MatchResult, MatchRunner, OvertimePolicy,
};
use super::sprt::SprtConfig;
pub use super::workspace::{GenerationMetrics, LoopStoragePaths};
use super::workspace::{GenerationSummaryRow, LoopWorkspace};
use crate::eval::EvalMode;
use crate::eval::halfkp::HalfKPEvaluator;
use crate::eval::halfkp_trainer::{
    HalfKPInitPolicy, HalfKPTargetPolicy, HalfKPTrainProgress, HalfKPTrainSessionConfig,
    HalfKPTrainSource, MAX_BATCH_SIZE, train_halfkp_session_with_progress,
};
use crate::selfplay::dataset::{
    DatasetEntry, DatasetHandler, is_hygienic_quiet_entry, is_relabel_candidate_quiet,
};
use crate::selfplay::{
    DEFAULT_RELABEL_MAX_NODES, RELABEL_MAX_ABS_EVAL_CP, RelabelConfig, SelfPlayConfig,
    SelfPlayManager, next_cli_arg, parse_cli_arg, relabel_deep_with_config, split_cli_flag,
};
use std::io::ErrorKind;
use std::sync::Arc;

/// やねうら王流 IIZ (多重反復雑巾絞り) で 1 世代あたり深読み再評価する最大局面数
pub const MAX_IIZ_RELABEL_PER_GEN: usize = 5_000;
/// データセットサンプリング時の最大局面数上限
pub const MAX_DATASET_SAMPLE_LIMIT: usize = 100_000;
/// 学習バッチにおける深読み再評価プール (`deep_dataset.tsv`) の優先ブレンド比率 (80%)
pub const TRAINING_DEEP_POOL_RATIO: f64 = 0.8;
/// 教師ターゲット作成時の評価スコア重み (80%)
pub const DISTILLATION_TEACHER_WEIGHT: f32 = 0.8;
/// アリーナ対戦の既定 TT サイズ (MiB)
pub const DEFAULT_ARENA_TT_MB: usize = 16;
/// ループ内昇格 SPRT の既定 H0 Elo
pub const DEFAULT_SPRT_ELO0: f64 = 0.0;
/// ループ内昇格 SPRT の既定 H1 Elo
pub const DEFAULT_SPRT_ELO1: f64 = 50.0;
/// 底10シグモイド勝率変換 `1 / (1 + 10^(-score / K))` のデフォルトスケール係数
/// (`K = 1600.0`, 自然対数換算 `T = K / ln(10) ≈ 695 cp` で勝率 ~73%, `1600 cp` で ~90.9%)
pub use crate::eval::halfkp_trainer::DEFAULT_SIGMOID_K;

/// 自己対局・アリーナ対戦パラメータ
#[derive(Clone, Debug, PartialEq)]
pub struct LoopArenaParams {
    pub eval_pairs: usize,
    pub max_eval_pairs: Option<usize>,
    pub threads: usize,
    pub depth: u8,
    pub selfplay_nodes: Option<u64>,
    pub arena_depth: Option<u8>,
    pub arena_tt_mb: usize,
    pub sprt_elo0: f64,
    pub sprt_elo1: f64,
    pub overtime_min_win_rate: f64,
    pub min_promotion_games: usize,
}

impl Default for LoopArenaParams {
    fn default() -> Self {
        Self {
            eval_pairs: 15,
            max_eval_pairs: None,
            threads: 2,
            depth: 2,
            selfplay_nodes: None,
            arena_depth: None,
            arena_tt_mb: DEFAULT_ARENA_TT_MB,
            sprt_elo0: DEFAULT_SPRT_ELO0,
            sprt_elo1: DEFAULT_SPRT_ELO1,
            overtime_min_win_rate: DEFAULT_OVERTIME_MIN_WIN_RATE,
            min_promotion_games: 20,
        }
    }
}

impl LoopArenaParams {
    /// 実効アリーナ探索深さ（未指定時は自己対局深さ `depth` を使用）
    pub fn effective_arena_depth(&self) -> u8 {
        self.arena_depth.unwrap_or(self.depth)
    }

    /// 実効最大アリーナペア数（未指定時は標準延長ポリシーの `eval_pairs * 3`）
    pub fn effective_max_eval_pairs(&self) -> usize {
        self.max_eval_pairs
            .unwrap_or_else(|| OvertimePolicy::standard(self.eval_pairs).max_pairs)
    }

    /// アリーナ対戦に適用する動的延長ポリシー
    pub fn overtime_policy(&self) -> OvertimePolicy {
        let mut overtime = OvertimePolicy::standard(self.eval_pairs);
        overtime.max_pairs = self.effective_max_eval_pairs();
        overtime.min_win_rate = self.overtime_min_win_rate;
        overtime
    }
}

/// Candidate 学習・Deep Relabeling・データセット抽出ハイパーパラメータ
#[derive(Clone, Debug, PartialEq)]
pub struct LoopTrainingParams {
    pub epochs: usize,
    pub lr: f32,
    pub batch_size: usize,
    pub relabel_count: usize,
    pub relabel_depth: Option<u8>,
    pub relabel_max_nodes: u64,
    pub max_dataset_samples: usize,
    pub replay_window: usize,
    pub teacher_weight: f32,
}

impl Default for LoopTrainingParams {
    fn default() -> Self {
        Self {
            epochs: 3,
            lr: 0.001,
            batch_size: 1024,
            relabel_count: MAX_IIZ_RELABEL_PER_GEN,
            relabel_depth: None,
            relabel_max_nodes: DEFAULT_RELABEL_MAX_NODES,
            max_dataset_samples: MAX_DATASET_SAMPLE_LIMIT,
            replay_window: 0,
            teacher_weight: DISTILLATION_TEACHER_WEIGHT,
        }
    }
}

impl LoopTrainingParams {
    /// 実効 Deep Relabeling 深さ（未指定時は `selfplay_depth + 2`）
    pub fn effective_relabel_depth(&self, selfplay_depth: u8) -> u8 {
        self.relabel_depth
            .unwrap_or_else(|| selfplay_depth.saturating_add(2))
    }
}

/// 自律的自己改善ループ全体設定
#[derive(Clone, Debug, PartialEq)]
pub struct LoopConfig {
    pub iterations: usize,
    pub start_iteration: Option<usize>,
    pub games_per_iteration: usize,
    pub bootstrap_only: bool,
    pub arena: LoopArenaParams,
    pub training: LoopTrainingParams,
    pub paths: LoopStoragePaths,
}

impl Default for LoopConfig {
    fn default() -> Self {
        Self {
            iterations: 3,
            start_iteration: None,
            games_per_iteration: 120,
            bootstrap_only: false,
            arena: LoopArenaParams::default(),
            training: LoopTrainingParams::default(),
            paths: LoopStoragePaths::default(),
        }
    }
}

impl LoopConfig {
    /// 全数値・範囲・整合性を fail-closed 検証する
    pub fn validate(&self) -> Result<(), String> {
        if self.iterations == 0 {
            return Err("Invalid --iterations: 0 (must be >= 1)".to_string());
        }
        if self.games_per_iteration == 0 {
            return Err("Invalid --games: 0 (must be >= 1)".to_string());
        }
        if self.arena.threads == 0 {
            return Err("Invalid --threads: 0 (must be >= 1)".to_string());
        }
        if self.arena.depth == 0 {
            return Err("Invalid --depth: 0 (must be >= 1)".to_string());
        }
        if self.arena.selfplay_nodes == Some(0) {
            return Err("Invalid --selfplay-nodes: 0 (must be >= 1)".to_string());
        }
        if self.arena.arena_depth == Some(0) {
            return Err("Invalid --arena-depth: 0 (must be >= 1)".to_string());
        }
        if self.arena.eval_pairs == 0 {
            return Err("Invalid --eval-pairs: 0 (must be >= 1)".to_string());
        }
        if let Some(max_pairs) = self.arena.max_eval_pairs
            && max_pairs < self.arena.eval_pairs
        {
            return Err(format!(
                "Invalid --max-eval-pairs: {} (must be >= --eval-pairs {})",
                max_pairs, self.arena.eval_pairs
            ));
        }
        if self.arena.arena_tt_mb == 0 {
            return Err("Invalid --arena-tt-mb: 0 (must be >= 1)".to_string());
        }
        if !self.arena.sprt_elo0.is_finite() {
            return Err(format!(
                "Invalid --sprt-elo0: {} (must be finite)",
                self.arena.sprt_elo0
            ));
        }
        if !self.arena.sprt_elo1.is_finite() {
            return Err(format!(
                "Invalid --sprt-elo1: {} (must be finite)",
                self.arena.sprt_elo1
            ));
        }
        if self.arena.sprt_elo1 <= self.arena.sprt_elo0 {
            return Err(format!(
                "Invalid SPRT bounds: --sprt-elo1 ({}) must be strictly greater than --sprt-elo0 ({})",
                self.arena.sprt_elo1, self.arena.sprt_elo0
            ));
        }
        if !self.arena.overtime_min_win_rate.is_finite()
            || self.arena.overtime_min_win_rate <= 0.0
            || self.arena.overtime_min_win_rate >= 1.0
        {
            return Err(format!(
                "Invalid --overtime-min-win-rate: {} (must be finite and strictly within (0.0, 1.0))",
                self.arena.overtime_min_win_rate
            ));
        }
        if self.training.epochs == 0 {
            return Err("Invalid --epochs: 0 (must be >= 1)".to_string());
        }
        if !self.training.lr.is_finite() || self.training.lr <= 0.0 {
            return Err(format!(
                "Invalid --lr: {} (must be positive and finite)",
                self.training.lr
            ));
        }
        if self.training.batch_size == 0 || self.training.batch_size > MAX_BATCH_SIZE {
            return Err(format!(
                "Invalid --batch-size: {} (must be between 1 and {})",
                self.training.batch_size, MAX_BATCH_SIZE
            ));
        }
        if self.training.relabel_depth == Some(0) {
            return Err("Invalid --relabel-depth: 0 (must be >= 1)".to_string());
        }
        if self.arena.selfplay_nodes.is_some() && self.training.relabel_depth.is_none() {
            return Err(
                "Invalid configuration: --selfplay-nodes requires explicit --relabel-depth <D> (refusing silent fallback to --depth + 2)"
                    .to_string(),
            );
        }
        if self.training.relabel_count > 0 && self.training.relabel_max_nodes == 0 {
            return Err(
                "Invalid --relabel-max-nodes: 0 (must be >= 1 when --relabel-count > 0)"
                    .to_string(),
            );
        }
        if self.training.max_dataset_samples == 0 {
            return Err("Invalid --max-dataset-samples: 0 (must be >= 1)".to_string());
        }
        if !self.training.teacher_weight.is_finite()
            || !(0.0..=1.0).contains(&self.training.teacher_weight)
        {
            return Err(format!(
                "Invalid --teacher-weight: {} (must be finite and within [0.0, 1.0])",
                self.training.teacher_weight
            ));
        }
        for (label, path) in [
            ("--state", &self.paths.state_path),
            ("--data", &self.paths.data_path),
            ("--deep-data", &self.paths.deep_data_path),
            ("--best", &self.paths.best_model_path),
            ("--candidate", &self.paths.candidate_model_path),
            ("--candidate-ckpt", &self.paths.candidate_ckpt_path),
            ("--summary", &self.paths.summary_path),
        ] {
            if path.trim().is_empty() {
                return Err(format!("Invalid {label}: path must not be empty"));
            }
        }
        Ok(())
    }
}

/// Parsed CLI action for `tabula-shogi loop`.
#[derive(Clone, Debug, PartialEq)]
pub enum LoopCliAction {
    Help,
    Run(Box<LoopConfig>),
}

/// Help message for `tabula-shogi loop`.
pub fn loop_help_text() -> &'static str {
    r#"TabulaShogi Autonomous Self-Improvement Loop (HalfKP)
USAGE:
    tabula-shogi loop [OPTIONS]

OPTIONS:
    -i, --iterations <N>          Number of improvement generations [default: 3]
    -g, --games <N>               Self-play games per generation [default: 120]
    -p, --eval-pairs <N>          Evaluation game pairs per generation [default: 15]
        --max-eval-pairs <N>      Max arena pairs including overtime [default: 3 * eval-pairs]
    -t, --threads <T>             Worker threads [default: 2]
    -d, --depth <D>               Self-play search depth (and opening temperature-sampling depth) [default: 2]
        --selfplay-nodes <N>      Fixed node budget per post-opening deterministic self-play move;
                                  opening temperature-sampling plies remain on shallow fixed-depth (--depth);
                                  requires explicit --relabel-depth <D> [default: off]
        --arena-depth <D>         Arena match search depth [default: same as --depth]
        --arena-tt-mb <MB>        Arena transposition table size in MiB [default: 16]
        --sprt-elo0 <FLOAT>       SPRT H0 Elo bound [default: 0.0]
        --sprt-elo1 <FLOAT>       SPRT H1 Elo bound (must satisfy elo1 > elo0) [default: 50.0]
        --overtime-min-win-rate <FLOAT>
                                  Min Candidate win rate in (0.0, 1.0) to trigger SPRT overtime [default: 0.52]
        --min-games <N>           Minimum evaluation games for promotion [default: 20]
    -e, --epochs <E>              HalfKP training epochs per generation [default: 3]
        --lr <FLOAT>              Learning rate [default: 0.001]
    -b, --batch-size <N>          Mini-batch size [default: 1024]
        --relabel-count <N>       Positions to Deep Relabel per generation (0 skips) [default: 5000]
        --relabel-depth <D>       Deep Relabeling search depth (required with --selfplay-nodes) [default: depth + 2]
        --relabel-max-nodes <N>   Max nodes per position in Deep Relabeling [default: 30000]
        --max-dataset-samples <N> Max blended training positions per generation [default: 100000]
        --replay-window <N>       Cap sampling to trailing N passing entries per pool (0 = unlimited) [default: 0]
        --teacher-weight <FLOAT>  Search score weight in [0.0, 1.0] [default: 0.8]
        --bootstrap-only          Run Champion-only self-play & Deep Relabeling only (no training/arena/state writes)
        --data <PATH>             Path to cumulative training dataset [default: data/loop_dataset.tsv]
        --deep-data <PATH>        Path to deep distilled position pool [default: data/deep_dataset.tsv]
        --best <PATH>             Path to Champion Evaluation Model [default: models/best_halfkp.bin]
        --candidate <PATH>        Path to Candidate Evaluation Model [default: models/candidate_halfkp.bin]
        --candidate-ckpt <PATH>   Path to Candidate Training Checkpoint [default: models/candidate_halfkp_ckpt.bin]
        --summary <PATH>          Path to CSV progress summary log [default: data/loop_summary.csv]
        --start-iter <N>          Explicit generation starting number
        --state <PATH>            Path to generation state file [default: data/loop_state.txt]
    -h, --help                    Print this help message
"#
}

/// Strictly parses and validates `tabula-shogi loop` CLI arguments without warning fallbacks.
pub fn parse_loop_cli_args(args: &[String]) -> Result<LoopCliAction, String> {
    if args.iter().any(|arg| arg == "--help" || arg == "-h") {
        return Ok(LoopCliAction::Help);
    }

    let mut config = LoopConfig::default();
    let mut i = 0usize;
    while i < args.len() {
        let (flag, inline_val) = split_cli_flag(args[i].as_str());
        match flag {
            "--iterations" | "-i" => {
                config.iterations = parse_cli_arg(args, &mut i, flag, inline_val)?;
            }
            "--games" | "-g" => {
                config.games_per_iteration = parse_cli_arg(args, &mut i, flag, inline_val)?;
            }
            "--eval-pairs" | "-p" => {
                config.arena.eval_pairs = parse_cli_arg(args, &mut i, flag, inline_val)?;
            }
            "--max-eval-pairs" => {
                config.arena.max_eval_pairs = Some(parse_cli_arg(args, &mut i, flag, inline_val)?);
            }
            "--threads" | "-t" => {
                config.arena.threads = parse_cli_arg(args, &mut i, flag, inline_val)?;
            }
            "--depth" | "-d" => {
                config.arena.depth = parse_cli_arg(args, &mut i, flag, inline_val)?;
            }
            "--selfplay-nodes" => {
                config.arena.selfplay_nodes = Some(parse_cli_arg(args, &mut i, flag, inline_val)?);
            }
            "--arena-depth" => {
                config.arena.arena_depth = Some(parse_cli_arg(args, &mut i, flag, inline_val)?);
            }
            "--arena-tt-mb" => {
                config.arena.arena_tt_mb = parse_cli_arg(args, &mut i, flag, inline_val)?;
            }
            "--sprt-elo0" => {
                config.arena.sprt_elo0 = parse_cli_arg(args, &mut i, flag, inline_val)?;
            }
            "--sprt-elo1" => {
                config.arena.sprt_elo1 = parse_cli_arg(args, &mut i, flag, inline_val)?;
            }
            "--overtime-min-win-rate" => {
                config.arena.overtime_min_win_rate = parse_cli_arg(args, &mut i, flag, inline_val)?;
            }
            "--min-games" => {
                config.arena.min_promotion_games = parse_cli_arg(args, &mut i, flag, inline_val)?;
            }
            "--epochs" | "-e" => {
                config.training.epochs = parse_cli_arg(args, &mut i, flag, inline_val)?;
            }
            "--lr" => {
                config.training.lr = parse_cli_arg(args, &mut i, flag, inline_val)?;
            }
            "--batch-size" | "-b" => {
                config.training.batch_size = parse_cli_arg(args, &mut i, flag, inline_val)?;
            }
            "--relabel-count" => {
                config.training.relabel_count = parse_cli_arg(args, &mut i, flag, inline_val)?;
            }
            "--relabel-depth" => {
                config.training.relabel_depth =
                    Some(parse_cli_arg(args, &mut i, flag, inline_val)?);
            }
            "--relabel-max-nodes" => {
                config.training.relabel_max_nodes = parse_cli_arg(args, &mut i, flag, inline_val)?;
            }
            "--max-dataset-samples" => {
                config.training.max_dataset_samples =
                    parse_cli_arg(args, &mut i, flag, inline_val)?;
            }
            "--replay-window" => {
                config.training.replay_window = parse_cli_arg(args, &mut i, flag, inline_val)?;
            }
            "--teacher-weight" => {
                config.training.teacher_weight = parse_cli_arg(args, &mut i, flag, inline_val)?;
            }
            "--bootstrap-only" => {
                if inline_val.is_some() {
                    return Err(format!("Flag '{flag}' does not take a value"));
                }
                config.bootstrap_only = true;
            }
            "--data" => {
                config.paths.data_path = next_cli_arg(args, &mut i, flag, inline_val)?.to_string();
            }
            "--deep-data" => {
                config.paths.deep_data_path =
                    next_cli_arg(args, &mut i, flag, inline_val)?.to_string();
            }
            "--best" => {
                config.paths.best_model_path =
                    next_cli_arg(args, &mut i, flag, inline_val)?.to_string();
            }
            "--candidate" => {
                config.paths.candidate_model_path =
                    next_cli_arg(args, &mut i, flag, inline_val)?.to_string();
            }
            "--candidate-ckpt" => {
                config.paths.candidate_ckpt_path =
                    next_cli_arg(args, &mut i, flag, inline_val)?.to_string();
            }
            "--summary" => {
                config.paths.summary_path =
                    next_cli_arg(args, &mut i, flag, inline_val)?.to_string();
            }
            "--start-iter" => {
                config.start_iteration = Some(parse_cli_arg(args, &mut i, flag, inline_val)?);
            }
            "--state" => {
                config.paths.state_path = next_cli_arg(args, &mut i, flag, inline_val)?.to_string();
            }
            other => {
                return Err(format!(
                    "Unknown argument: '{other}'. Run 'tabula-shogi loop --help' for usage."
                ));
            }
        }
        i += 1;
    }

    config.validate()?;
    Ok(LoopCliAction::Run(Box::new(config)))
}

/// Generation-scoped RAII guard for temporary Candidate exploration self-play files.
struct TempFileGuard(String);

impl TempFileGuard {
    fn path(&self) -> &str {
        &self.0
    }
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

pub struct SelfImprovementLoop;

impl SelfImprovementLoop {
    /// 自律的自己改善ループを実行 (本格 HalfKP 204,120次元)
    pub fn run(config: &LoopConfig) -> Result<(), String> {
        config.validate().inspect_err(|e| {
            eprintln!("[Fatal Error] Invalid loop configuration: {e}");
        })?;

        let effective_relabel_depth = config.training.effective_relabel_depth(config.arena.depth);
        let effective_arena_depth = config.arena.effective_arena_depth();
        let effective_max_eval_pairs = config.arena.effective_max_eval_pairs();

        println!("============================================================");
        println!("=== TabulaShogi Autonomous Self-Improvement Loop (HalfKP) ===");
        if config.bootstrap_only {
            println!("Mode: BootstrapOnly (Champion-only self-play + Deep Relabeling)");
        }
        println!(
            "Iterations: {}, Games/Iter: {}, EvalPairs: {} (max {}, {}..{} games)",
            config.iterations,
            config.games_per_iteration,
            config.arena.eval_pairs,
            effective_max_eval_pairs,
            config.arena.eval_pairs.saturating_mul(2),
            effective_max_eval_pairs.saturating_mul(2)
        );
        let selfplay_nodes_desc = config
            .arena
            .selfplay_nodes
            .map_or_else(|| "off (fixed-depth)".to_string(), |n| n.to_string());
        println!(
            "Threads: {}, SelfPlayDepth: {}, SelfPlayNodes: {}, ArenaDepth: {}, ArenaTT: {} MiB, SPRT: [{:.1}, {:.1}], OvertimeMinWR: {:.2}",
            config.arena.threads,
            config.arena.depth,
            selfplay_nodes_desc,
            effective_arena_depth,
            config.arena.arena_tt_mb,
            config.arena.sprt_elo0,
            config.arena.sprt_elo1,
            config.arena.overtime_min_win_rate
        );
        let replay_window_desc = if config.training.replay_window == 0 {
            "unlimited".to_string()
        } else {
            config.training.replay_window.to_string()
        };
        println!(
            "Epochs: {}, LR: {}, BatchSize: {}, MaxDatasetSamples: {}, ReplayWindow: {}, TeacherWeight: {:.2}",
            config.training.epochs,
            config.training.lr,
            config.training.batch_size,
            config.training.max_dataset_samples,
            replay_window_desc,
            config.training.teacher_weight
        );
        println!(
            "Relabel: count={}, depth={}, max_nodes={}",
            config.training.relabel_count,
            effective_relabel_depth,
            config.training.relabel_max_nodes
        );
        println!("Dataset: {}", config.paths.data_path);
        println!("Best Model: {}", config.paths.best_model_path);
        println!("Candidate Model: {}", config.paths.candidate_model_path);
        println!("Candidate Ckpt: {}", config.paths.candidate_ckpt_path);
        println!("Min Promotion Games: {}", config.arena.min_promotion_games);
        println!("Summary Log: {}", config.paths.summary_path);
        println!("============================================================");

        let workspace = LoopWorkspace::open(config.paths.clone()).inspect_err(|e| {
            eprintln!("[Fatal Error] {e}");
        })?;
        let mut current_best_eval = workspace.load_champion().inspect_err(|e| {
            eprintln!("[Fatal Error] {e}");
        })?;
        let start_gen = workspace
            .resolve_start_generation(config.start_iteration)
            .inspect_err(|e| {
                eprintln!("[Fatal Error] {e}");
            })?;
        println!(
            "Cumulative Generation Offset: Starting at Gen {}",
            start_gen
        );

        if config.bootstrap_only {
            return Self::run_bootstrap_only(config, &workspace, &current_best_eval, start_gen);
        }

        for round in 1..=config.iterations {
            let cur_gen = start_gen.checked_add(round - 1).ok_or_else(|| {
                let err_msg = format!(
                    "[Fatal Error] Generation counter overflow (start_gen={start_gen}, round={round})"
                );
                eprintln!("{err_msg}");
                err_msg
            })?;
            let gen_start_instant = std::time::Instant::now();
            println!(
                "\n>>> Generation {} (Round {} / {}) <<<",
                cur_gen, round, config.iterations
            );

            // Step 1: 自己対局データ生成 (I/O障害やworker異常時は fail-closed で即座に中断)
            // 世代開始時点のバイト長を記録し、Step 2 の Deep Relabeling で当該世代全体
            // (Champion + Candidate) から均等サンプリングできるようにする
            let gen_start_byte_offset =
                DatasetHandler::file_byte_len_or_zero(&workspace.paths().data_path)
                    .map_err(|e| {
                        format!(
                            "Failed to inspect dataset file '{}': {e}",
                            workspace.paths().data_path
                        )
                    })
                    .inspect_err(|e| {
                        eprintln!("[Fatal Error] {e}");
                    })?;
            let gen_seed = 0x9E3779B97F4A7C15u64
                .wrapping_add((cur_gen as u64).wrapping_mul(0x517cc1b727220a95));
            let cand_explore_guard = match Self::generate_selfplay_data(
                config.games_per_iteration,
                &config.arena,
                &workspace,
                &current_best_eval,
                cur_gen,
                gen_seed,
            ) {
                Ok(guard) => guard,
                Err(e) => {
                    let err_msg = format!(
                        "[Fatal Error] Step 1 Self-play failed in Gen {cur_gen}: {e}. Aborting pipeline to prevent training on corrupt/incomplete data."
                    );
                    eprintln!("{err_msg}");
                    return Err(err_msg);
                }
            };

            // Step 2: データセット準備 & IIZ 深読み再評価 (永続化障害は fail-closed)
            let prep_result = Self::prepare_training_dataset(
                &workspace,
                &config.arena,
                &config.training,
                gen_seed,
                gen_start_byte_offset,
                cand_explore_guard.as_ref().map(TempFileGuard::path),
                &current_best_eval,
            );
            drop(cand_explore_guard);
            let (mut dataset, successful_relabelled_count) = match prep_result? {
                Some(res) => res,
                None => {
                    println!("Warning: No dataset found or empty, skipping iteration.");
                    continue;
                }
            };

            // Step 3: Candidate 学習 & チェックポイント先行保存後の AdamW モメンタム即時解放
            let dataset_len = dataset.len();
            let (candidate_eval, init_mse, final_mse, loss_reduction) =
                Self::train_candidate_generation(
                    &config.training,
                    workspace.paths(),
                    gen_seed,
                    &mut dataset,
                    &current_best_eval,
                )?;
            drop(dataset);
            let candidate_eval = Arc::new(candidate_eval);

            // Step 4: アリーナ対戦 & SPRT 検定 (動的延長対局)
            let match_res = Self::run_arena_and_sprt(
                &config.arena,
                cur_gen,
                Arc::clone(&candidate_eval),
                &current_best_eval,
            );

            // Step 5: 厳格な昇格判定 & 成果物遷移 (王者保存 + チェックポイント整理 / 維持)
            let verdict = workspace.apply_promotion(
                cur_gen,
                &match_res,
                &candidate_eval,
                &mut current_best_eval,
                config.arena.min_promotion_games,
            )?;

            // Step 6: サマリ CSV 追記 & 世代状態永続化
            let metrics = GenerationMetrics {
                dataset_len,
                relabelled_count: successful_relabelled_count,
                init_mse,
                final_mse,
                loss_reduction,
            };
            workspace.record_generation(&GenerationSummaryRow {
                generation: cur_gen,
                champion_mode: current_best_eval.label(),
                duration_secs: gen_start_instant.elapsed().as_secs_f64(),
                metrics: &metrics,
                match_result: &match_res,
                promoted: verdict.is_promoted(),
            })?;
        }

        println!("\n============================================================");
        println!("Autonomous Self-Improvement Session Completed!");
        println!(
            "Best model preserved at: {}",
            workspace.paths().best_model_path
        );
        println!("============================================================");
        Ok(())
    }

    /// `--bootstrap-only` モード: Champion 単独自己対局と Deep Relabeling のみでプールを初期構築する。
    /// Candidate 探査・学習・アリーナ・昇格・状態ファイル (`loop_state.txt`, `loop_summary.csv`, モデル/CKPT)
    /// への書き込みは一切行わない。
    fn run_bootstrap_only(
        config: &LoopConfig,
        workspace: &LoopWorkspace,
        current_best_eval: &EvalMode,
        start_gen: usize,
    ) -> Result<(), String> {
        let data_path = &workspace.paths().data_path;
        let gen_start_byte_offset = DatasetHandler::file_byte_len_or_zero(data_path)
            .map_err(|e| format!("Failed to inspect dataset file '{data_path}': {e}"))
            .inspect_err(|e| {
                eprintln!("[Fatal Error] {e}");
            })?;
        let gen_seed =
            0x9E3779B97F4A7C15u64.wrapping_add((start_gen as u64).wrapping_mul(0x517cc1b727220a95));

        println!(
            "\n--- Bootstrap Step 1: Champion-Only Self-Play ({} Champion games) ---",
            config.games_per_iteration
        );
        Self::run_selfplay_batch(
            "Champion bootstrap self-play",
            config.games_per_iteration,
            0,
            gen_seed,
            current_best_eval.clone(),
            &config.arena,
            data_path,
        )
        .map_err(|e| {
            let err_msg = format!("[Fatal Error] Bootstrap self-play failed: {e}");
            eprintln!("{err_msg}");
            err_msg
        })?;

        println!("\n--- Bootstrap Step 2: Champion Deep Relabeling ---");
        let relabelled = match std::fs::symlink_metadata(data_path) {
            Ok(_) => Self::relabel_generation_slice(
                workspace,
                &config.arena,
                &config.training,
                gen_seed,
                gen_start_byte_offset,
                None,
                current_best_eval,
            )
            .inspect_err(|e| {
                eprintln!("[Fatal Error] {e}");
            })?,
            Err(e) if e.kind() == ErrorKind::NotFound => 0,
            Err(e) => {
                let err_msg = format!("Failed to inspect dataset file '{data_path}': {e}");
                eprintln!("[Fatal Error] {err_msg}");
                return Err(err_msg);
            }
        };

        println!("\n============================================================");
        println!(
            "Bootstrap-Only Session Completed! (relabelled: {relabelled}, data: {}, deep_data: {})",
            workspace.paths().data_path,
            workspace.paths().deep_data_path
        );
        println!("============================================================");
        Ok(())
    }

    /// Step 1: 自己対局データ生成
    /// - Champion 対局のみを永続 `data_path` へ追記する（教師ラベル品質の純度を維持）
    /// - 未昇格 Candidate による探査対局は一時ファイルへ隔離出力し、Step 2 の Champion
    ///   `relabel_deep` で教師ラベルを付け直した局面のみを `deep_dataset.tsv` へ投入する（DAgger）
    fn generate_selfplay_data(
        games_per_iteration: usize,
        arena: &LoopArenaParams,
        workspace: &LoopWorkspace,
        current_best_eval: &EvalMode,
        cur_gen: usize,
        gen_seed: u64,
    ) -> Result<Option<TempFileGuard>, String> {
        let half_games = games_per_iteration / 2;
        let champ_games = games_per_iteration - half_games;
        let data_path = &workspace.paths().data_path;

        println!(
            "\n--- Step 1: Self-Play Data Generation (Gen {cur_gen}: {} Champion games + {} Candidate exploration games) ---",
            champ_games, half_games
        );

        Self::run_selfplay_batch(
            "Champion self-play",
            champ_games,
            0,
            gen_seed,
            current_best_eval.clone(),
            arena,
            data_path,
        )?;

        // 候補モデル（Candidate HalfKP）が存在する場合は fail-closed で検証ロードし、
        // 生の Candidate スコアで loop_dataset.tsv を汚染しないよう一時ファイルへ隔離する
        let candidate_eval_opt = workspace.load_candidate_if_exists()?;
        if half_games > 0 {
            match candidate_eval_opt {
                Some(cand_eval) => {
                    let explore_path = format!(
                        "{data_path}.cand_explore.{}.gen{cur_gen}.tmp",
                        std::process::id()
                    );
                    match std::fs::remove_file(&explore_path) {
                        Ok(()) => {}
                        Err(e) if e.kind() == ErrorKind::NotFound => {}
                        Err(e) => {
                            return Err(format!(
                                "Failed to clear temporary Candidate exploration file '{explore_path}': {e}"
                            ));
                        }
                    }
                    let guard = TempFileGuard(explore_path);
                    Self::run_selfplay_batch(
                        "Candidate exploration self-play",
                        half_games,
                        champ_games,
                        gen_seed.wrapping_add(0x85ebca6b),
                        cand_eval,
                        arena,
                        guard.path(),
                    )?;
                    return Ok(Some(guard));
                }
                None => {
                    Self::run_selfplay_batch(
                        "Fallback champion self-play",
                        half_games,
                        champ_games,
                        gen_seed.wrapping_add(0x85ebca6b),
                        current_best_eval.clone(),
                        arena,
                        data_path,
                    )?;
                }
            }
        }

        Ok(None)
    }

    fn run_selfplay_batch(
        label: &str,
        num_games: usize,
        start_game_id: usize,
        seed: u64,
        eval_mode: EvalMode,
        arena: &LoopArenaParams,
        data_path: &str,
    ) -> Result<(), String> {
        if num_games == 0 {
            return Ok(());
        }
        let sp_cfg = SelfPlayConfig {
            num_games,
            threads: arena.threads,
            depth: arena.depth,
            nodes: arena.selfplay_nodes,
            data_output: Some(data_path.to_string()),
            eval_mode,
            seed,
            start_game_id,
            ..Default::default()
        };
        SelfPlayManager::run(sp_cfg).map_err(|e| format!("{label} failed: {e}"))?;
        Ok(())
    }

    /// 当該世代（または Bootstrap バッチ）の追記スライスから一様サンプリングし、
    /// Champion による Deep Relabeling 結果を `deep_data_path` へ fail-closed 追記する。
    fn relabel_generation_slice(
        workspace: &LoopWorkspace,
        arena: &LoopArenaParams,
        training: &LoopTrainingParams,
        gen_seed: u64,
        gen_start_byte_offset: u64,
        candidate_explore_path: Option<&str>,
        current_best_eval: &EvalMode,
    ) -> Result<usize, String> {
        let paths = workspace.paths();
        if training.relabel_count == 0 {
            println!("IIZ Distillation: skipped (--relabel-count 0)");
            return Ok(0);
        }

        let mut gen_entries = match candidate_explore_path {
            Some(explore_path) => {
                let cand_target = training.relabel_count / 2;
                let mut cand_entries = DatasetHandler::load_uniform_sample_from_offset_filtered(
                    explore_path,
                    0,
                    cand_target,
                    gen_seed.wrapping_add(0x9e3779b9),
                    is_relabel_candidate_quiet,
                )
                .map_err(|e| {
                    format!(
                        "Failed to load Candidate exploration dataset '{explore_path}' for deep relabeling: {e}"
                    )
                })?;
                let champ_target = training.relabel_count.saturating_sub(cand_entries.len());
                let mut champ_entries = DatasetHandler::load_uniform_sample_from_offset_filtered(
                    &paths.data_path,
                    gen_start_byte_offset,
                    champ_target,
                    gen_seed,
                    is_relabel_candidate_quiet,
                )
                .map_err(|e| {
                    format!(
                        "Failed to load current-generation Champion dataset '{}' from offset {gen_start_byte_offset} for deep relabeling: {e}",
                        paths.data_path
                    )
                })?;
                // If Champion produced fewer than champ_target, top up from Candidate explore file.
                if champ_entries.len() + cand_entries.len() < training.relabel_count
                    && cand_entries.len() == cand_target
                {
                    let expanded_cand = training
                        .relabel_count
                        .saturating_sub(champ_entries.len());
                    cand_entries = DatasetHandler::load_uniform_sample_from_offset_filtered(
                        explore_path,
                        0,
                        expanded_cand,
                        gen_seed.wrapping_add(0x9e3779b9),
                        is_relabel_candidate_quiet,
                    )
                    .map_err(|e| {
                        format!(
                            "Failed to reload Candidate exploration dataset '{explore_path}' for deep relabeling: {e}"
                        )
                    })?;
                }
                champ_entries.append(&mut cand_entries);
                champ_entries
            }
            None => DatasetHandler::load_uniform_sample_from_offset_filtered(
                &paths.data_path,
                gen_start_byte_offset,
                training.relabel_count,
                gen_seed,
                is_relabel_candidate_quiet,
            )
            .map_err(|e| {
                format!(
                    "Failed to load current-generation dataset '{}' from offset {gen_start_byte_offset} for deep relabeling: {e}",
                    paths.data_path
                )
            })?,
        };

        if gen_entries.is_empty() {
            return Ok(0);
        }

        let relabel_count = gen_entries.len();
        let relabel_depth = training.effective_relabel_depth(arena.depth);
        let relabel_cfg = RelabelConfig::new(
            relabel_depth,
            arena.depth,
            training.relabel_max_nodes,
            arena.threads,
        );
        let t_relabel = std::time::Instant::now();
        let report = relabel_deep_with_config(
            &mut gen_entries,
            relabel_count,
            &relabel_cfg,
            current_best_eval,
        );
        println!(
            "IIZ Distillation: accepted={}/{} (full={}, salvaged={}, discarded={}, min_accept_depth={}) at Depth {} (max_nodes={}) in {:.2}s [in_check={}, non_quiet={}, extreme_eval={}, incomplete={}, invalid_sfen={}]",
            report.accepted_count(),
            report.attempted,
            report.full,
            report.salvaged,
            report.discarded,
            report.min_accept_depth,
            relabel_depth,
            training.relabel_max_nodes,
            t_relabel.elapsed().as_secs_f64(),
            report.discarded_in_check,
            report.discarded_non_quiet,
            report.discarded_extreme_eval,
            report.discarded_incomplete,
            report.discarded_invalid_sfen,
        );

        // 衛生フィルタ・深さ基準を満たした採用局面のみを永続プールファイルに fail-closed 追記
        workspace.append_deep_pool(&report.entries)?;
        Ok(report.accepted_count())
    }

    /// Step 2: データセットサンプリング読込 & IIZ 深読み再評価 (知識蒸留)
    fn prepare_training_dataset(
        workspace: &LoopWorkspace,
        arena: &LoopArenaParams,
        training: &LoopTrainingParams,
        gen_seed: u64,
        gen_start_byte_offset: u64,
        candidate_explore_path: Option<&str>,
        current_best_eval: &EvalMode,
    ) -> Result<Option<(Vec<DatasetEntry>, usize)>, String> {
        println!(
            "\n--- Step 2: Training Candidate Model from Dataset (IIZ Distillation + HalfKP AdamW) ---"
        );
        let paths = workspace.paths();

        match std::fs::symlink_metadata(&paths.data_path) {
            Ok(_) => {}
            Err(e) if e.kind() == ErrorKind::NotFound => return Ok(None),
            Err(e) => {
                return Err(format!(
                    "Failed to inspect dataset file '{}': {e}",
                    paths.data_path
                ));
            }
        }

        // 1. やねうら王流 IIZ (多重反復雑巾絞り):
        // 当該世代の Champion 対局 (50%) + 隔離された Candidate 探査対局 (50%) から
        // 決定論的一様サンプリングし、Champion の Deep Relabeling で教師ラベルを付与する
        let successful_relabelled_count = Self::relabel_generation_slice(
            workspace,
            arena,
            training,
            gen_seed,
            gen_start_byte_offset,
            candidate_explore_path,
            current_best_eval,
        )?;

        // 2. 蓄積された深読み高品質プール (80%) と通常自己対局データ (20%) を静止・衛生フィルタ + Replay Window 付きでブレンド
        let dataset = DatasetHandler::load_sampled_with_deep_pool_filtered_windowed(
            &paths.data_path,
            Some(&paths.deep_data_path),
            training.max_dataset_samples,
            TRAINING_DEEP_POOL_RATIO,
            0.5,
            gen_seed,
            training.replay_window,
            |entry| is_hygienic_quiet_entry(entry, RELABEL_MAX_ABS_EVAL_CP),
        )
        .map_err(|e| format!("Failed to build blended training dataset: {e}"))?;

        if dataset.is_empty() {
            return Ok(None);
        }

        Ok(Some((dataset, successful_relabelled_count)))
    }

    /// Step 3: Candidate 学習 & メモリ即時解放
    fn train_candidate_generation(
        training: &LoopTrainingParams,
        paths: &LoopStoragePaths,
        gen_seed: u64,
        dataset: &mut [DatasetEntry],
        current_best_eval: &EvalMode,
    ) -> Result<(HalfKPEvaluator, f32, f32, f32), String> {
        let dataset_len = dataset.len();
        println!(
            "Sampled {} training positions (50% recent / 50% history). Training HalfKP for {} epochs (batch_size: {}, teacher_weight: {:.2})...",
            dataset_len, training.epochs, training.batch_size, training.teacher_weight
        );

        let init = match current_best_eval {
            EvalMode::HalfKP(best) => HalfKPInitPolicy::ResumeOrWarmStart {
                checkpoint_path: paths.candidate_ckpt_path.clone(),
                evaluator: best.as_ref(),
            },
            _ => HalfKPInitPolicy::ResumeOrFresh {
                checkpoint_path: paths.candidate_ckpt_path.clone(),
            },
        };

        let session_cfg = HalfKPTrainSessionConfig {
            init,
            target: HalfKPTargetPolicy::ScoreBlend {
                score_weight: training.teacher_weight,
            },
            epochs: training.epochs,
            batch_size: training.batch_size,
            lr: training.lr,
            k: DEFAULT_SIGMOID_K,
            model_output_path: Some(paths.candidate_model_path.clone()),
            checkpoint_output_path: Some(paths.candidate_ckpt_path.clone()),
            checkpoint_interval_batches: 0,
            persist_each_epoch: false,
        };

        let source = HalfKPTrainSource::InMemory {
            entries: dataset,
            shuffle_seed: gen_seed.wrapping_add(0xdeadbeef),
        };

        let outcome = train_halfkp_session_with_progress(
            session_cfg,
            source,
            |event| match event {
                HalfKPTrainProgress::Initialized { mode, detail } => {
                    println!("[{}] {detail}", mode.label());
                }
                HalfKPTrainProgress::EpochStarted {
                    epoch,
                    total_epochs,
                } => {
                    println!(
                        "  [Epoch {epoch}/{total_epochs}] Training {dataset_len} positions (batch_size: {})...",
                        training.batch_size
                    );
                }
                HalfKPTrainProgress::EpochCompleted {
                    epoch,
                    total_epochs,
                    avg_mse,
                    duration_secs,
                    ..
                } => {
                    println!(
                        "    -> Epoch {epoch}/{total_epochs} avg_mse={avg_mse:.6} ({duration_secs:.2}s)"
                    );
                }
                _ => {}
            },
        )?;

        let loss_label = if outcome.epochs_completed >= 2 {
            "MSE Loss (epoch avg)"
        } else {
            "MSE Loss"
        };
        println!(
            "HalfKP Training Complete in {:.2}s! {loss_label}: {:.6} -> {:.6} (Reduction: {:.2}%), Range Loss: {:.6}",
            outcome.total_duration_secs,
            outcome.init_loss.mse_loss,
            outcome.final_loss.mse_loss,
            outcome.loss_reduction_pct,
            outcome.final_loss.range_loss
        );
        let act = outcome.hidden_activation;
        println!(
            "HalfKP ClippedReLU Telemetry (128x2, samples={}): dormant={}/{} ({:.2}%), upper_saturated={}/{} ({:.2}%), mean_active={:.1}%",
            act.samples_observed,
            act.dormant_neurons,
            act.total_neurons,
            act.dormant_rate * 100.0,
            act.saturated_neurons,
            act.total_neurons,
            act.saturated_rate * 100.0,
            act.mean_active_rate * 100.0,
        );

        Ok((
            outcome.evaluator,
            outcome.init_loss.mse_loss,
            outcome.final_loss.mse_loss,
            outcome.loss_reduction_pct,
        ))
    }

    /// Step 4: アリーナ対戦 & SPRT 検定 (動的延長対局)
    fn run_arena_and_sprt(
        arena: &LoopArenaParams,
        cur_gen: usize,
        candidate_eval: Arc<HalfKPEvaluator>,
        current_best_eval: &EvalMode,
    ) -> MatchResult {
        println!("\n--- Step 3: Arena Match & SPRT Testing (Peak Memory < 200MB) ---");
        let match_cfg = MatchConfig {
            name_a: format!("Candidate_Gen{cur_gen}"),
            name_b: "Best_Model".to_string(),
            eval_a: EvalMode::HalfKP(candidate_eval),
            eval_b: current_best_eval.clone(),
            pairs: arena.eval_pairs,
            depth: arena.effective_arena_depth(),
            threads: arena.threads,
            generation: cur_gen,
            random_opening: 6,
            max_plies: 320,
            tt_size_mb: arena.arena_tt_mb,
            sprt_config: Some(SprtConfig {
                elo0: arena.sprt_elo0,
                elo1: arena.sprt_elo1,
                alpha: 0.05,
                beta: 0.05,
                min_games: arena.min_promotion_games,
            }),
        };

        let overtime = arena.overtime_policy();
        MatchRunner::run_match_with_overtime(&match_cfg, Some(overtime))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    struct LoopTempDir(PathBuf);

    impl LoopTempDir {
        fn new(prefix: &str) -> Self {
            static COUNTER: AtomicU64 = AtomicU64::new(0);
            let id = COUNTER.fetch_add(1, Ordering::Relaxed);
            let dir = std::env::temp_dir().join(format!(
                "tabula_loop_pipe_{prefix}_{}_{}",
                std::process::id(),
                id
            ));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }

        fn path(&self, name: &str) -> String {
            self.0.join(name).to_string_lossy().into_owned()
        }
    }

    impl Drop for LoopTempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn prepare_training_dataset_relabels_only_current_generation_slice_uniformly() {
        let tmp = LoopTempDir::new("prepare_slice");
        let paths = LoopStoragePaths {
            data_path: tmp.path("loop_dataset.tsv"),
            deep_data_path: tmp.path("deep_dataset.tsv"),
            best_model_path: tmp.path("best.bin"),
            candidate_model_path: tmp.path("cand.bin"),
            candidate_ckpt_path: tmp.path("cand_ckpt.bin"),
            summary_path: tmp.path("summary.csv"),
            state_path: tmp.path("state.txt"),
        };
        let workspace = LoopWorkspace::open(paths.clone()).unwrap();

        let startpos = "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1";
        let mk_entry = |mv: &str| DatasetEntry {
            sfen: startpos.to_string(),
            score: 0,
            result: 0.5,
            move_usi: mv.to_string(),
        };

        // Prior generation entries tagged with "old" must never enter deep_dataset.tsv.
        let prior: Vec<DatasetEntry> = (0..20).map(|_| mk_entry("old")).collect();
        DatasetHandler::append_to_file(&paths.data_path, &prior).unwrap();
        let gen_start_offset = DatasetHandler::file_byte_len_or_zero(&paths.data_path).unwrap();

        // Current generation: 20 Champion ("champ") in data_path, and 20 Candidate ("cand")
        // isolated in a separate exploration file (so raw Candidate scores never pollute data_path).
        let champ: Vec<DatasetEntry> = (0..20).map(|_| mk_entry("champ")).collect();
        let cand: Vec<DatasetEntry> = (0..20).map(|_| mk_entry("cand")).collect();
        DatasetHandler::append_to_file(&paths.data_path, &champ).unwrap();
        let cand_explore = tmp.path("cand_explore.tmp");
        DatasetHandler::append_to_file(&cand_explore, &cand).unwrap();

        let arena = LoopArenaParams {
            threads: 1,
            depth: 1,
            ..Default::default()
        };
        let training = LoopTrainingParams {
            relabel_count: 16,
            relabel_depth: Some(1),
            relabel_max_nodes: 5_000,
            max_dataset_samples: 64,
            ..Default::default()
        };

        let (_, relabelled) = SelfImprovementLoop::prepare_training_dataset(
            &workspace,
            &arena,
            &training,
            0x9e3779b9,
            gen_start_offset,
            Some(&cand_explore),
            &EvalMode::Hce,
        )
        .unwrap()
        .expect("dataset must be non-empty");
        assert_eq!(relabelled, 16);

        let deep_entries = DatasetHandler::load_from_file(&paths.deep_data_path).unwrap();
        assert_eq!(deep_entries.len(), 16);
        assert!(
            deep_entries.iter().all(|e| e.move_usi != "old"),
            "Prior generation entries must not be relabeled"
        );
        let champ_hits = deep_entries
            .iter()
            .filter(|e| e.move_usi == "champ")
            .count();
        let cand_hits = deep_entries.iter().filter(|e| e.move_usi == "cand").count();
        assert_eq!(
            champ_hits, 8,
            "Exactly 50% of relabel_count must come from Champion"
        );
        assert_eq!(
            cand_hits, 8,
            "Exactly 50% of relabel_count must come from Candidate exploration"
        );

        let main_entries = DatasetHandler::load_from_file(&paths.data_path).unwrap();
        assert!(
            main_entries.iter().all(|e| e.move_usi != "cand"),
            "Raw Candidate exploration entries must not pollute persistent loop_dataset.tsv"
        );
    }

    #[test]
    fn parse_loop_cli_args_handles_replay_window_bootstrap_only_and_selfplay_nodes_relabel_guard() {
        let to_args = |xs: &[&str]| xs.iter().map(|s| (*s).to_string()).collect::<Vec<_>>();

        let help = loop_help_text();
        assert!(help.contains("--replay-window"));
        assert!(help.contains("--bootstrap-only"));
        assert!(help.contains("--relabel-depth"));

        // Defaults preserve backward compatibility.
        let LoopCliAction::Run(default_cfg) = parse_loop_cli_args(&[]).unwrap() else {
            panic!("expected Run");
        };
        assert_eq!(default_cfg.training.replay_window, 0);
        assert!(!default_cfg.bootstrap_only);

        // --replay-window accepts 0 and positive integers (space and inline).
        let LoopCliAction::Run(rw_space) =
            parse_loop_cli_args(&to_args(&["--replay-window", "50000"])).unwrap()
        else {
            panic!("expected Run");
        };
        assert_eq!(rw_space.training.replay_window, 50_000);

        let LoopCliAction::Run(rw_inline) =
            parse_loop_cli_args(&to_args(&["--replay-window=12345"])).unwrap()
        else {
            panic!("expected Run");
        };
        assert_eq!(rw_inline.training.replay_window, 12_345);

        let LoopCliAction::Run(rw_zero) =
            parse_loop_cli_args(&to_args(&["--replay-window", "0"])).unwrap()
        else {
            panic!("expected Run");
        };
        assert_eq!(rw_zero.training.replay_window, 0);

        for bad in [
            &["--replay-window", "-1"][..],
            &["--replay-window", "abc"][..],
            &["--replay-window", ""][..],
            &["--replay-window="][..],
            &["--replay-window"][..],
        ] {
            assert!(
                parse_loop_cli_args(&to_args(bad)).is_err(),
                "expected invalid --replay-window args {bad:?} to fail closed"
            );
        }

        // --bootstrap-only parses without value and rejects inline values.
        let LoopCliAction::Run(boot_cfg) =
            parse_loop_cli_args(&to_args(&["--bootstrap-only"])).unwrap()
        else {
            panic!("expected Run");
        };
        assert!(boot_cfg.bootstrap_only);

        for bad in [
            &["--bootstrap-only=true"][..],
            &["--bootstrap-only="][..],
            &["--bootstrap-only=1"][..],
        ] {
            assert!(
                parse_loop_cli_args(&to_args(bad)).is_err(),
                "expected inline value on --bootstrap-only ({bad:?}) to fail closed"
            );
        }

        // --selfplay-nodes without explicit --relabel-depth must fail closed.
        let err_missing_depth = parse_loop_cli_args(&to_args(&["--selfplay-nodes", "5000"]))
            .expect_err("--selfplay-nodes without --relabel-depth must fail closed");
        assert!(
            err_missing_depth.contains("--relabel-depth"),
            "error must name --relabel-depth, got: {err_missing_depth}"
        );
        assert!(
            parse_loop_cli_args(&to_args(&["--selfplay-nodes=7500"])).is_err(),
            "inline --selfplay-nodes without --relabel-depth must fail closed"
        );
        assert!(
            parse_loop_cli_args(&to_args(&[
                "--selfplay-nodes",
                "5000",
                "--relabel-count",
                "0"
            ]))
            .is_err(),
            "--selfplay-nodes without --relabel-depth must fail closed even when --relabel-count 0"
        );

        // Passing both --selfplay-nodes and explicit --relabel-depth succeeds.
        let LoopCliAction::Run(nodes_ok) = parse_loop_cli_args(&to_args(&[
            "--selfplay-nodes",
            "5000",
            "--relabel-depth",
            "4",
        ]))
        .expect("--selfplay-nodes with explicit --relabel-depth must succeed") else {
            panic!("expected Run");
        };
        assert_eq!(nodes_ok.arena.selfplay_nodes, Some(5_000));
        assert_eq!(nodes_ok.training.relabel_depth, Some(4));
        assert_eq!(
            nodes_ok
                .training
                .effective_relabel_depth(nodes_ok.arena.depth),
            4
        );
    }

    #[test]
    fn prepare_training_dataset_applies_replay_window_without_mutating_pools() {
        let tmp = LoopTempDir::new("prepare_replay_window");
        let paths = LoopStoragePaths {
            data_path: tmp.path("loop_dataset.tsv"),
            deep_data_path: tmp.path("deep_dataset.tsv"),
            best_model_path: tmp.path("best.bin"),
            candidate_model_path: tmp.path("cand.bin"),
            candidate_ckpt_path: tmp.path("cand_ckpt.bin"),
            summary_path: tmp.path("summary.csv"),
            state_path: tmp.path("state.txt"),
        };
        let workspace = LoopWorkspace::open(paths.clone()).unwrap();

        let startpos = "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1";
        let deep_rows: Vec<DatasetEntry> = (1..=40)
            .map(|score| DatasetEntry {
                sfen: startpos.to_string(),
                score,
                result: 1.0,
                move_usi: "7g7f".to_string(),
            })
            .collect();
        let main_rows: Vec<DatasetEntry> = (101..=140)
            .map(|score| DatasetEntry {
                sfen: startpos.to_string(),
                score,
                result: 0.0,
                move_usi: "2g2f".to_string(),
            })
            .collect();
        DatasetHandler::append_to_file(&paths.deep_data_path, &deep_rows).unwrap();
        DatasetHandler::append_to_file(&paths.data_path, &main_rows).unwrap();

        let deep_before = std::fs::read(&paths.deep_data_path).unwrap();
        let main_before = std::fs::read(&paths.data_path).unwrap();

        let arena = LoopArenaParams {
            threads: 1,
            depth: 1,
            ..Default::default()
        };
        let training = LoopTrainingParams {
            relabel_count: 0,
            max_dataset_samples: 10,
            replay_window: 10,
            ..Default::default()
        };

        let (dataset, relabelled) = SelfImprovementLoop::prepare_training_dataset(
            &workspace,
            &arena,
            &training,
            42,
            0,
            None,
            &EvalMode::Hce,
        )
        .unwrap()
        .expect("dataset must be non-empty");
        assert_eq!(relabelled, 0);
        assert_eq!(dataset.len(), 10);

        let deep_scores: Vec<i32> = dataset
            .iter()
            .filter(|e| e.score <= 40)
            .map(|e| e.score)
            .collect();
        let main_scores: Vec<i32> = dataset
            .iter()
            .filter(|e| e.score >= 101)
            .map(|e| e.score)
            .collect();
        assert_eq!(deep_scores.len(), 8);
        assert_eq!(main_scores.len(), 2);
        assert!(deep_scores.iter().all(|&s| (31..=40).contains(&s)));
        assert!(main_scores.iter().all(|&s| (131..=140).contains(&s)));
        assert_eq!(std::fs::read(&paths.deep_data_path).unwrap(), deep_before);
        assert_eq!(std::fs::read(&paths.data_path).unwrap(), main_before);
    }

    #[test]
    fn bootstrap_only_seeds_pools_with_champion_only_and_leaves_state_summary_and_models_untouched()
    {
        let tmp = LoopTempDir::new("bootstrap_only");
        let paths = LoopStoragePaths {
            data_path: tmp.path("loop_dataset.tsv"),
            deep_data_path: tmp.path("deep_dataset.tsv"),
            best_model_path: tmp.path("best.bin"),
            candidate_model_path: tmp.path("cand.bin"),
            candidate_ckpt_path: tmp.path("cand_ckpt.bin"),
            summary_path: tmp.path("summary.csv"),
            state_path: tmp.path("state.txt"),
        };

        // Pre-populate state, summary, Champion, and sentinel Candidate/Checkpoint files.
        // Non-HalfKP sentinel bytes in candidate_model_path / candidate_ckpt_path also prove
        // --bootstrap-only never attempts to load Candidate or resume training.
        let champion = HalfKPEvaluator::new();
        champion.save_to_file(&paths.best_model_path).unwrap();
        std::fs::write(&paths.state_path, b"62").unwrap();
        std::fs::write(&paths.summary_path, b"existing-summary-sentinel\n").unwrap();
        std::fs::write(&paths.candidate_model_path, b"untouched-cand-sentinel").unwrap();
        std::fs::write(&paths.candidate_ckpt_path, b"untouched-ckpt-sentinel").unwrap();

        let best_before = std::fs::read(&paths.best_model_path).unwrap();
        let state_before = std::fs::read(&paths.state_path).unwrap();
        let summary_before = std::fs::read(&paths.summary_path).unwrap();
        let cand_before = std::fs::read(&paths.candidate_model_path).unwrap();
        let ckpt_before = std::fs::read(&paths.candidate_ckpt_path).unwrap();

        let config = LoopConfig {
            iterations: 3,
            start_iteration: None,
            games_per_iteration: 2,
            bootstrap_only: true,
            arena: LoopArenaParams {
                threads: 2,
                depth: 1,
                selfplay_nodes: Some(200),
                eval_pairs: 1,
                ..Default::default()
            },
            training: LoopTrainingParams {
                relabel_count: 4,
                relabel_depth: Some(2),
                relabel_max_nodes: 5_000,
                ..Default::default()
            },
            paths: paths.clone(),
        };

        SelfImprovementLoop::run(&config).expect("--bootstrap-only must succeed");

        let main_entries = DatasetHandler::load_from_file(&paths.data_path).unwrap();
        assert!(
            !main_entries.is_empty(),
            "--bootstrap-only must append Champion self-play entries to data_path"
        );
        let deep_entries = DatasetHandler::load_from_file(&paths.deep_data_path).unwrap();
        assert!(
            !deep_entries.is_empty() && deep_entries.len() <= 4,
            "--bootstrap-only must append relabeled entries to deep_data_path, got {}",
            deep_entries.len()
        );

        assert_eq!(std::fs::read(&paths.best_model_path).unwrap(), best_before);
        assert_eq!(std::fs::read(&paths.state_path).unwrap(), state_before);
        assert_eq!(std::fs::read(&paths.summary_path).unwrap(), summary_before);
        assert_eq!(
            std::fs::read(&paths.candidate_model_path).unwrap(),
            cand_before
        );
        assert_eq!(
            std::fs::read(&paths.candidate_ckpt_path).unwrap(),
            ckpt_before
        );
    }
}
