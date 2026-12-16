pub mod config;
pub mod csa;
pub mod dataset;
pub mod game;
pub mod manager;
pub mod partition;
pub mod relabel;

pub use config::SelfPlayConfig;
pub use csa::CsaSerializer;
pub use dataset::{
    DatasetBatchReader, DatasetEntry, DatasetHandler, is_hygienic_quiet_entry,
    is_relabel_candidate_quiet, is_tactical_move,
};
pub use game::{
    DEFAULT_SELFPLAY_MAX_NODES, GameRecord, GameResult, GameRunner, PlyRecord, SimpleRng,
};
pub use manager::{SelfPlayManager, SelfPlayStats};
pub use partition::{PartitionConfig, PartitionedSelfPlayManager, PartitionedSessionStats};
pub use relabel::{
    DEFAULT_RELABEL_MAX_NODES, RELABEL_MAX_ABS_EVAL_CP, RelabelConfig, RelabelReport,
    compute_relabel_min_accept_depth, relabel_deep, relabel_deep_with_config,
};

/// Parsed CLI action for `tabula-shogi selfplay`.
#[derive(Clone, Debug)]
pub enum SelfPlayCliAction {
    Help,
    Run(Box<SelfPlayConfig>),
}

/// Help message for `tabula-shogi selfplay`.
pub fn selfplay_help_text() -> &'static str {
    r#"TabulaShogi Self-Play Generator
USAGE:
    tabula-shogi selfplay [OPTIONS]

OPTIONS:
    -g, --games <N>           Number of games to generate [default: 10]
    -t, --threads <T>         Number of parallel worker threads [default: 1]
    -d, --depth <D>           Search depth for fixed-depth moves and opening temperature sampling [default: 3]
        --nodes <N>           Fixed node budget per post-opening deterministic move (ply > temperature_plies);
                              opening temperature-sampling plies remain on shallow fixed-depth (--depth)
                              to avoid biasing root move sampling [default: off]
    -r, --random-opening <K>  Number of initial plies to skip when exporting training dataset [default: 8]
    -m, --max-plies <M>       Maximum plies per game before declared draw [default: 320]
        --csa <PATH>          Path to append generated CSA game records [default: none]
        --data <PATH>         Path to append training dataset (TSV) [default: none]
        --tt-size <MB>        Transposition table size in MB [default: 16]
        --seed <SEED>         Pseudo-random number generator seed
        --use-book            Probe built-in opening book during opening plies [default: disabled for Tabula Rasa]
        --no-book             Explicitly disable built-in opening book
    -h, --help                Print this help message
"#
}

pub(crate) fn split_cli_flag(arg: &str) -> (&str, Option<&str>) {
    if arg.starts_with("--")
        && let Some((flag, inline_val)) = arg.split_once('=')
    {
        return (flag, Some(inline_val));
    }
    (arg, None)
}

pub(crate) fn next_cli_arg<'a>(
    args: &'a [String],
    idx: &mut usize,
    flag: &str,
    inline_val: Option<&'a str>,
) -> Result<&'a str, String> {
    let raw = match inline_val {
        Some(v) => v,
        None => {
            if *idx + 1 >= args.len() {
                return Err(format!("Missing value for '{flag}'"));
            }
            *idx += 1;
            args[*idx].as_str()
        }
    };
    if raw.is_empty() {
        return Err(format!("Missing value for '{flag}'"));
    }
    Ok(raw)
}

pub(crate) fn parse_cli_arg<T: std::str::FromStr>(
    args: &[String],
    idx: &mut usize,
    flag: &str,
    inline_val: Option<&str>,
) -> Result<T, String> {
    let raw = next_cli_arg(args, idx, flag, inline_val)?;
    raw.parse::<T>()
        .map_err(|_| format!("Invalid value for '{flag}': '{raw}'"))
}

/// Strictly parses and validates `tabula-shogi selfplay` CLI arguments without warning fallbacks.
pub fn parse_selfplay_cli_args(args: &[String]) -> Result<SelfPlayCliAction, String> {
    if args.iter().any(|arg| arg == "--help" || arg == "-h") {
        return Ok(SelfPlayCliAction::Help);
    }

    let mut config = SelfPlayConfig::default();
    let mut i = 0usize;

    while i < args.len() {
        let (flag, inline_val) = split_cli_flag(args[i].as_str());
        match flag {
            "--games" | "-g" => {
                config.num_games = parse_cli_arg(args, &mut i, flag, inline_val)?;
            }
            "--threads" | "-t" => {
                config.threads = parse_cli_arg(args, &mut i, flag, inline_val)?;
            }
            "--depth" | "-d" => {
                config.depth = parse_cli_arg(args, &mut i, flag, inline_val)?;
            }
            "--nodes" => {
                config.nodes = Some(parse_cli_arg(args, &mut i, flag, inline_val)?);
            }
            "--random-opening" | "-r" => {
                config.random_opening_plies = parse_cli_arg(args, &mut i, flag, inline_val)?;
            }
            "--max-plies" | "-m" => {
                config.max_plies = parse_cli_arg(args, &mut i, flag, inline_val)?;
            }
            "--csa" => {
                config.csa_output = Some(next_cli_arg(args, &mut i, flag, inline_val)?.to_string());
            }
            "--data" => {
                config.data_output =
                    Some(next_cli_arg(args, &mut i, flag, inline_val)?.to_string());
            }
            "--tt-size" => {
                config.tt_size_mb = parse_cli_arg(args, &mut i, flag, inline_val)?;
            }
            "--seed" => {
                config.seed = parse_cli_arg(args, &mut i, flag, inline_val)?;
            }
            "--use-book" => {
                if inline_val.is_some() {
                    return Err(format!("Flag '{flag}' does not take a value"));
                }
                config.use_book = true;
            }
            "--no-book" => {
                if inline_val.is_some() {
                    return Err(format!("Flag '{flag}' does not take a value"));
                }
                config.use_book = false;
            }
            other => {
                return Err(format!(
                    "Unknown argument: '{other}'. Run 'tabula-shogi selfplay --help' for usage."
                ));
            }
        }
        i += 1;
    }

    config.validate()?;
    Ok(SelfPlayCliAction::Run(Box::new(config)))
}

/// CLI引数をパースして自己対局を実行
pub fn run_cli(args: &[String]) {
    match parse_selfplay_cli_args(args) {
        Ok(SelfPlayCliAction::Help) => {
            print!("{}", selfplay_help_text());
        }
        Ok(SelfPlayCliAction::Run(config)) => {
            if let Err(e) = SelfPlayManager::run(*config) {
                eprintln!("[Fatal Error] {e}");
                std::process::exit(1);
            }
        }
        Err(e) => {
            eprintln!("Error: {e}");
            std::process::exit(1);
        }
    }
}
