use crate::eval::halfkp::{
    HALFKP_HIDDEN_SIZE, HALFKP_INPUT_SIZE, HALFKP_LEGACY_MAGIC, HALFKP_MAGIC,
};
use crate::eval::nnue::{NNUE_HIDDEN_SIZE, NNUE_INPUT_SIZE, NNUE_MAGIC};
use std::fmt;
use std::fs::{self, File};
use std::io::{ErrorKind, Read};
use std::path::Path;

pub const DEFAULT_THREADS: usize = 1;
pub const DEFAULT_HASH_MB: usize = 16;
pub const DEFAULT_OWN_BOOK: bool = false;
pub const DEFAULT_CONCURRENCY: usize = 8;
pub const DEFAULT_OPENING_PLIES: usize = 6;
pub const DEFAULT_SEED: usize = 0;
pub const DEFAULT_MAX_PLIES: usize = 320;
pub const DEFAULT_MAX_PAIRS: usize = 500;
pub const DEFAULT_MIN_GAMES: usize = 60;
pub const DEFAULT_ELO0: f64 = 0.0;
pub const DEFAULT_ELO1: f64 = 15.0;
pub const DEFAULT_ALPHA: f64 = 0.05;
pub const DEFAULT_BETA: f64 = 0.05;
pub const DEFAULT_TC_MS: u64 = 10_000;
pub const DEFAULT_INC_MS: u64 = 100;
pub const DEFAULT_OVERHEAD_MS: u64 = 100;
pub const DEFAULT_WATCHDOG_SEC: u64 = 60;

/// Lightweight, fail-closed specification of an engine's evaluation mode.
///
/// File-backed variants carry only the validated file path so the harness never
/// loads ~50 MiB HalfKP weights into its own address space (500 MiB RSS discipline).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EvalSpec {
    Hce,
    BuiltinHalfKP,
    BuiltinNnue,
    HalfKPFile(String),
    NnueFile(String),
}

impl fmt::Display for EvalSpec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Hce => write!(f, "HCE"),
            Self::BuiltinHalfKP => write!(f, "HalfKP"),
            Self::BuiltinNnue => write!(f, "NNUE"),
            Self::HalfKPFile(p) => write!(f, "HalfKP({p})"),
            Self::NnueFile(p) => write!(f, "NNUE({p})"),
        }
    }
}

/// Mutually exclusive search control mode for a `USI Match`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SearchControl {
    Fischer { tc_ms: u64, inc_ms: u64 },
    Byoyomi { byoyomi_ms: u64 },
    Nodes { nodes: u64 },
    Depth { depth: u8 },
}

impl fmt::Display for SearchControl {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::Fischer { tc_ms, inc_ms } => write!(f, "fischer {tc_ms}ms+{inc_ms}ms"),
            Self::Byoyomi { byoyomi_ms } => write!(f, "byoyomi {byoyomi_ms}ms"),
            Self::Nodes { nodes } => write!(f, "nodes {nodes}"),
            Self::Depth { depth } => write!(f, "depth {depth}"),
        }
    }
}

/// Parsed and preflight-checked configuration for `tabula-shogi usi-match`.
#[derive(Clone, Debug, PartialEq)]
pub struct UsiMatchConfig {
    pub base_path: String,
    pub new_path: String,
    pub base_eval: EvalSpec,
    pub new_eval: EvalSpec,
    pub threads: usize,
    pub hash_mb: usize,
    pub own_book: bool,
    pub concurrency: usize,
    pub opening_plies: usize,
    pub openings_file: Option<String>,
    pub seed: usize,
    pub max_plies: usize,
    pub max_pairs: usize,
    pub min_games: usize,
    pub elo0: f64,
    pub elo1: f64,
    pub alpha: f64,
    pub beta: f64,
    pub no_sprt: bool,
    pub max_faults: Option<usize>,
    pub summary_json: Option<String>,
    pub search_control: SearchControl,
    pub overhead_ms: u64,
    pub watchdog_sec: u64,
}

#[derive(Clone, Debug, PartialEq)]
pub enum UsiMatchCliAction {
    Help,
    Run(Box<UsiMatchConfig>),
}

pub fn help_text() -> &'static str {
    r#"TabulaShogi USI Match Harness (Baseline Engine vs Test Engine)
USAGE:
    tabula-shogi usi-match --base <PATH> --new <PATH> [OPTIONS]

REQUIRED:
        --base <PATH>           Path to Baseline Engine binary
        --new <PATH>            Path to Test Engine binary

EVALUATION OPTIONS:
        --base-eval <SPEC>      Baseline Engine eval (HCE|HalfKP|NNUE|<model_path>) [default: HCE]
        --new-eval <SPEC>       Test Engine eval (HCE|HalfKP|NNUE|<model_path>) [default: HCE]

ENGINE OPTIONS:
        --threads <N>           USI Threads option for both engines [default: 1]
        --hash <MB>             USI_Hash option in MiB for both engines [default: 16]
        --own-book [BOOL]       USI OwnBook option (true|false) [default: false]

SEARCH CONTROL (mutually exclusive; default: Fischer 10000ms + 100ms):
        --tc-ms <MS>            Fischer initial time in milliseconds [default: 10000]
        --inc-ms <MS>           Fischer increment per move in milliseconds [default: 100]
        --byoyomi <MS>          Fixed byoyomi per move in milliseconds
        --nodes <N>             Fixed node budget per move (`go nodes <N>`)
        --depth <D>             Fixed search depth per move (`go depth <D>`)
        --overhead-ms <MS>      Communication overhead margin in milliseconds [default: 100]
        --watchdog-sec <SEC>    Watchdog timeout for nodes/depth & USI handshakes [default: 60]

MATCH & SPRT OPTIONS:
        --concurrency <N>       Number of parallel worker engine pairs [default: 8]
        --opening <PLIES>       Deterministic random opening plies [default: 6]
        --openings-file <PATH>  File-backed SFEN Opening Suite (mutually exclusive with --opening)
        --seed <N>              Deterministic opening seed (matches MatchRunner) [default: 0]
        --max-plies <N>         Maximum plies before draw adjudication [default: 320]
        --max-pairs <N>         Maximum number of color-swapped pairs to play [default: 500]
        --min-games <N>         Minimum games before SPRT decision / acceptance [default: 60]
        --elo0 <F64>            SPRT H0 Elo bound [default: 0.0]
        --elo1 <F64>            SPRT H1 Elo bound (must satisfy elo0 < elo1) [default: 15.0]
        --alpha <F64>           SPRT false-positive rate (0 < alpha < 0.5) [default: 0.05]
        --beta <F64>            SPRT false-negative rate (0 < beta < 0.5) [default: 0.05]
        --no-sprt               Disable SPRT early stop and run all --max-pairs
        --max-faults <N>        Stop match early once total engine faults reach N (fail-closed)
        --summary-json <PATH>   Atomically write machine-readable match summary JSON
    -h, --help                  Print this help message
"#
}

/// Expected exact byte size of a `TABU_HK2` quantized HalfKP evaluation model file.
fn expected_halfkp_file_len() -> u64 {
    (16 + HALFKP_INPUT_SIZE * HALFKP_HIDDEN_SIZE * 2
        + HALFKP_HIDDEN_SIZE * 2
        + (HALFKP_HIDDEN_SIZE * 2) * 2
        + 4) as u64
}

/// Expected minimum byte size of a `TABU_NN5` quantized NNUE evaluation model file.
fn expected_nnue_min_len() -> u64 {
    (16 + NNUE_INPUT_SIZE * NNUE_HIDDEN_SIZE * 2
        + NNUE_HIDDEN_SIZE * 2
        + (NNUE_HIDDEN_SIZE * 2) * 2
        + 4) as u64
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ExpectedModelKind {
    Any,
    HalfKP,
    Nnue,
}

/// Inspects an evaluation specification fail-closed without loading weights into RAM.
///
/// Only the 16-byte fixed header (`magic`, `input_size`, `hidden_size`) and file length
/// are inspected for file-backed models.
pub fn inspect_eval_spec(spec: &str) -> Result<EvalSpec, String> {
    let trimmed = spec.trim();
    if trimmed.is_empty() {
        return Err("Evaluation spec must not be empty (fail-closed).".to_string());
    }
    if trimmed.eq_ignore_ascii_case("hce") {
        return Ok(EvalSpec::Hce);
    }
    if trimmed.eq_ignore_ascii_case("halfkp") {
        return Ok(EvalSpec::BuiltinHalfKP);
    }
    if trimmed.eq_ignore_ascii_case("nnue") {
        return Ok(EvalSpec::BuiltinNnue);
    }

    if let Some((prefix, rest)) = trimmed.split_once(':') {
        if prefix.eq_ignore_ascii_case("halfkp") {
            if rest.trim().is_empty() {
                return Err("Empty path after 'halfkp:' prefix (fail-closed).".to_string());
            }
            return inspect_model_file(rest, ExpectedModelKind::HalfKP);
        }
        if prefix.eq_ignore_ascii_case("nnue") {
            if rest.trim().is_empty() {
                return Err("Empty path after 'nnue:' prefix (fail-closed).".to_string());
            }
            return inspect_model_file(rest, ExpectedModelKind::Nnue);
        }
    }

    inspect_model_file(trimmed, ExpectedModelKind::Any)
}

fn inspect_model_file(path: &str, expected: ExpectedModelKind) -> Result<EvalSpec, String> {
    match fs::symlink_metadata(path) {
        Ok(_) => {}
        Err(e) if e.kind() == ErrorKind::NotFound => {
            return Err(format!(
                "Evaluation model file '{path}' does not exist (fail-closed)."
            ));
        }
        Err(e) => {
            return Err(format!(
                "Failed to inspect evaluation model path '{path}': {e} (fail-closed)."
            ));
        }
    }

    let mut file = File::open(path)
        .map_err(|e| format!("Failed to open evaluation model '{path}': {e} (fail-closed)."))?;
    let meta = file
        .metadata()
        .map_err(|e| format!("Failed to stat evaluation model '{path}': {e} (fail-closed)."))?;
    if !meta.is_file() {
        return Err(format!(
            "Evaluation model path '{path}' is not a regular file (fail-closed)."
        ));
    }
    let file_len = meta.len();

    let mut magic = [0u8; 8];
    file.read_exact(&mut magic).map_err(|e| {
        format!(
            "Failed to read 8-byte magic header from evaluation model '{path}': {e} (fail-closed)."
        )
    })?;

    if &magic == HALFKP_LEGACY_MAGIC {
        return Err(
            "Legacy HalfKP format TABU_HKP is not supported; re-export the original float checkpoint with `tabula-shogi export-halfkp` (fail-closed)."
                .to_string(),
        );
    }

    let mut dims = [0u8; 8];
    file.read_exact(&mut dims).map_err(|e| {
        format!(
            "Evaluation model '{path}' is truncated before 16-byte header end: {e} (fail-closed)."
        )
    })?;
    let input_size = u32::from_le_bytes(dims[0..4].try_into().unwrap()) as usize;
    let hidden_size = u32::from_le_bytes(dims[4..8].try_into().unwrap()) as usize;

    if &magic == HALFKP_MAGIC {
        if expected == ExpectedModelKind::Nnue {
            return Err(format!(
                "Expected NNUE model (TABU_NN5) for '{path}', found HalfKP (TABU_HK2) (fail-closed)."
            ));
        }
        let expected_len = expected_halfkp_file_len();
        if file_len != expected_len {
            return Err(format!(
                "HalfKP model '{path}' size mismatch: got {file_len} bytes, expected {expected_len} bytes (fail-closed)."
            ));
        }
        if input_size != HALFKP_INPUT_SIZE || hidden_size != HALFKP_HIDDEN_SIZE {
            return Err(format!(
                "HalfKP model '{path}' dimension mismatch: got ({input_size}, {hidden_size}), expected ({HALFKP_INPUT_SIZE}, {HALFKP_HIDDEN_SIZE}) (fail-closed)."
            ));
        }
        return Ok(EvalSpec::HalfKPFile(path.to_string()));
    }

    if &magic == NNUE_MAGIC {
        if expected == ExpectedModelKind::HalfKP {
            return Err(format!(
                "Expected HalfKP model (TABU_HK2) for '{path}', found NNUE (TABU_NN5) (fail-closed)."
            ));
        }
        let min_len = expected_nnue_min_len();
        if file_len < min_len {
            return Err(format!(
                "NNUE model '{path}' too short: got {file_len} bytes, expected at least {min_len} bytes (fail-closed)."
            ));
        }
        if input_size != NNUE_INPUT_SIZE || hidden_size != NNUE_HIDDEN_SIZE {
            return Err(format!(
                "NNUE model '{path}' dimension mismatch: got ({input_size}, {hidden_size}), expected ({NNUE_INPUT_SIZE}, {NNUE_HIDDEN_SIZE}) (fail-closed)."
            ));
        }
        return Ok(EvalSpec::NnueFile(path.to_string()));
    }

    Err(format!(
        "Unrecognized evaluation model magic header {:?} in '{path}' (expected TABU_HK2 or TABU_NN5; fail-closed).",
        String::from_utf8_lossy(&magic)
    ))
}

/// Strictly parses CLI arguments for `tabula-shogi usi-match` (fail-closed).
pub fn parse_usi_match_args(args: &[String]) -> Result<UsiMatchCliAction, String> {
    if args.iter().any(|a| a == "--help" || a == "-h") {
        return Ok(UsiMatchCliAction::Help);
    }

    let mut base_path: Option<String> = None;
    let mut new_path: Option<String> = None;
    let mut base_eval_raw: Option<String> = None;
    let mut new_eval_raw: Option<String> = None;
    let mut threads: usize = DEFAULT_THREADS;
    let mut hash_mb: usize = DEFAULT_HASH_MB;
    let mut own_book: bool = DEFAULT_OWN_BOOK;
    let mut concurrency: usize = DEFAULT_CONCURRENCY;
    let mut opening_plies: usize = DEFAULT_OPENING_PLIES;
    let mut opening_specified: bool = false;
    let mut openings_file: Option<String> = None;
    let mut seed: usize = DEFAULT_SEED;
    let mut max_plies: usize = DEFAULT_MAX_PLIES;
    let mut max_pairs: usize = DEFAULT_MAX_PAIRS;
    let mut min_games: usize = DEFAULT_MIN_GAMES;
    let mut elo0: f64 = DEFAULT_ELO0;
    let mut elo1: f64 = DEFAULT_ELO1;
    let mut alpha: f64 = DEFAULT_ALPHA;
    let mut beta: f64 = DEFAULT_BETA;
    let mut no_sprt: bool = false;
    let mut max_faults: Option<usize> = None;
    let mut summary_json: Option<String> = None;

    let mut tc_ms: Option<u64> = None;
    let mut inc_ms: Option<u64> = None;
    let mut byoyomi_ms: Option<u64> = None;
    let mut nodes: Option<u64> = None;
    let mut depth: Option<u8> = None;
    let mut overhead_ms: u64 = DEFAULT_OVERHEAD_MS;
    let mut watchdog_sec: u64 = DEFAULT_WATCHDOG_SEC;

    let mut i = 0;
    while i < args.len() {
        let arg = args[i].as_str();
        let (flag, inline_val) = match arg.split_once('=') {
            Some((k, v)) if k.starts_with("--") => (k, Some(v)),
            _ => (arg, None),
        };

        let take_value =
            |idx: &mut usize, inline: Option<&str>, name: &str| -> Result<String, String> {
                if let Some(v) = inline {
                    return Ok(v.to_string());
                }
                if *idx + 1 >= args.len() {
                    return Err(format!("Missing value for option '{name}'."));
                }
                *idx += 1;
                Ok(args[*idx].clone())
            };

        match flag {
            "--base" => {
                base_path = Some(take_value(&mut i, inline_val, "--base")?);
            }
            "--new" => {
                new_path = Some(take_value(&mut i, inline_val, "--new")?);
            }
            "--base-eval" => {
                base_eval_raw = Some(take_value(&mut i, inline_val, "--base-eval")?);
            }
            "--new-eval" => {
                new_eval_raw = Some(take_value(&mut i, inline_val, "--new-eval")?);
            }
            "--threads" => {
                let raw = take_value(&mut i, inline_val, "--threads")?;
                threads = parse_usize_positive("--threads", &raw)?;
            }
            "--hash" => {
                let raw = take_value(&mut i, inline_val, "--hash")?;
                hash_mb = parse_usize_positive("--hash", &raw)?;
            }
            "--own-book" => {
                if let Some(v) = inline_val {
                    own_book = parse_bool("--own-book", v)?;
                } else if i + 1 < args.len() && !args[i + 1].starts_with('-') {
                    i += 1;
                    own_book = parse_bool("--own-book", &args[i])?;
                } else {
                    own_book = true;
                }
            }
            "--concurrency" => {
                let raw = take_value(&mut i, inline_val, "--concurrency")?;
                concurrency = parse_usize_positive("--concurrency", &raw)?;
            }
            "--opening" => {
                let raw = take_value(&mut i, inline_val, "--opening")?;
                opening_plies = parse_usize("--opening", &raw)?;
                opening_specified = true;
            }
            "--openings-file" => {
                let raw = take_value(&mut i, inline_val, "--openings-file")?;
                if raw.trim().is_empty() {
                    return Err("Option '--openings-file' must not be empty.".to_string());
                }
                openings_file = Some(raw);
            }
            "--seed" => {
                let raw = take_value(&mut i, inline_val, "--seed")?;
                seed = parse_usize("--seed", &raw)?;
            }
            "--max-plies" => {
                let raw = take_value(&mut i, inline_val, "--max-plies")?;
                max_plies = parse_usize_positive("--max-plies", &raw)?;
            }
            "--max-pairs" => {
                let raw = take_value(&mut i, inline_val, "--max-pairs")?;
                max_pairs = parse_usize_positive("--max-pairs", &raw)?;
            }
            "--min-games" => {
                let raw = take_value(&mut i, inline_val, "--min-games")?;
                min_games = parse_usize("--min-games", &raw)?;
            }
            "--elo0" => {
                let raw = take_value(&mut i, inline_val, "--elo0")?;
                elo0 = parse_finite_f64("--elo0", &raw)?;
            }
            "--elo1" => {
                let raw = take_value(&mut i, inline_val, "--elo1")?;
                elo1 = parse_finite_f64("--elo1", &raw)?;
            }
            "--alpha" => {
                let raw = take_value(&mut i, inline_val, "--alpha")?;
                alpha = parse_sprt_error_rate("--alpha", &raw)?;
            }
            "--beta" => {
                let raw = take_value(&mut i, inline_val, "--beta")?;
                beta = parse_sprt_error_rate("--beta", &raw)?;
            }
            "--no-sprt" => {
                if let Some(v) = inline_val {
                    no_sprt = parse_bool("--no-sprt", v)?;
                } else {
                    no_sprt = true;
                }
            }
            "--max-faults" => {
                let raw = take_value(&mut i, inline_val, "--max-faults")?;
                max_faults = Some(parse_usize_positive("--max-faults", &raw)?);
            }
            "--summary-json" => {
                let raw = take_value(&mut i, inline_val, "--summary-json")?;
                crate::arena::usi_match::summary::validate_summary_json_syntax(Path::new(&raw))?;
                summary_json = Some(raw);
            }
            "--tc-ms" => {
                let raw = take_value(&mut i, inline_val, "--tc-ms")?;
                tc_ms = Some(parse_u64("--tc-ms", &raw)?);
            }
            "--inc-ms" => {
                let raw = take_value(&mut i, inline_val, "--inc-ms")?;
                inc_ms = Some(parse_u64("--inc-ms", &raw)?);
            }
            "--byoyomi" => {
                let raw = take_value(&mut i, inline_val, "--byoyomi")?;
                let v = parse_u64("--byoyomi", &raw)?;
                if v == 0 {
                    return Err("--byoyomi must be greater than 0.".to_string());
                }
                byoyomi_ms = Some(v);
            }
            "--nodes" => {
                let raw = take_value(&mut i, inline_val, "--nodes")?;
                let v = parse_u64("--nodes", &raw)?;
                if v == 0 {
                    return Err("--nodes must be greater than 0.".to_string());
                }
                nodes = Some(v);
            }
            "--depth" => {
                let raw = take_value(&mut i, inline_val, "--depth")?;
                let v = raw
                    .parse::<u8>()
                    .map_err(|_| format!("Invalid integer for '--depth': '{raw}'."))?;
                if v == 0 {
                    return Err("--depth must be greater than 0.".to_string());
                }
                depth = Some(v);
            }
            "--overhead-ms" => {
                let raw = take_value(&mut i, inline_val, "--overhead-ms")?;
                overhead_ms = parse_u64("--overhead-ms", &raw)?;
            }
            "--watchdog-sec" => {
                let raw = take_value(&mut i, inline_val, "--watchdog-sec")?;
                let v = parse_u64("--watchdog-sec", &raw)?;
                if v == 0 {
                    return Err("--watchdog-sec must be greater than 0.".to_string());
                }
                watchdog_sec = v;
            }
            _ => {
                return Err(format!(
                    "Unknown or unexpected argument '{arg}'. Use 'tabula-shogi usi-match --help' for usage."
                ));
            }
        }
        i += 1;
    }

    let base_path = base_path
        .filter(|s| !s.trim().is_empty())
        .ok_or_else(|| "Missing required option '--base <PATH>'.".to_string())?;
    let new_path = new_path
        .filter(|s| !s.trim().is_empty())
        .ok_or_else(|| "Missing required option '--new <PATH>'.".to_string())?;

    let fischer_specified = tc_ms.is_some() || inc_ms.is_some();
    let active_modes = usize::from(fischer_specified)
        + usize::from(byoyomi_ms.is_some())
        + usize::from(nodes.is_some())
        + usize::from(depth.is_some());
    if active_modes > 1 {
        return Err(
            "Conflicting search control options: specify at most one of Fischer (--tc-ms/--inc-ms), --byoyomi, --nodes, or --depth."
                .to_string(),
        );
    }

    let search_control = if let Some(ms) = byoyomi_ms {
        SearchControl::Byoyomi { byoyomi_ms: ms }
    } else if let Some(n) = nodes {
        SearchControl::Nodes { nodes: n }
    } else if let Some(d) = depth {
        SearchControl::Depth { depth: d }
    } else {
        let tc = tc_ms.unwrap_or(DEFAULT_TC_MS);
        let inc = inc_ms.unwrap_or(DEFAULT_INC_MS);
        if tc == 0 && inc == 0 {
            return Err("Fischer time control requires --tc-ms > 0 or --inc-ms > 0.".to_string());
        }
        SearchControl::Fischer {
            tc_ms: tc,
            inc_ms: inc,
        }
    };

    if openings_file.is_some() && opening_specified {
        return Err(
            "Conflicting opening source options: specify at most one of --opening or --openings-file."
                .to_string(),
        );
    }
    if openings_file.is_some() {
        opening_plies = 0;
    }

    if elo0 >= elo1 {
        return Err(format!(
            "Invalid SPRT bounds: --elo0 ({elo0}) must be strictly less than --elo1 ({elo1})."
        ));
    }

    let base_eval = match base_eval_raw {
        Some(ref spec) => {
            inspect_eval_spec(spec).map_err(|e| format!("Invalid --base-eval '{spec}': {e}"))?
        }
        None => EvalSpec::Hce,
    };
    let new_eval = match new_eval_raw {
        Some(ref spec) => {
            inspect_eval_spec(spec).map_err(|e| format!("Invalid --new-eval '{spec}': {e}"))?
        }
        None => EvalSpec::Hce,
    };

    Ok(UsiMatchCliAction::Run(Box::new(UsiMatchConfig {
        base_path,
        new_path,
        base_eval,
        new_eval,
        threads,
        hash_mb,
        own_book,
        concurrency,
        opening_plies,
        openings_file,
        seed,
        max_plies,
        max_pairs,
        min_games,
        elo0,
        elo1,
        alpha,
        beta,
        no_sprt,
        max_faults,
        summary_json,
        search_control,
        overhead_ms,
        watchdog_sec,
    })))
}

/// Validates engine binary paths and optional output target fail-closed before launching workers.
pub fn validate_config_preflight(config: &UsiMatchConfig) -> Result<(), String> {
    validate_engine_binary("--base", &config.base_path)?;
    validate_engine_binary("--new", &config.new_path)?;
    crate::arena::usi_match::arbiter::load_optional_openings(config)?;
    if let Some(ref json_path) = config.summary_json {
        crate::arena::usi_match::summary::validate_summary_json_target(Path::new(json_path))?;
    }
    Ok(())
}

fn validate_engine_binary(flag: &str, path: &str) -> Result<(), String> {
    match fs::symlink_metadata(path) {
        Ok(_) => {}
        Err(e) if e.kind() == ErrorKind::NotFound => {
            return Err(format!(
                "Engine binary for {flag} ('{path}') does not exist (fail-closed)."
            ));
        }
        Err(e) => {
            return Err(format!(
                "Failed to inspect engine binary for {flag} ('{path}'): {e} (fail-closed)."
            ));
        }
    }

    let meta = fs::metadata(path).map_err(|e| {
        format!("Failed to resolve engine binary for {flag} ('{path}'): {e} (fail-closed).")
    })?;
    if !meta.is_file() {
        return Err(format!(
            "Engine binary for {flag} ('{path}') is not a regular file (fail-closed)."
        ));
    }

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        if (meta.permissions().mode() & 0o111) == 0 {
            return Err(format!(
                "Engine binary for {flag} ('{path}') is not executable (fail-closed)."
            ));
        }
    }

    Ok(())
}

fn parse_usize(flag: &str, raw: &str) -> Result<usize, String> {
    raw.parse::<usize>()
        .map_err(|_| format!("Invalid integer for '{flag}': '{raw}'."))
}

fn parse_usize_positive(flag: &str, raw: &str) -> Result<usize, String> {
    let v = parse_usize(flag, raw)?;
    if v == 0 {
        return Err(format!("{flag} must be greater than 0."));
    }
    Ok(v)
}

fn parse_u64(flag: &str, raw: &str) -> Result<u64, String> {
    raw.parse::<u64>()
        .map_err(|_| format!("Invalid integer for '{flag}': '{raw}'."))
}

fn parse_finite_f64(flag: &str, raw: &str) -> Result<f64, String> {
    let v = raw
        .parse::<f64>()
        .map_err(|_| format!("Invalid floating-point value for '{flag}': '{raw}'."))?;
    if !v.is_finite() {
        return Err(format!("{flag} must be a finite number, got '{raw}'."));
    }
    Ok(v)
}

fn parse_sprt_error_rate(flag: &str, raw: &str) -> Result<f64, String> {
    let v = parse_finite_f64(flag, raw)?;
    if v <= 0.0 || v >= 0.5 {
        return Err(format!("{flag} must satisfy 0.0 < {flag} < 0.5, got {v}."));
    }
    Ok(v)
}

fn parse_bool(flag: &str, raw: &str) -> Result<bool, String> {
    if raw.eq_ignore_ascii_case("true") {
        Ok(true)
    } else if raw.eq_ignore_ascii_case("false") {
        Ok(false)
    } else {
        Err(format!(
            "Invalid boolean for '{flag}': '{raw}' (expected 'true' or 'false')."
        ))
    }
}
