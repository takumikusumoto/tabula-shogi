use crate::arena::sprt::{Sprt, elo_diff_from_win_rate, win_rate};
use crate::arena::usi_match::arbiter::{
    EngineFaultCounts, FaultRecord, PairBreakdown, UsiMatchSummary, color_name, sprt_status_str,
};
use crate::arena::usi_match::cli::{SearchControl, UsiMatchConfig};
use std::fmt::Write as _;
use std::fs::{self, File};
use std::io::{self, BufWriter, ErrorKind, Write as _};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// Removes a temporary file on drop unless explicitly disarmed after a successful atomic rename.
struct TempFileGuard {
    path: PathBuf,
    armed: bool,
}

impl TempFileGuard {
    fn new(path: PathBuf) -> Self {
        Self { path, armed: true }
    }

    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        if self.armed {
            let _ = fs::remove_file(&self.path);
        }
    }
}

/// Formats a concise single-line progress update emitted during a `USI Match`.
#[allow(clippy::too_many_arguments)]
pub fn format_progress_line(
    pairs_completed: usize,
    max_pairs: usize,
    wins: usize,
    losses: usize,
    draws: usize,
    pairs: &PairBreakdown,
    sprt: Option<&Sprt>,
) -> String {
    let total_games = wins + losses + draws;
    let wr = win_rate(wins, losses, draws);
    let raw_elo = elo_diff_from_win_rate(wr);
    let elo = if raw_elo == 0.0 { 0.0 } else { raw_elo };
    let sprt_part = match sprt {
        Some(s) => {
            let status = sprt_status_str(s.status);
            format!(
                "LLR={:+.2} [{:+.2}, {:+.2}] SPRT={status}",
                s.llr, s.lower_bound, s.upper_bound
            )
        }
        None => "SPRT=disabled".to_string(),
    };
    format!(
        "[USI-MATCH] pairs={pairs_completed}/{max_pairs} games={total_games} W/L/D={wins}/{losses}/{draws} ({:.2}%, {:+.1} Elo) pairs(WW/WD/WL+DD/LD/LL)={}/{}/{}/{}/{} {sprt_part}",
        wr * 100.0,
        elo,
        pairs.ww,
        pairs.wd,
        pairs.wl_plus_dd(),
        pairs.ld,
        pairs.ll,
    )
}

/// Formats a complete human-readable final summary from the `Test Engine` perspective.
pub fn format_summary(config: &UsiMatchConfig, summary: &UsiMatchSummary) -> String {
    let t = &summary.terminations;
    let bf = &t.baseline_faults;
    let tf = &t.test_faults;
    let p = &summary.pairs;
    let s = &summary.sprt;
    let early_note = if summary.fault_limit_reached {
        " [early stop: max-faults reached]"
    } else if summary.stopped_early {
        " [early stop]"
    } else {
        ""
    };

    let sprt_line = if s.enabled {
        let llr_str = format_opt_signed_f64(s.llr);
        let lower_str = format_opt_signed_f64(s.lower_bound);
        let upper_str = format_opt_signed_f64(s.upper_bound);
        format!(
            "status={} accepted={} LLR={} bounds=[{}, {}] (elo0={:.1}, elo1={:.1}, alpha={}, beta={}, min-games={}, evaluated={}, model={}, pairs={})",
            s.status_str(),
            s.accepted,
            llr_str,
            lower_str,
            upper_str,
            s.elo0,
            s.elo1,
            s.alpha,
            s.beta,
            s.min_games,
            s.evaluated_games,
            s.mode.as_str(),
            s.evaluated_pairs
        )
    } else {
        format!(
            "status=disabled accepted=false (--no-sprt; min-games={})",
            s.min_games
        )
    };

    let opening_desc = match config.openings_file {
        Some(ref path) => format!("file={path}"),
        None => format!("{} plies", config.opening_plies),
    };

    format!(
        "=== TabulaShogi USI Match Summary ===\n\
         Baseline Engine : {} [eval: {}]\n\
         Test Engine     : {} [eval: {}]\n\
         Search Control  : {} (overhead={}ms, watchdog={}s)\n\
         Engine Options  : Threads={} USI_Hash={}MiB OwnBook={} Concurrency={}\n\
         Opening / Seed  : {} / seed={} / max-plies={} / max-pairs={}\n\
         Pairs / Games   : {} pairs ({} games){}\n\
         Test Engine W/L/D: {} / {} / {} (WinRate: {:.2}%, Est. Elo: {:+.1})\n\
         Pair Breakdown  : WW={} WD={} WL+DD={} (WL={}, DD={}) LD={} LL={}\n\
         SPRT Verdict    : {}\n\
         Terminations    : checkmate={} resign={} declaration_win={} repetition={} max_plies={} illegal={} protocol={} timeout={} crash={} perpetual={}\n\
         Engine Faults   : baseline={} (illegal={} protocol={} timeout={} crash={} perpetual={}) | test={} (illegal={} protocol={} timeout={} crash={} perpetual={})\n",
        config.base_path,
        config.base_eval,
        config.new_path,
        config.new_eval,
        config.search_control,
        config.overhead_ms,
        config.watchdog_sec,
        config.threads,
        config.hash_mb,
        config.own_book,
        config.concurrency,
        opening_desc,
        config.seed,
        config.max_plies,
        config.max_pairs,
        summary.pairs_completed,
        summary.total_games,
        early_note,
        summary.wins,
        summary.losses,
        summary.draws,
        summary.win_rate() * 100.0,
        {
            let elo = summary.elo_diff();
            if elo == 0.0 { 0.0 } else { elo }
        },
        p.ww,
        p.wd,
        p.wl_plus_dd(),
        p.wl,
        p.dd,
        p.ld,
        p.ll,
        sprt_line,
        t.checkmate,
        t.resign,
        t.declaration_win,
        t.repetition_draw,
        t.max_plies_draw,
        t.illegal_move,
        t.protocol_error,
        t.timeout,
        t.crash,
        t.perpetual_check_forfeit,
        bf.total(),
        bf.illegal_move,
        bf.protocol_error,
        bf.timeout,
        bf.crash,
        bf.perpetual_check_forfeit,
        tf.total(),
        tf.illegal_move,
        tf.protocol_error,
        tf.timeout,
        tf.crash,
        tf.perpetual_check_forfeit,
    )
}

fn format_opt_signed_f64(val: Option<f64>) -> String {
    match val {
        Some(v) if v.is_finite() => format!("{v:+.3}"),
        _ => "null".to_string(),
    }
}

fn push_json_string(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\x08' => out.push_str("\\b"),
            '\x0c' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

fn push_json_f64(out: &mut String, val: f64) {
    if val.is_finite() {
        let normalized = if val == 0.0 { 0.0 } else { val };
        let _ = write!(out, "{normalized}");
    } else {
        out.push_str("null");
    }
}

fn push_json_opt_f64(out: &mut String, val: Option<f64>) {
    match val {
        Some(v) => push_json_f64(out, v),
        None => out.push_str("null"),
    }
}

fn push_engine_fault_counts(out: &mut String, indent: &str, counts: &EngineFaultCounts) {
    let inner = format!("{indent}  ");
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "{inner}\"total\": {},", counts.total());
    let _ = writeln!(out, "{inner}\"illegal_move\": {},", counts.illegal_move);
    let _ = writeln!(out, "{inner}\"protocol_error\": {},", counts.protocol_error);
    let _ = writeln!(out, "{inner}\"timeout\": {},", counts.timeout);
    let _ = writeln!(out, "{inner}\"crash\": {},", counts.crash);
    let _ = writeln!(
        out,
        "{inner}\"perpetual_check_forfeit\": {}",
        counts.perpetual_check_forfeit
    );
    let _ = write!(out, "{indent}}}");
}

fn push_fault_record(out: &mut String, indent: &str, rec: &FaultRecord) {
    let inner = format!("{indent}  ");
    let _ = writeln!(out, "{indent}{{");
    let _ = writeln!(out, "{inner}\"pair_index\": {},", rec.pair_index);
    let _ = writeln!(out, "{inner}\"game_in_pair\": {},", rec.game_in_pair);
    let _ = writeln!(out, "{inner}\"opening_seed\": {},", rec.opening_seed);
    let _ = write!(out, "{inner}\"engine\": ");
    push_json_string(out, rec.engine.as_str());
    out.push_str(",\n");
    let _ = write!(out, "{inner}\"side_to_move\": ");
    push_json_string(out, color_name(rec.side_to_move));
    out.push_str(",\n");
    let _ = write!(out, "{inner}\"reason\": ");
    push_json_string(out, rec.reason.as_str());
    out.push_str(",\n");
    let _ = write!(out, "{inner}\"detail\": ");
    push_json_string(out, &rec.detail);
    out.push_str(",\n");
    let _ = writeln!(out, "{inner}\"ply\": {},", rec.ply);
    let _ = write!(out, "{inner}\"sfen\": ");
    push_json_string(out, &rec.sfen);
    out.push_str(",\n");
    let _ = write!(out, "{inner}\"position_cmd\": ");
    push_json_string(out, &rec.position_cmd);
    out.push_str(",\n");
    let _ = write!(out, "{inner}\"go_cmd\": ");
    push_json_string(out, &rec.go_cmd);
    out.push_str(",\n");
    let _ = write!(out, "{inner}\"stderr_tail\": [");
    for (idx, line) in rec.stderr_tail.iter().enumerate() {
        if idx > 0 {
            out.push_str(", ");
        }
        push_json_string(out, line);
    }
    out.push_str("]\n");
    let _ = write!(out, "{indent}}}");
}

/// Serializes the full `USI Match` summary into strict RFC 8259 JSON using Pure Rust only.
///
/// All strings are strictly escaped (including control bytes `0x00..=0x1F`) and any non-finite
/// floating-point value (`NaN`, `±inf`) is safely emitted as `null`.
pub fn serialize_summary_json(config: &UsiMatchConfig, summary: &UsiMatchSummary) -> String {
    let mut out = String::with_capacity(2048);
    out.push_str("{\n");

    // config
    out.push_str("  \"config\": {\n");
    out.push_str("    \"base_path\": ");
    push_json_string(&mut out, &config.base_path);
    out.push_str(",\n");
    out.push_str("    \"new_path\": ");
    push_json_string(&mut out, &config.new_path);
    out.push_str(",\n");
    out.push_str("    \"base_eval\": ");
    push_json_string(&mut out, &config.base_eval.to_string());
    out.push_str(",\n");
    out.push_str("    \"new_eval\": ");
    push_json_string(&mut out, &config.new_eval.to_string());
    out.push_str(",\n");
    let _ = writeln!(out, "    \"threads\": {},", config.threads);
    let _ = writeln!(out, "    \"hash_mb\": {},", config.hash_mb);
    let _ = writeln!(out, "    \"own_book\": {},", config.own_book);
    let _ = writeln!(out, "    \"concurrency\": {},", config.concurrency);
    let _ = writeln!(out, "    \"opening_plies\": {},", config.opening_plies);
    out.push_str("    \"openings_file\": ");
    match config.openings_file {
        Some(ref path) => push_json_string(&mut out, path),
        None => out.push_str("null"),
    }
    out.push_str(",\n");
    let _ = writeln!(out, "    \"seed\": {},", config.seed);
    let _ = writeln!(out, "    \"max_plies\": {},", config.max_plies);
    let _ = writeln!(out, "    \"max_pairs\": {},", config.max_pairs);
    out.push_str("    \"search_control\": ");
    match config.search_control {
        SearchControl::Fischer { tc_ms, inc_ms } => {
            let _ = writeln!(
                out,
                "{{\"mode\": \"fischer\", \"tc_ms\": {tc_ms}, \"inc_ms\": {inc_ms}}},"
            );
        }
        SearchControl::Byoyomi { byoyomi_ms } => {
            let _ = writeln!(
                out,
                "{{\"mode\": \"byoyomi\", \"byoyomi_ms\": {byoyomi_ms}}},"
            );
        }
        SearchControl::Nodes { nodes } => {
            let _ = writeln!(out, "{{\"mode\": \"nodes\", \"nodes\": {nodes}}},");
        }
        SearchControl::Depth { depth } => {
            let _ = writeln!(out, "{{\"mode\": \"depth\", \"depth\": {depth}}},");
        }
    }
    let _ = writeln!(out, "    \"overhead_ms\": {},", config.overhead_ms);
    let _ = writeln!(out, "    \"watchdog_sec\": {},", config.watchdog_sec);
    let _ = writeln!(out, "    \"no_sprt\": {},", config.no_sprt);
    match config.max_faults {
        Some(limit) => {
            let _ = writeln!(out, "    \"max_faults\": {limit}");
        }
        None => {
            out.push_str("    \"max_faults\": null\n");
        }
    }
    out.push_str("  },\n");

    // results
    out.push_str("  \"results\": {\n");
    let _ = writeln!(out, "    \"wins\": {},", summary.wins);
    let _ = writeln!(out, "    \"losses\": {},", summary.losses);
    let _ = writeln!(out, "    \"draws\": {},", summary.draws);
    let _ = writeln!(out, "    \"total_games\": {},", summary.total_games);
    let _ = writeln!(out, "    \"pairs_completed\": {},", summary.pairs_completed);
    let _ = writeln!(out, "    \"stopped_early\": {},", summary.stopped_early);
    let _ = writeln!(
        out,
        "    \"fault_limit_reached\": {},",
        summary.fault_limit_reached
    );
    out.push_str("    \"win_rate\": ");
    push_json_f64(&mut out, summary.win_rate());
    out.push_str(",\n");
    out.push_str("    \"elo_diff\": ");
    push_json_f64(&mut out, summary.elo_diff());
    out.push_str("\n  },\n");

    // pair_breakdown
    let p = &summary.pairs;
    out.push_str("  \"pair_breakdown\": {\n");
    let _ = writeln!(out, "    \"ww\": {},", p.ww);
    let _ = writeln!(out, "    \"wd\": {},", p.wd);
    let _ = writeln!(out, "    \"wl\": {},", p.wl);
    let _ = writeln!(out, "    \"dd\": {},", p.dd);
    let _ = writeln!(out, "    \"ld\": {},", p.ld);
    let _ = writeln!(out, "    \"ll\": {},", p.ll);
    let _ = writeln!(out, "    \"wl_plus_dd\": {}", p.wl_plus_dd());
    out.push_str("  },\n");

    // sprt
    let s = &summary.sprt;
    out.push_str("  \"sprt\": {\n");
    let _ = writeln!(out, "    \"enabled\": {},", s.enabled);
    out.push_str("    \"model\": ");
    push_json_string(&mut out, s.mode.as_str());
    out.push_str(",\n");
    out.push_str("    \"status\": ");
    push_json_string(&mut out, s.status_str());
    out.push_str(",\n");
    out.push_str("    \"llr\": ");
    push_json_opt_f64(&mut out, s.llr);
    out.push_str(",\n");
    out.push_str("    \"lower_bound\": ");
    push_json_opt_f64(&mut out, s.lower_bound);
    out.push_str(",\n");
    out.push_str("    \"upper_bound\": ");
    push_json_opt_f64(&mut out, s.upper_bound);
    out.push_str(",\n");
    let _ = writeln!(out, "    \"evaluated_games\": {},", s.evaluated_games);
    let _ = writeln!(out, "    \"evaluated_pairs\": {},", s.evaluated_pairs);
    let _ = writeln!(out, "    \"min_games\": {},", s.min_games);
    let _ = writeln!(out, "    \"accepted\": {},", s.accepted);
    out.push_str("    \"elo0\": ");
    push_json_f64(&mut out, s.elo0);
    out.push_str(",\n");
    out.push_str("    \"elo1\": ");
    push_json_f64(&mut out, s.elo1);
    out.push_str(",\n");
    out.push_str("    \"alpha\": ");
    push_json_f64(&mut out, s.alpha);
    out.push_str(",\n");
    out.push_str("    \"beta\": ");
    push_json_f64(&mut out, s.beta);
    out.push_str(",\n");
    let _ = writeln!(
        out,
        "    \"pentanomial\": {{\"ll\": {}, \"ld\": {}, \"wl_plus_dd\": {}, \"wd\": {}, \"ww\": {}}}",
        p.ll,
        p.ld,
        p.wl_plus_dd(),
        p.wd,
        p.ww
    );
    out.push_str("  },\n");

    // terminations
    let t = &summary.terminations;
    out.push_str("  \"terminations\": {\n");
    let _ = writeln!(out, "    \"checkmate\": {},", t.checkmate);
    let _ = writeln!(out, "    \"resign\": {},", t.resign);
    let _ = writeln!(out, "    \"declaration_win\": {},", t.declaration_win);
    let _ = writeln!(out, "    \"illegal_move\": {},", t.illegal_move);
    let _ = writeln!(out, "    \"protocol_error\": {},", t.protocol_error);
    let _ = writeln!(out, "    \"timeout\": {},", t.timeout);
    let _ = writeln!(out, "    \"crash\": {},", t.crash);
    let _ = writeln!(
        out,
        "    \"perpetual_check_forfeit\": {},",
        t.perpetual_check_forfeit
    );
    let _ = writeln!(out, "    \"repetition_draw\": {},", t.repetition_draw);
    let _ = writeln!(out, "    \"max_plies_draw\": {},", t.max_plies_draw);
    out.push_str("    \"baseline_faults\": ");
    push_engine_fault_counts(&mut out, "    ", &t.baseline_faults);
    out.push_str(",\n");
    out.push_str("    \"test_faults\": ");
    push_engine_fault_counts(&mut out, "    ", &t.test_faults);
    out.push_str("\n  },\n");

    // total_faults & bounded faults array
    let _ = writeln!(out, "  \"total_faults\": {},", summary.total_faults);
    if summary.faults.is_empty() {
        out.push_str("  \"faults\": []\n");
    } else {
        out.push_str("  \"faults\": [\n");
        for (idx, rec) in summary.faults.iter().enumerate() {
            if idx > 0 {
                out.push_str(",\n");
            }
            push_fault_record(&mut out, "    ", rec);
        }
        out.push_str("\n  ]\n");
    }
    out.push_str("}\n");

    out
}

/// Validates `--summary-json` path syntax without touching the filesystem.
pub(crate) fn validate_summary_json_syntax(path: &Path) -> Result<(), String> {
    if path.as_os_str().is_empty()
        || path.to_str().is_some_and(|s| s.trim().is_empty())
        || path.file_name().is_none()
    {
        return Err(format!(
            "Invalid --summary-json target file path '{}' (fail-closed).",
            path.display()
        ));
    }
    Ok(())
}

/// Validates a `--summary-json` output target fail-closed via `symlink_metadata`.
///
/// Rejects invalid file paths, existing directories, symlinks resolving to directories,
/// broken/unresolvable symlinks (including `ELOOP` / permission errors), and any non-directory
/// or broken-symlink existing parent ancestor.
pub(crate) fn validate_summary_json_target(path: &Path) -> Result<(), String> {
    validate_summary_json_syntax(path)?;

    match fs::symlink_metadata(path) {
        Ok(meta) => {
            if meta.is_dir() {
                return Err(format!(
                    "--summary-json target '{}' is an existing directory (fail-closed).",
                    path.display()
                ));
            }
            if meta.file_type().is_symlink() {
                let resolved = fs::metadata(path).map_err(|e| {
                    format!(
                        "Failed to resolve --summary-json symlink target '{}': {e} (fail-closed).",
                        path.display()
                    )
                })?;
                if resolved.is_dir() {
                    return Err(format!(
                        "--summary-json target '{}' resolves to a directory (fail-closed).",
                        path.display()
                    ));
                }
            }
            Ok(())
        }
        Err(e) if e.kind() == ErrorKind::NotFound => {
            if let Some(mut ancestor) = path.parent() {
                while !ancestor.as_os_str().is_empty() {
                    match fs::symlink_metadata(ancestor) {
                        Ok(meta) => {
                            if meta.file_type().is_symlink() {
                                let resolved = fs::metadata(ancestor).map_err(|err| {
                                    format!(
                                        "Failed to resolve parent symlink '{}' for --summary-json target '{}': {err} (fail-closed).",
                                        ancestor.display(),
                                        path.display()
                                    )
                                })?;
                                if !resolved.is_dir() {
                                    return Err(format!(
                                        "Parent '{}' for --summary-json target '{}' resolves to a non-directory (fail-closed).",
                                        ancestor.display(),
                                        path.display()
                                    ));
                                }
                            } else if !meta.is_dir() {
                                return Err(format!(
                                    "Parent '{}' for --summary-json target '{}' is not a directory (fail-closed).",
                                    ancestor.display(),
                                    path.display()
                                ));
                            }
                            break;
                        }
                        Err(pe) if pe.kind() == ErrorKind::NotFound => match ancestor.parent() {
                            Some(next) if next != ancestor => ancestor = next,
                            _ => break,
                        },
                        Err(pe) => {
                            return Err(format!(
                                "Failed to inspect parent '{}' for --summary-json target '{}': {pe} (fail-closed).",
                                ancestor.display(),
                                path.display()
                            ));
                        }
                    }
                }
            }
            Ok(())
        }
        Err(e) => Err(format!(
            "Failed to inspect --summary-json target '{}': {e} (fail-closed).",
            path.display()
        )),
    }
}

/// Atomically writes the JSON summary to `path` via same-directory unique temp file +
/// `flush()` + `sync_all()` + `rename()`, with bare-relative-path parent guard and RAII
/// temp-file cleanup on any error.
pub fn write_summary_json_atomic(
    path: &str,
    config: &UsiMatchConfig,
    summary: &UsiMatchSummary,
) -> Result<(), String> {
    let target_path = Path::new(path);
    validate_summary_json_target(target_path)?;

    if let Some(parent) = target_path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(|e| {
            format!(
                "Failed to create parent directory '{}' for --summary-json: {e}",
                parent.display()
            )
        })?;
    }

    let json = serialize_summary_json(config, summary);
    let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_path = PathBuf::from(format!("{path}.tmp.{}.{seq}", std::process::id()));
    let mut tmp_guard = TempFileGuard::new(tmp_path.clone());

    {
        let file = File::create(&tmp_path).map_err(|e| {
            format!(
                "Failed to create temporary summary JSON file '{}': {e}",
                tmp_path.display()
            )
        })?;
        let mut writer = BufWriter::new(file);
        writer.write_all(json.as_bytes()).map_err(|e| {
            format!(
                "Failed to write temporary summary JSON file '{}': {e}",
                tmp_path.display()
            )
        })?;
        writer.flush().map_err(|e| {
            format!(
                "Failed to flush temporary summary JSON file '{}': {e}",
                tmp_path.display()
            )
        })?;
        let file = writer
            .into_inner()
            .map_err(io::IntoInnerError::into_error)
            .map_err(|e| {
                format!(
                    "Failed to finalize writer for temporary summary JSON file '{}': {e}",
                    tmp_path.display()
                )
            })?;
        file.sync_all().map_err(|e| {
            format!(
                "Failed to sync temporary summary JSON file '{}': {e}",
                tmp_path.display()
            )
        })?;
    }

    rename_replacing(&tmp_path, target_path).map_err(|e| {
        format!(
            "Failed to atomically rename temporary summary JSON '{}' -> '{}': {e}",
            tmp_path.display(),
            target_path.display()
        )
    })?;
    tmp_guard.disarm();
    Ok(())
}

fn rename_replacing(src: &Path, dst: &Path) -> io::Result<()> {
    let mut last_err = None;
    for attempt in 0..3 {
        match fs::rename(src, dst) {
            Ok(()) => return Ok(()),
            Err(err) => {
                last_err = Some(err);
                if attempt < 2 {
                    std::thread::sleep(std::time::Duration::from_millis(20));
                }
            }
        }
    }

    #[cfg(windows)]
    {
        if fs::remove_file(dst).is_ok() {
            return fs::rename(src, dst);
        }
    }

    Err(last_err.expect("rename failed at least once"))
}
