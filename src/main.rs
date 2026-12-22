use std::env;
use tabula_shogi::UsiHandler;

fn main() {
    let args: Vec<String> = env::args().collect();

    if args.len() <= 1 {
        // デフォルト: USIプロトコル通信ループ起動 (将棋所/ShogiGUI等のGUI互換)
        let mut handler = UsiHandler::new();
        handler.run();
        return;
    }

    match args[1].as_str() {
        "usi" => {
            let mut handler = UsiHandler::new();
            handler.run();
        }
        "selfplay" => {
            tabula_shogi::selfplay::run_cli(&args[2..]);
        }
        "tune" => {
            tabula_shogi::tune::run_cli(&args[2..]);
        }
        "train-nnue" => {
            run_train_nnue(&args[2..]);
        }
        "export-halfkp" => {
            run_export_halfkp(&args[2..]);
        }
        "match" => {
            run_match(&args[2..]);
        }
        "usi-match" => {
            if let Err(e) = tabula_shogi::arena::usi_match::run_cli(&args[2..]) {
                eprintln!("{e}");
                std::process::exit(1);
            }
        }
        "loop" => {
            run_loop(&args[2..]);
        }
        "bench" => {
            run_benchmark(&args[2..]);
        }
        "--help" | "-h" | "help" => {
            print_main_help();
        }
        "--version" | "-v" | "version" => {
            println!("TabulaShogi {}", env!("CARGO_PKG_VERSION"));
        }
        _ => {
            eprintln!("Unknown command: '{}'. Use --help for usage.", args[1]);
            std::process::exit(1);
        }
    }
}

fn run_export_halfkp(args: &[String]) {
    use tabula_shogi::eval::halfkp::{
        HALFKP_BIAS_SCALE, HALFKP_FEATURE_SCALE, HALFKP_MAGIC, HALFKP_OUTPUT_SCALE,
    };
    use tabula_shogi::eval::halfkp_trainer::export_halfkp_checkpoint;

    let parser = ArgParser::new(args);
    if parser.has_flag("--help", Some("-h")) {
        println!(
            r#"TabulaShogi HalfKP Checkpoint Exporter
USAGE:
    tabula-shogi export-halfkp [OPTIONS]

OPTIONS:
        --checkpoint <PATH>   Float AdamW checkpoint [default: models/candidate_halfkp_ckpt.bin]
    -o, --out <PATH>          TABU_HK2 quantized model [default: models/candidate_halfkp.bin]
        --samples <N>         Deterministic positions for float/int verification [default: 128]
    -h, --help                Print this help message
"#
        );
        return;
    }

    let checkpoint_path = parser
        .get_string("--checkpoint", None)
        .unwrap_or_else(|| "models/candidate_halfkp_ckpt.bin".to_string());
    let output_path = parser
        .get_string("--out", Some("-o"))
        .unwrap_or_else(|| "models/candidate_halfkp.bin".to_string());
    let sample_count = parser.get_value("--samples", None).unwrap_or(128usize);

    println!("=== TabulaShogi HalfKP TABU_HK2 Export ===");
    println!("Checkpoint: {checkpoint_path}");
    println!("Output:     {output_path}");
    println!(
        "Scales: feature={}, output={}, bias={}",
        HALFKP_FEATURE_SCALE, HALFKP_OUTPUT_SCALE, HALFKP_BIAS_SCALE
    );

    let report = export_halfkp_checkpoint(&checkpoint_path, &output_path, sample_count)
        .unwrap_or_else(|e| {
            eprintln!("Error: {e}");
            std::process::exit(1);
        });
    let stats = report.quantization;
    let feature_total = stats.feature_values.max(1) as f64;

    println!(
        "Feature non-zero: float={}/{} ({:.4}%), TABU_HK2={}/{} ({:.4}%)",
        stats.float_nonzero_features,
        stats.feature_values,
        stats.float_nonzero_features as f64 * 100.0 / feature_total,
        stats.quantized_nonzero_features,
        stats.feature_values,
        stats.quantized_nonzero_features as f64 * 100.0 / feature_total
    );
    println!(
        "Changed from deterministic initialization: float={}/{} ({:.4}%), legacy-scale-survivors={}/{} ({:.4}%), TABU_HK2-survivors={}/{} ({:.4}%)",
        stats.float_changed_from_initial,
        stats.feature_values,
        stats.float_changed_from_initial as f64 * 100.0 / feature_total,
        stats.legacy_changed_from_initial,
        stats.feature_values,
        stats.legacy_changed_from_initial as f64 * 100.0 / feature_total,
        stats.scaled_changed_from_initial,
        stats.feature_values,
        stats.scaled_changed_from_initial as f64 * 100.0 / feature_total
    );
    println!(
        "Saturation: feature={}, feature_bias={}, output={}, output_bias={}",
        stats.feature_saturations,
        stats.feature_bias_saturations,
        stats.output_saturations,
        usize::from(stats.output_bias_saturated)
    );
    println!(
        "Output weights non-zero: {}/{}",
        stats.output_nonzero,
        report.evaluator.output_weights.len()
    );
    println!(
        "Float/int verification: samples={}, MAE={:.6} cp, max_abs_error={:.6} cp",
        report.verification_samples,
        report.verification_mae_cp,
        report.verification_max_abs_error_cp
    );
    println!(
        "Reload validation: magic={}, bytes={}, startpos_eval={} cp",
        String::from_utf8_lossy(HALFKP_MAGIC),
        report.output_bytes,
        report.startpos_eval_cp
    );
    println!("Export completed successfully.");
}

struct ArgParser<'a> {
    args: &'a [String],
}

impl<'a> ArgParser<'a> {
    fn new(args: &'a [String]) -> Self {
        Self { args }
    }

    fn has_flag(&self, long: &str, short: Option<&str>) -> bool {
        self.args
            .iter()
            .any(|arg| arg == long || short.map(|s| arg == s).unwrap_or(false))
    }

    fn get_value<T: std::str::FromStr>(&self, long: &str, short: Option<&str>) -> Option<T> {
        let mut i = 0;
        while i < self.args.len() {
            let is_match =
                self.args[i] == long || short.map(|s| self.args[i] == s).unwrap_or(false);
            if is_match && i + 1 < self.args.len() {
                return match self.args[i + 1].parse::<T>() {
                    Ok(val) => Some(val),
                    Err(_) => {
                        eprintln!(
                            "Warning: Invalid value for '{}': '{}'",
                            long,
                            self.args[i + 1]
                        );
                        None
                    }
                };
            }
            i += 1;
        }
        None
    }

    fn get_string(&self, long: &str, short: Option<&str>) -> Option<String> {
        let mut i = 0;
        while i < self.args.len() {
            let is_match =
                self.args[i] == long || short.map(|s| self.args[i] == s).unwrap_or(false);
            if is_match && i + 1 < self.args.len() {
                return Some(self.args[i + 1].clone());
            }
            i += 1;
        }
        None
    }
}

fn run_train_nnue(args: &[String]) {
    use tabula_shogi::eval::NNUETrainer;
    use tabula_shogi::selfplay::DatasetHandler;

    let parser = ArgParser::new(args);
    if parser.has_flag("--help", Some("-h")) {
        println!(
            r#"TabulaShogi NNUE Trainer
USAGE:
    tabula-shogi train-nnue --data <PATH> [OPTIONS]

OPTIONS:
        --data <PATH>        Path to self-play training dataset (TSV) [REQUIRED]
    -o, --out <PATH>         Path to output quantized NNUE weights binary [default: nnue.bin]
    -e, --epochs <N>         Number of training epochs [default: 20]
        --lr <FLOAT>         Learning rate for Adam optimizer [default: 0.001]
    -b, --batch-size <N>     Mini-batch size [default: 64]
        --k <FLOAT>          Logistic scale factor K [default: 400.0]
    -h, --help               Print this help message
"#
        );
        return;
    }

    let data_path = parser.get_string("--data", None).unwrap_or_default();
    let out_path = parser
        .get_string("--out", Some("-o"))
        .unwrap_or_else(|| "nnue.bin".to_string());
    let epochs = parser.get_value("--epochs", Some("-e")).unwrap_or(20);
    let lr = parser.get_value("--lr", None).unwrap_or(0.001f32);
    let batch_size = parser.get_value("--batch-size", Some("-b")).unwrap_or(64);
    let k = parser.get_value("--k", None).unwrap_or(400.0f32);

    if data_path.is_empty() {
        eprintln!("Error: --data <FILE> is required.");
        eprintln!("Run 'tabula-shogi train-nnue --help' for usage.");
        return;
    }

    println!("=== TabulaShogi Scratch NNUE Trainer ===");
    println!("Dataset: {data_path}");
    println!("Epochs: {epochs}, BatchSize: {batch_size}, LR: {lr}, K: {k}");
    println!("Output File: {out_path}");
    println!("Loading dataset...");

    let entries = match DatasetHandler::load_from_file(&data_path) {
        Ok(e) => e,
        Err(err) => {
            eprintln!("Failed to read dataset: {err}");
            return;
        }
    };

    if entries.is_empty() {
        eprintln!("Dataset contains 0 entries.");
        return;
    }

    println!(
        "Loaded {} entries. Initializing NNUE backpropagation network...",
        entries.len()
    );
    let mut trainer = NNUETrainer::new();

    let start_time = std::time::Instant::now();
    let (trained_eval, init_loss, final_loss) =
        trainer.train_dataset(&entries, epochs, lr, batch_size, k);
    let elapsed = start_time.elapsed();

    let reduction = ((init_loss - final_loss) / init_loss.max(1e-7)) * 100.0;
    println!("--------------------------------------");
    println!("Training Complete in {:.2}s!", elapsed.as_secs_f64());
    println!("Initial MSE Loss: {:.6}", init_loss);
    println!(
        "Final MSE Loss:   {:.6} (Reduction: {:.2}%)",
        final_loss, reduction
    );

    println!("Quantizing and saving weights to '{out_path}'...");
    if let Err(e) = trained_eval.save_to_file(&out_path) {
        eprintln!("Failed to save weights file: {e}");
    } else {
        println!("Successfully saved quantized NNUE model to '{out_path}' (355 KB)!");
    }
    println!("======================================");
}

/// 連続手ウォーム TT 監査用の決定論的 44 手手順（横歩取り・駒取り・駒打ち・成り・取り返しを網羅）
/// 評価関数や探索変更に依存せず同一局面列を再現するため、固定手順を採用する。
const WARM_BENCH_MOVES: [&str; 44] = [
    "7g7f", "3c3d", "2g2f", "8c8d", "2f2e", "8d8e", "6i7h", "4a3b", "2e2d", "2c2d", "2h2d", "P*2c",
    "2d3d", "2b8h", "7i8h", "B*2e", "3d3f", "2e3f", "3g3f", "R*2g", "B*5e", "2a3c", "2i3g", "5a4b",
    "B*1e", "2g2i+", "3g4e", "2c2d", "4e3c", "3b3c", "3i2h", "N*2g", "1e3g", "3c4d", "5e4f",
    "2g1i+", "2h1i", "4d4e", "1i2h", "4e4f", "3g4f", "L*2b", "G*1i", "B*2f",
];

/// すべて 40 駒完全整合の決定論的ベンチマーク局面
const BENCH_POSITIONS: [(&str, &str); 4] = [
    (
        "startpos",
        "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1",
    ),
    (
        "midgame-hand",
        "lnsg3nl/1r2gk1b1/p2pppp2/2p3s1p/1p5P1/2P3P2/PP1SPPN1P/1BG1K2R1/LNS2G2L b Pp 35",
    ),
    (
        "tactical-promo",
        "ln1gk1snl/1r4gb1/p1pPpp1pp/1p4p2/9/2P4P1/PP2PP2P/1B5R1/LNSGKGSNL b Pps 41",
    ),
    (
        "midgame-white",
        "lnsg3nl/1r2gk1b1/p2pppp2/2p3s1p/1p5P1/2P3P2/PP1SPPN1P/1BG1K2R1/LNS2G2L w Pp 36",
    ),
];

/// 終盤 NPS・探索挙動を測るための 40 駒完全整合・非王手・非詰みの決定論的ベンチマーク局面（`bench --endgame`）
const BENCH_ENDGAME_POSITIONS: [(&str, &str); 3] = [
    (
        "endgame-hand-b",
        "5gknl/4r2b1/p2ppppsp/6p2/1p5P1/2P3P2/PP1SPPN1P/1BG1K2R1/LNS2G2L b GLSNPp 70",
    ),
    (
        "endgame-hand-w",
        "1n1g1k1nl/4r4/p1pp1p+B1p/4p1s2/1p3P2P/2P1G1P2/PP1S1P3/1B2K2R1/LNS2G2L w GNLSP3p 80",
    ),
    (
        "endgame-tight",
        "3gkg3/3s1s3/3ppp3/9/9/9/3PPP3/3S1S3/3GKG3 b RB2N2L6Prb2n2l6p 110",
    ),
];

fn select_bench_positions(
    position_filter: Option<&str>,
) -> Result<Vec<(&'static str, &'static str)>, String> {
    match position_filter {
        None => Ok(BENCH_POSITIONS.to_vec()),
        Some(name) => BENCH_POSITIONS
            .iter()
            .copied()
            .find(|(pos_name, _)| *pos_name == name)
            .map(|entry| vec![entry])
            .ok_or_else(|| {
                let valid = BENCH_POSITIONS
                    .iter()
                    .map(|(n, _)| *n)
                    .collect::<Vec<_>>()
                    .join(", ");
                format!("Unknown --position '{name}'. Valid positions: {valid}")
            }),
    }
}

fn run_bench_search(
    engine: &mut tabula_shogi::search::SearchEngine,
    pos: &mut tabula_shogi::board::Position,
    depth: u8,
    verbose: bool,
) -> (Option<tabula_shogi::types::Move>, i32) {
    if !verbose {
        return engine.search_fixed_depth(pos, depth);
    }
    use std::sync::Arc;
    use std::sync::atomic::AtomicBool;
    use tabula_shogi::search::{SearchEvent, TimeControl};

    let tc = TimeControl {
        depth: Some(depth),
        ..Default::default()
    };
    let outcome = engine.search_with_events(pos, &tc, Arc::new(AtomicBool::new(false)), |ev| {
        if let SearchEvent::Iteration(info) = ev {
            let score_str = match info.mate_in() {
                Some(m) => format!("mate {m:+}"),
                None => format!("cp {:+6}", info.score),
            };
            let pv_str = info
                .pv
                .iter()
                .map(|m| m.to_usi())
                .collect::<Vec<_>>()
                .join(" ");
            println!(
                "    info depth {:2} score {score_str} time {:5}ms nodes {:9} nps {:9} pv {pv_str}",
                info.depth, info.elapsed_ms, info.nodes, info.nps
            );
        }
    });
    (outcome.best_move(), outcome.score())
}

fn run_benchmark(args: &[String]) {
    use std::time::Instant;
    use tabula_shogi::board::Position;
    use tabula_shogi::search::SearchEngine;
    use tabula_shogi::types::Move;

    let parser = ArgParser::new(args);
    if parser.has_flag("--help", Some("-h")) {
        println!("TabulaShogi Search Benchmark");
        println!("USAGE:\n    tabula-shogi bench [OPTIONS]");
        println!("OPTIONS:");
        println!(
            "    -d, --depth <D>                  Fixed search depth per position [default: 6, or 5 with --warm]"
        );
        println!("        --eval <HCE|NNUE|HALFKP|PATH> Evaluation model [default: HCE]");
        println!(
            "        --hash <MB>                  TT size in MiB [default: 64, or 16 with --warm]"
        );
        println!(
            "        --warm                       Run consecutive-move warm-TT audit (no clear between moves)"
        );
        println!(
            "        --endgame                    Run fixed 3-position endgame suite with hands (preserves default 4-position contract)"
        );
        println!(
            "        --position <NAME>            Run only one built-in position (startpos|midgame-hand|tactical-promo|midgame-white)"
        );
        println!(
            "    -v, --verbose                    Print per-depth search info (score, nodes, NPS, PV)"
        );
        return;
    }

    let warm = parser.has_flag("--warm", None);
    let endgame = parser.has_flag("--endgame", None);
    let verbose = parser.has_flag("--verbose", Some("-v"));
    let has_position_flag = parser.has_flag("--position", None);
    let position_filter = parser.get_string("--position", None);
    if warm && endgame {
        eprintln!("Error: --warm and --endgame are mutually exclusive.");
        std::process::exit(1);
    }
    if has_position_flag {
        if position_filter
            .as_deref()
            .is_none_or(|v| v.starts_with('-'))
        {
            eprintln!("Error: --position requires a position name.");
            std::process::exit(1);
        }
        if warm || endgame {
            eprintln!("Error: --position cannot be combined with --warm or --endgame.");
            std::process::exit(1);
        }
    }
    let selected_positions = if warm {
        Vec::new()
    } else if endgame {
        BENCH_ENDGAME_POSITIONS.to_vec()
    } else {
        select_bench_positions(position_filter.as_deref()).unwrap_or_else(|e| {
            eprintln!("Error: {e}");
            std::process::exit(1);
        })
    };

    let depth: u8 = parser
        .get_value("--depth", Some("-d"))
        .unwrap_or(if warm { 5 } else { 6 });
    let hash_mb: usize = parser
        .get_value::<usize>("--hash", None)
        .unwrap_or(if warm { 16 } else { 64 })
        .max(1);
    let eval_desc = extract_eval_arg(args).unwrap_or_else(|e| {
        eprintln!("Error: {e}");
        std::process::exit(1);
    });
    let (eval_label, eval_mode) = parse_eval_mode(&eval_desc);

    let mut engine = SearchEngine::new(hash_mb).with_eval_mode(eval_mode);
    engine.use_book = false;

    if warm {
        println!(
            "=== TabulaShogi Warm-TT Consecutive Benchmark (Depth {depth}, Eval: {eval_label}, Hash: {hash_mb}MiB, Book: OFF) ==="
        );
        let mut pos = Position::startpos();
        let mut total_nodes: u64 = 0;
        let mut total_search_elapsed = std::time::Duration::ZERO;
        let mut turns = 0usize;

        for (ply_idx, chunk) in WARM_BENCH_MOVES.chunks(2).enumerate() {
            let start = Instant::now();
            let (best_mv, score) = run_bench_search(&mut engine, &mut pos, depth, verbose);
            let elapsed = start.elapsed();
            let nodes = engine.nodes();
            total_nodes += nodes;
            total_search_elapsed += elapsed;
            turns += 1;
            let nps = if elapsed.as_secs_f64() > 0.0 {
                (nodes as f64 / elapsed.as_secs_f64()) as u64
            } else {
                0
            };
            println!(
                "  [turn {:2} ply {:2}] Best: {:6} | Score: {:+6} cp | Nodes: {:8} | Time: {:6.3}s | NPS: {:9} | TTgen: {:2}",
                ply_idx + 1,
                ply_idx * 2,
                best_mv
                    .map(|m| m.to_usi())
                    .unwrap_or_else(|| "none".to_string()),
                score,
                nodes,
                elapsed.as_secs_f64(),
                nps,
                engine.tt.generation()
            );

            for mv_str in chunk {
                let mv = Move::from_usi(mv_str).expect("Built-in warm bench move must parse");
                pos.do_move(mv);
            }
        }

        let total_nps = if total_search_elapsed.as_secs_f64() > 0.0 {
            (total_nodes as f64 / total_search_elapsed.as_secs_f64()) as u64
        } else {
            0
        };
        println!(
            "--------------------------------------------------------------------------------------------"
        );
        println!(
            "Warm Total ({turns} turns): {total_nodes} nodes in {:.3}s | Overall NPS: {total_nps}",
            total_search_elapsed.as_secs_f64()
        );
        return;
    }

    if endgame {
        println!(
            "=== TabulaShogi Endgame Benchmark (Depth {depth}, Eval: {eval_label}, Hash: {hash_mb}MiB, Book: OFF) ==="
        );
    } else {
        println!(
            "=== TabulaShogi Benchmark (Depth {depth}, Eval: {eval_label}, Hash: {hash_mb}MiB, Book: OFF) ==="
        );
    }

    let mut total_nodes: u64 = 0;
    let mut total_search_elapsed = std::time::Duration::ZERO;

    for (name, sfen) in selected_positions {
        engine.clear();
        let mut pos = Position::from_sfen(sfen).expect("Built-in bench SFEN must be valid");
        let start = Instant::now();
        let (best_mv, score) = run_bench_search(&mut engine, &mut pos, depth, verbose);
        let elapsed = start.elapsed();
        let nodes = engine.nodes();
        total_nodes += nodes;
        total_search_elapsed += elapsed;
        let nps = if elapsed.as_secs_f64() > 0.0 {
            (nodes as f64 / elapsed.as_secs_f64()) as u64
        } else {
            0
        };
        println!(
            "  [{name:14}] Best: {:6} | Score: {:+6} cp | Nodes: {:9} | Time: {:6.3}s | NPS: {:9}",
            best_mv
                .map(|m| m.to_usi())
                .unwrap_or_else(|| "none".to_string()),
            score,
            nodes,
            elapsed.as_secs_f64(),
            nps
        );
    }

    let total_nps = if total_search_elapsed.as_secs_f64() > 0.0 {
        (total_nodes as f64 / total_search_elapsed.as_secs_f64()) as u64
    } else {
        0
    };
    println!("-------------------------------------------------------------------------------");
    println!(
        "Total: {total_nodes} nodes in {:.3}s | Overall NPS: {total_nps}",
        total_search_elapsed.as_secs_f64()
    );
}

fn extract_eval_arg(args: &[String]) -> Result<String, String> {
    let mut selected: Option<String> = None;
    let mut i = 0;
    while i < args.len() {
        let arg = &args[i];
        if arg == "--eval" {
            let Some(val) = args.get(i + 1) else {
                return Err("--eval requires a value (fail-closed).".to_string());
            };
            if val.trim().is_empty() || val.starts_with('-') {
                return Err("--eval requires a non-empty value (fail-closed).".to_string());
            }
            selected = Some(val.clone());
            i += 2;
            continue;
        }
        if let Some(val) = arg.strip_prefix("--eval=") {
            if val.trim().is_empty() {
                return Err("--eval value must not be empty (fail-closed).".to_string());
            }
            selected = Some(val.to_string());
        }
        i += 1;
    }
    Ok(selected.unwrap_or_else(|| "HCE".to_string()))
}

fn parse_eval_mode(desc: &str) -> (String, tabula_shogi::eval::EvalMode) {
    tabula_shogi::eval::EvalMode::resolve_spec(desc).unwrap_or_else(|e| {
        eprintln!("Error: {e}");
        std::process::exit(1);
    })
}

fn run_match(args: &[String]) {
    use tabula_shogi::arena::{MatchConfig, MatchRunner, SprtConfig};

    let parser = ArgParser::new(args);
    if parser.has_flag("--help", Some("-h")) {
        println!("TabulaShogi Arena Match");
        println!("USAGE:\n    tabula-shogi match [OPTIONS]");
        println!("OPTIONS:");
        println!("    --engine1 <HCE|NNUE|HALFKP|PATH>   First engine model [default: HCE]");
        println!("    --engine2 <HCE|NNUE|HALFKP|PATH>   Second engine model [default: HalfKP]");
        println!(
            "    -p, --pairs <N>                    Number of game pairs [default: 20] (total = 2*pairs)"
        );
        println!("    -d, --depth <D>                    Search depth [default: 2]");
        println!("    -t, --threads <T>                  Worker threads [default: 2]");
        println!("    -o, --opening <K>                  Random opening plies [default: 6]");
        println!("        --generation <N>               Opening seed generation [default: 0]");
        return;
    }

    let engine1_desc = parser
        .get_value("--engine1", None)
        .unwrap_or_else(|| "HCE".to_string());
    let engine2_desc = parser
        .get_value("--engine2", None)
        .unwrap_or_else(|| "HalfKP".to_string());
    let pairs = parser.get_value("--pairs", Some("-p")).unwrap_or(20);
    let depth = parser.get_value("--depth", Some("-d")).unwrap_or(2);
    let threads = parser.get_value("--threads", Some("-t")).unwrap_or(2);
    let opening = parser.get_value("--opening", Some("-o")).unwrap_or(6);
    let generation = parser.get_value("--generation", None).unwrap_or(0);

    let (name_a, eval_a) = parse_eval_mode(&engine1_desc);
    let (name_b, eval_b) = parse_eval_mode(&engine2_desc);

    let config = MatchConfig {
        name_a,
        name_b,
        eval_a,
        eval_b,
        pairs,
        depth,
        threads,
        generation,
        random_opening: opening,
        max_plies: 320,
        tt_size_mb: 16,
        sprt_config: Some(SprtConfig::default()),
    };

    MatchRunner::run_match(&config);
}

fn run_loop(args: &[String]) {
    use tabula_shogi::arena::{
        LoopCliAction, SelfImprovementLoop, loop_help_text, parse_loop_cli_args,
    };

    match parse_loop_cli_args(args) {
        Ok(LoopCliAction::Help) => {
            print!("{}", loop_help_text());
        }
        Ok(LoopCliAction::Run(config)) => {
            if let Err(e) = SelfImprovementLoop::run(&config) {
                eprintln!("{e}");
                std::process::exit(1);
            }
        }
        Err(e) => {
            eprintln!("Error: {e}");
            std::process::exit(1);
        }
    }
}

fn print_main_help() {
    println!(
        r#"TabulaShogi {} — An Autonomous Rust Shogi Engine (Tabula Rasa)

USAGE:
    tabula-shogi [COMMAND] [OPTIONS]

COMMANDS:
    usi         Run USI (Universal Shogi Interface) engine loop [DEFAULT]
    selfplay    Autonomous self-play generation pipeline (games, CSA, dataset)
    tune        Texel Tuning solver for evaluation parameter optimization
    train-nnue  Scratch NNUE neural network trainer (backprop + Adam)
    export-halfkp Export a float HalfKP checkpoint to scaled TABU_HK2 weights
    match       Arena game-pair match between two models with SPRT testing
    usi-match   Binary-to-binary USI Match harness (Baseline Engine vs Test Engine)
    loop        Full autonomous self-improvement loop (selfplay -> train -> match -> promote)
    bench       Run search performance benchmark on standard positions

OPTIONS:
    -h, --help       Print this help message
    -v, --version    Print version information

Run 'tabula-shogi <COMMAND> --help' for details on a specific command.
"#,
        env!("CARGO_PKG_VERSION")
    );
}

#[cfg(test)]
mod tests {
    use super::{
        BENCH_ENDGAME_POSITIONS, BENCH_POSITIONS, WARM_BENCH_MOVES, extract_eval_arg,
        run_bench_search, select_bench_positions,
    };
    use tabula_shogi::board::Position;
    use tabula_shogi::movegen::MoveGenerator;
    use tabula_shogi::search::SearchEngine;
    use tabula_shogi::types::Move;

    #[test]
    fn warm_bench_trajectory_moves_are_all_legal_in_sequence() {
        let mut pos = Position::startpos();
        for (idx, mv_str) in WARM_BENCH_MOVES.iter().enumerate() {
            let mv = Move::from_usi(mv_str)
                .unwrap_or_else(|| panic!("WARM_BENCH_MOVES[{idx}] '{mv_str}' failed to parse"));
            let legal = MoveGenerator::generate_legal_moves(&mut pos);
            assert!(
                legal.contains(&mv),
                "WARM_BENCH_MOVES[{idx}] '{mv_str}' is illegal at ply {idx} (sfen={})",
                pos.to_sfen()
            );
            pos.do_move(mv);
        }
    }

    #[test]
    fn bench_endgame_positions_are_valid_non_check_40_piece_sfens() {
        for (name, sfen) in BENCH_ENDGAME_POSITIONS {
            let mut pos = Position::from_sfen(sfen)
                .unwrap_or_else(|e| panic!("endgame bench '{name}' failed to parse: {e}"));
            assert!(
                !pos.is_in_check(pos.side_to_move),
                "endgame bench '{name}' must not have side to move in check"
            );
            assert!(
                !pos.is_in_check(pos.side_to_move.opposite()),
                "endgame bench '{name}' must not have opponent king in check"
            );
            let board_pieces = pos.board.iter().filter(|c| c.is_some()).count();
            let hand_pieces: usize = pos
                .hand
                .iter()
                .flat_map(|h| h.iter())
                .map(|&n| n as usize)
                .sum();
            assert_eq!(
                board_pieces + hand_pieces,
                40,
                "endgame bench '{name}' must preserve exact 40-piece total"
            );
            assert!(
                hand_pieces > 0,
                "endgame bench '{name}' must have hand pieces"
            );
            assert!(
                !MoveGenerator::generate_legal_moves(&mut pos).is_empty(),
                "endgame bench '{name}' must have legal moves"
            );
        }
    }

    #[test]
    fn select_bench_positions_filters_built_ins_and_rejects_unknown() {
        let all = select_bench_positions(None).expect("None must select all built-in positions");
        assert_eq!(all.len(), BENCH_POSITIONS.len());

        for (name, sfen) in BENCH_POSITIONS {
            let single = select_bench_positions(Some(name))
                .unwrap_or_else(|e| panic!("valid position '{name}' must succeed: {e}"));
            assert_eq!(single, vec![(name, sfen)]);
        }

        let err = select_bench_positions(Some("nonexistent"))
            .expect_err("unknown position name must fail closed");
        assert!(err.contains("nonexistent"));
        assert!(err.contains("midgame-white"));
    }

    #[test]
    fn verbose_bench_search_matches_quiet_fixed_depth_nodes_and_score() {
        let mut pos = Position::startpos();
        let mut quiet_engine = SearchEngine::new(4).with_use_book(false);
        let quiet_res = run_bench_search(&mut quiet_engine, &mut pos, 3, false);
        let quiet_nodes = quiet_engine.nodes();

        let mut verbose_engine = SearchEngine::new(4).with_use_book(false);
        let verbose_res = run_bench_search(&mut verbose_engine, &mut pos, 3, true);
        let verbose_nodes = verbose_engine.nodes();

        assert_eq!(verbose_res, quiet_res);
        assert_eq!(verbose_nodes, quiet_nodes);
    }

    #[test]
    fn extract_eval_arg_rejects_missing_empty_flag_and_trailing_malformed_values() {
        let to_args = |xs: &[&str]| xs.iter().map(|s| (*s).to_string()).collect::<Vec<_>>();

        assert_eq!(extract_eval_arg(&to_args(&[])).unwrap(), "HCE");
        assert_eq!(
            extract_eval_arg(&to_args(&["--eval", "HalfKP:model.bin"])).unwrap(),
            "HalfKP:model.bin"
        );
        assert_eq!(
            extract_eval_arg(&to_args(&["--eval=HCE", "--eval", "HalfKP"])).unwrap(),
            "HalfKP"
        );

        for bad in [
            &["--eval"][..],
            &["--eval", ""][..],
            &["--eval", "   "][..],
            &["--eval="][..],
            &["--eval=   "][..],
            &["--eval", "--depth", "1"][..],
            &["--eval", "HCE", "--eval="][..],
            &["--eval=HCE", "--eval"][..],
        ] {
            assert!(
                extract_eval_arg(&to_args(bad)).is_err(),
                "expected fail-closed error for args {:?}",
                bad
            );
        }
    }
}
