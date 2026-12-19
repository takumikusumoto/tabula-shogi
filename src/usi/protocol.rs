use super::parse::UsiCommand;
use crate::board::Position;
use crate::eval::{EvalMode, sha256};
use crate::search::{SearchEngine, TimeControl};
use std::io::{self, BufRead, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;

fn println_and_flush(line: &str) {
    let stdout = io::stdout();
    let mut handle = stdout.lock();
    let _ = writeln!(handle, "{line}");
    let _ = handle.flush();
}

enum ActiveSearch {
    Search(thread::JoinHandle<SearchEngine>),
    Mate(thread::JoinHandle<()>),
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct LoadedHalfKPInfo {
    path: String,
    hash8: String,
}

pub const DEFAULT_HALFKP_REL_PATH: &str = "models/best_halfkp.bin";
const DEFAULT_NNUE_REL_PATH: &str = "models/nnue.bin";

#[derive(Debug)]
struct DefaultHalfKPLoad {
    mode: EvalMode,
    path: String,
    digest: [u8; 32],
}

#[derive(Debug)]
struct DefaultHalfKPError {
    attempted_path: String,
    message: String,
}

fn probe_halfkp_stage(
    path: &Path,
    display: String,
) -> Result<Option<DefaultHalfKPLoad>, DefaultHalfKPError> {
    match EvalMode::load_if_exists_halfkp_with_sha256(path) {
        Ok(Some((mode, digest))) => Ok(Some(DefaultHalfKPLoad {
            mode,
            path: display,
            digest,
        })),
        Ok(None) => Ok(None),
        Err(message) => Err(DefaultHalfKPError {
            attempted_path: display,
            message,
        }),
    }
}

/// 2-stage default HalfKP model lookup without `fs::canonicalize()` (avoids Windows `\\?\` prefix traps):
/// 1. CWD-relative `models/best_halfkp.bin`
/// 2. `exe_dir.join("models").join("best_halfkp.bin")` only when Stage 1 is strictly `NotFound`.
///
/// Fail-closed: if Stage 1 exists and fails inspection/validation, returns `Err` immediately without
/// falling through to Stage 2. If `exe_path` is `None` (e.g. `current_exe()` failed) or lacks a
/// non-empty parent directory, treats Stage 2 as absent (`Ok(None)`) without panicking.
fn load_default_halfkp_two_stage(
    cwd_dir: Option<&Path>,
    exe_path: Option<&Path>,
) -> Result<Option<DefaultHalfKPLoad>, DefaultHalfKPError> {
    let (stage1_path, stage1_display) = match cwd_dir {
        Some(dir) => {
            let p = dir.join("models").join("best_halfkp.bin");
            let d = p.display().to_string();
            (p, d)
        }
        None => (
            PathBuf::from(DEFAULT_HALFKP_REL_PATH),
            DEFAULT_HALFKP_REL_PATH.to_string(),
        ),
    };
    if let Some(loaded) = probe_halfkp_stage(&stage1_path, stage1_display)? {
        return Ok(Some(loaded));
    }

    let Some(exe_dir) = exe_path
        .and_then(Path::parent)
        .filter(|dir| !dir.as_os_str().is_empty())
    else {
        return Ok(None);
    };

    let stage2_path = exe_dir.join("models").join("best_halfkp.bin");
    let stage2_display = stage2_path.display().to_string();
    probe_halfkp_stage(&stage2_path, stage2_display)
}

pub struct UsiHandler {
    pos: Position,
    engine: Option<SearchEngine>,
    eval_mode: EvalMode,
    threads: usize,
    tt_size_mb: usize,
    use_book: bool,
    stop_flag: Arc<AtomicBool>,
    active_search: Option<ActiveSearch>,
    halfkp_path: String,
    halfkp_path_explicit: bool,
    loaded_halfkp: Option<LoadedHalfKPInfo>,
    exe_path: Option<PathBuf>,
    nnue_path: String,
}

impl Default for UsiHandler {
    fn default() -> Self {
        Self::new()
    }
}

pub const DEFAULT_TT_SIZE_MB: usize = 64;
pub const DEFAULT_THREADS: usize = 1;

impl UsiHandler {
    pub fn new() -> Self {
        Self::new_with_paths(None, std::env::current_exe().ok())
    }

    /// Constructs a `UsiHandler` using optional explicit working directory and executable path for
    /// 2-stage default model lookup. Passing `exe_path = None` exercises the fail-closed
    /// `current_exe()`-failure fallback cleanly without panicking.
    pub fn new_with_paths(cwd_dir: Option<&Path>, exe_path: Option<PathBuf>) -> Self {
        let mut halfkp_path = DEFAULT_HALFKP_REL_PATH.to_string();
        let nnue_path = DEFAULT_NNUE_REL_PATH.to_string();
        let mut loaded_halfkp = None;

        let initial_eval = match load_default_halfkp_two_stage(cwd_dir, exe_path.as_deref()) {
            Ok(Some(loaded)) => {
                let hash8 = sha256::short_hex8(&loaded.digest);
                halfkp_path = loaded.path.clone();
                loaded_halfkp = Some(LoadedHalfKPInfo {
                    path: loaded.path,
                    hash8,
                });
                loaded.mode
            }
            Ok(None) => EvalMode::Hce,
            Err(err) => {
                eprintln!(
                    "Error loading default HalfKP file '{}': {}. Starting in HCE mode (fail-closed).",
                    err.attempted_path, err.message
                );
                EvalMode::Hce
            }
        };

        UsiHandler {
            pos: Position::startpos(),
            engine: Some(
                SearchEngine::new(DEFAULT_TT_SIZE_MB).with_eval_mode(initial_eval.clone()),
            ),
            eval_mode: initial_eval,
            threads: DEFAULT_THREADS,
            tt_size_mb: DEFAULT_TT_SIZE_MB,
            use_book: true,
            stop_flag: Arc::new(AtomicBool::new(false)),
            active_search: None,
            halfkp_path,
            halfkp_path_explicit: false,
            loaded_halfkp,
            exe_path,
            nnue_path,
        }
    }

    /// メインUSIループ
    pub fn run(&mut self) {
        let stdin = io::stdin();
        let mut lines = stdin.lock().lines();

        while let Some(Ok(line)) = lines.next() {
            let cmd = UsiCommand::parse(&line);
            if !self.process_command(cmd) {
                break;
            }
        }
    }

    /// 単一のUSIコマンドを処理 (継続する場合はtrue, 終了時はfalse)
    pub fn process_command(&mut self, cmd: UsiCommand) -> bool {
        match cmd {
            UsiCommand::Usi => {
                println!("id name TabulaShogi {}", env!("CARGO_PKG_VERSION"));
                println!("id author Takumi Kusumoto");
                println!("option name USI_Hash type spin default 64 min 1 max 8192");
                println!(
                    "option name Threads type spin default {} min 1 max 64",
                    self.threads
                );
                println!("option name OwnBook type check default true");
                let default_eval = self.eval_mode.label();
                println!(
                    "option name Eval_Type type combo default {default_eval} var HalfKP var HCE var NNUE"
                );
                println!("option name HalfKP_File type string default {DEFAULT_HALFKP_REL_PATH}");
                println!("option name NNUE_File type string default <empty>");
                if let Some(info) = &self.loaded_halfkp {
                    println!("info string Loaded HalfKP: {} ({})", info.path, info.hash8);
                }
                println_and_flush("usiok");
            }
            UsiCommand::IsReady => {
                println_and_flush("readyok");
            }
            UsiCommand::SetOption { name, value } => {
                if name.eq_ignore_ascii_case("usi_hash") {
                    if let Ok(mb) = value.parse::<usize>() {
                        self.stop_search_if_running();
                        self.tt_size_mb = mb;
                        self.engine = Some(self.build_fresh_engine(mb));
                    }
                } else if name.eq_ignore_ascii_case("threads")
                    && let Ok(t) = value.parse::<usize>()
                {
                    self.threads = t.clamp(1, 64);
                } else if name.eq_ignore_ascii_case("ownbook") {
                    if value.eq_ignore_ascii_case("true") {
                        self.use_book = true;
                        if let Some(eng) = self.engine.as_mut() {
                            eng.use_book = true;
                        }
                    } else if value.eq_ignore_ascii_case("false") {
                        self.use_book = false;
                        if let Some(eng) = self.engine.as_mut() {
                            eng.use_book = false;
                        }
                    }
                } else if name.eq_ignore_ascii_case("eval_type") {
                    if value.eq_ignore_ascii_case("halfkp") {
                        self.switch_to_halfkp_eval_mode();
                    } else if value.eq_ignore_ascii_case("nnue") {
                        self.switch_to_nnue_eval_mode();
                    } else {
                        self.loaded_halfkp = None;
                        self.set_eval_mode(EvalMode::Hce);
                        println_and_flush("info string Evaluation mode switched to HCE");
                    }
                } else if name.eq_ignore_ascii_case("halfkp_file") {
                    self.apply_halfkp_file_option(&value);
                } else if name.eq_ignore_ascii_case("nnue_file") {
                    self.nnue_path = value.clone();
                    match EvalMode::load_nnue(&value) {
                        Ok(mode) => {
                            self.loaded_halfkp = None;
                            self.set_eval_mode(mode);
                            println_and_flush(&format!(
                                "info string Loaded NNUE weights from {value}"
                            ));
                        }
                        Err(e) => {
                            eprintln!(
                                "Error loading NNUE file '{value}': {e}. Evaluation mode unchanged (fail-closed)."
                            );
                        }
                    }
                }
            }
            UsiCommand::UsiNewGame => {
                self.reclaim_engine_mut().clear();
                self.pos = Position::startpos();
            }
            UsiCommand::Position { sfen, moves } => {
                self.stop_search_if_running();

                if let Some(sfen_str) = sfen {
                    match Position::from_sfen(&sfen_str) {
                        Ok(p) => self.pos = p,
                        Err(e) => eprintln!("Error parsing SFEN: {e}"),
                    }
                } else {
                    self.pos = Position::startpos();
                }

                for mv in moves {
                    self.pos.do_move(mv);
                }
            }
            UsiCommand::Go(tc) => {
                self.start_search(tc);
            }
            UsiCommand::GoMate(_limit) => {
                self.start_mate_search();
            }
            UsiCommand::Stop => {
                self.stop_search_if_running();
            }
            UsiCommand::Quit => {
                self.stop_search_if_running();
                return false;
            }
            UsiCommand::GameOver(_) => {
                self.stop_search_if_running();
            }
            UsiCommand::Eval => match &self.eval_mode {
                crate::eval::EvalMode::Hce => {
                    let breakdown = crate::eval::Evaluator::evaluate_detailed(&self.pos);
                    println!("info string --- HCE Evaluation Breakdown ---");
                    println!(
                        "info string material_board: {:+6} cp",
                        breakdown.material_board
                    );
                    println!(
                        "info string material_hand:  {:+6} cp",
                        breakdown.material_hand
                    );
                    println!(
                        "info string piece_square:   {:+6} cp",
                        breakdown.piece_square
                    );
                    println!(
                        "info string king_safety:    {:+6} cp",
                        breakdown.king_safety
                    );
                    println!(
                        "info string king_danger:    {:+6} cp",
                        breakdown.king_danger
                    );
                    println!("info string mobility:       {:+6} cp", breakdown.mobility);
                    println!(
                        "info string coordination:   {:+6} cp",
                        breakdown.coordination
                    );
                    println!("info string outposts:       {:+6} cp", breakdown.outposts);
                    println!("info string tempo:          {:+6} cp", breakdown.tempo);
                    println!("info string -------------------------------");
                    println!("info string total:          {:+6} cp", breakdown.total);
                    println!("eval {}", breakdown.total);
                }
                EvalMode::Nnue(_) | EvalMode::HalfKP(_) => {
                    let score = self.eval_mode.evaluate(&self.pos);
                    println!("info string --- {} Evaluation ---", self.eval_mode.label());
                    println!("info string total:          {:+6} cp", score);
                    println!("eval {}", score);
                }
            },
            UsiCommand::Unknown(_) => {}
        }
        true
    }

    /// 現在の評価モードを取得
    pub fn eval_mode(&self) -> &crate::eval::EvalMode {
        &self.eval_mode
    }

    /// 現在の OwnBook (定跡参照) 有効状態を取得
    pub fn use_book(&self) -> bool {
        self.use_book
    }

    fn build_fresh_engine(&self, tt_size_mb: usize) -> SearchEngine {
        SearchEngine::new(tt_size_mb)
            .with_eval_mode(self.eval_mode.clone())
            .with_use_book(self.use_book)
    }

    fn set_eval_mode(&mut self, mode: EvalMode) {
        self.eval_mode = mode.clone();
        if let Some(eng) = self.engine.as_mut() {
            eng.eval_mode = mode;
        }
    }

    fn reclaim_engine_mut(&mut self) -> &mut SearchEngine {
        self.stop_search_if_running();
        if self.engine.is_none() {
            self.engine = Some(self.build_fresh_engine(self.tt_size_mb));
        }
        self.engine
            .as_mut()
            .expect("SearchEngine must be initialized after reclaim")
    }

    fn commit_loaded_halfkp(
        &mut self,
        mode: EvalMode,
        path: String,
        digest: [u8; 32],
        explicit: bool,
    ) {
        let hash8 = sha256::short_hex8(&digest);
        self.halfkp_path = path.clone();
        self.halfkp_path_explicit = explicit;
        self.loaded_halfkp = Some(LoadedHalfKPInfo {
            path: path.clone(),
            hash8: hash8.clone(),
        });
        self.set_eval_mode(mode);
        println_and_flush(&format!("info string Loaded HalfKP: {path} ({hash8})"));
    }

    fn apply_halfkp_file_option(&mut self, value: &str) {
        if value == DEFAULT_HALFKP_REL_PATH {
            match load_default_halfkp_two_stage(None, self.exe_path.as_deref()) {
                Ok(Some(loaded)) => {
                    self.commit_loaded_halfkp(loaded.mode, loaded.path, loaded.digest, false);
                }
                Ok(None) => {
                    self.halfkp_path = value.to_string();
                    self.halfkp_path_explicit = true;
                    eprintln!(
                        "Error loading HalfKP file '{value}': file not found in CWD or executable directory. Evaluation mode unchanged (fail-closed)."
                    );
                }
                Err(err) => {
                    self.halfkp_path = err.attempted_path.clone();
                    self.halfkp_path_explicit = false;
                    eprintln!(
                        "Error loading HalfKP file '{}': {}. Evaluation mode unchanged (fail-closed).",
                        err.attempted_path, err.message
                    );
                }
            }
            return;
        }

        match EvalMode::load_halfkp_with_sha256(value) {
            Ok((mode, digest)) => {
                self.commit_loaded_halfkp(mode, value.to_string(), digest, true);
            }
            Err(e) => {
                self.halfkp_path = value.to_string();
                self.halfkp_path_explicit = true;
                eprintln!(
                    "Error loading HalfKP file '{value}': {e}. Evaluation mode unchanged (fail-closed)."
                );
            }
        }
    }

    fn switch_to_halfkp_eval_mode(&mut self) {
        if self.halfkp_path_explicit {
            let path = self.halfkp_path.clone();
            match EvalMode::load_halfkp_with_sha256(&path) {
                Ok((mode, digest)) => {
                    self.commit_loaded_halfkp(mode, path, digest, true);
                }
                Err(e) => {
                    eprintln!(
                        "Error loading HalfKP file '{path}': {e}. Evaluation mode unchanged (fail-closed)."
                    );
                }
            }
            return;
        }

        match load_default_halfkp_two_stage(None, self.exe_path.as_deref()) {
            Ok(Some(loaded)) => {
                self.commit_loaded_halfkp(loaded.mode, loaded.path, loaded.digest, false);
            }
            Ok(None) => {
                self.loaded_halfkp = None;
                self.set_eval_mode(EvalMode::builtin_halfkp());
                println_and_flush(&format!(
                    "info string Evaluation mode switched to built-in HalfKP (no file at {})",
                    self.halfkp_path
                ));
            }
            Err(err) => {
                eprintln!(
                    "Error loading HalfKP file '{}': {}. Evaluation mode unchanged (fail-closed).",
                    err.attempted_path, err.message
                );
            }
        }
    }

    fn switch_to_nnue_eval_mode(&mut self) {
        let path = self.nnue_path.clone();
        match EvalMode::load_if_exists_nnue(&path) {
            Ok(Some(mode)) => {
                self.loaded_halfkp = None;
                self.set_eval_mode(mode);
                println_and_flush(&format!(
                    "info string Evaluation mode switched to NNUE ({path})"
                ));
            }
            Ok(None) => {
                self.loaded_halfkp = None;
                self.set_eval_mode(EvalMode::builtin_nnue());
                println_and_flush(&format!(
                    "info string Evaluation mode switched to built-in NNUE (no file at {path})"
                ));
            }
            Err(e) => {
                eprintln!(
                    "Error loading NNUE file '{path}': {e}. Evaluation mode unchanged (fail-closed)."
                );
            }
        }
    }

    fn start_search(&mut self, tc: TimeControl) {
        self.stop_search_if_running();

        self.stop_flag.store(false, Ordering::Relaxed);
        let stop_flag = Arc::clone(&self.stop_flag);
        let mut main_pos = self.pos.clone();
        let num_threads = self.threads;
        let eval_mode = self.eval_mode.clone();
        let use_book = self.use_book;

        // 同一対局内の連続 go で TT およびメイン探索ヒューリスティック（History / Countermove）を引き継ぐ
        let mut main_engine = self
            .engine
            .take()
            .unwrap_or_else(|| self.build_fresh_engine(self.tt_size_mb));
        main_engine.eval_mode = eval_mode.clone();
        main_engine.use_book = use_book;
        let shared_tt = Arc::clone(&main_engine.tt);

        // マルチスレッド Lazy SMP 探索（メイン探索は本スレッド上で直接実行し終了後に SearchEngine を返却）
        let handle = thread::spawn(move || {
            let mut helper_handles = Vec::with_capacity(num_threads.saturating_sub(1));

            // ヘルパースレッド (Thread 1..num_threads)
            // go nodes 指定時は厳密な単一ノード予算を守るためヘルパースレッドを起動しない
            if num_threads > 1 && tc.nodes.is_none() {
                for thread_id in 1..num_threads {
                    let helper_tt = Arc::clone(&shared_tt);
                    let mut helper_pos = main_pos.clone();
                    let helper_tc = tc;
                    let helper_stop = Arc::clone(&stop_flag);
                    let helper_eval = eval_mode.clone();

                    let h = thread::spawn(move || {
                        let mut searcher = SearchEngine::with_shared_tt(helper_tt)
                            .with_eval_mode(helper_eval)
                            .with_use_book(false);
                        searcher.search_helper(&mut helper_pos, &helper_tc, helper_stop, thread_id);
                    });
                    helper_handles.push(h);
                }
            }

            let outcome = main_engine.search_with_events(
                &mut main_pos,
                &tc,
                Arc::clone(&stop_flag),
                |event| match event {
                    crate::search::SearchEvent::DeclarationWin => {
                        println!("info score mate +");
                    }
                    crate::search::SearchEvent::BookMove(mv) => {
                        println!("info string book move found: {}", mv.to_usi());
                    }
                    crate::search::SearchEvent::IllegalBookMove(mv) => {
                        eprintln!(
                            "Warning: Book move {} is not legal in current position! Falling back to search.",
                            mv.to_usi()
                        );
                    }
                    crate::search::SearchEvent::MateFound(mv) => {
                        println!("info score mate 1 pv {}", mv.to_usi());
                    }
                    crate::search::SearchEvent::Iteration(info) => {
                        let pv_str = info
                            .pv
                            .iter()
                            .map(|m| m.to_usi())
                            .collect::<Vec<_>>()
                            .join(" ");
                        let score_str = match info.mate_in() {
                            Some(mate_in) => format!("score mate {mate_in}"),
                            None => format!("score cp {}", info.score),
                        };
                        println!(
                            "info depth {} {} time {} nodes {} nps {} pv {}",
                            info.depth, score_str, info.elapsed_ms, info.nodes, info.nps, pv_str
                        );
                    }
                },
            );

            // メイン探索が終了したらヘルパースレッドに停止フラグを通知
            stop_flag.store(true, Ordering::Relaxed);
            for h in helper_handles {
                let _ = h.join();
            }

            match outcome {
                crate::search::SearchOutcome::DeclarationWin => {
                    println_and_flush("bestmove win");
                }
                _ => {
                    if let Some(mv) = outcome.best_move() {
                        println_and_flush(&format!("bestmove {}", mv.to_usi()));
                    } else {
                        println_and_flush("bestmove resign");
                    }
                }
            }

            main_engine
        });

        self.active_search = Some(ActiveSearch::Search(handle));
    }

    fn start_mate_search(&mut self) {
        self.stop_search_if_running();

        let mut pos = self.pos.clone();
        let handle = thread::spawn(move || {
            let mut solver = crate::search::DfpnSolver::new(500_000);
            let (is_mate, mate_move) = solver.solve(&mut pos);
            if is_mate {
                if let Some(mv) = mate_move {
                    println_and_flush(&format!("checkmate {}", mv.to_usi()));
                } else {
                    println_and_flush("checkmate notimplemented");
                }
            } else {
                println_and_flush("checkmate nomate");
            }
        });

        self.active_search = Some(ActiveSearch::Mate(handle));
    }

    fn finish_active_search(&mut self, request_stop: bool) {
        if request_stop {
            self.stop_flag.store(true, Ordering::Relaxed);
        }
        if let Some(active) = self.active_search.take() {
            match active {
                ActiveSearch::Search(handle) => {
                    if let Ok(engine) = handle.join() {
                        self.engine = Some(engine);
                    }
                }
                ActiveSearch::Mate(handle) => {
                    let _ = handle.join();
                }
            }
        }
    }

    fn stop_search_if_running(&mut self) {
        self.finish_active_search(true);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{Color, Move};

    #[test]
    fn usi_consecutive_go_decays_and_persists_heuristics_and_resets_on_newgame_and_hash() {
        let mut handler = UsiHandler::new();
        handler.process_command(UsiCommand::SetOption {
            name: "Eval_Type".to_string(),
            value: "HCE".to_string(),
        });
        handler.process_command(UsiCommand::SetOption {
            name: "OwnBook".to_string(),
            value: "false".to_string(),
        });
        handler.process_command(UsiCommand::UsiNewGame);

        // 1. 対局 1 手目の go depth 4 でメイン SearchEngine の History / Countermove が学習される
        handler.process_command(UsiCommand::Position {
            sfen: Some(
                "lnsg3nl/1r2gk1b1/p2pppp2/2p3s1p/1p5P1/2P3P2/PP1SPPN1P/1BG1K2R1/LNS2G2L b Pp 35"
                    .to_string(),
            ),
            moves: vec![],
        });
        handler.process_command(UsiCommand::Go(TimeControl {
            depth: Some(4),
            ..Default::default()
        }));
        handler.finish_active_search(false);

        let eng1 = handler.engine.as_ref().expect("engine must be reclaimed");
        assert!(
            eng1.has_nonzero_history(),
            "first USI go must populate persistent main SearchEngine history"
        );
        assert!(
            eng1.has_nonzero_counter_moves(),
            "first USI go must populate persistent main SearchEngine counter_moves"
        );
        assert_eq!(eng1.tt.generation(), 1);

        // 2. センチネルを注入し、同一対局内の連続 go で減衰引き継ぎされることを検証
        let sentinel_mv = Move::from_usi("9i9h").unwrap();
        let prev_drop = Move::from_usi("P*8e").unwrap();
        let reply_drop = Move::from_usi("S*7e").unwrap();
        let eng1_mut = handler.engine.as_mut().unwrap();
        eng1_mut.set_history_entry(Color::Black, sentinel_mv, 800);
        eng1_mut.set_counter_move_entry(Color::Black, prev_drop, reply_drop);

        handler.process_command(UsiCommand::Position {
            sfen: Some("4k4/9/9/9/9/9/4P4/9/4K4 b - 30".to_string()),
            moves: vec![],
        });
        handler.process_command(UsiCommand::Go(TimeControl {
            depth: Some(1),
            ..Default::default()
        }));
        handler.finish_active_search(false);

        let eng2 = handler.engine.as_ref().expect("engine must be reclaimed");
        assert_eq!(
            eng2.history_entry(Color::Black, sentinel_mv),
            400,
            "consecutive USI go must decay history (800 -> 400) instead of resetting"
        );
        assert_eq!(
            eng2.counter_move_entry(Color::Black, prev_drop),
            Some(reply_drop),
            "consecutive USI go must preserve counter_moves within the same game"
        );
        assert_eq!(eng2.tt.generation(), 2);

        // 3. usinewgame で History / Countermove / TT が全リセットされること
        handler.process_command(UsiCommand::UsiNewGame);
        let eng_newgame = handler.engine.as_ref().expect("engine must exist");
        assert!(!eng_newgame.has_nonzero_history());
        assert!(!eng_newgame.has_nonzero_counter_moves());
        assert_eq!(eng_newgame.tt.generation(), 0);

        // 4. 再度 go で履歴を蓄積したのち、USI_Hash 変更でも全リセットされること
        handler.process_command(UsiCommand::Position {
            sfen: Some(
                "lnsg3nl/1r2gk1b1/p2pppp2/2p3s1p/1p5P1/2P3P2/PP1SPPN1P/1BG1K2R1/LNS2G2L b Pp 35"
                    .to_string(),
            ),
            moves: vec![],
        });
        handler.process_command(UsiCommand::Go(TimeControl {
            depth: Some(4),
            ..Default::default()
        }));
        handler.finish_active_search(false);
        assert!(handler.engine.as_ref().unwrap().has_nonzero_history());

        handler.process_command(UsiCommand::SetOption {
            name: "USI_Hash".to_string(),
            value: "8".to_string(),
        });
        let eng_hash = handler.engine.as_ref().expect("engine must exist");
        assert!(!eng_hash.has_nonzero_history());
        assert!(!eng_hash.has_nonzero_counter_moves());
        assert_eq!(eng_hash.tt.generation(), 0);
        assert!(!handler.use_book());
    }

    #[test]
    fn two_stage_default_probe_handles_missing_current_exe_and_corrupt_stage1_fail_closed() {
        use crate::eval::HalfKPEvaluator;
        use std::fs;
        use std::sync::atomic::{AtomicUsize, Ordering};

        static DIR_COUNTER: AtomicUsize = AtomicUsize::new(0);
        let id = DIR_COUNTER.fetch_add(1, Ordering::Relaxed);
        let root = std::env::temp_dir().join(format!(
            "tabula_usi_two_stage_unit_{}_{}",
            std::process::id(),
            id
        ));
        let _ = fs::remove_dir_all(&root);
        let empty_cwd = root.join("empty_cwd");
        let corrupt_cwd = root.join("corrupt_cwd");
        let exe_dir = root.join("exe_dir");
        fs::create_dir_all(&empty_cwd).unwrap();
        fs::create_dir_all(corrupt_cwd.join("models")).unwrap();
        fs::create_dir_all(exe_dir.join("models")).unwrap();

        let fake_exe = exe_dir.join("tabula-shogi");
        let stage2_model = exe_dir.join("models").join("best_halfkp.bin");
        HalfKPEvaluator::new()
            .save_to_file(&stage2_model.to_string_lossy())
            .unwrap();

        // 1. current_exe() failure (None) or parentless path must not panic and must return Ok(None)
        assert!(
            load_default_halfkp_two_stage(Some(&empty_cwd), None)
                .unwrap()
                .is_none()
        );
        assert!(
            load_default_halfkp_two_stage(Some(&empty_cwd), Some(Path::new("tabula-shogi")))
                .unwrap()
                .is_none()
        );

        // 2. Stage 2 succeeds when Stage 1 is absent
        let loaded = load_default_halfkp_two_stage(Some(&empty_cwd), Some(&fake_exe))
            .ok()
            .flatten()
            .expect("Stage 2 model next to executable must be loaded");
        assert_eq!(loaded.path, stage2_model.display().to_string());

        // 3. Corrupt Stage 1 fails closed immediately without falling through to valid Stage 2
        fs::write(corrupt_cwd.join("models").join("best_halfkp.bin"), b"BAD").unwrap();
        let err = match load_default_halfkp_two_stage(Some(&corrupt_cwd), Some(&fake_exe)) {
            Err(err) => err,
            Ok(_) => {
                panic!("corrupt Stage 1 must fail closed rather than falling through to Stage 2")
            }
        };
        assert!(err.attempted_path.contains("corrupt_cwd"));

        let _ = fs::remove_dir_all(&root);
    }
}
