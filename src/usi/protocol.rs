use super::parse::UsiCommand;
use crate::board::Position;
use crate::eval::EvalMode;
use crate::search::{SearchEngine, TimeControl};
use std::io::{self, BufRead, Write};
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
        let halfkp_path = "models/best_halfkp.bin".to_string();
        let nnue_path = "models/nnue.bin".to_string();
        let initial_eval = match EvalMode::load_if_exists_halfkp(&halfkp_path) {
            Ok(Some(mode)) => mode,
            Ok(None) => EvalMode::Hce,
            Err(e) => {
                eprintln!(
                    "Error loading default HalfKP file '{halfkp_path}': {e}. Starting in HCE mode (fail-closed)."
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
                println!("option name HalfKP_File type string default models/best_halfkp.bin");
                println!("option name NNUE_File type string default <empty>");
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
                        self.switch_neural_eval_mode(
                            "HalfKP",
                            &self.halfkp_path.clone(),
                            EvalMode::load_if_exists_halfkp,
                            EvalMode::builtin_halfkp,
                        );
                    } else if value.eq_ignore_ascii_case("nnue") {
                        self.switch_neural_eval_mode(
                            "NNUE",
                            &self.nnue_path.clone(),
                            EvalMode::load_if_exists_nnue,
                            EvalMode::builtin_nnue,
                        );
                    } else {
                        self.set_eval_mode(EvalMode::Hce);
                        println!("info string Evaluation mode switched to HCE");
                    }
                } else if name.eq_ignore_ascii_case("halfkp_file") {
                    self.halfkp_path = value.clone();
                    match EvalMode::load_halfkp(&value) {
                        Ok(mode) => {
                            self.set_eval_mode(mode);
                            println!("info string Loaded HalfKP weights from {value}");
                        }
                        Err(e) => {
                            eprintln!("Error loading HalfKP file '{value}': {e}");
                        }
                    }
                } else if name.eq_ignore_ascii_case("nnue_file") {
                    self.nnue_path = value.clone();
                    match EvalMode::load_nnue(&value) {
                        Ok(mode) => {
                            self.set_eval_mode(mode);
                            println!("info string Loaded NNUE weights from {value}");
                        }
                        Err(e) => {
                            eprintln!("Error loading NNUE file '{value}': {e}");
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

    fn switch_neural_eval_mode(
        &mut self,
        label: &str,
        path: &str,
        loader: fn(&str) -> Result<Option<EvalMode>, String>,
        builtin: fn() -> EvalMode,
    ) {
        match loader(path) {
            Ok(Some(mode)) => {
                self.set_eval_mode(mode);
                println!("info string Evaluation mode switched to {label} ({path})");
            }
            Ok(None) => {
                self.set_eval_mode(builtin());
                println!(
                    "info string Evaluation mode switched to built-in {label} (no file at {path})"
                );
            }
            Err(e) => {
                eprintln!(
                    "Error loading {label} file '{path}': {e}. Evaluation mode unchanged (fail-closed)."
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

            let best_move = main_engine
                .search_with_events(&mut main_pos, &tc, Arc::clone(&stop_flag), |event| match event {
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
                })
                .best_move();

            // メイン探索が終了したらヘルパースレッドに停止フラグを通知
            stop_flag.store(true, Ordering::Relaxed);
            for h in helper_handles {
                let _ = h.join();
            }

            if let Some(mv) = best_move {
                println_and_flush(&format!("bestmove {}", mv.to_usi()));
            } else {
                println_and_flush("bestmove resign");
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
}
