use super::config::SelfPlayConfig;
use crate::board::Position;
use crate::book::OpeningBook;
use crate::movegen::MoveGenerator;
use crate::search::SearchEngine;
use crate::types::{Color, Move};

/// Default per-move node cap applied to fixed-depth self-play searches as a safety valve
/// against pathological qsearch / check-extension explosions. Normal `depth=3..4` moves use
/// ~1k-25k nodes, so `200_000` does not disturb standard self-play while preventing single-game hangs.
pub const DEFAULT_SELFPLAY_MAX_NODES: u64 = 200_000;

pub(crate) fn with_default_max_nodes<R>(
    engine: &mut SearchEngine,
    default_cap: u64,
    f: impl FnOnce(&mut SearchEngine) -> R,
) -> R {
    let prev = engine.max_nodes;
    if engine.max_nodes.is_none() {
        engine.max_nodes = Some(default_cap);
    }
    let result = f(engine);
    engine.max_nodes = prev;
    result
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GameEndReason {
    Checkmate,
    Resignation,
    DeclarationWin,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DrawReason {
    Sennichite,
    MaxPliesExceeded,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GameResult {
    BlackWin(GameEndReason),
    WhiteWin(GameEndReason),
    Draw(DrawReason),
}

impl GameResult {
    fn win(winner: Color, reason: GameEndReason) -> Self {
        match winner {
            Color::Black => GameResult::BlackWin(reason),
            Color::White => GameResult::WhiteWin(reason),
        }
    }

    pub fn score_black(&self) -> f32 {
        match self {
            GameResult::BlackWin(_) => 1.0,
            GameResult::WhiteWin(_) => 0.0,
            GameResult::Draw(_) => 0.5,
        }
    }

    pub fn to_csa_end_comment(&self) -> &'static str {
        match self {
            GameResult::BlackWin(GameEndReason::Checkmate)
            | GameResult::WhiteWin(GameEndReason::Checkmate) => "%TSUMI",
            GameResult::BlackWin(GameEndReason::Resignation)
            | GameResult::WhiteWin(GameEndReason::Resignation) => "%TORYO",
            GameResult::BlackWin(GameEndReason::DeclarationWin)
            | GameResult::WhiteWin(GameEndReason::DeclarationWin) => "%KACHI",
            GameResult::Draw(DrawReason::Sennichite) => "%SENNICHITE",
            GameResult::Draw(DrawReason::MaxPliesExceeded) => "%JISHOGI",
        }
    }
}

#[derive(Debug, Clone)]
pub struct PlyRecord {
    pub ply: usize,
    pub sfen: String,
    pub side_to_move: Color,
    pub mv: Move,
    pub score: i32,
}

#[derive(Debug, Clone)]
pub struct GameRecord {
    pub game_id: usize,
    pub plies: Vec<PlyRecord>,
    pub result: GameResult,
    pub total_plies: usize,
}

/// ゼロ依存の自律的擬似乱数生成器 (XorShift64)
pub struct SimpleRng(pub u64);

impl SimpleRng {
    pub fn new(seed: u64) -> Self {
        SimpleRng(if seed == 0 { 0x853c49e6748fea9b } else { seed })
    }

    #[inline(always)]
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    #[inline(always)]
    pub fn gen_range(&mut self, upper: usize) -> usize {
        if upper == 0 {
            0
        } else {
            (self.next_u64() as usize) % upper
        }
    }
}

pub struct GameRunner;

impl GameRunner {
    /// 自己対局を 1 局実行する。
    /// `engine.max_nodes` が未設定 (`None`) の場合は安全弁として
    /// `DEFAULT_SELFPLAY_MAX_NODES` を適用し、終了時に元の設定へ戻す。
    pub fn play_game(
        game_id: usize,
        config: &SelfPlayConfig,
        engine: &mut SearchEngine,
        rng: &mut SimpleRng,
    ) -> GameRecord {
        Self::play_game_from_position(game_id, Position::startpos(), config, engine, rng)
    }

    /// 指定局面から自己対局を 1 局実行する。
    /// `engine.max_nodes` が未設定 (`None`) の場合は安全弁として
    /// `DEFAULT_SELFPLAY_MAX_NODES` を適用し、終了時に元の設定へ戻す。
    pub fn play_game_from_position(
        game_id: usize,
        initial_pos: Position,
        config: &SelfPlayConfig,
        engine: &mut SearchEngine,
        rng: &mut SimpleRng,
    ) -> GameRecord {
        with_default_max_nodes(engine, DEFAULT_SELFPLAY_MAX_NODES, |eng| {
            Self::play_game_inner(game_id, initial_pos, config, eng, rng)
        })
    }

    fn play_game_inner(
        game_id: usize,
        mut pos: Position,
        config: &SelfPlayConfig,
        engine: &mut SearchEngine,
        rng: &mut SimpleRng,
    ) -> GameRecord {
        let mut plies = Vec::with_capacity(128);
        let mut consecutive_low_eval_black = 0;
        let mut consecutive_low_eval_white = 0;

        let result;

        loop {
            // 1. 千日手判定 (4回同形出現)
            if pos.repetition_count() >= 4 {
                result = GameResult::Draw(DrawReason::Sennichite);
                break;
            }

            // 2. 詰み判定 (合法手なし = 詰み負け; 規定最終手での詰みは最大手数引き分けに優先)
            let legal_moves = MoveGenerator::generate_legal_moves(&mut pos);
            if legal_moves.is_empty() {
                result = GameResult::win(pos.side_to_move.opposite(), GameEndReason::Checkmate);
                break;
            }

            // 3. 手数上限判定 (規定手数超過後の宣言は不可 = 最大手数引き分け)
            if pos.ply > config.max_plies {
                result = GameResult::Draw(DrawReason::MaxPliesExceeded);
                break;
            }

            // 4. 入玉宣言勝ち判定 (27点法)
            // 宣言局面自体は着手を伴わないため plies には積まず、直前までの全教師局面へ勝敗結果を反映する
            if pos.can_declare_win() {
                result = GameResult::win(pos.side_to_move, GameEndReason::DeclarationWin);
                break;
            }

            let sfen = pos.to_sfen();
            let current_side = pos.side_to_move;

            // 5. 着手の決定
            let (chosen_move, score) = if pos.ply <= config.temperature_plies {
                // 序盤の多様性確保: config.use_book が有効な場合のみ定跡ツリーから確率サンプリング (白紙自律強化学習時は無効化)
                let book_sample = if config.use_book {
                    OpeningBook::probe_sample(&pos, rng.next_u64() as u32)
                } else {
                    None
                };
                if let Some(bm) = book_sample
                    && legal_moves.contains(&bm)
                {
                    let eval = engine.evaluate(&pos);
                    (bm, eval)
                } else {
                    // 定跡無効または定跡外の場合は温度付きソフトマックスサンプリング (ボルツマン探査)
                    // 1〜10手目: T = 1.0 (有力手の中で柔軟に分岐)
                    // 11〜temperature_plies: T = 0.6 (上位2〜3手の最善手筋に絞って揺らぐ)
                    let temp = if pos.ply <= 10 { 1.0 } else { 0.6 };
                    let (t_mv, t_score) = engine.search_with_temperature(
                        &mut pos,
                        config.depth,
                        temp,
                        rng.next_u64(),
                    );
                    match t_mv {
                        Some(mv) => (mv, t_score),
                        None => {
                            result = GameResult::win(
                                current_side.opposite(),
                                GameEndReason::Resignation,
                            );
                            break;
                        }
                    }
                }
            } else {
                // 探索による最善手 (SearchOutcome による型分離)
                // 固定ノードモード有効時は指定ノード予算で反復深化 (デフォルト暴走安全弁を上書き)
                let outcome = match config.nodes {
                    Some(node_budget) => engine.search_fixed_nodes_outcome(&mut pos, node_budget),
                    None => engine.search_fixed_depth_outcome(&mut pos, config.depth),
                };
                let (best_mv, eval_score) = match outcome {
                    crate::search::SearchOutcome::DeclarationWin => {
                        result = GameResult::win(current_side, GameEndReason::DeclarationWin);
                        break;
                    }
                    crate::search::SearchOutcome::NoLegalMoves => {
                        result = GameResult::win(current_side.opposite(), GameEndReason::Checkmate);
                        break;
                    }
                    crate::search::SearchOutcome::Book { best_move } => {
                        // 定跡手の場合はスコア0で汚染せず、エンジンの静的評価値を初期ラベルとして付与
                        (Some(best_move), engine.evaluate(&pos))
                    }
                    crate::search::SearchOutcome::Completed {
                        score, best_move, ..
                    } => (best_move, score),
                    crate::search::SearchOutcome::Aborted {
                        fallback_score,
                        best_move,
                        ..
                    } => (best_move, fallback_score),
                    crate::search::SearchOutcome::MateProven { score, best_move } => {
                        (best_move, score)
                    }
                };
                match best_mv {
                    Some(mv) => (mv, eval_score),
                    None => {
                        // 探索がNoneを返した場合は投了扱い
                        result =
                            GameResult::win(current_side.opposite(), GameEndReason::Resignation);
                        break;
                    }
                }
            };

            // 5. 投了判定 (2手連続で極端な劣勢、序盤・温度サンプリング期間外)
            if score <= config.resign_threshold && pos.ply > config.temperature_plies {
                match current_side {
                    Color::Black => consecutive_low_eval_black += 1,
                    Color::White => consecutive_low_eval_white += 1,
                }
            } else {
                match current_side {
                    Color::Black => consecutive_low_eval_black = 0,
                    Color::White => consecutive_low_eval_white = 0,
                }
            }

            if consecutive_low_eval_black >= 2 {
                result = GameResult::WhiteWin(GameEndReason::Resignation);
                break;
            }
            if consecutive_low_eval_white >= 2 {
                result = GameResult::BlackWin(GameEndReason::Resignation);
                break;
            }

            // 6. 記録
            plies.push(PlyRecord {
                ply: pos.ply,
                sfen,
                side_to_move: current_side,
                mv: chosen_move,
                score,
            });

            // 7. 着手の実行
            pos.do_move(chosen_move);
        }

        let total_plies = plies.len();
        GameRecord {
            game_id,
            plies,
            result,
            total_plies,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::search::engine::MATE_SCORE;

    #[test]
    fn play_game_applies_default_max_nodes_safety_cap_and_handles_tight_cap_safely() {
        assert_eq!(DEFAULT_SELFPLAY_MAX_NODES, 200_000);

        let mut engine = SearchEngine::new(2).with_use_book(false);
        assert_eq!(engine.max_nodes, None);
        let observed_inside =
            with_default_max_nodes(&mut engine, DEFAULT_SELFPLAY_MAX_NODES, |eng| eng.max_nodes);
        assert_eq!(observed_inside, Some(DEFAULT_SELFPLAY_MAX_NODES));
        assert_eq!(
            engine.max_nodes, None,
            "with_default_max_nodes must restore caller's None setting"
        );

        // Exercise both temperature sampling (plies 1..=4) and fixed-depth search (plies 5..=8)
        // under a tight node cap that forces mid-search aborts at depth 4.
        engine.max_nodes = Some(50);
        let cfg = SelfPlayConfig {
            depth: 4,
            temperature_plies: 4,
            max_plies: 8,
            use_book: false,
            ..Default::default()
        };
        let mut rng = SimpleRng::new(0x1234_5678);
        let record = GameRunner::play_game(1, &cfg, &mut engine, &mut rng);

        assert_eq!(
            engine.max_nodes,
            Some(50),
            "Explicit caller max_nodes cap must be preserved"
        );
        assert_eq!(
            record.total_plies, 8,
            "Tight max_nodes cap must still yield legal moves through max_plies, got {:?}",
            record.result
        );
        assert_eq!(
            record.result,
            GameResult::Draw(DrawReason::MaxPliesExceeded)
        );
        assert!(
            engine.nodes() >= 50,
            "Tight max_nodes=50 cap must actually trigger during depth-4 search, got nodes={}",
            engine.nodes()
        );
        for ply in &record.plies {
            let mut check_pos = Position::from_sfen(&ply.sfen).expect("Recorded SFEN must parse");
            let legal = MoveGenerator::generate_legal_moves(&mut check_pos);
            assert!(
                legal.contains(&ply.mv),
                "Recorded move {:?} must be legal in '{}'",
                ply.mv,
                ply.sfen
            );
            assert!(
                ply.score.abs() < MATE_SCORE,
                "Aborted search fallback score must remain finite, got {}",
                ply.score
            );
        }

        // Calling play_game with max_nodes = None succeeds and restores None.
        engine.max_nodes = None;
        let short_cfg = SelfPlayConfig {
            depth: 1,
            temperature_plies: 2,
            max_plies: 4,
            use_book: false,
            ..Default::default()
        };
        let rec2 = GameRunner::play_game(2, &short_cfg, &mut engine, &mut rng);
        assert_eq!(rec2.total_plies, 4);
        assert_eq!(engine.max_nodes, None);
    }
}
