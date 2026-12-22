//! SPRT (Sequential Probability Ratio Test: 逐次確率比検定) ソルバー
//!
//! 外部ライブラリを一切使わず、Stockfish / Fishtest で標準的な Wald の逐次検定を実装。
//! 2つのモデル間の勝敗推移から、新モデルが統計的有意に強化されたかを判定します。

/// SPRT と最低対局数に基づく昇格判定結果
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PromotionVerdict {
    /// SPRT が H1 合格 (`Pass`) かつ最低対局数を満たしたため昇格
    Promote,
    /// SPRT は H1 合格 (`Pass`) だが最低対局数に未達のため昇格保留
    DeferredInsufficientGames { played: usize, required: usize },
    /// SPRT が H1 合格に達しなかった (`Fail` / `Continue` / 無効) ため不採用
    Reject,
}

impl PromotionVerdict {
    pub fn is_promoted(self) -> bool {
        matches!(self, Self::Promote)
    }
}

/// 勝敗・引き分け数から勝率 (0.0..=1.0) を算出（0 局時は 0.5）
pub fn win_rate(wins: usize, losses: usize, draws: usize) -> f64 {
    let total = wins + losses + draws;
    if total == 0 {
        return 0.5;
    }
    (wins as f64 + 0.5 * draws as f64) / (total as f64)
}

/// 勝率 (0.0..=1.0) から推定 Elo 差を算出（極端な勝率は ±1000.0 にクランプ）
pub fn elo_diff_from_win_rate(wr: f64) -> f64 {
    if wr <= 0.001 {
        return -1000.0;
    }
    if wr >= 0.999 {
        return 1000.0;
    }
    -400.0 * (1.0 / wr - 1.0).log10()
}

/// SPRT 結果と総対局数から昇格可否を判定する単一ゲート
pub fn evaluate_promotion_verdict(
    sprt: Option<&Sprt>,
    total_games: usize,
    min_promotion_games: usize,
) -> PromotionVerdict {
    let Some(sprt) = sprt else {
        return PromotionVerdict::Reject;
    };
    if sprt.status != SprtStatus::Pass {
        return PromotionVerdict::Reject;
    }
    // SPRT 判定確定時点の対局数と総対局数の双方で最低対局数を満たすことを要求
    let evaluated_games = sprt.total_games().min(total_games);
    if evaluated_games < min_promotion_games {
        return PromotionVerdict::DeferredInsufficientGames {
            played: evaluated_games,
            required: min_promotion_games,
        };
    }
    PromotionVerdict::Promote
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SprtStatus {
    /// 帰無仮説を棄却し対立仮説を採択 (有意に強化された -> モデル昇格)
    Pass,
    /// 対立仮説を棄却 (強化されていない -> モデル破棄)
    Fail,
    /// 判定保留 (データ不足のため対局継続)
    Continue,
}

#[derive(Debug, Clone)]
pub struct SprtConfig {
    /// 帰無仮説 H0 の Elo 差 (通常 0.0)
    pub elo0: f64,
    /// 対立仮説 H1 の Elo 差 (例: +5.0 または +10.0)
    pub elo1: f64,
    /// 第1種過誤確率 alpha (偽陽性: 強くないのに合格と判定する確率)
    pub alpha: f64,
    /// 第2種過誤確率 beta (偽陰性: 強いのに不合格と判定する確率)
    pub beta: f64,
    /// 最低対局数 (Pass または Fail 判定を確定するまでの最小対局数)
    pub min_games: usize,
}

impl Default for SprtConfig {
    fn default() -> Self {
        Self {
            elo0: 0.0,
            elo1: 10.0,
            alpha: 0.05,
            beta: 0.05,
            min_games: 0,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SprtMode {
    /// 1 局単位の三項モデル (win / draw / loss)
    Trinomial,
    /// 先後入れ替えペア単位の 5 項モデル (`[LL, LD, WL+DD, WD, WW]`)
    Pentanomial,
}

impl SprtMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Trinomial => "trinomial",
            Self::Pentanomial => "pentanomial",
        }
    }
}

#[derive(Debug, Clone)]
pub struct Sprt {
    pub config: SprtConfig,
    mode: SprtMode,
    pub wins: usize,
    pub losses: usize,
    pub draws: usize,
    /// Pentanomial pair counts ordered as `[LL, LD, WL+DD, WD, WW]`.
    pair_counts: [usize; 5],
    pub llr: f64,
    pub lower_bound: f64,
    pub upper_bound: f64,
    pub status: SprtStatus,
}

impl Sprt {
    pub fn new(config: SprtConfig) -> Self {
        Self::with_mode(config, SprtMode::Trinomial)
    }

    pub fn new_pentanomial(config: SprtConfig) -> Self {
        Self::with_mode(config, SprtMode::Pentanomial)
    }

    fn with_mode(config: SprtConfig, mode: SprtMode) -> Self {
        // Wald の境界値
        let lower_bound = (config.beta / (1.0 - config.alpha)).ln();
        let upper_bound = ((1.0 - config.beta) / config.alpha).ln();

        Self {
            config,
            mode,
            wins: 0,
            losses: 0,
            draws: 0,
            pair_counts: [0; 5],
            llr: 0.0,
            lower_bound,
            upper_bound,
            status: SprtStatus::Continue,
        }
    }

    pub fn mode(&self) -> SprtMode {
        self.mode
    }

    /// Pentanomial pair counts ordered as `[LL, LD, WL+DD, WD, WW]`.
    pub fn pair_counts(&self) -> [usize; 5] {
        self.pair_counts
    }

    pub fn total_pairs(&self) -> usize {
        self.pair_counts.iter().sum()
    }

    /// 対局結果を 1 局追加 (1.0: 勝ち, 0.5: 引分, 0.0: 負け)
    pub fn record_result(&mut self, score: f64) {
        debug_assert_eq!(
            self.mode,
            SprtMode::Trinomial,
            "record_result is only valid in trinomial mode"
        );
        // 終端状態 (Pass または Fail) に達した検定結果は不可逆（ラッチ）
        if self.status != SprtStatus::Continue {
            return;
        }

        if score >= 0.75 {
            self.wins += 1;
        } else if score <= 0.25 {
            self.losses += 1;
        } else {
            self.draws += 1;
        }

        self.update_llr();
    }

    /// 対局結果のバッチ追加
    pub fn record_batch(&mut self, wins: usize, losses: usize, draws: usize) {
        debug_assert_eq!(
            self.mode,
            SprtMode::Trinomial,
            "record_batch is only valid in trinomial mode"
        );
        // 終端状態 (Pass または Fail) に達した検定結果は不可逆（ラッチ）
        if self.status != SprtStatus::Continue {
            return;
        }

        self.wins += wins;
        self.losses += losses;
        self.draws += draws;
        self.update_llr();
    }

    /// 先後入れ替え 1 ペア (2 局) の結果を Pentanomial バケットへ追加
    pub fn record_pair(&mut self, pair_wins: usize, pair_losses: usize, pair_draws: usize) {
        debug_assert_eq!(
            self.mode,
            SprtMode::Pentanomial,
            "record_pair is only valid in pentanomial mode"
        );
        if self.status != SprtStatus::Continue {
            return;
        }

        let bucket = match (pair_wins, pair_losses, pair_draws) {
            (0, 2, 0) => 0,             // LL
            (0, 1, 1) => 1,             // LD
            (1, 1, 0) | (0, 0, 2) => 2, // WL / DD
            (1, 0, 1) => 3,             // WD
            (2, 0, 0) => 4,             // WW
            other => {
                debug_assert!(
                    false,
                    "invalid pair W/L/D counts (must sum to 2): {other:?}"
                );
                return;
            }
        };

        self.pair_counts[bucket] += 1;
        self.wins += pair_wins;
        self.losses += pair_losses;
        self.draws += pair_draws;
        self.update_llr();
    }

    /// Pentanomial ペア結果 `[LL, LD, WL+DD, WD, WW]` のバッチ追加
    pub fn record_pentanomial_batch(
        &mut self,
        ll: usize,
        ld: usize,
        wl_dd: usize,
        wd: usize,
        ww: usize,
    ) {
        debug_assert_eq!(
            self.mode,
            SprtMode::Pentanomial,
            "record_pentanomial_batch is only valid in pentanomial mode"
        );
        if self.status != SprtStatus::Continue {
            return;
        }

        self.pair_counts[0] += ll;
        self.pair_counts[1] += ld;
        self.pair_counts[2] += wl_dd;
        self.pair_counts[3] += wd;
        self.pair_counts[4] += ww;
        // WL and DD contribute identically to aggregate wins/losses/draws (1 win + 1 loss vs 2 draws)
        // when treated purely by score sum; record exact W/L/D if callers track WL vs DD separately.
        self.wins += 2 * ww + wd + wl_dd;
        self.losses += 2 * ll + ld + wl_dd;
        self.draws += wd + ld;
        self.update_llr();
    }

    /// 検定が確定（Pass または Fail）したかを判定
    pub fn is_decided(&self) -> bool {
        self.status != SprtStatus::Continue
    }

    /// 対数尤度比 (LLR) の更新
    fn update_llr(&mut self) {
        if self.status != SprtStatus::Continue {
            return;
        }

        // Elo 差から勝率期待値への変換: P(win) = 1 / (1 + 10^(-elo / 400))
        let p0 = 1.0 / (1.0 + 10.0f64.powf(-self.config.elo0 / 400.0));
        let p1 = 1.0 / (1.0 + 10.0f64.powf(-self.config.elo1 / 400.0));
        let delta_p = p1 - p0;
        let mid_p = (p0 + p1) / 2.0;

        match self.mode {
            SprtMode::Trinomial => {
                let total = (self.wins + self.losses + self.draws) as f64;
                if total < 2.0 {
                    self.status = SprtStatus::Continue;
                    return;
                }

                let w = self.wins as f64;
                let d = self.draws as f64;
                let l = self.losses as f64;

                // 標本勝率
                let s = (w + 0.5 * d) / total;

                // 標本分散: sum((x_i - s)^2) / N
                // 分散下限: 全勝・全敗時の極小分散によるLLR爆発を防ぐため 0.05 を下限として設定
                let sample_var =
                    (w * (1.0 - s).powi(2) + d * (0.5 - s).powi(2) + l * (0.0 - s).powi(2)) / total;
                let var = sample_var.max(0.05);

                // 正規近似に基づく LLR 計算 (Fishtest 準拠)
                // LLR = (p1 - p0) / var * sum(x_i - (p0 + p1) / 2)
                let sum_diff = (w + 0.5 * d) - total * mid_p;
                self.llr = (delta_p / var) * sum_diff;
            }
            SprtMode::Pentanomial => {
                let total_pairs = self.total_pairs() as f64;
                if total_pairs < 2.0 {
                    self.status = SprtStatus::Continue;
                    return;
                }

                const PAIR_SCORES: [f64; 5] = [0.0, 0.25, 0.5, 0.75, 1.0];
                let mean: f64 = self
                    .pair_counts
                    .iter()
                    .zip(PAIR_SCORES.iter())
                    .map(|(&c, &a)| (c as f64) * a)
                    .sum::<f64>()
                    / total_pairs;

                // ペア平均スコアの標本分散。独立局時は var_pair = var_game / 2 のため、
                // 下限も三項モデルの 0.05 / 2 = 0.025 を使用する。
                let sample_var: f64 = self
                    .pair_counts
                    .iter()
                    .zip(PAIR_SCORES.iter())
                    .map(|(&c, &a)| (c as f64) * (a - mean).powi(2))
                    .sum::<f64>()
                    / total_pairs;
                let var = sample_var.max(0.025);

                // Pentanomial 正規近似 LLR (開局バイアス分散 E[b_i^2] を控除; 厳密 MLE / VdB 比較根拠: docs/research/sprt-design-and-stage-b-calibration_2026-11-29.md §2.3)
                self.llr = (delta_p / var) * total_pairs * (mean - mid_p);
            }
        }

        // 最低対局数 min_games を満たしている場合のみ、Pass または Fail の確定判定を行う
        if self.total_games() >= self.config.min_games {
            if self.llr >= self.upper_bound {
                self.status = SprtStatus::Pass;
            } else if self.llr <= self.lower_bound {
                self.status = SprtStatus::Fail;
            } else {
                self.status = SprtStatus::Continue;
            }
        } else {
            self.status = SprtStatus::Continue;
        }
    }

    /// 総対局数
    pub fn total_games(&self) -> usize {
        self.wins + self.losses + self.draws
    }

    /// 勝率 (0.0..=1.0)
    pub fn win_rate(&self) -> f64 {
        win_rate(self.wins, self.losses, self.draws)
    }

    /// 推定 Elo 差
    pub fn elo_diff(&self) -> f64 {
        elo_diff_from_win_rate(self.win_rate())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sprt_min_games_gating() {
        let config = SprtConfig {
            elo0: 0.0,
            elo1: 50.0,
            alpha: 0.05,
            beta: 0.05,
            min_games: 20,
        };

        let mut sprt = Sprt::new(config);

        // 6勝0敗: LLR は高いが min_games (20) 未満のため Continue を維持
        sprt.record_batch(6, 0, 0);
        assert_eq!(sprt.status, SprtStatus::Continue);
        assert!(!sprt.is_decided());
        assert!(sprt.llr > sprt.upper_bound);

        // 追加で14勝 (計20局 >= 20): ここで初めて Pass へ遷移
        sprt.record_batch(14, 0, 0);
        assert_eq!(sprt.status, SprtStatus::Pass);
        assert!(sprt.is_decided());
    }

    #[test]
    fn test_win_rate_and_elo_diff_helpers() {
        assert!((win_rate(0, 0, 0) - 0.5).abs() < 1e-12);
        assert!((win_rate(3, 1, 2) - 4.0 / 6.0).abs() < 1e-12);
        assert!((elo_diff_from_win_rate(0.5) - 0.0).abs() < 1e-12);
        assert_eq!(elo_diff_from_win_rate(0.0), -1000.0);
        assert_eq!(elo_diff_from_win_rate(1.0), 1000.0);
    }

    #[test]
    fn test_evaluate_promotion_verdict_enforces_sprt_and_min_games() {
        assert_eq!(
            evaluate_promotion_verdict(None, 100, 20),
            PromotionVerdict::Reject
        );

        let mut pass_early = Sprt::new(SprtConfig {
            elo0: 0.0,
            elo1: 50.0,
            alpha: 0.05,
            beta: 0.05,
            min_games: 0,
        });
        pass_early.record_batch(6, 0, 0);
        assert_eq!(pass_early.status, SprtStatus::Pass);
        assert_eq!(
            evaluate_promotion_verdict(Some(&pass_early), 6, 20),
            PromotionVerdict::DeferredInsufficientGames {
                played: 6,
                required: 20,
            }
        );
        // 6 局で早期 Pass ラッチ後に total_games だけ増えても、SPRT 評価済み 6 局 < 20 のため昇格不可
        assert_eq!(
            evaluate_promotion_verdict(Some(&pass_early), 24, 20),
            PromotionVerdict::DeferredInsufficientGames {
                played: 6,
                required: 20,
            }
        );

        let mut pass_enough = Sprt::new(SprtConfig {
            elo0: 0.0,
            elo1: 50.0,
            alpha: 0.05,
            beta: 0.05,
            min_games: 20,
        });
        pass_enough.record_batch(20, 0, 0);
        assert_eq!(pass_enough.status, SprtStatus::Pass);
        assert_eq!(
            evaluate_promotion_verdict(Some(&pass_enough), 20, 20),
            PromotionVerdict::Promote
        );

        let mut cont = Sprt::new(SprtConfig::default());
        cont.record_batch(5, 5, 0);
        assert_eq!(cont.status, SprtStatus::Continue);
        assert_eq!(
            evaluate_promotion_verdict(Some(&cont), 30, 20),
            PromotionVerdict::Reject
        );

        let mut fail = Sprt::new(SprtConfig::default());
        fail.record_batch(0, 30, 0);
        assert_eq!(fail.status, SprtStatus::Fail);
        assert_eq!(
            evaluate_promotion_verdict(Some(&fail), 30, 20),
            PromotionVerdict::Reject
        );
    }

    #[test]
    fn test_pentanomial_llr_matches_reference_values_and_subtracts_opening_bias() {
        let cfg = SprtConfig {
            elo0: 0.0,
            elo1: 15.0,
            alpha: 0.05,
            beta: 0.05,
            min_games: 60,
        };

        // Reference values from docs/research/sprt-design-and-stage-b-calibration_2026-11-29.md §2.3
        for (counts, expected_llr) in [
            ([97usize, 3, 257, 7, 136], 2.8078f64), // Attempt 1
            ([106, 4, 254, 1, 135], 1.4977),        // Retry 1
            ([114, 5, 228, 4, 149], 1.9461),        // Retry 2
        ] {
            let mut sprt = Sprt::new_pentanomial(cfg.clone());
            sprt.record_pentanomial_batch(counts[0], counts[1], counts[2], counts[3], counts[4]);
            assert_eq!(sprt.mode(), SprtMode::Pentanomial);
            assert_eq!(sprt.pair_counts(), counts);
            assert_eq!(sprt.total_pairs(), 500);
            assert_eq!(sprt.total_games(), 1000);
            assert_eq!(sprt.status, SprtStatus::Continue);
            assert!(
                (sprt.llr - expected_llr).abs() < 1e-3,
                "expected LLR ~{expected_llr}, got {} for {counts:?}",
                sprt.llr
            );
        }

        // Opening-bias subtraction: WL-heavy biased suite has strictly larger |LLR| than trinomial
        // with identical game W/L/D totals (260W, 240L, 0D over 250 pairs = 500 games).
        let mut tri = Sprt::new(cfg.clone());
        tri.record_batch(260, 240, 0);
        let mut penta_biased = Sprt::new_pentanomial(cfg);
        // WW=20, WL=230, LL=0 => W=270, L=230; use WW=20, WL=220, LL=10 => W=260, L=240
        penta_biased.record_pentanomial_batch(10, 0, 220, 0, 20);
        assert_eq!(penta_biased.wins, 260);
        assert_eq!(penta_biased.losses, 240);
        assert_eq!(penta_biased.draws, 0);
        assert!(
            penta_biased.llr.abs() > tri.llr.abs(),
            "biased pentanomial |LLR| ({}) should exceed trinomial |LLR| ({})",
            penta_biased.llr,
            tri.llr
        );
    }

    #[test]
    fn test_pentanomial_zero_bias_matches_trinomial_and_honors_min_games_and_latch() {
        // Balanced independent binomial distribution (p=0.5, d=0):
        // WW=25, WL=50, LL=25 => W=100, L=100, D=0; var_tri = 0.25, 2*var_pair = 0.25 exactly.
        let cfg = SprtConfig {
            elo0: 0.0,
            elo1: 15.0,
            alpha: 0.05,
            beta: 0.05,
            min_games: 100,
        };
        let mut tri = Sprt::new(cfg.clone());
        tri.record_batch(100, 100, 0);
        let mut penta = Sprt::new_pentanomial(cfg);
        penta.record_pentanomial_batch(25, 0, 50, 0, 25);
        assert!(
            (penta.llr - tri.llr).abs() < 1e-12,
            "zero-bias pentanomial LLR ({}) must equal trinomial LLR ({})",
            penta.llr,
            tri.llr
        );

        // min_games gating + irreversible Pass latch on record_pair
        let gate_cfg = SprtConfig {
            elo0: 0.0,
            elo1: 50.0,
            alpha: 0.05,
            beta: 0.05,
            min_games: 10,
        };
        let mut gated = Sprt::new_pentanomial(gate_cfg.clone());
        for _ in 0..4 {
            gated.record_pair(2, 0, 0); // 8 games < 10
        }
        assert_eq!(gated.status, SprtStatus::Continue);
        assert!(gated.llr > gated.upper_bound);
        gated.record_pair(2, 0, 0); // 10 games >= 10 -> Pass
        assert_eq!(gated.status, SprtStatus::Pass);
        assert_eq!(
            evaluate_promotion_verdict(Some(&gated), 10, 10),
            PromotionVerdict::Promote
        );
        // Once latched, subsequent LL pairs must not mutate state or counts.
        let latched_llr = gated.llr;
        gated.record_pair(0, 2, 0);
        assert_eq!(gated.status, SprtStatus::Pass);
        assert_eq!(gated.total_pairs(), 5);
        assert_eq!(gated.llr, latched_llr);

        // Variance floor prevents LLR explosion on pure WL draw-like sweeps & handles all-LL Fail
        let mut fail = Sprt::new_pentanomial(gate_cfg);
        for _ in 0..5 {
            fail.record_pair(0, 2, 0);
        }
        assert_eq!(fail.status, SprtStatus::Fail);
        assert!(fail.llr.is_finite());
        assert_eq!(
            evaluate_promotion_verdict(Some(&fail), 10, 10),
            PromotionVerdict::Reject
        );

        // Pure 1-pair stays Continue
        let mut one = Sprt::new_pentanomial(SprtConfig::default());
        one.record_pair(2, 0, 0);
        assert_eq!(one.status, SprtStatus::Continue);
        assert_eq!(one.total_pairs(), 1);
        assert_eq!(one.total_games(), 2);

        // Pure WL sweep produces finite negative LLR for [0, 15]
        let mut all_wl = Sprt::new_pentanomial(SprtConfig {
            elo0: 0.0,
            elo1: 15.0,
            alpha: 0.05,
            beta: 0.05,
            min_games: 0,
        });
        all_wl.record_pentanomial_batch(0, 0, 10, 0, 0);
        assert!(all_wl.llr.is_finite() && all_wl.llr < 0.0);
    }

    #[test]
    fn test_pentanomial_record_pair_buckets_all_five_outcomes() {
        let mut sprt = Sprt::new_pentanomial(SprtConfig::default());
        sprt.record_pair(0, 2, 0); // LL
        sprt.record_pair(0, 1, 1); // LD
        sprt.record_pair(1, 1, 0); // WL
        sprt.record_pair(0, 0, 2); // DD
        sprt.record_pair(1, 0, 1); // WD
        sprt.record_pair(2, 0, 0); // WW
        assert_eq!(sprt.pair_counts(), [1, 1, 2, 1, 1]);
        assert_eq!(sprt.total_pairs(), 6);
        assert_eq!(sprt.total_games(), 12);
        assert_eq!(sprt.wins, 4);
        assert_eq!(sprt.losses, 4);
        assert_eq!(sprt.draws, 4);
    }
}
