use super::engine::INF;
use super::pruning::{NON_MATE_SCORE_BOUND, is_non_mate_score};

/// Aspiration Window を適用する最小反復深さ
pub const ASPIRATION_MIN_DEPTH: u8 = 4;
/// 幾何倍拡 Aspiration Window の初期半幅（ADR-0010 第 2 層: マジック配列なし・単一幾何倍拡 `120 -> 240 -> ±INF`）
pub const ASPIRATION_INIT_DELTA: i32 = 120;
/// 幾何倍拡 Aspiration Window の上限半幅（超過時または詰み域遷移時は即座に `[-INF, +INF]` へ全開）
pub const ASPIRATION_MAX_DELTA: i32 = 240;

/// 反復深化ルート探索用の単一幾何倍拡 Aspiration Window 状態機械。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AspirationWindow {
    alpha: i32,
    beta: i32,
    center: i32,
    delta: i32,
    max_delta: i32,
}

impl AspirationWindow {
    #[inline(always)]
    pub const fn full() -> Self {
        Self {
            alpha: -INF,
            beta: INF,
            center: 0,
            delta: INF,
            max_delta: 0,
        }
    }

    #[inline(always)]
    pub const fn for_iteration(use_aspiration: bool, depth: u8, prev_score: i32) -> Self {
        Self::with_config(
            use_aspiration,
            depth,
            prev_score,
            ASPIRATION_INIT_DELTA,
            ASPIRATION_MAX_DELTA,
        )
    }

    #[inline(always)]
    const fn with_config(
        use_aspiration: bool,
        depth: u8,
        prev_score: i32,
        init_delta: i32,
        max_delta: i32,
    ) -> Self {
        if !use_aspiration
            || depth < ASPIRATION_MIN_DEPTH
            || !is_non_mate_score(prev_score)
            || init_delta <= 0
            || init_delta > max_delta
        {
            return Self::full();
        }
        let raw_alpha = prev_score.saturating_sub(init_delta);
        let raw_beta = prev_score.saturating_add(init_delta);
        let alpha = if is_non_mate_score(raw_alpha) {
            raw_alpha
        } else {
            -INF
        };
        let beta = if is_non_mate_score(raw_beta) {
            raw_beta
        } else {
            INF
        };
        if alpha <= -INF && beta >= INF {
            return Self::full();
        }
        Self {
            alpha,
            beta,
            center: prev_score,
            delta: init_delta,
            max_delta,
        }
    }

    #[inline(always)]
    pub const fn alpha(&self) -> i32 {
        self.alpha
    }

    #[inline(always)]
    pub const fn beta(&self) -> i32 {
        self.beta
    }

    #[inline(always)]
    const fn open_full(&mut self) {
        self.alpha = -INF;
        self.beta = INF;
        self.delta = INF;
    }

    #[inline(always)]
    const fn widen_side(&mut self, score: i32, is_upper: bool) -> bool {
        if (is_upper && self.beta >= INF) || (!is_upper && self.alpha <= -INF) {
            return false;
        }
        if !is_non_mate_score(score) {
            self.open_full();
            return true;
        }
        loop {
            let next_delta = self.delta.saturating_mul(2);
            if next_delta > self.max_delta {
                self.open_full();
                return true;
            }
            self.delta = next_delta;
            if is_upper {
                let new_beta = self.center.saturating_add(next_delta);
                if new_beta >= NON_MATE_SCORE_BOUND {
                    self.open_full();
                    return true;
                }
                if new_beta > score {
                    self.beta = new_beta;
                    return true;
                }
            } else {
                let new_alpha = self.center.saturating_sub(next_delta);
                if new_alpha <= -NON_MATE_SCORE_BOUND {
                    self.open_full();
                    return true;
                }
                if new_alpha < score {
                    self.alpha = new_alpha;
                    return true;
                }
            }
        }
    }

    /// 探索スコアが現在ウィンドウ外（fail-low / fail-high）なら単一幾何倍拡（`delta *= 2`）で
    /// 該当側境界を拡張し、上限超過または詰み域スコア時は即座に `[-INF, +INF]` へ全開して `true` を返す。
    /// ウィンドウ内に収まった（または該当側が既に `±INF` の）場合は `false` を返す。
    #[inline(always)]
    pub const fn widen_on_fail(&mut self, score: i32) -> bool {
        if score <= self.alpha {
            self.widen_side(score, false)
        } else if score >= self.beta {
            self.widen_side(score, true)
        } else {
            false
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn activation_guards_open_full_window_below_min_depth_disabled_or_in_mate_territory() {
        assert_eq!(
            AspirationWindow::for_iteration(false, 6, 50),
            AspirationWindow::full()
        );
        assert_eq!(
            AspirationWindow::for_iteration(true, 3, 50),
            AspirationWindow::full()
        );
        assert_eq!(
            AspirationWindow::for_iteration(true, 4, NON_MATE_SCORE_BOUND),
            AspirationWindow::full()
        );
        assert_eq!(
            AspirationWindow::for_iteration(true, 4, -NON_MATE_SCORE_BOUND),
            AspirationWindow::full()
        );
        assert_eq!(
            AspirationWindow::with_config(true, 4, 50, 0, 240),
            AspirationWindow::full()
        );
        assert_eq!(
            AspirationWindow::with_config(true, 4, 50, 240, 120),
            AspirationWindow::full()
        );

        let w = AspirationWindow::for_iteration(true, 4, 50);
        assert_eq!(w.alpha(), 50 - ASPIRATION_INIT_DELTA);
        assert_eq!(w.beta(), 50 + ASPIRATION_INIT_DELTA);
    }

    #[test]
    fn in_window_score_completes_without_research() {
        let mut w = AspirationWindow::for_iteration(true, 5, 100);
        assert!(!w.widen_on_fail(100));
        assert!(!w.widen_on_fail(100 - ASPIRATION_INIT_DELTA + 1));
        assert!(!w.widen_on_fail(100 + ASPIRATION_INIT_DELTA - 1));
        assert_eq!(w.alpha(), 100 - ASPIRATION_INIT_DELTA);
        assert_eq!(w.beta(), 100 + ASPIRATION_INIT_DELTA);
    }

    #[test]
    fn geometric_fail_low_widens_one_sided_then_opens_full_beyond_cap() {
        let mut w = AspirationWindow::with_config(true, 4, 50, 120, 240);
        assert_eq!((w.alpha(), w.beta()), (-70, 170));

        // 1st fail-low: 120 -> 240 on lower bound only
        assert!(w.widen_on_fail(-70));
        assert_eq!((w.alpha(), w.beta()), (-190, 170));

        // 2nd fail-low: 240 -> 480 > max(240) => immediate full [-INF, +INF]
        assert!(w.widen_on_fail(-190));
        assert_eq!((w.alpha(), w.beta()), (-INF, INF));

        // Already full window must terminate even on extreme scores
        assert!(!w.widen_on_fail(-INF));
        assert!(!w.widen_on_fail(INF));
    }

    #[test]
    fn geometric_fail_high_widens_one_sided_then_opens_full_beyond_cap() {
        let mut w = AspirationWindow::with_config(true, 5, -20, 120, 240);
        assert_eq!((w.alpha(), w.beta()), (-140, 100));

        // 1st fail-high: 120 -> 240 on upper bound only
        assert!(w.widen_on_fail(100));
        assert_eq!((w.alpha(), w.beta()), (-140, 220));

        // 2nd fail-high: 240 -> 480 > max(240) => immediate full [-INF, +INF]
        assert!(w.widen_on_fail(220));
        assert_eq!((w.alpha(), w.beta()), (-INF, INF));

        assert!(!w.widen_on_fail(INF));
    }

    #[test]
    fn oscillation_never_resets_delta_and_terminates_finitely() {
        let mut w = AspirationWindow::with_config(true, 6, 0, 60, 240);
        assert_eq!((w.alpha(), w.beta()), (-60, 60));

        // Fail-low -> delta 120
        assert!(w.widen_on_fail(-60));
        assert_eq!((w.alpha(), w.beta()), (-120, 60));

        // Fail-high -> delta 240 (NOT reset!)
        assert!(w.widen_on_fail(60));
        assert_eq!((w.alpha(), w.beta()), (-120, 240));

        // Fail-low again -> delta 480 > 240 => full [-INF, +INF]
        assert!(w.widen_on_fail(-120));
        assert_eq!((w.alpha(), w.beta()), (-INF, INF));
        assert!(!w.widen_on_fail(-120));
    }

    #[test]
    fn mate_territory_or_large_fail_soft_jumps_directly_to_full_window() {
        // Mate score on fail-high opens directly to [-INF, +INF]
        let mut w_mate_hi = AspirationWindow::with_config(true, 4, 100, 120, 240);
        assert!(w_mate_hi.widen_on_fail(NON_MATE_SCORE_BOUND));
        assert_eq!((w_mate_hi.alpha(), w_mate_hi.beta()), (-INF, INF));

        // Mate score on fail-low opens directly to [-INF, +INF]
        let mut w_mate_lo = AspirationWindow::with_config(true, 4, -100, 120, 240);
        assert!(w_mate_lo.widen_on_fail(-NON_MATE_SCORE_BOUND));
        assert_eq!((w_mate_lo.alpha(), w_mate_lo.beta()), (-INF, INF));

        // Fail-soft score already beyond center + max_delta skips redundant intermediate bound
        let mut w_soft = AspirationWindow::with_config(true, 4, 0, 120, 240);
        assert!(w_soft.widen_on_fail(300));
        assert_eq!((w_soft.alpha(), w_soft.beta()), (-INF, INF));

        // Fail-soft score already below center - max_delta skips redundant intermediate bound
        let mut w_soft_lo = AspirationWindow::with_config(true, 4, 0, 120, 240);
        assert!(w_soft_lo.widen_on_fail(-300));
        assert_eq!((w_soft_lo.alpha(), w_soft_lo.beta()), (-INF, INF));

        // Initial bound near mate boundary clamps crossing side directly to ±INF
        let mut w_near_mate = AspirationWindow::with_config(true, 4, 27_750, 120, 240);
        assert_eq!(w_near_mate.alpha(), 27_630);
        assert_eq!(w_near_mate.beta(), INF);
        // Mate score inside [27_630, INF] is already exact
        assert!(!w_near_mate.widen_on_fail(27_995));
    }
}
