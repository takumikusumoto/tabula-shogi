use crate::types::Color;
use std::time::{Duration, Instant};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TimeControl {
    pub btime: Option<u64>,
    pub wtime: Option<u64>,
    pub byoyomi: Option<u64>,
    pub binc: Option<u64>,
    pub winc: Option<u64>,
    pub nodes: Option<u64>,
    pub depth: Option<u8>,
    pub infinite: bool,
}

impl TimeControl {
    #[inline]
    pub(crate) fn has_clock(&self) -> bool {
        self.btime.is_some() || self.wtime.is_some() || self.byoyomi.is_some()
    }

    #[inline]
    pub(crate) fn has_search_limit(&self) -> bool {
        self.nodes.is_some() || self.depth.is_some()
    }
}

pub struct TimeManager {
    start_time: Instant,
    target_duration: Duration,
    hard_limit: Duration,
    is_infinite: bool,
}

const DEFAULT_AVAILABLE_MS: u64 = 2000;
const SAFETY_MARGIN_RATIO: u64 = 15;
const MIN_SAFETY_MARGIN_MS: u64 = 20;
const MAX_SAFETY_MARGIN_MS: u64 = 150;
const MIN_USABLE_MS: u64 = 10;
const TIME_DIVISOR_BYOYOMI: u64 = 30;
const TIME_DIVISOR_NORMAL: u64 = 35;
const MAX_ALLOC_RATIO: u64 = 3;

const DFPN_BASE_MAX_MS: u64 = 50;
pub(crate) const DFPN_BASE_MAX_NODES: u32 = 50_000;
/// Minimum target move duration before root df-pn may expand beyond the tight STC ceiling.
/// Keeps STC (`10s + 0.1s` -> ~385 ms), 1s byoyomi (~934 ms), and 2s byoyomi (~1867 ms) tight,
/// while enabling expansion for 3s–10s byoyomi and ample LTC clocks (`60s + 0.6s` -> ~2314 ms).
const DFPN_EXPAND_MIN_TARGET_MS: u64 = 2_000;
const DFPN_EXPAND_MAX_MS: u64 = 500;
const DFPN_EXPAND_MAX_NODES: u32 = 1_000_000;
const DFPN_EXPAND_NODES_PER_MS: u64 = 2_000;

/// Dynamic time and node budget for root-only df-pn mate pre-search.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DfpnBudget {
    pub deadline: Option<Instant>,
    pub max_nodes: u32,
}

impl TimeManager {
    pub fn new(tc: &TimeControl, us: Color) -> Self {
        let start_time = Instant::now();

        if tc.infinite || (tc.has_search_limit() && !tc.has_clock()) {
            return TimeManager {
                start_time,
                target_duration: Duration::from_secs(3600),
                hard_limit: Duration::from_secs(3600),
                is_infinite: true,
            };
        }

        let (remaining_time, inc) = match us {
            Color::Black => (tc.btime, tc.binc.unwrap_or(0)),
            Color::White => (tc.wtime, tc.winc.unwrap_or(0)),
        };

        // この手で利用可能な最大時間 (フィッシャー制の加算は着手後に付与されるため、着手前上限は残り時間のみ)
        // 設計レビュー 9.3: 利用可能時間より長い時間を割り当てて時間切れ負けするバグを防止
        let available_ms = if let Some(byo) = tc.byoyomi {
            if byo > 0 {
                byo
            } else if let Some(rem) = remaining_time {
                rem
            } else {
                DEFAULT_AVAILABLE_MS
            }
        } else if let Some(rem) = remaining_time {
            rem
        } else {
            DEFAULT_AVAILABLE_MS
        };

        // 通信バッファ・安全マージン (最小20ms, 最大150ms)
        let safety_margin =
            (available_ms / SAFETY_MARGIN_RATIO).clamp(MIN_SAFETY_MARGIN_MS, MAX_SAFETY_MARGIN_MS);
        let usable_ms = available_ms
            .saturating_sub(safety_margin)
            .max(MIN_USABLE_MS);

        let target_ms = if let Some(byo) = tc.byoyomi {
            if byo > 0 {
                // 秒読み重視: 安全マージンを引いた秒読み時間
                byo.saturating_sub(safety_margin).max(MIN_USABLE_MS)
            } else if let Some(rem) = remaining_time {
                // 持ち時間制: 残り時間の1/30 + 加算
                ((rem / TIME_DIVISOR_BYOYOMI) + inc)
                    .min(usable_ms)
                    .max(MIN_USABLE_MS)
            } else {
                usable_ms.min(DEFAULT_AVAILABLE_MS)
            }
        } else if let Some(rem) = remaining_time {
            // 秒読みなしの持ち時間制
            let mut alloc = (rem / TIME_DIVISOR_NORMAL) + inc;
            if alloc > rem / MAX_ALLOC_RATIO {
                alloc = rem / MAX_ALLOC_RATIO;
            }
            alloc.min(usable_ms).max(MIN_USABLE_MS)
        } else {
            usable_ms.min(DEFAULT_AVAILABLE_MS)
        };

        // ハードリミット: どんなに延長しても利用可能時間 (usable_ms) を超えない
        let hard_ms = (target_ms * 2).clamp(target_ms, usable_ms);

        let target_duration = Duration::from_millis(target_ms);
        let hard_limit = Duration::from_millis(hard_ms);

        TimeManager {
            start_time,
            target_duration,
            hard_limit,
            is_infinite: false,
        }
    }

    /// 反復深化で「次の深さの探索を開始すべきか」の判定
    #[inline(always)]
    pub fn should_continue_deepening(&self) -> bool {
        if self.is_infinite {
            return true;
        }
        self.start_time.elapsed() < self.target_duration
    }

    /// 探索ノード内で「直ちに探索を打ち切るべきか（ハードリミット）」の判定
    #[inline(always)]
    pub fn is_time_up(&self) -> bool {
        if self.is_infinite {
            return false;
        }
        self.start_time.elapsed() >= self.hard_limit
    }

    /// 事前詰み探索 (df-pn precheck) に割り当てる保守的ハード締切（上限 50ms）
    /// 無制限探索では `None`（ノード上限のみ）、時間制限探索では残り予算のごく一部（上限 50ms）に制限する。
    #[inline]
    pub fn dfpn_deadline(&self) -> Option<Instant> {
        self.dfpn_budget(false).deadline
    }

    /// 事前詰み探索 (root df-pn precheck) の動的予算（締切とノード上限）を返す。
    ///
    /// - 無制限・固定深さ・ノード制限探索: `deadline = None`, `max_nodes = 50_000`（呼び出し側で上書き可）
    /// - 短時間対局（STC `10s + 0.1s`、秒読み `< 3s` など `target_duration < 2000ms`）または
    ///   `king_danger == false`: 従来どおり `<= 50 ms` / `<= 50,000` ノードに厳格制限する
    /// - 長秒読み（`3s–10s`）または十分な LTC 持ち時間（`target_duration >= 2000ms`）かつ
    ///   `king_danger == true`: `target_duration / 8` かつ `hard_limit / 4` の範囲内で
    ///   最大 `500 ms` / `1,000,000` ノードまで段階的に拡張する
    #[inline]
    pub fn dfpn_budget(&self, king_danger: bool) -> DfpnBudget {
        if self.is_infinite {
            return DfpnBudget {
                deadline: None,
                max_nodes: DFPN_BASE_MAX_NODES,
            };
        }
        let raw_budget = (self.target_duration / 8).min(self.hard_limit / 4);
        let allow_expand =
            king_danger && self.target_duration >= Duration::from_millis(DFPN_EXPAND_MIN_TARGET_MS);
        let max_ms = if allow_expand {
            DFPN_EXPAND_MAX_MS
        } else {
            DFPN_BASE_MAX_MS
        };
        let budget = raw_budget.min(Duration::from_millis(max_ms));
        let max_nodes = if allow_expand {
            let scaled = (budget.as_millis() as u64).saturating_mul(DFPN_EXPAND_NODES_PER_MS);
            scaled.clamp(
                u64::from(DFPN_BASE_MAX_NODES),
                u64::from(DFPN_EXPAND_MAX_NODES),
            ) as u32
        } else {
            DFPN_BASE_MAX_NODES
        };
        DfpnBudget {
            deadline: Some(self.start_time + budget),
            max_nodes,
        }
    }

    pub fn elapsed_ms(&self) -> u64 {
        self.start_time.elapsed().as_millis() as u64
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fischer_hard_limit_never_exceeds_remaining_time_and_bounds_dfpn_budget() {
        // 加算が大きく残り時間が少ない場合でも、着色前上限は残り時間 rem のみで算出しハードリミットが rem を超えない
        let tc_low = TimeControl {
            btime: Some(100),
            wtime: Some(5_000),
            binc: Some(500),
            winc: Some(500),
            ..Default::default()
        };
        let tm_low = TimeManager::new(&tc_low, Color::Black);
        assert!(
            tm_low.hard_limit <= Duration::from_millis(80),
            "hard_limit {:?} must stay strictly below remaining 100ms with safety margin",
            tm_low.hard_limit
        );
        let dfpn_budget_low = tm_low
            .dfpn_deadline()
            .expect("timed search must set dfpn deadline")
            .saturating_duration_since(tm_low.start_time);
        assert!(dfpn_budget_low <= tm_low.hard_limit / 4);
        assert!(dfpn_budget_low <= Duration::from_millis(50));

        // 長めの持ち時間でも dfpn_precheck 予算は最大 50ms にキャップされる
        let tc_ltc = TimeControl {
            btime: Some(60_000),
            wtime: Some(60_000),
            binc: Some(600),
            winc: Some(600),
            ..Default::default()
        };
        let tm_ltc = TimeManager::new(&tc_ltc, Color::Black);
        let dfpn_budget_ltc = tm_ltc
            .dfpn_deadline()
            .expect("timed search must set dfpn deadline")
            .saturating_duration_since(tm_ltc.start_time);
        assert_eq!(dfpn_budget_ltc, Duration::from_millis(50));

        // 無制限・固定深さ・ノード制限探索では dfpn_deadline は None
        let tc_depth = TimeControl {
            depth: Some(6),
            ..Default::default()
        };
        assert!(
            TimeManager::new(&tc_depth, Color::Black)
                .dfpn_deadline()
                .is_none()
        );
    }

    #[test]
    fn nodes_or_depth_without_clock_suppresses_default_timeout() {
        let tc_nodes = TimeControl {
            nodes: Some(10_000),
            ..Default::default()
        };
        let tm_nodes = TimeManager::new(&tc_nodes, Color::Black);
        assert!(tm_nodes.is_infinite);
        assert!(tm_nodes.should_continue_deepening());
        assert!(!tm_nodes.is_time_up());

        let tc_depth = TimeControl {
            depth: Some(6),
            ..Default::default()
        };
        let tm_depth = TimeManager::new(&tc_depth, Color::White);
        assert!(tm_depth.is_infinite);
        assert!(tm_depth.should_continue_deepening());
        assert!(!tm_depth.is_time_up());

        let tc_both = TimeControl {
            nodes: Some(50_000),
            depth: Some(4),
            ..Default::default()
        };
        let tm_both = TimeManager::new(&tc_both, Color::Black);
        assert!(tm_both.is_infinite);
    }

    #[test]
    fn clock_with_nodes_or_depth_enforces_time_budget() {
        let tc_btime = TimeControl {
            btime: Some(5_000),
            nodes: Some(100_000),
            ..Default::default()
        };
        assert!(!TimeManager::new(&tc_btime, Color::Black).is_infinite);

        let tc_wtime = TimeControl {
            wtime: Some(5_000),
            depth: Some(6),
            ..Default::default()
        };
        assert!(!TimeManager::new(&tc_wtime, Color::White).is_infinite);

        let tc_byoyomi = TimeControl {
            byoyomi: Some(1_000),
            depth: Some(8),
            ..Default::default()
        };
        assert!(!TimeManager::new(&tc_byoyomi, Color::Black).is_infinite);

        // Plain `go` without any arguments preserves the 2-second fallback
        assert!(!TimeManager::new(&TimeControl::default(), Color::Black).is_infinite);
    }

    #[test]
    fn dfpn_budget_keeps_stc_tight_and_expands_for_long_byoyomi_and_ltc_with_king_danger() {
        let budget_ms = |tm: &TimeManager, king_danger: bool| -> (u64, u32) {
            let b = tm.dfpn_budget(king_danger);
            let ms = b
                .deadline
                .expect("timed search must set deadline")
                .saturating_duration_since(tm.start_time)
                .as_millis() as u64;
            (ms, b.max_nodes)
        };

        // STC 10s + 0.1s: strictly <= 50 ms / <= 50k nodes even with king_danger
        let tm_stc = TimeManager::new(
            &TimeControl {
                btime: Some(10_000),
                wtime: Some(10_000),
                binc: Some(100),
                winc: Some(100),
                ..Default::default()
            },
            Color::Black,
        );
        let (stc_ms, stc_nodes) = budget_ms(&tm_stc, true);
        assert!(stc_ms <= 50, "STC budget {stc_ms} ms must stay <= 50 ms");
        assert!(stc_nodes <= 50_000);

        // 1s byoyomi: stays tight even with king_danger
        let tm_byo1 = TimeManager::new(
            &TimeControl {
                byoyomi: Some(1_000),
                ..Default::default()
            },
            Color::Black,
        );
        let (byo1_ms, byo1_nodes) = budget_ms(&tm_byo1, true);
        assert!(byo1_ms <= 50);
        assert_eq!(byo1_nodes, 50_000);

        // 3s byoyomi: expands only when king_danger is true
        let tm_byo3 = TimeManager::new(
            &TimeControl {
                byoyomi: Some(3_000),
                ..Default::default()
            },
            Color::Black,
        );
        let (byo3_quiet_ms, byo3_quiet_nodes) = budget_ms(&tm_byo3, false);
        assert_eq!(byo3_quiet_ms, 50);
        assert_eq!(byo3_quiet_nodes, 50_000);
        let (byo3_danger_ms, byo3_danger_nodes) = budget_ms(&tm_byo3, true);
        assert!(
            (300..=500).contains(&byo3_danger_ms),
            "3s byoyomi danger budget {byo3_danger_ms} ms should be in 300..=500 ms"
        );
        assert!(
            (300_000..=1_000_000).contains(&byo3_danger_nodes),
            "3s byoyomi danger nodes {byo3_danger_nodes} should be in 300k..=1M"
        );

        // 10s byoyomi: capped at 500 ms / 1,000,000 nodes
        let tm_byo10 = TimeManager::new(
            &TimeControl {
                byoyomi: Some(10_000),
                ..Default::default()
            },
            Color::Black,
        );
        let (byo10_ms, byo10_nodes) = budget_ms(&tm_byo10, true);
        assert_eq!(byo10_ms, 500);
        assert_eq!(byo10_nodes, 1_000_000);

        // LTC 60s + 0.6s: expands when king_danger is true, respects target/8 and <= 500 ms
        let tm_ltc = TimeManager::new(
            &TimeControl {
                btime: Some(60_000),
                wtime: Some(60_000),
                binc: Some(600),
                winc: Some(600),
                ..Default::default()
            },
            Color::Black,
        );
        let (ltc_quiet_ms, ltc_quiet_nodes) = budget_ms(&tm_ltc, false);
        assert_eq!(ltc_quiet_ms, 50);
        assert_eq!(ltc_quiet_nodes, 50_000);
        let (ltc_danger_ms, ltc_danger_nodes) = budget_ms(&tm_ltc, true);
        assert!(
            (250..=500).contains(&ltc_danger_ms),
            "LTC danger budget {ltc_danger_ms} ms should expand safely"
        );
        assert!(ltc_danger_ms <= (tm_ltc.target_duration / 8).as_millis() as u64);
        assert!(
            (300_000..=1_000_000).contains(&ltc_danger_nodes),
            "LTC danger nodes {ltc_danger_nodes} should be in 300k..=1M"
        );

        // Infinite search returns None deadline
        let tm_inf = TimeManager::new(
            &TimeControl {
                infinite: true,
                ..Default::default()
            },
            Color::Black,
        );
        let inf_b = tm_inf.dfpn_budget(true);
        assert!(inf_b.deadline.is_none());
        assert_eq!(inf_b.max_nodes, 50_000);
    }
}
