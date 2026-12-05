use super::ordering::HISTORY_MAX;

/// LMR 事前計算テーブルの最大深さ軸 (`0..64`、上限超過は `63` へクランプ)
pub const LMR_MAX_DEPTH: usize = 64;
/// LMR 事前計算テーブルの最大着手順位軸 (`0..128`、将棋の広い分岐幅に対応し上限超過は `127` へクランプ)
pub const LMR_MAX_MOVES: usize = 128;
/// LMR を適用開始する最小探索深さ
pub const LMR_MIN_DEPTH: u8 = 3;
/// LMR を適用開始する最小合法着手順位（1 = PV 手、2 = 次点手は削減しない）
pub const LMR_MIN_MOVE_NUM: usize = 3;
/// 対数 LMR テーブルの基本オフセット・除数（評価スケール非依存の普遍係数）
pub const LMR_BASE_OFFSET: f64 = 0.75;
pub const LMR_LOG_DIVISOR: f64 = 2.25;
/// `#16` で `[-HISTORY_MAX, +HISTORY_MAX]` に正規化済みの History スコアに対する単一線形除数（`HISTORY_MAX / 4`）
pub const LMR_HISTORY_DIVISOR: i32 = HISTORY_MAX / 4;

/// コンパイル時テーブル生成専用の自然対数 (`x >= 1.0`, 絶対誤差 `< 1e-13`)
const fn const_ln(mut x: f64) -> f64 {
    if x <= 1.0 {
        return 0.0;
    }
    let mut exp = 0u32;
    while x >= 2.0 {
        x *= 0.5;
        exp += 1;
    }
    // x ∈ [1.0, 2.0) -> y = (x - 1) / (x + 1) ∈ [0.0, 1/3)
    // ln(x) = 2 * sum_{k=0..=12} y^(2k+1) / (2k+1)
    let y = (x - 1.0) / (x + 1.0);
    let y2 = y * y;
    let mut term = y;
    let mut sum = y;
    let mut k = 1u32;
    while k <= 12 {
        term *= y2;
        sum += term / ((2 * k + 1) as f64);
        k += 1;
    }
    2.0 * sum + (exp as f64) * std::f64::consts::LN_2
}

const fn build_lmr_table() -> [[u8; LMR_MAX_MOVES]; LMR_MAX_DEPTH] {
    let mut table = [[0u8; LMR_MAX_MOVES]; LMR_MAX_DEPTH];
    let mut d = 1usize;
    while d < LMR_MAX_DEPTH {
        let ln_d = const_ln(d as f64);
        let mut m = 1usize;
        while m < LMR_MAX_MOVES {
            let ln_m = const_ln(m as f64);
            let raw = LMR_BASE_OFFSET + (ln_d * ln_m) / LMR_LOG_DIVISOR;
            table[d][m] = if raw <= 0.0 {
                0
            } else if raw >= u8::MAX as f64 {
                u8::MAX
            } else {
                raw as u8
            };
            m += 1;
        }
        d += 1;
    }
    table
}

/// 深さ × 着手順位の対数 LMR 基本削減テーブル（コンパイル時生成・スタック消費 0 B・8 KiB）
static LMR_TABLE: [[u8; LMR_MAX_MOVES]; LMR_MAX_DEPTH] = build_lmr_table();

/// 静的 LMR テーブルの占有バイト数（メモリ予算テスト計測用）
#[cfg(test)]
pub(crate) const fn lmr_table_bytes() -> usize {
    std::mem::size_of::<[[u8; LMR_MAX_MOVES]; LMR_MAX_DEPTH]>()
}

/// 対数 LMR テーブルから基本削減量を取得（上限超過インデックスを安全にクランプ）
#[inline(always)]
pub fn lmr_base_reduction(depth: u8, move_num: usize) -> u8 {
    let d = (depth as usize).min(LMR_MAX_DEPTH - 1);
    let m = move_num.min(LMR_MAX_MOVES - 1);
    LMR_TABLE[d][m]
}

/// 普遍 4 調整項を含む LMR 削減量計算の入力
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LmrInput {
    pub depth: u8,
    pub move_num: usize,
    pub new_depth: u8,
    pub is_pv: bool,
    pub gives_check: bool,
    pub is_killer_or_counter: bool,
    pub history_score: i16,
}

/// 対数基本削減量＋普遍 4 調整項（`is_pv`・`gives_check`・Killer/Countermove・単一線形 History）を合算し、
/// `0..=(new_depth.saturating_sub(1))` に厳密クランプした削減量を返す。
///
/// `new_depth >= 1` のとき `reduced_depth = new_depth - r` は常に `1..=new_depth` に収まり、
/// qsearch 直行（`reduced_depth == 0`）や誤延長（`reduced_depth > new_depth`）を構造的に防止する。
#[inline(always)]
pub fn lmr_reduction(input: LmrInput) -> u8 {
    let max_reduction = i32::from(input.new_depth.saturating_sub(1));
    if max_reduction == 0 {
        return 0;
    }

    let mut r = i32::from(lmr_base_reduction(input.depth, input.move_num));
    if input.is_pv {
        r -= 1;
    }
    if input.gives_check {
        r -= 1;
    }
    if input.is_killer_or_counter {
        r -= 1;
    }
    r -= i32::from(input.history_score) / LMR_HISTORY_DIVISOR;

    r.clamp(0, max_reduction) as u8
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lmr_table_matches_std_f64_ln_and_is_monotone_non_decreasing() {
        assert_eq!(lmr_table_bytes(), LMR_MAX_DEPTH * LMR_MAX_MOVES);

        for d in 0..LMR_MAX_DEPTH {
            for m in 0..LMR_MAX_MOVES {
                let actual = lmr_base_reduction(d as u8, m);
                let expected = if d == 0 || m == 0 {
                    0
                } else {
                    (LMR_BASE_OFFSET + (d as f64).ln() * (m as f64).ln() / LMR_LOG_DIVISOR) as u8
                };
                assert_eq!(
                    actual, expected,
                    "const_ln LMR table mismatch at depth={d}, move_num={m}"
                );
                if d > 0 {
                    assert!(
                        actual >= lmr_base_reduction((d - 1) as u8, m),
                        "LMR table must be monotone non-decreasing in depth at d={d}, m={m}"
                    );
                }
                if m > 0 {
                    assert!(
                        actual >= lmr_base_reduction(d as u8, m - 1),
                        "LMR table must be monotone non-decreasing in move_num at d={d}, m={m}"
                    );
                }
            }
        }

        // 上限超過インデックスは最大エントリへ安全にクランプされる
        let max_entry = lmr_base_reduction((LMR_MAX_DEPTH - 1) as u8, LMR_MAX_MOVES - 1);
        assert!(max_entry >= 4);
        assert_eq!(lmr_base_reduction(u8::MAX, usize::MAX), max_entry);
        assert_eq!(
            lmr_base_reduction(100, 10),
            lmr_base_reduction((LMR_MAX_DEPTH - 1) as u8, 10)
        );
        assert_eq!(
            lmr_base_reduction(10, 500),
            lmr_base_reduction(10, LMR_MAX_MOVES - 1)
        );
    }

    #[test]
    fn lmr_reduction_clamps_strictly_to_safe_bounds() {
        // new_depth == 0 / 1 では削減量 0（qsearch 直行やアンダーフローなし）
        for new_depth in [0u8, 1u8] {
            let r = lmr_reduction(LmrInput {
                depth: 12,
                move_num: 64,
                new_depth,
                is_pv: false,
                gives_check: false,
                is_killer_or_counter: false,
                history_score: -(HISTORY_MAX as i16),
            });
            assert_eq!(r, 0, "new_depth={new_depth} must never reduce");
        }

        // 極端な悪履歴でも reduced_depth >= 1 を常に維持
        for new_depth in 2u8..=20 {
            let r = lmr_reduction(LmrInput {
                depth: 63,
                move_num: 127,
                new_depth,
                is_pv: false,
                gives_check: false,
                is_killer_or_counter: false,
                history_score: i16::MIN,
            });
            assert!(
                r < new_depth,
                "reduction {r} must be < new_depth ({new_depth}) so reduced_depth >= 1"
            );
            let reduced_depth = new_depth - r;
            assert!((1..=new_depth).contains(&reduced_depth));
        }

        // 極端な好履歴 + 全軽減フラグでも r >= 0（誤延長なし）
        for new_depth in 1u8..=20 {
            let r = lmr_reduction(LmrInput {
                depth: 3,
                move_num: 3,
                new_depth,
                is_pv: true,
                gives_check: true,
                is_killer_or_counter: true,
                history_score: i16::MAX,
            });
            assert_eq!(r, 0, "reduction must clamp at 0 and never extend");
        }
    }

    #[test]
    fn lmr_reduction_applies_all_four_universal_adjustments_independently() {
        // base(depth=10, move_num=16) = floor(0.75 + ln(10)*ln(16)/2.25) = 3, new_depth=9 (max_r=8)
        let neutral = LmrInput {
            depth: 10,
            move_num: 16,
            new_depth: 9,
            is_pv: false,
            gives_check: false,
            is_killer_or_counter: false,
            history_score: 0,
        };
        let base_r = lmr_reduction(neutral);
        assert_eq!(base_r, 3);

        // 1. is_pv: -1
        assert_eq!(
            lmr_reduction(LmrInput {
                is_pv: true,
                ..neutral
            }),
            base_r - 1
        );

        // 2. gives_check: -1
        assert_eq!(
            lmr_reduction(LmrInput {
                gives_check: true,
                ..neutral
            }),
            base_r - 1
        );

        // 3. killer / countermove: -1
        assert_eq!(
            lmr_reduction(LmrInput {
                is_killer_or_counter: true,
                ..neutral
            }),
            base_r - 1
        );

        // 4. 単一線形 History 項: 好履歴で軽減、悪履歴で強化、絶対値 < divisor では 0
        assert_eq!(
            lmr_reduction(LmrInput {
                history_score: (LMR_HISTORY_DIVISOR - 1) as i16,
                ..neutral
            }),
            base_r
        );
        assert_eq!(
            lmr_reduction(LmrInput {
                history_score: LMR_HISTORY_DIVISOR as i16,
                ..neutral
            }),
            base_r - 1
        );
        assert_eq!(
            lmr_reduction(LmrInput {
                history_score: (2 * LMR_HISTORY_DIVISOR) as i16,
                ..neutral
            }),
            base_r - 2
        );
        assert_eq!(
            lmr_reduction(LmrInput {
                history_score: -(LMR_HISTORY_DIVISOR as i16),
                ..neutral
            }),
            base_r + 1
        );
        assert_eq!(
            lmr_reduction(LmrInput {
                history_score: -(2 * LMR_HISTORY_DIVISOR) as i16,
                ..neutral
            }),
            base_r + 2
        );

        // 複合調整: PV + 王手 + Killer/Countermove は合計 -3 で 0 に着地
        assert_eq!(
            lmr_reduction(LmrInput {
                is_pv: true,
                gives_check: true,
                is_killer_or_counter: true,
                ..neutral
            }),
            0
        );
    }
}
