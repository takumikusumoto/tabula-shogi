use crate::types::Move;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};

/// 未評価または王手中ノードを示す静的評価キャッシュのセンチネル値（16bit 符号付き下端）
pub const NONE_EVAL: i16 = i16::MIN;
/// 6bit ラップアラウンド世代カウンタのマスク（0..=63）
pub const GENERATION_MASK: u8 = 0x3F;
/// 1 キャッシュライン（64B = 4 × 16B）単位のバケットサイズ
pub const TT_BUCKET_SIZE: usize = 4;
/// Number of leading TT slots sampled by `hashfull()` (O(1) permille estimate).
const HASHFULL_SAMPLE_SLOTS: usize = 1000;

const MIN_VALID_EVAL: i32 = (i16::MIN as i32) + 1;
const MAX_VALID_EVAL: i32 = i16::MAX as i32;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum NodeType {
    Exact = 0,
    LowerBound = 1, // ベータカット発生 (score >= beta)
    UpperBound = 2, // 全探索でアルファ更新なし (score <= alpha)
}

impl NodeType {
    #[inline(always)]
    pub fn from_u8(val: u8) -> Self {
        match val {
            1 => NodeType::LowerBound,
            2 => NodeType::UpperBound,
            _ => NodeType::Exact,
        }
    }

    /// TT 内部 2bit 表現（0 は空スロット予約、1..=3 が有効境界）
    #[inline(always)]
    fn to_tt_bits(self) -> u64 {
        match self {
            NodeType::Exact => 1,
            NodeType::LowerBound => 2,
            NodeType::UpperBound => 3,
        }
    }

    #[inline(always)]
    fn from_tt_bits(bits: u64) -> Option<Self> {
        match bits & 0x03 {
            1 => Some(NodeType::Exact),
            2 => Some(NodeType::LowerBound),
            3 => Some(NodeType::UpperBound),
            _ => None,
        }
    }
}

#[inline(always)]
fn encode_score(score: i32) -> u16 {
    score.clamp(MIN_VALID_EVAL, MAX_VALID_EVAL) as i16 as u16
}

#[inline(always)]
fn decode_score(bits: u16) -> i32 {
    i32::from(bits as i16)
}

#[inline(always)]
fn encode_static_eval(static_eval: Option<i32>) -> u16 {
    match static_eval {
        Some(v) => v.clamp(MIN_VALID_EVAL, MAX_VALID_EVAL) as i16 as u16,
        None => NONE_EVAL as u16,
    }
}

#[inline(always)]
fn decode_static_eval(bits: u16) -> Option<i32> {
    let raw = bits as i16;
    if raw == NONE_EVAL {
        None
    } else {
        Some(i32::from(raw))
    }
}

#[inline(always)]
fn unpack_generation(data: u64) -> u8 {
    ((data >> 2) & u64::from(GENERATION_MASK)) as u8
}

#[inline(always)]
fn pack_data(
    node_type: NodeType,
    generation: u8,
    depth: u8,
    score: i32,
    static_eval: Option<i32>,
    move_u16: u16,
) -> u64 {
    node_type.to_tt_bits()
        | (u64::from(generation & GENERATION_MASK) << 2)
        | (u64::from(depth) << 8)
        | (u64::from(encode_score(score)) << 16)
        | (u64::from(encode_static_eval(static_eval)) << 32)
        | (u64::from(move_u16) << 48)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TTEntry {
    pub hash: u64,
    pub depth: u8,
    pub score: i32,
    pub static_eval: Option<i32>,
    pub node_type: NodeType,
    pub generation: u8,
    pub best_move: Option<Move>,
}

/// Lock-free 16B packed entry (64-bit XOR key + 64-bit packed payload)
/// key:  hash ^ data
/// data: [ best_move(16) | static_eval(16) | score(16) | depth(8) | generation(6) | node_type(2) ]
struct AtomicTTEntry {
    key: AtomicU64,
    data: AtomicU64,
}

const _: () = assert!(
    std::mem::size_of::<AtomicTTEntry>() == 16,
    "AtomicTTEntry must be strictly 16 bytes per entry"
);

impl AtomicTTEntry {
    pub fn new() -> Self {
        AtomicTTEntry {
            key: AtomicU64::new(0),
            data: AtomicU64::new(0),
        }
    }
}

impl Default for AtomicTTEntry {
    fn default() -> Self {
        Self::new()
    }
}

pub struct TranspositionTable {
    entries: Vec<AtomicTTEntry>,
    bucket_mask: usize,
    generation: AtomicU8,
}

impl TranspositionTable {
    /// 指定のサイズ(MB)で共有置換表を確保（4 スロット＝64B キャッシュライン単位のバケット構成）
    pub fn new(size_mb: usize) -> Self {
        let entry_size = std::mem::size_of::<AtomicTTEntry>();
        let num_entries = (size_mb * 1024 * 1024) / entry_size;
        // 2の累乗以下の最大サイズ (要求サイズを超えない範囲で最大化、必ず TT_BUCKET_SIZE の倍数)
        let capacity = if num_entries.is_power_of_two() && num_entries >= 1024 {
            num_entries
        } else {
            (num_entries.next_power_of_two() / 2).max(1024)
        };
        let num_buckets = capacity / TT_BUCKET_SIZE;

        let entries = (0..capacity).map(|_| AtomicTTEntry::default()).collect();

        TranspositionTable {
            entries,
            bucket_mask: num_buckets - 1,
            generation: AtomicU8::new(0),
        }
    }

    #[inline(always)]
    fn bucket_base(&self, hash: u64) -> usize {
        ((hash as usize) & self.bucket_mask) * TT_BUCKET_SIZE
    }

    /// 新しいルート探索開始時に世代カウンタを 1 進める（6bit ラップアラウンド: 0..=63）
    #[inline]
    pub fn new_search(&self) -> u8 {
        let prev = self.generation.fetch_add(1, Ordering::Relaxed);
        prev.wrapping_add(1) & GENERATION_MASK
    }

    /// 現在の置換表世代（0..=63）を取得
    #[inline]
    pub fn generation(&self) -> u8 {
        self.generation.load(Ordering::Relaxed) & GENERATION_MASK
    }

    /// O(1) generation-aware permille occupancy estimate (0..=1000) over the first 1,000 TT slots.
    pub fn hashfull(&self) -> u32 {
        let sample = self.entries.len().min(HASHFULL_SAMPLE_SLOTS);
        if sample == 0 {
            return 0;
        }
        let current_gen = self.generation.load(Ordering::Relaxed) & GENERATION_MASK;
        let mut occupied = 0usize;
        for entry in &self.entries[..sample] {
            let data = entry.data.load(Ordering::Relaxed);
            if NodeType::from_tt_bits(data).is_some() && unpack_generation(data) == current_gen {
                occupied += 1;
            }
        }
        ((occupied * 1000) / sample) as u32
    }

    #[inline(always)]
    pub fn probe(&self, hash: u64) -> Option<TTEntry> {
        let base = self.bucket_base(hash);
        for slot in 0..TT_BUCKET_SIZE {
            let entry = &self.entries[base + slot];

            // Lock-free XOR 整合性検証: key = hash ^ data と data の組を検証し、他スレッド混在書き込みを排除
            let key = entry.key.load(Ordering::Acquire);
            let data = entry.data.load(Ordering::Acquire);
            if (key ^ data) != hash {
                continue;
            }

            let Some(node_type) = NodeType::from_tt_bits(data) else {
                continue;
            };
            let generation = unpack_generation(data);
            let depth = ((data >> 8) & 0xFF) as u8;
            let score = decode_score(((data >> 16) & 0xFFFF) as u16);
            let static_eval = decode_static_eval(((data >> 32) & 0xFFFF) as u16);
            let move_u16 = ((data >> 48) & 0xFFFF) as u16;
            let best_move = Move::from_u16(move_u16);

            return Some(TTEntry {
                hash,
                depth,
                score,
                static_eval,
                node_type,
                generation,
                best_move,
            });
        }
        None
    }

    #[inline(always)]
    pub fn store(
        &self,
        hash: u64,
        depth: u8,
        score: i32,
        static_eval: Option<i32>,
        node_type: NodeType,
        best_move: Option<Move>,
    ) {
        let base = self.bucket_base(hash);
        let current_gen = self.generation.load(Ordering::Relaxed) & GENERATION_MASK;

        let mut victim_slot = 0usize;
        let mut victim_value = i32::MAX;
        let mut empty_slot: Option<usize> = None;

        for slot in 0..TT_BUCKET_SIZE {
            let entry = &self.entries[base + slot];
            let existing_key = entry.key.load(Ordering::Relaxed);
            let existing_data = entry.data.load(Ordering::Relaxed);
            let Some(ex_type) = NodeType::from_tt_bits(existing_data) else {
                if empty_slot.is_none() {
                    empty_slot = Some(slot);
                }
                continue;
            };

            let existing_hash = existing_key ^ existing_data;
            let ex_gen = unpack_generation(existing_data);
            let ex_depth = ((existing_data >> 8) & 0xFF) as u8;

            // 同一ハッシュの既存スロットを発見した場合はその場で更新（重複登録を防止）
            if existing_hash == hash {
                let mut effective_move_u16 = best_move.map_or(0, Move::as_u16);
                let mut effective_static_eval = static_eval;
                if effective_move_u16 == 0 {
                    effective_move_u16 = ((existing_data >> 48) & 0xFFFF) as u16;
                }
                if effective_static_eval.is_none() {
                    effective_static_eval =
                        decode_static_eval(((existing_data >> 32) & 0xFFFF) as u16);
                }

                // 同一局面のより深い（または同深さ Exact の）既存エントリは世代を跨いでも浅い探索で劣化させない。
                // 異世代だった場合は世代のみ現在世代へリフレッシュして再利用を保護する。
                let new_priority =
                    u16::from(depth) + if node_type == NodeType::Exact { 2 } else { 0 };
                let ex_priority =
                    u16::from(ex_depth) + if ex_type == NodeType::Exact { 2 } else { 0 };
                if new_priority < ex_priority {
                    if ex_gen != current_gen
                        || (effective_move_u16 != ((existing_data >> 48) & 0xFFFF) as u16)
                        || (effective_static_eval.is_some()
                            && decode_static_eval(((existing_data >> 32) & 0xFFFF) as u16)
                                .is_none())
                    {
                        let refreshed = (existing_data & !(u64::from(GENERATION_MASK) << 2))
                            | (u64::from(current_gen) << 2);
                        let refreshed =
                            if effective_move_u16 != 0 && ((existing_data >> 48) & 0xFFFF) == 0 {
                                (refreshed & 0x0000_FFFF_FFFF_FFFF)
                                    | (u64::from(effective_move_u16) << 48)
                            } else {
                                refreshed
                            };
                        let refreshed = if let Some(ev) = effective_static_eval
                            && decode_static_eval(((existing_data >> 32) & 0xFFFF) as u16).is_none()
                        {
                            (refreshed & !(0xFFFFu64 << 32))
                                | (u64::from(encode_static_eval(Some(ev))) << 32)
                        } else {
                            refreshed
                        };
                        entry.data.store(refreshed, Ordering::Relaxed);
                        entry.key.store(hash ^ refreshed, Ordering::Release);
                    }
                    return;
                }

                let data = pack_data(
                    node_type,
                    current_gen,
                    depth,
                    score,
                    effective_static_eval,
                    effective_move_u16,
                );
                entry.data.store(data, Ordering::Relaxed);
                entry.key.store(hash ^ data, Ordering::Release);
                return;
            }

            // 異ハッシュの置換候補評価: 古い世代を最優先で追い出し、同世代では浅い非 Exact を選ぶ
            let age = i32::from(current_gen.wrapping_sub(ex_gen) & GENERATION_MASK);
            let value =
                i32::from(ex_depth) + if ex_type == NodeType::Exact { 2 } else { 0 } - age * 512;
            if value < victim_value {
                victim_value = value;
                victim_slot = slot;
            }
        }

        let target_slot = empty_slot.unwrap_or(victim_slot);
        let entry = &self.entries[base + target_slot];
        let move_u16 = best_move.map_or(0, Move::as_u16);
        let data = pack_data(node_type, current_gen, depth, score, static_eval, move_u16);

        // data を先に書き込み、XOR 結合した key を Release で公開する
        entry.data.store(data, Ordering::Relaxed);
        entry.key.store(hash ^ data, Ordering::Release);
    }

    pub fn clear(&self) {
        for entry in &self.entries {
            entry.key.store(0, Ordering::Relaxed);
            entry.data.store(0, Ordering::Relaxed);
        }
        self.generation.store(0, Ordering::Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn atomic_tt_entry_is_strictly_16_bytes_and_table_respects_budget() {
        assert_eq!(std::mem::size_of::<AtomicTTEntry>(), 16);
        assert!(std::mem::align_of::<AtomicTTEntry>() <= 16);

        let tt = TranspositionTable::new(1);
        assert!(tt.entries.len().is_power_of_two());
        assert_eq!(tt.entries.len(), (1024 * 1024) / 16);
        assert_eq!(
            tt.entries.len() * std::mem::size_of::<AtomicTTEntry>(),
            1024 * 1024
        );
    }

    #[test]
    fn packed_tt_entry_roundtrips_all_fields_sentinel_and_generation_wrap() {
        let tt = TranspositionTable::new(1);
        assert_eq!(tt.generation(), 0);
        assert!(tt.probe(0).is_none());

        let normal_mv = Move::from_usi("7g7f").unwrap();
        let promo_mv = Move::from_usi("8h2b+").unwrap();
        let drop_mv = Move::from_usi("P*5b").unwrap();

        let cases = [
            (0u64, 0u8, 0i32, None, NodeType::Exact, None),
            (
                0x1234_5678_9ABC_DEF1,
                1,
                28_000,
                Some(-1234),
                NodeType::Exact,
                Some(normal_mv),
            ),
            (
                0x2345_6789_ABCD_EF12,
                127,
                -28_000,
                Some(4567),
                NodeType::LowerBound,
                Some(promo_mv),
            ),
            (
                0x3456_789A_BCDE_F123,
                255,
                30_000,
                Some(0),
                NodeType::UpperBound,
                Some(drop_mv),
            ),
        ];

        for (i, (hash, depth, score, static_eval, node_type, best_move)) in
            cases.into_iter().enumerate()
        {
            if i > 0 {
                let expected_gen = (i as u8) & GENERATION_MASK;
                assert_eq!(tt.new_search(), expected_gen);
            }
            let expected_gen = tt.generation();
            tt.store(hash, depth, score, static_eval, node_type, best_move);
            let entry = tt.probe(hash).expect("stored entry must be found");
            assert_eq!(entry.hash, hash);
            assert_eq!(entry.depth, depth);
            assert_eq!(entry.score, score);
            assert_eq!(entry.static_eval, static_eval);
            assert_eq!(entry.node_type, node_type);
            assert_eq!(entry.generation, expected_gen);
            assert_eq!(entry.best_move, best_move);
        }

        // クランプ境界: Some(i16::MIN) は NONE_EVAL センチネルへ誤変換されず MIN_VALID_EVAL になる
        let clamp_hash = 0xCAFE_BABE_DEAD_BEEF;
        tt.store(
            clamp_hash,
            5,
            i32::MIN,
            Some(i32::from(NONE_EVAL)),
            NodeType::Exact,
            Some(normal_mv),
        );
        let clamped = tt.probe(clamp_hash).unwrap();
        assert_eq!(clamped.score, MIN_VALID_EVAL);
        assert_eq!(clamped.static_eval, Some(MIN_VALID_EVAL));

        // 世代 6bit ラップアラウンド (0..=63 -> 0) と clear() リセット検証
        tt.clear();
        assert_eq!(tt.generation(), 0);
        for step in 1u16..=130 {
            let g = tt.new_search();
            assert_eq!(g, (step as u8) & GENERATION_MASK);
            assert_eq!(tt.generation(), g);
        }
        let wrap_hash = 0x5555_AAAA_3333_CCCC;
        tt.store(wrap_hash, 4, 42, Some(12), NodeType::LowerBound, None);
        assert_eq!(tt.probe(wrap_hash).unwrap().generation, tt.generation());
        tt.clear();
        assert_eq!(tt.generation(), 0);
        assert!(tt.probe(wrap_hash).is_none());
    }

    #[test]
    fn xor_integrity_rejects_corrupted_key_or_data() {
        let tt = TranspositionTable::new(1);
        let hash = 0x9E37_79B9_7F4A_7C15;
        let mv = Move::from_usi("2g2f").unwrap();
        tt.store(hash, 6, 210, Some(180), NodeType::Exact, Some(mv));
        assert!(tt.probe(hash).is_some());

        let idx = tt.bucket_base(hash);
        let orig_data = tt.entries[idx].data.load(Ordering::Relaxed);
        let orig_key = tt.entries[idx].key.load(Ordering::Relaxed);

        // data の 1bit 破損を XOR で検知して排除
        tt.entries[idx]
            .data
            .store(orig_data ^ (1 << 20), Ordering::Relaxed);
        assert!(
            tt.probe(hash).is_none(),
            "probe must reject entry when packed data is torn/corrupted"
        );

        // data 復旧後に key の 1bit 破損を XOR で検知して排除
        tt.entries[idx].data.store(orig_data, Ordering::Relaxed);
        tt.entries[idx]
            .key
            .store(orig_key ^ (1 << 7), Ordering::Relaxed);
        assert!(
            tt.probe(hash).is_none(),
            "probe must reject entry when XOR key is torn/corrupted"
        );

        // 両方復旧すれば再び正常に取得できる
        tt.entries[idx].key.store(orig_key, Ordering::Relaxed);
        let recovered = tt.probe(hash).expect("restored entry must probe cleanly");
        assert_eq!(recovered.score, 210);
        assert_eq!(recovered.static_eval, Some(180));
        assert_eq!(recovered.best_move, Some(mv));
    }

    #[test]
    fn hashfull_samples_first_1000_slots_generation_aware() {
        let tt = TranspositionTable::new(1);
        assert_eq!(tt.hashfull(), 0);

        let mv = Move::from_usi("7g7f").unwrap();
        // Directly populate 100 entries in the first 1000 slots at gen 0, and 50 entries beyond slot 1000.
        let data_g0 = pack_data(NodeType::Exact, 0, 4, 10, Some(5), mv.as_u16());
        for i in 0..100usize {
            let hash = 0x1000_0000_u64 + i as u64;
            tt.entries[i].data.store(data_g0, Ordering::Relaxed);
            tt.entries[i].key.store(hash ^ data_g0, Ordering::Relaxed);
        }
        for i in 1000..1050usize {
            let hash = 0x2000_0000_u64 + i as u64;
            tt.entries[i].data.store(data_g0, Ordering::Relaxed);
            tt.entries[i].key.store(hash ^ data_g0, Ordering::Relaxed);
        }
        // Only the first 1000 slots are sampled -> 100 / 1000 = 100 permille.
        assert_eq!(tt.hashfull(), 100);

        // Advancing generation excludes stale gen-0 entries.
        assert_eq!(tt.new_search(), 1);
        assert_eq!(tt.hashfull(), 0);

        // Populate all 1000 sampled slots with gen 1 -> capped at 1000 permille.
        let data_g1 = pack_data(NodeType::LowerBound, 1, 5, -20, None, mv.as_u16());
        for i in 0..1000usize {
            let hash = 0x3000_0000_u64 + i as u64;
            tt.entries[i].data.store(data_g1, Ordering::Relaxed);
            tt.entries[i].key.store(hash ^ data_g1, Ordering::Relaxed);
        }
        assert_eq!(tt.hashfull(), 1000);

        // clear() resets occupancy and generation to 0.
        tt.clear();
        assert_eq!(tt.hashfull(), 0);
    }
}
