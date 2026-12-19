use super::game::{GameRecord, SimpleRng};
use crate::board::Position;
use crate::types::{Color, Move};
use std::collections::VecDeque;
use std::fs::{File, OpenOptions};
use std::io::{self, BufRead, BufReader, ErrorKind, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

/// Returns `true` when `mv` is a capture or promotion on `pos` (non-quiet tactical move).
#[inline]
pub fn is_tactical_move(pos: &Position, mv: Move) -> bool {
    mv.is_promote() || (!mv.is_drop() && pos.board[mv.to().index()].is_some())
}

/// Returns `true` when `entry` is a valid, non-check, non-tactical position suitable as a
/// Deep Relabeling input candidate (score is intentionally unchecked because Deep Relabeling
/// replaces the score with a Champion search and applies the `|score| <= max_abs_eval_cp` gate).
pub fn is_relabel_candidate_quiet(entry: &DatasetEntry) -> bool {
    let Ok(pos) = Position::from_sfen(&entry.sfen) else {
        return false;
    };
    if pos.is_in_check(pos.side_to_move) || pos.is_in_check(pos.side_to_move.opposite()) {
        return false;
    }
    if let Some(mv) = Move::from_usi(&entry.move_usi)
        && is_tactical_move(&pos, mv)
    {
        return false;
    }
    true
}

/// Returns `true` when `entry` passes quiet and score hygiene filters for NNUE/HalfKP training:
/// - `|score| <= max_abs_eval_cp` (excludes mate scores and decisive blown-out positions)
/// - `sfen` parses as a valid `Position` with neither king in check
/// - if `move_usi` parses as a USI move, it is quiet (neither capture nor promotion)
pub fn is_hygienic_quiet_entry(entry: &DatasetEntry, max_abs_eval_cp: i32) -> bool {
    let eval_limit = max_abs_eval_cp.max(0);
    if entry.score.saturating_abs() > eval_limit {
        return false;
    }
    is_relabel_candidate_quiet(entry)
}

#[derive(Debug, Clone, PartialEq)]
pub struct DatasetEntry {
    pub sfen: String,
    pub score: i32,
    pub result: f32, // 1.0: 手番側勝利, 0.5: 引分, 0.0: 手番側敗北
    pub move_usi: String,
}

pub struct DatasetHandler;

impl DatasetHandler {
    /// 1対局の記録から学習用レコード群を抽出
    /// (序盤のランダム手はノイズを避けるため除外し、探索が行われた局面のみを抽出)
    pub fn extract_entries(game: &GameRecord, min_ply: usize) -> Vec<DatasetEntry> {
        Self::extract_entries_checked(game, min_ply).unwrap_or_default()
    }

    /// `GameRecord` の構造整合性を確認してから学習用レコード群を抽出する。
    ///
    /// `GameResult` は通常引分と最大手数引分を型で区別しており、どちらも 0.5 として
    /// 保持する。一方、破損した記録（手数とレコード数の不一致）は引分に読み替えず拒否する。
    pub fn extract_entries_checked(
        game: &GameRecord,
        min_ply: usize,
    ) -> Result<Vec<DatasetEntry>, String> {
        if game.total_plies != game.plies.len() {
            return Err(format!(
                "Invalid game record {}: total_plies={} but ply records={}",
                game.game_id,
                game.total_plies,
                game.plies.len()
            ));
        }

        if game.plies.windows(2).any(|pair| pair[0].ply >= pair[1].ply) {
            return Err(format!(
                "Invalid game record {}: ply numbers are not strictly increasing",
                game.game_id
            ));
        }

        let mut entries = Vec::with_capacity(game.plies.len());
        let game_score_black = game.result.score_black();

        for ply_rec in &game.plies {
            if ply_rec.ply < min_ply {
                continue;
            }

            // 手番視点での対局結果 (1.0 = 勝ち, 0.0 = 負け, 0.5 = 引分)
            let result_for_turn = match ply_rec.side_to_move {
                Color::Black => game_score_black,
                Color::White => 1.0 - game_score_black,
            };

            entries.push(DatasetEntry {
                sfen: ply_rec.sfen.clone(),
                score: ply_rec.score,
                result: result_for_turn,
                move_usi: ply_rec.mv.to_usi(),
            });
        }

        Ok(entries)
    }

    /// TSV形式の1行にシリアライズ
    pub fn format_entry(entry: &DatasetEntry) -> String {
        format!(
            "{}\t{}\t{:.1}\t{}\n",
            entry.sfen, entry.score, entry.result, entry.move_usi
        )
    }

    /// TSV形式の1行からパース
    pub fn parse_entry(line: &str) -> Option<DatasetEntry> {
        let parts: Vec<&str> = line.trim().split('\t').collect();
        if parts.len() < 4 {
            return None;
        }

        let sfen = parts[0].to_string();
        let score = parts[1].parse::<i32>().ok()?;
        let result = parts[2].parse::<f32>().ok()?;
        let move_usi = parts[3].to_string();

        Some(DatasetEntry {
            sfen,
            score,
            result,
            move_usi,
        })
    }

    /// データセットファイルへ追記保存
    pub fn append_to_file(path: &str, entries: &[DatasetEntry]) -> io::Result<()> {
        if let Some(parent) = Path::new(path).parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        let mut file = OpenOptions::new().create(true).append(true).open(path)?;

        for entry in entries {
            file.write_all(Self::format_entry(entry).as_bytes())?;
        }
        file.flush()?;
        Ok(())
    }

    /// データセットファイルから全件読み込み
    pub fn load_from_file(path: &str) -> io::Result<Vec<DatasetEntry>> {
        let file = File::open(path)?;
        let reader = BufReader::new(file);
        let mut entries = Vec::new();

        for line in reader.lines() {
            let l = line?;
            if let Some(entry) = Self::parse_entry(&l) {
                entries.push(entry);
            }
        }

        Ok(entries)
    }

    /// データセットから最新世代および過去履歴をバランスよくサンプリングして読み込み
    /// - total_sample: 抽出する総局面数 (例: 100,000)
    /// - recent_ratio: 最新局面の比率 (例: 0.5 = 50% 最新, 50% 過去)
    /// - メモリ使用量は sample_size に制限され、ファイル全体の巨大アロケーションを防止
    pub fn load_sampled(
        path: &str,
        total_sample: usize,
        recent_ratio: f64,
        seed: u64,
    ) -> io::Result<Vec<DatasetEntry>> {
        let mut result = Self::load_sampled_unshuffled(path, total_sample, recent_ratio, seed)?;
        shuffle_slice(&mut result, seed);
        Ok(result)
    }

    /// 深読みプールを優先してサンプリングするデータローダー（既存ファイルの読込障害は fail-closed）
    /// - main_path: 通常の自己対局データ（loop_dataset.tsv）
    /// - deep_path: 永続化された深読み再評価データ（deep_dataset.tsv）
    /// - total_sample: 抽出する総局面数 (例: 100,000)
    /// - deep_ratio: 深読みデータの目標比率 (例: 0.8 = 最大80%を深読みデータから優先抽出)
    /// - recent_ratio: 通常データ枠における最新局面比率 (例: 0.5)
    pub fn load_sampled_with_deep_pool(
        main_path: &str,
        deep_path: Option<&str>,
        total_sample: usize,
        deep_ratio: f64,
        recent_ratio: f64,
        seed: u64,
    ) -> io::Result<Vec<DatasetEntry>> {
        Self::load_sampled_with_deep_pool_filtered(
            main_path,
            deep_path,
            total_sample,
            deep_ratio,
            recent_ratio,
            seed,
            |_| true,
        )
    }

    /// 衛生・静止フィルタ (`predicate`) を適用しながら深読みプール優先でサンプリングするデータローダー。
    /// フィルタはストリーム読込中に適用されるため、メモリ使用量は `total_sample` 件に厳密制限される。
    pub fn load_sampled_with_deep_pool_filtered<F>(
        main_path: &str,
        deep_path: Option<&str>,
        total_sample: usize,
        deep_ratio: f64,
        recent_ratio: f64,
        seed: u64,
        predicate: F,
    ) -> io::Result<Vec<DatasetEntry>>
    where
        F: Fn(&DatasetEntry) -> bool,
    {
        Self::load_sampled_with_deep_pool_filtered_windowed(
            main_path,
            deep_path,
            total_sample,
            deep_ratio,
            recent_ratio,
            seed,
            0,
            predicate,
        )
    }

    /// 衛生・静止フィルタ (`predicate`) と非破壊 Replay Window (`replay_window`) を適用しながら
    /// 深読みプール優先でサンプリングするデータローダー。
    ///
    /// - `replay_window == 0`: 無制限（単一パス、既存挙動と完全同一）。
    /// - `replay_window > 0`: 各プール (`deep_path`, `main_path`) について 2-pass `BufReader` ストリーミングを行い、
    ///   フィルタ通過レコードの末尾 `replay_window` 件のみを対象に 50% 最新 / 50% リザーバ抽出を行う。
    ///   メモリ使用量は `O(total_sample)` に厳密制限され、TSV ファイルは一切変更されない。
    #[allow(clippy::too_many_arguments)]
    pub fn load_sampled_with_deep_pool_filtered_windowed<F>(
        main_path: &str,
        deep_path: Option<&str>,
        total_sample: usize,
        deep_ratio: f64,
        recent_ratio: f64,
        seed: u64,
        replay_window: usize,
        predicate: F,
    ) -> io::Result<Vec<DatasetEntry>>
    where
        F: Fn(&DatasetEntry) -> bool,
    {
        let target_deep = ((total_sample as f64) * deep_ratio.clamp(0.0, 1.0)).round() as usize;
        let deep_entries = match deep_path {
            Some(dp) if target_deep > 0 => match path_exists_fail_closed(dp)? {
                true => Self::load_sampled_unshuffled_filtered_windowed(
                    dp,
                    target_deep,
                    0.5,
                    seed,
                    replay_window,
                    &predicate,
                )?,
                false => Vec::new(),
            },
            _ => Vec::new(),
        };

        let remaining = total_sample.saturating_sub(deep_entries.len());
        let mut main_entries = if remaining > 0 && path_exists_fail_closed(main_path)? {
            Self::load_sampled_unshuffled_filtered_windowed(
                main_path,
                remaining,
                recent_ratio,
                seed.wrapping_add(1),
                replay_window,
                &predicate,
            )?
        } else {
            Vec::new()
        };

        let mut combined = deep_entries;
        combined.append(&mut main_entries);

        // 結合後に 1 回だけインプレースシャッフル (Fisher-Yates)
        shuffle_slice(&mut combined, seed);

        Ok(combined)
    }

    fn load_sampled_unshuffled(
        path: &str,
        total_sample: usize,
        recent_ratio: f64,
        seed: u64,
    ) -> io::Result<Vec<DatasetEntry>> {
        Self::load_sampled_unshuffled_filtered_windowed(
            path,
            total_sample,
            recent_ratio,
            seed,
            0,
            |_| true,
        )
    }

    fn load_sampled_unshuffled_filtered_windowed<F>(
        path: &str,
        total_sample: usize,
        recent_ratio: f64,
        seed: u64,
        replay_window: usize,
        predicate: F,
    ) -> io::Result<Vec<DatasetEntry>>
    where
        F: Fn(&DatasetEntry) -> bool,
    {
        let mut file = File::open(path)?;
        if !file.metadata()?.is_file() {
            return Err(io::Error::new(
                ErrorKind::InvalidInput,
                format!("Dataset path '{path}' is not a regular file"),
            ));
        }
        if total_sample == 0 {
            return Ok(Vec::new());
        }

        let mut line_buf = String::new();
        let skip_passing = if replay_window > 0 {
            let mut total_passing = 0usize;
            let mut reader = BufReader::new(file);
            loop {
                line_buf.clear();
                let bytes_read = reader.read_line(&mut line_buf)?;
                if bytes_read == 0 {
                    break;
                }
                if let Some(entry) = Self::parse_entry(&line_buf)
                    && predicate(&entry)
                {
                    total_passing += 1;
                }
            }
            if total_passing == 0 {
                return Ok(Vec::new());
            }
            file = reader.into_inner();
            file.seek(SeekFrom::Start(0))?;
            total_passing.saturating_sub(replay_window)
        } else {
            0
        };

        let mut reader = BufReader::new(file);

        let clamped_ratio = recent_ratio.clamp(0.0, 1.0);
        let recent_target = ((total_sample as f64) * clamped_ratio).round() as usize;
        let history_target = total_sample.saturating_sub(recent_target);

        let mut recent_queue = VecDeque::with_capacity(recent_target);
        let mut history_samples = Vec::with_capacity(history_target);
        let mut history_count = 0usize;
        let mut skipped_passing = 0usize;
        let mut rng = SimpleRng::new(if seed == 0 { 0xdeadbeefcafe } else { seed });

        loop {
            line_buf.clear();
            let bytes_read = reader.read_line(&mut line_buf)?;
            if bytes_read == 0 {
                break;
            }
            if let Some(entry) = Self::parse_entry(&line_buf) {
                if !predicate(&entry) {
                    continue;
                }
                if skipped_passing < skip_passing {
                    skipped_passing += 1;
                    continue;
                }
                if recent_target == 0 {
                    // 全量を過去履歴リザーバサンプリングとして直接処理
                    history_count += 1;
                    if history_samples.len() < history_target {
                        history_samples.push(entry);
                    } else if history_target > 0 {
                        let j = rng.gen_range(history_count);
                        if j < history_target {
                            history_samples[j] = entry;
                        }
                    }
                } else if recent_queue.len() < recent_target {
                    recent_queue.push_back(entry);
                } else {
                    // 最新バッファからあふれた最古の要素が過去プールに流入
                    let displaced = recent_queue.pop_front().unwrap_or_else(|| entry.clone());
                    recent_queue.push_back(entry);

                    history_count += 1;
                    if history_samples.len() < history_target {
                        history_samples.push(displaced);
                    } else if history_target > 0 {
                        // リザーバサンプリング (一様確率で置換)
                        let j = rng.gen_range(history_count);
                        if j < history_target {
                            history_samples[j] = displaced;
                        }
                    }
                }
            }
        }

        let mut result = history_samples;
        result.extend(recent_queue);
        Ok(result)
    }

    /// 指定データセットファイルの現在バイト長を fail-closed に取得する。
    /// `symlink_metadata` が `ErrorKind::NotFound` の場合のみ `Ok(0)` を返し、
    /// 壊れたシンボリックリンク・ディレクトリ・権限エラーは `Err` とする。
    pub fn file_byte_len_or_zero(path: &str) -> io::Result<u64> {
        match std::fs::symlink_metadata(path) {
            Ok(_) => {
                let meta = std::fs::metadata(path)?;
                if !meta.is_file() {
                    return Err(io::Error::new(
                        ErrorKind::InvalidInput,
                        format!("Dataset path '{path}' is not a regular file"),
                    ));
                }
                Ok(meta.len())
            }
            Err(e) if e.kind() == ErrorKind::NotFound => Ok(0),
            Err(e) => Err(e),
        }
    }

    /// 指定バイトオフセット以降（例: 直近 1 世代で追記された Champion + Candidate 対局領域全体）から
    /// `sample_size` 件を決定論的シードで一様リザーバサンプリングして読み込む。
    ///
    /// - `start_byte_offset` より前の旧世代レコードは読み込まない（O(1) seek）。
    /// - メモリ使用量は `sample_size` 件に厳密制限される。
    /// - ディレクトリ指定や `start_byte_offset > file_len` は fail-closed で `Err` を返す。
    pub fn load_uniform_sample_from_offset(
        path: &str,
        start_byte_offset: u64,
        sample_size: usize,
        seed: u64,
    ) -> io::Result<Vec<DatasetEntry>> {
        Self::load_uniform_sample_from_offset_filtered(
            path,
            start_byte_offset,
            sample_size,
            seed,
            |_| true,
        )
    }

    /// 指定バイトオフセット以降から `predicate` を満たすレコードのみを
    /// `sample_size` 件、決定論的シードで一様リザーバサンプリングする。
    pub fn load_uniform_sample_from_offset_filtered<F>(
        path: &str,
        start_byte_offset: u64,
        sample_size: usize,
        seed: u64,
        predicate: F,
    ) -> io::Result<Vec<DatasetEntry>>
    where
        F: Fn(&DatasetEntry) -> bool,
    {
        let mut file = File::open(path)?;
        let meta = file.metadata()?;
        if !meta.is_file() {
            return Err(io::Error::new(
                ErrorKind::InvalidInput,
                format!("Dataset path '{path}' is not a regular file"),
            ));
        }
        let file_len = meta.len();
        if start_byte_offset > file_len {
            return Err(io::Error::new(
                ErrorKind::InvalidData,
                format!(
                    "Start byte offset {start_byte_offset} exceeds dataset length {file_len} for '{path}'"
                ),
            ));
        }
        if sample_size == 0 || start_byte_offset == file_len {
            return Ok(Vec::new());
        }

        file.seek(SeekFrom::Start(start_byte_offset))?;
        let reader = BufReader::new(file);
        let mut reservoir = Vec::with_capacity(sample_size);
        let mut seen = 0usize;
        let mut rng = SimpleRng::new(if seed == 0 { 0xdeadbeefcafe } else { seed });

        for line in reader.lines() {
            let l = line?;
            if let Some(entry) = Self::parse_entry(&l) {
                if !predicate(&entry) {
                    continue;
                }
                seen += 1;
                if reservoir.len() < sample_size {
                    reservoir.push(entry);
                } else {
                    let j = rng.gen_range(seen);
                    if j < sample_size {
                        reservoir[j] = entry;
                    }
                }
            }
        }

        shuffle_slice(&mut reservoir, seed);
        Ok(reservoir)
    }
}

fn path_exists_fail_closed(path: &str) -> io::Result<bool> {
    match std::fs::symlink_metadata(path) {
        Ok(_) => Ok(true),
        Err(e) if e.kind() == ErrorKind::NotFound => Ok(false),
        Err(e) => Err(e),
    }
}

fn shuffle_slice<T>(items: &mut [T], seed: u64) {
    if items.len() <= 1 {
        return;
    }
    let mut rng = SimpleRng::new(if seed == 0 { 0xdeadbeefcafe } else { seed });
    for i in (1..items.len()).rev() {
        let j = rng.gen_range(i + 1);
        items.swap(i, j);
    }
}

fn validate_batch_size(batch_size: usize) -> io::Result<()> {
    if batch_size == 0 {
        return Err(io::Error::new(
            ErrorKind::InvalidInput,
            "batch_size must be greater than 0",
        ));
    }
    Ok(())
}

/// 単一 TSV ファイルおよび複数パーティション TSV ディレクトリを透過的にバッチ読込する単一ストリーミングリーダー
pub struct DatasetBatchReader {
    file_paths: Vec<PathBuf>,
    current_file_idx: usize,
    current_reader: Option<BufReader<File>>,
    batch_size: usize,
    line_buf: String,
}

impl DatasetBatchReader {
    /// ファイルパス一覧とバッチサイズを指定して新規作成
    pub fn from_files(file_paths: Vec<PathBuf>, batch_size: usize) -> io::Result<Self> {
        validate_batch_size(batch_size)?;
        Ok(Self {
            file_paths,
            current_file_idx: 0,
            current_reader: None,
            batch_size,
            line_buf: String::new(),
        })
    }

    /// 単一 TSV ファイルを即時オープン検証して新規作成
    pub fn from_file(path: impl Into<PathBuf>, batch_size: usize) -> io::Result<Self> {
        validate_batch_size(batch_size)?;
        let path_buf = path.into();
        let file = File::open(&path_buf)?;
        Ok(Self {
            file_paths: vec![path_buf],
            current_file_idx: 1,
            current_reader: Some(BufReader::new(file)),
            batch_size,
            line_buf: String::new(),
        })
    }

    /// 読み込み対象のファイル数を取得
    pub fn file_count(&self) -> usize {
        self.file_paths.len()
    }

    /// 読み込み順序を Fisher-Yates でシャッフルし、先頭へ巻き戻す（エポック間でのファイル順偏向を低減）
    pub fn shuffle_files(&mut self, seed: u64) {
        shuffle_slice(&mut self.file_paths, seed);
        self.reset();
    }

    /// 読み込み位置を全ファイルの先頭に巻き戻す
    pub fn reset(&mut self) {
        self.current_file_idx = 0;
        self.current_reader = None;
        self.line_buf.clear();
    }

    /// 次のバッチを読み込む。全ファイルの末尾に達した場合は None を返す。
    pub fn next_batch(&mut self) -> io::Result<Option<Vec<DatasetEntry>>> {
        let mut batch = Vec::with_capacity(self.batch_size);

        while batch.len() < self.batch_size {
            let reader = match self.current_reader.as_mut() {
                Some(reader) => reader,
                None => {
                    if self.current_file_idx >= self.file_paths.len() {
                        break;
                    }
                    let next_path = &self.file_paths[self.current_file_idx];
                    let file = File::open(next_path)?;
                    self.current_file_idx += 1;
                    self.current_reader.insert(BufReader::new(file))
                }
            };

            self.line_buf.clear();
            let bytes_read = reader.read_line(&mut self.line_buf)?;

            if bytes_read == 0 {
                self.current_reader = None;
                continue;
            }

            if let Some(entry) = DatasetHandler::parse_entry(&self.line_buf) {
                batch.push(entry);
            }
        }

        if batch.is_empty() {
            Ok(None)
        } else {
            Ok(Some(batch))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    struct TempDirGuard(PathBuf);

    impl TempDirGuard {
        fn new(prefix: &str) -> Self {
            static COUNTER: AtomicU64 = AtomicU64::new(0);
            let id = COUNTER.fetch_add(1, Ordering::Relaxed);
            let dir = std::env::temp_dir().join(format!(
                "tabula_shogi_ds_{prefix}_{}_{}",
                std::process::id(),
                id
            ));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }

        fn path(&self, name: &str) -> String {
            self.0.join(name).to_string_lossy().into_owned()
        }
    }

    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn sample_entry(score: i32) -> DatasetEntry {
        DatasetEntry {
            sfen: "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1".to_string(),
            score,
            result: 1.0,
            move_usi: "7g7f".to_string(),
        }
    }

    #[test]
    fn dataset_batch_reader_supports_single_file_reset_and_rejects_invalid_inputs() {
        let tmp = TempDirGuard::new("batch_single");
        let path = tmp.path("single.tsv");
        let entries: Vec<DatasetEntry> = (0..7).map(sample_entry).collect();
        DatasetHandler::append_to_file(&path, &entries).unwrap();

        assert!(DatasetBatchReader::from_file(&path, 0).is_err());
        assert!(DatasetBatchReader::from_file(tmp.path("missing.tsv"), 4).is_err());

        let mut reader = DatasetBatchReader::from_file(&path, 3).unwrap();
        assert_eq!(reader.file_count(), 1);
        assert_eq!(reader.next_batch().unwrap().unwrap().len(), 3);
        assert_eq!(reader.next_batch().unwrap().unwrap().len(), 3);
        assert_eq!(reader.next_batch().unwrap().unwrap().len(), 1);
        assert!(reader.next_batch().unwrap().is_none());

        reader.reset();
        assert_eq!(reader.next_batch().unwrap().unwrap().len(), 3);
    }

    #[test]
    fn dataset_batch_reader_from_files_crosses_boundaries_and_shuffles() {
        let tmp = TempDirGuard::new("batch_multi");
        let p1 = tmp.path("a.tsv");
        let p2 = tmp.path("b.tsv");
        DatasetHandler::append_to_file(&p1, &[sample_entry(1), sample_entry(2), sample_entry(3)])
            .unwrap();
        DatasetHandler::append_to_file(&p2, &[sample_entry(4), sample_entry(5)]).unwrap();

        assert!(DatasetBatchReader::from_files(vec![PathBuf::from(&p1)], 0).is_err());

        let mut reader =
            DatasetBatchReader::from_files(vec![PathBuf::from(&p1), PathBuf::from(&p2)], 2)
                .unwrap();
        assert_eq!(reader.file_count(), 2);

        let mut total = 0;
        while let Some(batch) = reader.next_batch().unwrap() {
            assert!(batch.len() <= 2);
            total += batch.len();
        }
        assert_eq!(total, 5);

        reader.shuffle_files(7);
        let mut after_shuffle = 0;
        while let Some(batch) = reader.next_batch().unwrap() {
            after_shuffle += batch.len();
        }
        assert_eq!(after_shuffle, 5);
    }

    #[test]
    fn load_sampled_with_deep_pool_fails_closed_on_unreadable_deep_pool() {
        let tmp = TempDirGuard::new("deep_fail_closed");
        let main_path = tmp.path("main.tsv");
        let deep_dir = tmp.path("deep_as_dir");
        std::fs::create_dir_all(&deep_dir).unwrap();
        DatasetHandler::append_to_file(&main_path, &[sample_entry(10), sample_entry(20)]).unwrap();

        // Missing deep pool is allowed and falls back to main_path
        let missing_deep = tmp.path("absent_deep.tsv");
        let ok = DatasetHandler::load_sampled_with_deep_pool(
            &main_path,
            Some(&missing_deep),
            10,
            0.5,
            0.5,
            42,
        )
        .unwrap();
        assert_eq!(ok.len(), 2);

        // Existing but unreadable deep pool (directory) must fail closed
        let err = DatasetHandler::load_sampled_with_deep_pool(
            &main_path,
            Some(&deep_dir),
            10,
            0.5,
            0.5,
            42,
        );
        assert!(
            err.is_err(),
            "Unreadable existing deep_path must fail closed instead of silently degrading"
        );
    }

    #[test]
    fn load_uniform_sample_from_offset_samples_both_halves_deterministically_and_excludes_prior_gens()
     {
        let tmp = TempDirGuard::new("uniform_offset");
        let path = tmp.path("loop_dataset.tsv");

        // Prior generation entries (scores 0..500) must never be sampled.
        let prior_entries: Vec<DatasetEntry> = (0..500).map(sample_entry).collect();
        DatasetHandler::append_to_file(&path, &prior_entries).unwrap();
        let gen_start_offset = std::fs::metadata(&path).unwrap().len();

        // Current generation: Champion batch (scores 1000..2000) + Candidate batch (scores 2000..3000).
        let champ_entries: Vec<DatasetEntry> = (1000..2000).map(sample_entry).collect();
        let cand_entries: Vec<DatasetEntry> = (2000..3000).map(sample_entry).collect();
        DatasetHandler::append_to_file(&path, &champ_entries).unwrap();
        DatasetHandler::append_to_file(&path, &cand_entries).unwrap();

        let sample_a =
            DatasetHandler::load_uniform_sample_from_offset(&path, gen_start_offset, 400, 0x1234)
                .unwrap();
        let sample_b =
            DatasetHandler::load_uniform_sample_from_offset(&path, gen_start_offset, 400, 0x1234)
                .unwrap();
        let sample_c =
            DatasetHandler::load_uniform_sample_from_offset(&path, gen_start_offset, 400, 0x5678)
                .unwrap();

        assert_eq!(sample_a.len(), 400);
        assert_eq!(
            sample_a, sample_b,
            "Same seed must produce bit-exact identical sample"
        );
        assert_ne!(
            sample_a, sample_c,
            "Different seeds must produce distinct samples"
        );

        let mut prior_count = 0usize;
        let mut champ_count = 0usize;
        let mut cand_count = 0usize;
        for entry in &sample_a {
            if entry.score < 1000 {
                prior_count += 1;
            } else if entry.score < 2000 {
                champ_count += 1;
            } else {
                cand_count += 1;
            }
        }
        assert_eq!(
            prior_count, 0,
            "Entries before start_byte_offset must never leak into the generation sample"
        );
        // Expected 200 each (stddev ~ 10); [140, 260] is > 6 sigma safe while catching any tail-only bias.
        assert!(
            (140..=260).contains(&champ_count) && (140..=260).contains(&cand_count),
            "Both Champion ({champ_count}) and Candidate ({cand_count}) batches must be uniformly represented"
        );

        // Requesting more than available returns all entries in the current generation slice.
        let all_gen =
            DatasetHandler::load_uniform_sample_from_offset(&path, gen_start_offset, 5000, 99)
                .unwrap();
        assert_eq!(all_gen.len(), 2000);
        assert!(all_gen.iter().all(|e| e.score >= 1000));

        // Edge cases: sample_size == 0, offset == file_len, offset > file_len (fail-closed).
        assert!(
            DatasetHandler::load_uniform_sample_from_offset(&path, gen_start_offset, 0, 1)
                .unwrap()
                .is_empty()
        );
        let eof_offset = std::fs::metadata(&path).unwrap().len();
        assert!(
            DatasetHandler::load_uniform_sample_from_offset(&path, eof_offset, 100, 1)
                .unwrap()
                .is_empty()
        );
        let oob_err =
            DatasetHandler::load_uniform_sample_from_offset(&path, eof_offset + 1, 100, 1)
                .expect_err("Offset beyond file length must fail closed");
        assert_eq!(oob_err.kind(), ErrorKind::InvalidData);

        // Directory path must fail closed even when sample_size == 0.
        let dir_path = tmp.path("dir_as_dataset");
        std::fs::create_dir_all(&dir_path).unwrap();
        let dir_err = DatasetHandler::load_uniform_sample_from_offset(&dir_path, 0, 0, 1)
            .expect_err("Directory path must fail closed");
        assert_eq!(dir_err.kind(), ErrorKind::InvalidInput);
    }

    #[test]
    fn file_byte_len_or_zero_handles_missing_regular_dir_and_broken_symlink() {
        let tmp = TempDirGuard::new("byte_len");
        let missing = tmp.path("absent.tsv");
        assert_eq!(DatasetHandler::file_byte_len_or_zero(&missing).unwrap(), 0);

        let file = tmp.path("present.tsv");
        std::fs::write(&file, b"sfen\t10\t1.0\t7g7f\n").unwrap();
        assert_eq!(DatasetHandler::file_byte_len_or_zero(&file).unwrap(), 17);

        let dir_path = tmp.path("a_dir");
        std::fs::create_dir_all(&dir_path).unwrap();
        assert!(DatasetHandler::file_byte_len_or_zero(&dir_path).is_err());

        #[cfg(unix)]
        {
            let broken = tmp.path("broken_link.tsv");
            std::os::unix::fs::symlink(tmp.path("nonexistent_target.tsv"), &broken).unwrap();
            assert!(
                DatasetHandler::file_byte_len_or_zero(&broken).is_err(),
                "Broken symlink must fail closed rather than returning offset 0"
            );
        }
    }

    #[test]
    fn quiet_hygiene_filter_excludes_captures_promotions_checks_and_extreme_scores() {
        let startpos = "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1";
        let quiet_ok = DatasetEntry {
            sfen: startpos.to_string(),
            score: 3000,
            result: 1.0,
            move_usi: "7g7f".to_string(),
        };
        assert!(is_hygienic_quiet_entry(&quiet_ok, 3000));

        // Extreme score (> 3000) -> rejected by training filter, accepted as relabel candidate
        let extreme = DatasetEntry {
            score: 3001,
            ..quiet_ok.clone()
        };
        assert!(!is_hygienic_quiet_entry(&extreme, 3000));
        assert!(is_relabel_candidate_quiet(&extreme));

        // Promotion (black pawn on 3d promoting onto empty 3c) -> rejected
        let promo = DatasetEntry {
            sfen: "lnsgkgsnl/1r5b1/pppppp1pp/6P2/9/9/PPPPPP1PP/1B5R1/LNSGKGSNL b p 1".to_string(),
            score: 200,
            result: 1.0,
            move_usi: "3d3c+".to_string(),
        };
        assert!(!is_hygienic_quiet_entry(&promo, 3000));
        assert!(!is_relabel_candidate_quiet(&promo));

        // Capture (3f pawn captures white pawn on 3e) -> rejected
        let capture = DatasetEntry {
            sfen: "lnsgkgsnl/1r5b1/pppppp1pp/9/6p2/6P2/PPPPPP1PP/1B5R1/LNSGKGSNL b - 1".to_string(),
            score: 100,
            result: 1.0,
            move_usi: "3f3e".to_string(),
        };
        assert!(!is_hygienic_quiet_entry(&capture, 3000));
        assert!(!is_relabel_candidate_quiet(&capture));

        // Drop onto empty square (17 board pawns + 1 hand pawn = 18 total) -> accepted
        let drop_ok = DatasetEntry {
            sfen: "lnsgkgsnl/1r5b1/pppppp1pp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b P 1".to_string(),
            score: 150,
            result: 1.0,
            move_usi: "P*3e".to_string(),
        };
        assert!(is_hygienic_quiet_entry(&drop_ok, 3000));

        // In-check position -> rejected (white rook on 5h checks black king on 5i)
        let in_check = DatasetEntry {
            sfen: "4k4/9/9/9/9/9/9/4r4/4K4 b - 1".to_string(),
            score: -500,
            result: 0.0,
            move_usi: "5i4i".to_string(),
        };
        assert!(!is_hygienic_quiet_entry(&in_check, 3000));
        assert!(!is_relabel_candidate_quiet(&in_check));

        // Filtered blended loader keeps 80% deep quiet entries and drops non-quiet/extreme entries
        let tmp = TempDirGuard::new("quiet_blend");
        let main_path = tmp.path("main.tsv");
        let deep_path = tmp.path("deep.tsv");
        let mut deep_rows = Vec::new();
        for _ in 0..80 {
            deep_rows.push(DatasetEntry {
                sfen: startpos.to_string(),
                score: 100,
                result: 1.0,
                move_usi: "7g7f".to_string(),
            });
            deep_rows.push(capture.clone());
        }
        let mut main_rows = Vec::new();
        for _ in 0..40 {
            main_rows.push(DatasetEntry {
                sfen: startpos.to_string(),
                score: -200,
                result: 0.0,
                move_usi: "2g2f".to_string(),
            });
            main_rows.push(extreme.clone());
        }
        DatasetHandler::append_to_file(&deep_path, &deep_rows).unwrap();
        DatasetHandler::append_to_file(&main_path, &main_rows).unwrap();

        let sampled = DatasetHandler::load_sampled_with_deep_pool_filtered(
            &main_path,
            Some(&deep_path),
            100,
            0.8,
            0.5,
            7,
            |e| is_hygienic_quiet_entry(e, 3000),
        )
        .unwrap();
        assert_eq!(sampled.len(), 100);
        let deep_cnt = sampled.iter().filter(|e| e.score == 100).count();
        let main_cnt = sampled.iter().filter(|e| e.score == -200).count();
        assert_eq!(
            deep_cnt, 80,
            "80% of filtered batch must come from deep pool"
        );
        assert_eq!(
            main_cnt, 20,
            "20% of filtered batch must come from main pool"
        );
    }

    #[test]
    fn load_sampled_with_deep_pool_filtered_windowed_caps_to_trailing_passing_window_without_mutating_files()
     {
        let startpos = "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1";
        let capture = DatasetEntry {
            sfen: "lnsgkgsnl/1r5b1/pppppp1pp/9/6p2/6P2/PPPPPP1PP/1B5R1/LNSGKGSNL b - 1".to_string(),
            score: 100,
            result: 1.0,
            move_usi: "3f3e".to_string(),
        };
        let extreme = DatasetEntry {
            sfen: startpos.to_string(),
            score: 3500,
            result: 1.0,
            move_usi: "7g7f".to_string(),
        };

        let tmp = TempDirGuard::new("replay_window");
        let main_path = tmp.path("main.tsv");
        let deep_path = tmp.path("deep.tsv");

        // 100 passing deep entries (scores 1..=100), interleaved with non-passing captures/extremes.
        let mut deep_rows = Vec::new();
        for s in 1..=100 {
            deep_rows.push(DatasetEntry {
                sfen: startpos.to_string(),
                score: s,
                result: 1.0,
                move_usi: "7g7f".to_string(),
            });
            if s % 2 == 0 {
                deep_rows.push(capture.clone());
            } else {
                deep_rows.push(extreme.clone());
            }
        }
        // Trailing non-passing rows must not consume replay-window slots.
        for _ in 0..15 {
            deep_rows.push(capture.clone());
        }

        // 60 passing main entries (scores 1001..=1060), interleaved with non-passing rows.
        let mut main_rows = Vec::new();
        for s in 1001..=1060 {
            main_rows.push(DatasetEntry {
                sfen: startpos.to_string(),
                score: s,
                result: 0.0,
                move_usi: "2g2f".to_string(),
            });
            main_rows.push(extreme.clone());
        }

        DatasetHandler::append_to_file(&deep_path, &deep_rows).unwrap();
        DatasetHandler::append_to_file(&main_path, &main_rows).unwrap();

        let deep_bytes_before = std::fs::read(&deep_path).unwrap();
        let main_bytes_before = std::fs::read(&main_path).unwrap();

        // 1. Blended 80% deep / 20% main strictly within trailing 25 passing entries of each pool.
        let blended = DatasetHandler::load_sampled_with_deep_pool_filtered_windowed(
            &main_path,
            Some(&deep_path),
            20,
            0.8,
            0.5,
            42,
            25,
            |e| is_hygienic_quiet_entry(e, 3000),
        )
        .unwrap();
        assert_eq!(blended.len(), 20);
        let deep_selected: Vec<i32> = blended
            .iter()
            .filter(|e| e.score <= 100)
            .map(|e| e.score)
            .collect();
        let main_selected: Vec<i32> = blended
            .iter()
            .filter(|e| e.score >= 1001)
            .map(|e| e.score)
            .collect();
        assert_eq!(
            deep_selected.len(),
            16,
            "80% of sample must come from deep pool"
        );
        assert_eq!(
            main_selected.len(),
            4,
            "20% of sample must come from main pool"
        );
        assert!(
            deep_selected.iter().all(|&s| (76..=100).contains(&s)),
            "Deep pool sample must draw exclusively from trailing 25 passing entries (76..=100), got {deep_selected:?}"
        );
        assert!(
            main_selected.iter().all(|&s| (1036..=1060).contains(&s)),
            "Main pool sample must draw exclusively from trailing 25 passing entries (1036..=1060), got {main_selected:?}"
        );

        // 2. 50% recent / 50% reservoir split strictly inside the trailing 40-entry window (61..=100).
        let split = DatasetHandler::load_sampled_with_deep_pool_filtered_windowed(
            &main_path,
            Some(&deep_path),
            20,
            1.0,
            0.5,
            99,
            40,
            |e| is_hygienic_quiet_entry(e, 3000),
        )
        .unwrap();
        assert_eq!(split.len(), 20);
        let mut recent_hits: Vec<i32> = split
            .iter()
            .map(|e| e.score)
            .filter(|s| (91..=100).contains(s))
            .collect();
        recent_hits.sort_unstable();
        assert_eq!(
            recent_hits,
            (91..=100).collect::<Vec<_>>(),
            "All 10 trailing entries (91..=100) must occupy the 50% recent half within the window"
        );
        let reservoir_hits: Vec<i32> = split
            .iter()
            .map(|e| e.score)
            .filter(|s| (61..=90).contains(s))
            .collect();
        assert_eq!(
            reservoir_hits.len(),
            10,
            "Exactly 10 entries must be reservoir-sampled from the earlier half (61..=90) of the window"
        );
        assert!(
            split.iter().all(|e| e.score >= 61),
            "No entries older than the replay window (<= 60) may leak into the sample"
        );

        // 3. replay_window == 0 (unlimited) and replay_window >= total_passing match unwindowed loader bit-exact.
        let unwindowed = DatasetHandler::load_sampled_with_deep_pool_filtered(
            &main_path,
            Some(&deep_path),
            30,
            0.8,
            0.5,
            123,
            |e| is_hygienic_quiet_entry(e, 3000),
        )
        .unwrap();
        let window_zero = DatasetHandler::load_sampled_with_deep_pool_filtered_windowed(
            &main_path,
            Some(&deep_path),
            30,
            0.8,
            0.5,
            123,
            0,
            |e| is_hygienic_quiet_entry(e, 3000),
        )
        .unwrap();
        let window_large = DatasetHandler::load_sampled_with_deep_pool_filtered_windowed(
            &main_path,
            Some(&deep_path),
            30,
            0.8,
            0.5,
            123,
            500,
            |e| is_hygienic_quiet_entry(e, 3000),
        )
        .unwrap();
        assert_eq!(window_zero, unwindowed);
        assert_eq!(window_large, unwindowed);

        // 4. Underlying TSV files must remain completely untouched on disk.
        assert_eq!(std::fs::read(&deep_path).unwrap(), deep_bytes_before);
        assert_eq!(std::fs::read(&main_path).unwrap(), main_bytes_before);

        // 5. Existing unreadable deep pool (directory) still fails closed with replay_window > 0.
        let deep_dir = tmp.path("deep_dir");
        std::fs::create_dir_all(&deep_dir).unwrap();
        assert!(
            DatasetHandler::load_sampled_with_deep_pool_filtered_windowed(
                &main_path,
                Some(&deep_dir),
                10,
                0.8,
                0.5,
                7,
                20,
                |_| true,
            )
            .is_err()
        );
    }
}
