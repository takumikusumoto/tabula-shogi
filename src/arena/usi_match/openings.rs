use crate::board::Position;
use crate::movegen::MoveGenerator;
use crate::types::{Color, PieceType};
use std::fs::{self, File};
use std::io::{BufRead, BufReader, ErrorKind};
use std::path::Path;

/// Validated, deterministically ordered file-backed **Opening Suite** for paired `USI Match` runs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OpeningSuite {
    entries: Vec<String>,
    order: Vec<usize>,
}

impl OpeningSuite {
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Returns the deterministic suite entry index assigned to `pair_index`.
    pub fn index_for_pair(&self, pair_index: usize) -> usize {
        self.order[pair_index % self.order.len()]
    }

    /// Returns the canonical starting SFEN assigned to `pair_index`.
    /// Both games of a color-swapped pair share this exact starting position.
    pub fn sfen_for_pair(&self, pair_index: usize) -> &str {
        &self.entries[self.index_for_pair(pair_index)]
    }
}

/// SplitMix64 generator matching `MatchRunner::opening_seed`'s mixing constants.
fn splitmix64_next(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e3779b97f4a7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
    z ^ (z >> 31)
}

fn deterministic_permutation(len: usize, seed: usize) -> Vec<usize> {
    let mut order: Vec<usize> = (0..len).collect();
    let mut rng_state = seed as u64;
    for i in (1..len).rev() {
        let j = (splitmix64_next(&mut rng_state) % ((i + 1) as u64)) as usize;
        order.swap(i, j);
    }
    order
}

/// Validates a single SFEN string strictly (fail-closed) and returns its canonical SFEN form.
///
/// Rejects malformed rows/counts/turns/hands/ply tokens, missing or duplicate kings,
/// positions where the non-side-to-move king is already in check, and positions with
/// zero legal moves.
pub fn validate_opening_sfen(raw: &str) -> Result<String, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("SFEN line is empty".to_string());
    }

    let parts: Vec<&str> = trimmed.split_whitespace().collect();
    if parts.len() != 3 && parts.len() != 4 {
        return Err(format!(
            "SFEN must have 3 or 4 whitespace-separated fields (board, turn, hand[, ply]), got {}",
            parts.len()
        ));
    }

    validate_sfen_board(parts[0])?;

    if parts[1] != "b" && parts[1] != "w" {
        return Err(format!(
            "Invalid SFEN turn '{}' (expected 'b' or 'w')",
            parts[1]
        ));
    }

    validate_sfen_hand(parts[2])?;

    if let Some(ply_str) = parts.get(3) {
        validate_sfen_ply(ply_str)?;
    }

    let mut pos = Position::from_sfen(trimmed)?;

    let opponent = pos.side_to_move.opposite();
    if pos.is_in_check(opponent) {
        return Err(format!(
            "Illegal SFEN position: non-side-to-move king ({opponent:?}) is already in check"
        ));
    }

    if MoveGenerator::generate_legal_moves(&mut pos).is_empty() {
        return Err("Illegal SFEN position: side to move has zero legal moves".to_string());
    }

    Ok(pos.to_sfen())
}

fn validate_sfen_board(board: &str) -> Result<(), String> {
    let rows: Vec<&str> = board.split('/').collect();
    if rows.len() != 9 {
        return Err(format!("SFEN board must have 9 rows, got {}", rows.len()));
    }

    let mut black_kings = 0usize;
    let mut white_kings = 0usize;

    for (rank_idx, row) in rows.iter().enumerate() {
        if row.is_empty() {
            return Err(format!("SFEN board row {rank_idx} is empty"));
        }
        let mut remaining: i8 = 9;
        let mut advance = |step: i8| -> Result<(), String> {
            remaining -= step;
            if remaining < 0 {
                return Err(format!("SFEN board row {rank_idx} exceeds 9 squares"));
            }
            Ok(())
        };
        let mut chars = row.chars();
        while let Some(c) = chars.next() {
            if c.is_ascii_digit() {
                let d = c.to_digit(10).expect("ascii digit") as i8;
                if d == 0 {
                    return Err(format!(
                        "SFEN board row {rank_idx} contains invalid digit '0'"
                    ));
                }
                advance(d)?;
            } else if c == '+' {
                let piece_char = chars
                    .next()
                    .ok_or_else(|| format!("SFEN board row {rank_idx} has dangling '+'"))?;
                let (base_pt, _) = PieceType::from_sfen_char(piece_char).ok_or_else(|| {
                    format!("SFEN board row {rank_idx} has invalid promoted piece '{piece_char}'")
                })?;
                if base_pt.promote().is_none() {
                    return Err(format!(
                        "SFEN board row {rank_idx} cannot promote '{piece_char}'"
                    ));
                }
                advance(1)?;
            } else {
                let (pt, color) = PieceType::from_sfen_char(c).ok_or_else(|| {
                    format!("SFEN board row {rank_idx} has invalid piece char '{c}'")
                })?;
                if pt == PieceType::King {
                    match color {
                        Color::Black => black_kings += 1,
                        Color::White => white_kings += 1,
                    }
                }
                advance(1)?;
            }
        }
        if remaining != 0 {
            return Err(format!(
                "SFEN board row {rank_idx} has {} squares instead of 9",
                9 - remaining
            ));
        }
    }

    if black_kings != 1 || white_kings != 1 {
        return Err(format!(
            "SFEN board must contain exactly 1 Black king and 1 White king (got {black_kings} and {white_kings})"
        ));
    }

    Ok(())
}

fn validate_sfen_hand(hand: &str) -> Result<(), String> {
    if hand == "-" {
        return Ok(());
    }
    if hand.is_empty() {
        return Err("SFEN hand field is empty".to_string());
    }

    let mut hand_totals = [[0u8; 7]; 2];
    let mut count: Option<u8> = None;
    for c in hand.chars() {
        if c.is_ascii_digit() {
            let d = c.to_digit(10).expect("ascii digit") as u8;
            let next = match count {
                None => {
                    if d == 0 {
                        return Err(format!(
                            "SFEN hand '{hand}' contains invalid leading digit '0'"
                        ));
                    }
                    d
                }
                Some(prev) => prev
                    .checked_mul(10)
                    .and_then(|v| v.checked_add(d))
                    .ok_or_else(|| format!("SFEN hand '{hand}' count overflows"))?,
            };
            count = Some(next);
        } else {
            let (pt, color) = PieceType::from_sfen_char(c)
                .ok_or_else(|| format!("SFEN hand '{hand}' has invalid piece char '{c}'"))?;
            let h_idx = pt
                .hand_index()
                .ok_or_else(|| format!("SFEN hand '{hand}' cannot contain {pt:?}"))?;
            let num = count.unwrap_or(1);
            hand_totals[color.index()][h_idx] = hand_totals[color.index()][h_idx]
                .checked_add(num)
                .ok_or_else(|| format!("SFEN hand '{hand}' total for {pt:?} overflows"))?;
            count = None;
        }
    }

    if count.is_some() {
        return Err(format!(
            "SFEN hand '{hand}' has trailing count without piece"
        ));
    }

    Ok(())
}

fn validate_sfen_ply(ply_str: &str) -> Result<(), String> {
    if ply_str.is_empty() || !ply_str.bytes().all(|b| b.is_ascii_digit()) {
        return Err(format!(
            "Invalid SFEN ply '{ply_str}' (expected positive integer)"
        ));
    }
    let ply = ply_str
        .parse::<usize>()
        .map_err(|_| format!("Invalid SFEN ply '{ply_str}' (overflow or malformed integer)"))?;
    if ply == 0 {
        return Err("Invalid SFEN ply '0' (must be >= 1)".to_string());
    }
    Ok(())
}

/// Streams and validates a file-backed **Opening Suite** fail-closed before launching engines.
///
/// Blank lines and lines starting with `#` (after trimming leading whitespace) are skipped.
pub fn load_openings_file(path: &Path, seed: usize) -> Result<OpeningSuite, String> {
    match fs::symlink_metadata(path) {
        Ok(_) => {}
        Err(e) if e.kind() == ErrorKind::NotFound => {
            return Err(format!(
                "Opening suite file '{}' does not exist (fail-closed).",
                path.display()
            ));
        }
        Err(e) => {
            return Err(format!(
                "Failed to inspect opening suite path '{}': {e} (fail-closed).",
                path.display()
            ));
        }
    }

    let file = File::open(path).map_err(|e| {
        format!(
            "Failed to open opening suite file '{}': {e} (fail-closed).",
            path.display()
        )
    })?;
    let meta = file.metadata().map_err(|e| {
        format!(
            "Failed to stat opening suite file '{}': {e} (fail-closed).",
            path.display()
        )
    })?;
    if !meta.is_file() {
        return Err(format!(
            "Opening suite path '{}' is not a regular file (fail-closed).",
            path.display()
        ));
    }

    let reader = BufReader::new(file);
    let mut entries = Vec::new();
    for (idx, line_res) in reader.lines().enumerate() {
        let line_no = idx + 1;
        let line = line_res.map_err(|e| {
            format!(
                "Failed to read opening suite '{}' at line {line_no}: {e} (fail-closed).",
                path.display()
            )
        })?;
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let canonical = validate_opening_sfen(trimmed).map_err(|e| {
            format!(
                "Invalid SFEN in opening suite '{}' at line {line_no}: {e} (fail-closed).",
                path.display()
            )
        })?;
        entries.push(canonical);
    }

    if entries.is_empty() {
        return Err(format!(
            "Opening suite file '{}' is empty (no valid SFEN positions; fail-closed).",
            path.display()
        ));
    }

    let order = deterministic_permutation(entries.len(), seed);
    Ok(OpeningSuite { entries, order })
}
