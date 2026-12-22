use std::fs;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc::{self, Receiver};
use std::time::{Duration, Instant};

#[allow(dead_code)]
pub const SFEN_MATE_1PLY: &str = "4k4/3p1p3/4G4/9/9/9/9/9/4K4 b G 30";
#[allow(dead_code)]
pub const SFEN_MATE_1PLY_PLY1: &str = "4k4/3p1p3/4G4/9/9/9/9/9/4K4 b G 1";
#[allow(dead_code)]
pub const SFEN_MATE_3PLY: &str = "7sk/9/7PP/9/9/9/9/9/4K4 b 2G 1";
#[allow(dead_code)]
pub const SFEN_UCHIFUZUME: &str = "3lkl3/3p1p3/4G4/9/9/9/9/9/4K4 b P 1";
#[allow(dead_code)]
pub const SFEN_UCHIFUZUME_WITH_SILVER: &str = "3lkl3/3p1p3/4G4/9/9/9/9/9/4K4 b PS 1";
#[allow(dead_code)]
pub const SFEN_TSUKIFUZUME: &str = "3lkl3/3p1p3/4P4/4R4/9/9/9/9/4K4 b - 1";

/// Parses an SFEN test fixture and asserts that the non-moving side's king is not already in check.
#[allow(dead_code)]
pub fn parse_legal_sfen(sfen: &str) -> tabula_shogi::board::Position {
    let pos = tabula_shogi::board::Position::from_sfen(sfen)
        .unwrap_or_else(|e| panic!("invalid SFEN fixture '{sfen}': {e}"));
    assert!(
        !pos.is_in_check(pos.side_to_move.opposite()),
        "SFEN fixture must be legally reachable (non-moving king not in check): {sfen}"
    );
    pos
}

/// RAII-guarded USI child process driver for integration tests.
/// Closes stdin, kills, and reaps the child process on drop (including panics).
#[allow(dead_code)]
pub struct UsiProc {
    pub child: Child,
    pub stdin: Option<ChildStdin>,
    rx: Receiver<String>,
}

impl UsiProc {
    #[allow(dead_code)]
    pub fn spawn() -> Self {
        let mut child = Command::new(env!("CARGO_BIN_EXE_tabula-shogi"))
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .expect("failed to spawn tabula-shogi binary");
        let stdin = child.stdin.take().expect("child stdin must be piped");
        let stdout = child.stdout.take().expect("child stdout must be piped");
        let (tx, rx) = mpsc::channel();
        std::thread::spawn(move || {
            let reader = BufReader::new(stdout);
            for line in reader.lines().map_while(Result::ok) {
                if tx.send(line).is_err() {
                    break;
                }
            }
        });
        Self {
            child,
            stdin: Some(stdin),
            rx,
        }
    }

    #[allow(dead_code)]
    pub fn send(&mut self, cmd: &str) {
        let stdin = self.stdin.as_mut().expect("stdin already closed");
        writeln!(stdin, "{cmd}").expect("failed to write USI command");
        stdin.flush().expect("failed to flush USI stdin");
    }

    #[allow(dead_code)]
    pub fn read_until(&self, predicate: impl Fn(&str) -> bool, timeout: Duration) -> Vec<String> {
        let deadline = Instant::now() + timeout;
        let mut lines = Vec::new();
        loop {
            let remaining = deadline
                .checked_duration_since(Instant::now())
                .expect("timed out waiting for USI response (possible missing stdout flush)");
            let line = self
                .rx
                .recv_timeout(remaining)
                .expect("timed out or EOF waiting for USI response");
            let matched = predicate(&line);
            lines.push(line);
            if matched {
                return lines;
            }
        }
    }
}

impl Drop for UsiProc {
    fn drop(&mut self) {
        self.stdin.take();
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// RAII ガード付きテスト専用一時作業ディレクトリ
/// スコープを抜けた際（テストパニック時含む）に自動でディレクトリごと完全削除される。
#[allow(dead_code)]
pub struct TestTempDir {
    dir: PathBuf,
}

impl TestTempDir {
    #[allow(dead_code)]
    pub fn new(prefix: &str) -> Self {
        let unique_name = format!(
            "{}_{}_{}",
            prefix,
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        );
        let dir = std::env::temp_dir().join(unique_name);
        fs::create_dir_all(&dir).expect("Failed to create test temp directory");
        Self { dir }
    }

    #[allow(dead_code)]
    pub fn path(&self) -> &Path {
        &self.dir
    }

    #[allow(dead_code)]
    pub fn file_path(&self, filename: &str) -> String {
        self.dir
            .join(filename)
            .to_str()
            .expect("Valid UTF-8 path")
            .to_string()
    }
}

impl Drop for TestTempDir {
    fn drop(&mut self) {
        if self.dir.exists() {
            let _ = fs::remove_dir_all(&self.dir);
        }
    }
}
