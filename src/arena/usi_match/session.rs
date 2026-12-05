use crate::arena::usi_match::cli::EvalSpec;
use std::collections::VecDeque;
use std::fmt;
use std::io::{self, BufRead, BufReader, Write};
use std::process::{Child, ChildStdin, Command, ExitStatus, Stdio};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

pub const STDERR_MAX_LINES: usize = 32;
pub const STDERR_MAX_BYTES: usize = 8 * 1024;
pub const STDERR_MAX_LINE_BYTES: usize = 512;
const GRACEFUL_QUIT_WAIT: Duration = Duration::from_millis(100);
const GRACEFUL_QUIT_POLL: Duration = Duration::from_millis(5);
const EXIT_STATUS_POLL_WAIT: Duration = Duration::from_millis(50);
const EXIT_STATUS_POLL_STEP: Duration = Duration::from_millis(2);

/// Identifies which binary in a `USI Match` a session belongs to.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum EngineSide {
    Baseline,
    Test,
}

impl EngineSide {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Baseline => "baseline",
            Self::Test => "test",
        }
    }

    pub(crate) fn label(self) -> &'static str {
        match self {
            Self::Baseline => "Baseline Engine",
            Self::Test => "Test Engine",
        }
    }
}

impl fmt::Display for EngineSide {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Failure modes when receiving a line from an engine USI session.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RecvError {
    Timeout,
    Eof,
    Io(String),
}

impl fmt::Display for RecvError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Timeout => write!(f, "timed out waiting for engine response"),
            Self::Eof => write!(f, "engine closed stdout (EOF / crash)"),
            Self::Io(msg) => write!(f, "engine I/O error: {msg}"),
        }
    }
}

/// Failure modes when performing USI startup or inter-game readiness handshakes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum HandshakeError {
    Timeout(String),
    Protocol(String),
    Crash(String),
}

impl fmt::Display for HandshakeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Timeout(msg) | Self::Protocol(msg) | Self::Crash(msg) => f.write_str(msg),
        }
    }
}

impl std::error::Error for HandshakeError {}

/// Structured error returned when spawning or initializing a `ProcessUsiSession` fails.
///
/// Keeps `detail` separate from `stderr_tail` so callers can render handshake diagnostics
/// without flattening or duplicating child stderr output.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SessionInitError {
    pub detail: String,
    pub stderr_tail: Vec<String>,
}

impl fmt::Display for SessionInitError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.detail)
    }
}

impl std::error::Error for SessionInitError {}

/// Configuration applied to a USI engine process during startup handshake.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UsiEngineOptions {
    pub threads: usize,
    pub hash_mb: usize,
    pub own_book: bool,
    pub eval_spec: EvalSpec,
    pub watchdog: Duration,
}

/// Minimal seam between the `USI Match` arbiter and an engine process.
pub trait UsiSession: Send {
    fn send_line(&mut self, line: &str) -> Result<(), String>;
    fn recv_line_timeout(&mut self, timeout: Duration) -> Result<String, RecvError>;
    fn restart(&mut self) -> Result<(), String>;
    fn stderr_tail(&self) -> Vec<String>;
    fn exit_detail(&mut self) -> Option<String>;

    /// Optional deterministic elapsed duration reported by a test double for the most recent `go`
    /// turn. Production sessions return `None` to measure real monotonic wall time.
    fn take_simulated_elapsed(&mut self) -> Option<Duration> {
        None
    }
}

/// Performs the standard USI startup handshake (`usi` -> `usiok` -> `setoption`s -> `isready` -> `readyok`).
///
/// For file-backed evaluation models, `HalfKP_File` / `NNUE_File` is intentionally sent BEFORE
/// `Eval_Type` so `UsiHandler` never falls back to probing a default CWD model path first.
pub fn initialize_usi_session(
    session: &mut dyn UsiSession,
    opts: &UsiEngineOptions,
) -> Result<(), HandshakeError> {
    send_handshake_line(session, "usi")?;
    wait_for_handshake_line(session, "usiok", true, opts.watchdog)?;

    send_handshake_line(
        session,
        &format!("setoption name Threads value {}", opts.threads),
    )?;
    send_handshake_line(
        session,
        &format!("setoption name USI_Hash value {}", opts.hash_mb),
    )?;
    send_handshake_line(
        session,
        &format!(
            "setoption name OwnBook value {}",
            if opts.own_book { "true" } else { "false" }
        ),
    )?;

    match &opts.eval_spec {
        EvalSpec::Hce => {
            send_handshake_line(session, "setoption name Eval_Type value HCE")?;
        }
        EvalSpec::BuiltinHalfKP => {
            send_handshake_line(session, "setoption name Eval_Type value HalfKP")?;
        }
        EvalSpec::BuiltinNnue => {
            send_handshake_line(session, "setoption name Eval_Type value NNUE")?;
        }
        EvalSpec::HalfKPFile(path) => {
            send_handshake_line(session, &format!("setoption name HalfKP_File value {path}"))?;
            send_handshake_line(session, "setoption name Eval_Type value HalfKP")?;
        }
        EvalSpec::NnueFile(path) => {
            send_handshake_line(session, &format!("setoption name NNUE_File value {path}"))?;
            send_handshake_line(session, "setoption name Eval_Type value NNUE")?;
        }
    }

    send_handshake_line(session, "isready")?;
    wait_for_handshake_line(session, "readyok", false, opts.watchdog)?;

    Ok(())
}

/// Prepares an already-initialized engine session for the next game (`usinewgame` -> `isready` -> `readyok`).
pub fn prepare_new_game(
    session: &mut dyn UsiSession,
    timeout: Duration,
) -> Result<(), HandshakeError> {
    send_handshake_line(session, "usinewgame")?;
    send_handshake_line(session, "isready")?;
    wait_for_handshake_line(session, "readyok", false, timeout)
}

fn send_handshake_line(session: &mut dyn UsiSession, line: &str) -> Result<(), HandshakeError> {
    session.send_line(line).map_err(|e| {
        let suffix = session
            .exit_detail()
            .map(|d| format!(" ({d})"))
            .unwrap_or_default();
        HandshakeError::Crash(format!("Failed sending '{line}': {e}{suffix}"))
    })
}

fn is_allowed_handshake_preamble(trimmed: &str, allow_usi_declarations: bool) -> bool {
    if trimmed.is_empty() || trimmed == "info" || trimmed.starts_with("info ") {
        return true;
    }
    if allow_usi_declarations
        && (trimmed == "id"
            || trimmed.starts_with("id ")
            || trimmed == "option"
            || trimmed.starts_with("option "))
    {
        return true;
    }
    false
}

fn wait_for_handshake_line(
    session: &mut dyn UsiSession,
    expected: &str,
    allow_usi_declarations: bool,
    timeout: Duration,
) -> Result<(), HandshakeError> {
    let deadline = Instant::now() + timeout;
    loop {
        let Some(remaining) = deadline.checked_duration_since(Instant::now()) else {
            return Err(HandshakeError::Timeout(format!(
                "Timed out waiting for '{expected}' (watchdog {}ms)",
                timeout.as_millis()
            )));
        };
        match session.recv_line_timeout(remaining) {
            Ok(line) => {
                let trimmed = line.trim();
                if trimmed == expected {
                    return Ok(());
                }
                if is_allowed_handshake_preamble(trimmed, allow_usi_declarations) {
                    continue;
                }
                return Err(HandshakeError::Protocol(format!(
                    "Unexpected USI line while waiting for '{expected}': '{trimmed}'"
                )));
            }
            Err(RecvError::Timeout) => {
                return Err(HandshakeError::Timeout(format!(
                    "Timed out waiting for '{expected}' (watchdog {}ms)",
                    timeout.as_millis()
                )));
            }
            Err(RecvError::Eof) => {
                let detail = session
                    .exit_detail()
                    .unwrap_or_else(|| "engine closed stdout (EOF / crash)".to_string());
                return Err(HandshakeError::Crash(format!(
                    "Engine terminated while waiting for '{expected}': {detail}"
                )));
            }
            Err(RecvError::Io(e)) => {
                let suffix = session
                    .exit_detail()
                    .map(|d| format!(" ({d})"))
                    .unwrap_or_default();
                return Err(HandshakeError::Crash(format!(
                    "I/O error while waiting for '{expected}': {e}{suffix}"
                )));
            }
        }
    }
}

struct StderrRingBuffer {
    lines: VecDeque<String>,
    total_bytes: usize,
}

impl StderrRingBuffer {
    fn new() -> Self {
        Self {
            lines: VecDeque::with_capacity(STDERR_MAX_LINES),
            total_bytes: 0,
        }
    }

    fn push(&mut self, raw: String) {
        let line = if raw.len() > STDERR_MAX_LINE_BYTES {
            let mut end = STDERR_MAX_LINE_BYTES;
            while end > 0 && !raw.is_char_boundary(end) {
                end -= 1;
            }
            format!("{}...[truncated]", &raw[..end])
        } else {
            raw
        };
        let len = line.len();
        while !self.lines.is_empty()
            && (self.lines.len() >= STDERR_MAX_LINES || self.total_bytes + len > STDERR_MAX_BYTES)
        {
            if let Some(evicted) = self.lines.pop_front() {
                self.total_bytes = self.total_bytes.saturating_sub(evicted.len());
            }
        }
        self.total_bytes += len;
        self.lines.push_back(line);
    }

    fn snapshot(&self) -> Vec<String> {
        self.lines.iter().cloned().collect()
    }

    fn clear(&mut self) {
        self.lines.clear();
        self.total_bytes = 0;
    }
}

struct LiveChild {
    child: Child,
    stdin: Option<ChildStdin>,
    stdout_rx: Receiver<io::Result<String>>,
    stdout_thread: Option<JoinHandle<()>>,
    stderr_thread: Option<JoinHandle<()>>,
    stdout_closed: bool,
    cached_exit_status: Option<ExitStatus>,
}

impl LiveChild {
    fn spawn(binary_path: &str, stderr_buf: Arc<Mutex<StderrRingBuffer>>) -> Result<Self, String> {
        let mut child = Command::new(binary_path)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| format!("Failed to spawn engine binary '{binary_path}': {e}"))?;

        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| format!("Engine '{binary_path}' stdin was not piped"))?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| format!("Engine '{binary_path}' stdout was not piped"))?;
        let stderr = child
            .stderr
            .take()
            .ok_or_else(|| format!("Engine '{binary_path}' stderr was not piped"))?;

        let (tx, rx) = mpsc::channel();
        let stdout_thread = thread::spawn(move || {
            let mut reader = BufReader::new(stdout);
            let mut buf = String::new();
            loop {
                buf.clear();
                match reader.read_line(&mut buf) {
                    Ok(0) => break,
                    Ok(_) => {
                        let line = buf.trim_end_matches(&['\r', '\n'][..]).to_string();
                        if tx.send(Ok(line)).is_err() {
                            break;
                        }
                    }
                    Err(e) => {
                        let _ = tx.send(Err(e));
                        break;
                    }
                }
            }
        });

        let stderr_thread = thread::spawn(move || {
            let mut reader = BufReader::new(stderr);
            let mut buf = String::new();
            loop {
                buf.clear();
                match reader.read_line(&mut buf) {
                    Ok(0) => break,
                    Ok(_) => {
                        let line = buf.trim_end_matches(&['\r', '\n'][..]).to_string();
                        if let Ok(mut guard) = stderr_buf.lock() {
                            guard.push(line);
                        }
                    }
                    Err(_) => break,
                }
            }
        });

        Ok(Self {
            child,
            stdin: Some(stdin),
            stdout_rx: rx,
            stdout_thread: Some(stdout_thread),
            stderr_thread: Some(stderr_thread),
            stdout_closed: false,
            cached_exit_status: None,
        })
    }

    fn shutdown(&mut self, force_kill: bool) {
        if self.cached_exit_status.is_some() {
            self.stdin.take();
            self.join_readers();
            return;
        }
        if !force_kill && let Some(mut stdin) = self.stdin.take() {
            let _ = writeln!(stdin, "quit");
            let _ = stdin.flush();
            drop(stdin);

            let deadline = Instant::now() + GRACEFUL_QUIT_WAIT;
            loop {
                match self.child.try_wait() {
                    Ok(Some(status)) => {
                        self.cached_exit_status = Some(status);
                        self.join_readers();
                        return;
                    }
                    Ok(None) => {
                        if Instant::now() >= deadline {
                            break;
                        }
                        thread::sleep(GRACEFUL_QUIT_POLL);
                    }
                    Err(_) => break,
                }
            }
        } else {
            self.stdin.take();
        }

        let _ = self.child.kill();
        if let Ok(status) = self.child.wait() {
            self.cached_exit_status = Some(status);
        }
        self.join_readers();
    }

    fn join_readers(&mut self) {
        if let Some(handle) = self.stdout_thread.take() {
            let _ = handle.join();
        }
        if let Some(handle) = self.stderr_thread.take() {
            let _ = handle.join();
        }
    }

    fn poll_exit_status(&mut self) -> Result<Option<ExitStatus>, io::Error> {
        if let Some(status) = self.cached_exit_status {
            return Ok(Some(status));
        }
        match self.child.try_wait()? {
            Some(status) => {
                self.cached_exit_status = Some(status);
                if let Some(handle) = self.stderr_thread.take() {
                    let _ = handle.join();
                }
                return Ok(Some(status));
            }
            None if !self.stdout_closed => return Ok(None),
            None => {}
        }

        // Stdout already hit EOF; wait briefly for the OS to finish tearing down the child
        // so exit status and final stderr lines are captured deterministically.
        let deadline = Instant::now() + EXIT_STATUS_POLL_WAIT;
        loop {
            match self.child.try_wait()? {
                Some(status) => {
                    self.cached_exit_status = Some(status);
                    if let Some(handle) = self.stderr_thread.take() {
                        let _ = handle.join();
                    }
                    return Ok(Some(status));
                }
                None => {
                    if Instant::now() >= deadline {
                        return Ok(None);
                    }
                    thread::sleep(EXIT_STATUS_POLL_STEP);
                }
            }
        }
    }
}

/// Production `UsiSession` backed by a persistent child process (`std::process::Child`).
pub struct ProcessUsiSession {
    binary_path: String,
    options: UsiEngineOptions,
    stderr_buf: Arc<Mutex<StderrRingBuffer>>,
    live: Option<LiveChild>,
}

impl ProcessUsiSession {
    pub fn spawn(
        binary_path: impl Into<String>,
        options: UsiEngineOptions,
    ) -> Result<Self, SessionInitError> {
        let binary_path = binary_path.into();
        let stderr_buf = Arc::new(Mutex::new(StderrRingBuffer::new()));
        let live = LiveChild::spawn(&binary_path, Arc::clone(&stderr_buf)).map_err(|detail| {
            SessionInitError {
                detail,
                stderr_tail: Vec::new(),
            }
        })?;
        let mut session = Self {
            binary_path,
            options,
            stderr_buf,
            live: Some(live),
        };
        session.initialize_or_teardown()?;
        Ok(session)
    }

    fn initialize_or_teardown(&mut self) -> Result<(), SessionInitError> {
        let opts = self.options.clone();
        if let Err(e) = initialize_usi_session(self, &opts) {
            // Shut down and join stderr reader BEFORE snapshotting stderr_tail so late crash lines
            // are captured and zero zombie processes / reader threads leak.
            if let Some(mut failed) = self.live.take() {
                failed.shutdown(true);
            }
            return Err(SessionInitError {
                detail: e.to_string(),
                stderr_tail: self.stderr_tail(),
            });
        }
        Ok(())
    }

    /// Returns the OS process ID of the currently running child, if alive.
    pub fn pid(&self) -> Option<u32> {
        self.live.as_ref().map(|l| l.child.id())
    }
}

impl UsiSession for ProcessUsiSession {
    fn send_line(&mut self, line: &str) -> Result<(), String> {
        let live = self
            .live
            .as_mut()
            .ok_or_else(|| "Engine process is not running".to_string())?;
        let stdin = live
            .stdin
            .as_mut()
            .ok_or_else(|| "Engine stdin is closed".to_string())?;
        writeln!(stdin, "{line}")
            .and_then(|()| stdin.flush())
            .map_err(|e| format!("Failed to write '{line}' to engine stdin: {e}"))
    }

    fn recv_line_timeout(&mut self, timeout: Duration) -> Result<String, RecvError> {
        let live = self.live.as_mut().ok_or(RecvError::Eof)?;
        match live.stdout_rx.recv_timeout(timeout) {
            Ok(Ok(line)) => Ok(line),
            Ok(Err(e)) => Err(RecvError::Io(e.to_string())),
            Err(RecvTimeoutError::Timeout) => Err(RecvError::Timeout),
            Err(RecvTimeoutError::Disconnected) => {
                live.stdout_closed = true;
                Err(RecvError::Eof)
            }
        }
    }

    fn restart(&mut self) -> Result<(), String> {
        if let Some(mut old) = self.live.take() {
            old.shutdown(true);
        }
        if let Ok(mut guard) = self.stderr_buf.lock() {
            guard.clear();
        }
        let fresh = LiveChild::spawn(&self.binary_path, Arc::clone(&self.stderr_buf))?;
        self.live = Some(fresh);
        self.initialize_or_teardown().map_err(|e| e.detail)
    }

    fn stderr_tail(&self) -> Vec<String> {
        self.stderr_buf
            .lock()
            .map(|g| g.snapshot())
            .unwrap_or_default()
    }

    fn exit_detail(&mut self) -> Option<String> {
        let live = self.live.as_mut()?;
        match live.poll_exit_status() {
            Ok(Some(status)) => Some(format!("exited with {status}")),
            Ok(None) => None,
            Err(e) => Some(format!("failed to query exit status: {e}")),
        }
    }
}

impl Drop for ProcessUsiSession {
    fn drop(&mut self) {
        if let Some(mut live) = self.live.take() {
            live.shutdown(false);
        }
    }
}
