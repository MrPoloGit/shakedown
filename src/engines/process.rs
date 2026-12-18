//! An engine server process that shakedown owns: logs go to files, it is killed
//! on drop, and stopping confirms the process is really gone.

use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::{Duration, Instant};

use crate::sys::{self, Signal};

/// How a stop went.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StopOutcome {
    /// Exited after SIGTERM.
    Exited,
    /// Needed SIGKILL.
    Killed,
    /// Still present after SIGKILL; something is very wrong.
    StillAlive,
}

/// A running engine process.
#[derive(Debug)]
pub struct EngineProcess {
    child: tokio::process::Child,
    pid: u32,
    program: String,
    /// File holding the engine's stdout.
    pub stdout_log: PathBuf,
    /// File holding the engine's stderr.
    pub stderr_log: PathBuf,
    started: Instant,
}

impl EngineProcess {
    /// Starts `program` with `args`, logging to `<log_dir>/engine-{stdout,stderr}.log`.
    /// The process gets its own process group, so a terminal Ctrl-C reaches
    /// shakedown only and shakedown decides how to stop the engine.
    pub fn spawn(
        program: &Path,
        args: &[String],
        env: &[(String, String)],
        log_dir: &Path,
    ) -> std::io::Result<Self> {
        std::fs::create_dir_all(log_dir)?;
        let stdout_log = log_dir.join("engine-stdout.log");
        let stderr_log = log_dir.join("engine-stderr.log");
        let mut command = tokio::process::Command::new(program);
        command
            .args(args)
            .envs(env.iter().map(|(k, v)| (k, v)))
            .stdin(Stdio::null())
            .stdout(std::fs::File::create(&stdout_log)?)
            .stderr(std::fs::File::create(&stderr_log)?)
            .kill_on_drop(true);
        // Tokio only offers `process_group` on Unix; Windows gets no group.
        #[cfg(unix)]
        command.process_group(0);
        let child = command.spawn()?;
        let pid = child
            .id()
            .ok_or_else(|| std::io::Error::other("engine exited before it had a pid"))?;
        let program = program
            .file_name()
            .map_or_else(String::new, |n| n.to_string_lossy().into_owned());
        Ok(EngineProcess {
            child,
            pid,
            program,
            stdout_log,
            stderr_log,
            started: Instant::now(),
        })
    }

    /// Process ID.
    pub fn pid(&self) -> u32 {
        self.pid
    }

    /// Executable name, used to recognise the process after a crash.
    pub fn program(&self) -> &str {
        &self.program
    }

    /// Time since launch.
    pub fn uptime(&self) -> Duration {
        self.started.elapsed()
    }

    /// `Some(exit code)` once the process has exited (`None` code means a signal).
    pub fn exit_status(&mut self) -> Option<Option<i32>> {
        match self.child.try_wait() {
            Ok(Some(status)) => Some(status.code()),
            Ok(None) => None,
            Err(_) => Some(None),
        }
    }

    /// Both logs, stderr first, each cut to its last 256 KiB.
    pub fn logs(&self) -> String {
        [&self.stderr_log, &self.stdout_log]
            .iter()
            .map(|p| tail(p, 256 << 10))
            .collect::<Vec<_>>()
            .join("\n")
    }

    /// SIGTERM, wait up to `grace`, then SIGKILL; confirms the pid is gone.
    pub async fn stop(mut self, grace: Duration) -> StopOutcome {
        if self.exit_status().is_some() {
            return StopOutcome::Exited;
        }
        let _ = sys::send_signal(self.pid, Signal::Term);
        if tokio::time::timeout(grace, self.child.wait()).await.is_ok() {
            return StopOutcome::Exited;
        }
        let _ = self.child.start_kill();
        let _ = tokio::time::timeout(Duration::from_secs(5), self.child.wait()).await;
        if sys::is_alive(self.pid) {
            StopOutcome::StillAlive
        } else {
            StopOutcome::Killed
        }
    }
}

/// The last `max` bytes of a file, lossily decoded; empty if unreadable.
pub fn tail(path: &Path, max: u64) -> String {
    use std::io::{Read, Seek, SeekFrom};
    let Ok(mut file) = std::fs::File::open(path) else {
        return String::new();
    };
    let len = file.metadata().map_or(0, |m| m.len());
    let _ = file.seek(SeekFrom::Start(len.saturating_sub(max)));
    let mut bytes = Vec::new();
    let _ = file.read_to_end(&mut bytes);
    String::from_utf8_lossy(&bytes).into_owned()
}

/// Kills a process left over from an earlier, interrupted shakedown, but only
/// if it still runs `program` (pids get reused). Returns true if one was killed.
pub async fn kill_leftover(pid: u32, program: &str) -> bool {
    if !sys::is_alive(pid) || !runs_program(pid, program).await {
        return false;
    }
    let _ = sys::send_signal(pid, Signal::Term);
    for _ in 0..50 {
        if !sys::is_alive(pid) {
            return true;
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    let _ = sys::send_signal(pid, Signal::Kill);
    for _ in 0..50 {
        if !sys::is_alive(pid) {
            return true;
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    true
}

#[cfg(unix)]
async fn runs_program(pid: u32, program: &str) -> bool {
    let Ok(out) = tokio::process::Command::new("ps")
        .args(["-o", "comm=", "-p", &pid.to_string()])
        .output()
        .await
    else {
        return false;
    };
    let comm = String::from_utf8_lossy(&out.stdout);
    let comm = comm.trim();
    !program.is_empty()
        && Path::new(comm)
            .file_name()
            .is_some_and(|n| n.to_string_lossy() == program)
}

/// `ps` has no Windows equivalent; `tasklist`'s closest match is its CSV
/// image-name column, quoted and including the `.exe` extension.
#[cfg(windows)]
async fn runs_program(pid: u32, program: &str) -> bool {
    let Ok(out) = tokio::process::Command::new("tasklist")
        .args(["/FI", &format!("PID eq {pid}"), "/FO", "CSV", "/NH"])
        .output()
        .await
    else {
        return false;
    };
    let text = String::from_utf8_lossy(&out.stdout);
    let Some(image) = text.lines().next().and_then(|l| l.split(',').next()) else {
        return false;
    };
    let image = image.trim_matches('"');
    !program.is_empty()
        && Path::new(image)
            .file_name()
            .is_some_and(|n| n.to_string_lossy() == program)
}

/// A free localhost TCP port. Racy by nature; the engine fails fast if taken.
pub fn free_port() -> std::io::Result<u16> {
    let listener = std::net::TcpListener::bind(("127.0.0.1", 0))?;
    Ok(listener.local_addr()?.port())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The name `tasklist`/`ps` reports for the `sleep` test helper, as
    /// `kill_leftover` callers would see it (Windows processes carry `.exe`).
    #[cfg(windows)]
    const SLEEP: &str = "sleep.exe";
    #[cfg(not(windows))]
    const SLEEP: &str = "sleep";

    #[tokio::test]
    async fn stop_ends_a_process_that_ignores_nothing() {
        let dir = std::env::temp_dir().join(format!("shakedown-proc-{}", std::process::id()));
        let process = EngineProcess::spawn(Path::new("sleep"), &["30".into()], &[], &dir).unwrap();
        let pid = process.pid();
        assert!(sys::is_alive(pid));
        assert_eq!(
            process.stop(Duration::from_secs(2)).await,
            StopOutcome::Exited
        );
        assert!(!sys::is_alive(pid));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn leftovers_are_only_killed_when_the_program_matches() {
        let mut child = std::process::Command::new("sleep")
            .arg("30")
            .spawn()
            .unwrap();
        let pid = child.id();
        // Reap on another thread, as launchd would for a real orphan.
        let reaper = std::thread::spawn(move || child.wait());
        assert!(
            !kill_leftover(pid, "llama-server").await,
            "pid reuse must not kill strangers"
        );
        assert!(sys::is_alive(pid));
        assert!(kill_leftover(pid, SLEEP).await);
        assert!(reaper.join().is_ok());
        assert!(!sys::is_alive(pid));
    }
}
