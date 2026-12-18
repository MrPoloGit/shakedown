//! Samples memory while a run is measured: engine peak memory, system memory,
//! and swap. Swap growth raises an alarm, since swapped numbers are meaningless.

use std::time::Duration;

use serde::Serialize;
use tokio::sync::watch;
use tokio::task::JoinHandle;

use crate::core::Bytes;
use crate::discover::{self, MemoryState, Pressure};

/// Swap growth during a run that counts as swapping. Small changes are normal
/// background noise on macOS.
pub const SWAP_GROWTH_LIMIT: Bytes = Bytes(256 << 20);
/// Processes using more than this are named in the idle check.
const BIG_PROCESS: Bytes = Bytes(2 << 30);

/// What the sampler saw.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
pub struct TelemetrySummary {
    /// Highest resident memory of the engine process.
    pub peak_process: Option<Bytes>,
    /// Highest system memory in use.
    pub peak_system: Option<Bytes>,
    /// Largest swap growth over the baseline.
    pub swap_growth: Bytes,
    /// Samples taken.
    pub samples: u32,
}

/// A background sampler for one engine process.
pub struct Sampler {
    stop: watch::Sender<bool>,
    alarm: watch::Receiver<bool>,
    task: Option<JoinHandle<TelemetrySummary>>,
}

impl Drop for Sampler {
    fn drop(&mut self) {
        // A run that failed mid-way drops its sampler; don't leave it running.
        let _ = self.stop.send(true);
        if let Some(task) = self.task.take() {
            task.abort();
        }
    }
}

impl Sampler {
    /// Starts sampling `pid` every `interval`, comparing swap with `baseline`.
    /// `pid` is `None` for a connect-only engine: shakedown doesn't own its
    /// process, so only system-wide memory and swap are tracked.
    pub fn start(pid: Option<u32>, baseline: MemoryState, interval: Duration) -> Sampler {
        let (stop, mut stopped) = watch::channel(false);
        let (alarm_tx, alarm) = watch::channel(false);
        let task = tokio::spawn(async move {
            let mut summary = TelemetrySummary::default();
            loop {
                sample(pid, baseline, &mut summary, &alarm_tx).await;
                tokio::select! {
                    _ = tokio::time::sleep(interval) => {}
                    _ = stopped.changed() => break,
                }
            }
            summary
        });
        Sampler {
            stop,
            alarm,
            task: Some(task),
        }
    }

    /// Resolves when swap has grown past the limit; never resolves otherwise.
    pub async fn swapping(&self) {
        let mut alarm = self.alarm.clone();
        let _ = alarm.wait_for(|on| *on).await;
        if !*alarm.borrow() {
            std::future::pending::<()>().await;
        }
    }

    /// Stops sampling and returns the summary.
    pub async fn finish(mut self) -> TelemetrySummary {
        let _ = self.stop.send(true);
        match self.task.take() {
            Some(task) => task.await.unwrap_or_default(),
            None => TelemetrySummary::default(),
        }
    }
}

async fn sample(
    pid: Option<u32>,
    baseline: MemoryState,
    summary: &mut TelemetrySummary,
    alarm: &watch::Sender<bool>,
) {
    if let Some(rss) = match pid {
        Some(pid) => process_rss(pid).await,
        None => None,
    } {
        summary.peak_process = Some(summary.peak_process.map_or(rss, |p| p.max(rss)));
    }
    let state = tokio::task::spawn_blocking(discover::memory_state).await;
    if let Ok(Ok(state)) = state {
        summary.peak_system = Some(
            summary
                .peak_system
                .map_or(state.used, |p| p.max(state.used)),
        );
        let growth = Bytes(state.swap_used.0.saturating_sub(baseline.swap_used.0));
        summary.swap_growth = summary.swap_growth.max(growth);
        if growth > SWAP_GROWTH_LIMIT {
            let _ = alarm.send(true);
        }
    }
    summary.samples += 1;
}

/// Resident memory of a process and everything it started, from `ps`. Engines
/// like Ollama keep the model in a child process, so the parent alone says little.
#[cfg(unix)]
pub async fn process_rss(pid: u32) -> Option<Bytes> {
    let out = tokio::process::Command::new("ps")
        .args(["-Ao", "pid=,ppid=,rss="])
        .output()
        .await
        .ok()?;
    tree_rss(&String::from_utf8_lossy(&out.stdout), pid)
}

/// Same as the Unix version, but `ps` doesn't exist here: ask WMI through
/// PowerShell for every process's id, parent id and working set instead.
#[cfg(windows)]
pub async fn process_rss(pid: u32) -> Option<Bytes> {
    let out = tokio::process::Command::new("powershell")
        .args([
            "-NoProfile",
            "-NonInteractive",
            "-Command",
            "Get-CimInstance Win32_Process | ForEach-Object { \"$($_.ProcessId) $($_.ParentProcessId) $([math]::Floor($_.WorkingSetSize / 1024))\" }",
        ])
        .output()
        .await
        .ok()?;
    tree_rss(&String::from_utf8_lossy(&out.stdout), pid)
}

/// Sums `rss` over `root` and its descendants in `ps -Ao pid=,ppid=,rss=` output.
/// `None` when `root` isn't listed.
pub fn tree_rss(text: &str, root: u32) -> Option<Bytes> {
    let rows: Vec<(u32, u32, u64)> = text
        .lines()
        .filter_map(|line| {
            let mut fields = line.split_whitespace();
            Some((
                fields.next()?.parse().ok()?,
                fields.next()?.parse().ok()?,
                fields.next()?.parse().ok()?,
            ))
        })
        .collect();
    rows.iter().find(|r| r.0 == root)?;
    let mut members = vec![root];
    let mut total_kib = 0u64;
    let mut next = 0;
    while next < members.len() {
        let parent = members[next];
        next += 1;
        for &(pid, ppid, rss) in &rows {
            if pid == parent {
                total_kib += rss;
            } else if ppid == parent && !members.contains(&pid) {
                members.push(pid);
            }
        }
    }
    Some(Bytes(total_kib * 1024))
}

/// Warnings about a busy machine before a run: memory pressure and big processes.
pub async fn idle_check(state: &MemoryState) -> Vec<String> {
    let mut warnings = Vec::new();
    if matches!(state.pressure, Pressure::Warning | Pressure::Critical) {
        warnings.push(format!(
            "memory pressure is {:?} before the run; results may be slower than this machine can do",
            state.pressure
        ));
    }
    if let Ok(out) = tokio::process::Command::new("ps")
        .args(["-Ao", "rss=,comm="])
        .output()
        .await
    {
        let text = String::from_utf8_lossy(&out.stdout);
        let mut big = big_processes(&text);
        big.truncate(3);
        if !big.is_empty() {
            let list: Vec<String> = big
                .iter()
                .map(|(n, b)| format!("{n} ({})", b.human()))
                .collect();
            warnings.push(format!("large processes are running: {}", list.join(", ")));
        }
    }
    warnings
}

/// Parses `ps -Ao rss=,comm=` and returns processes over the size limit, biggest first.
pub fn big_processes(text: &str) -> Vec<(String, Bytes)> {
    let mut out: Vec<(String, Bytes)> = text
        .lines()
        .filter_map(|line| {
            let line = line.trim();
            let (rss, comm) = line.split_once(char::is_whitespace)?;
            let bytes = Bytes(rss.parse::<u64>().ok()? * 1024);
            let name = std::path::Path::new(comm.trim())
                .file_name()?
                .to_string_lossy()
                .into_owned();
            (bytes > BIG_PROCESS).then_some((name, bytes))
        })
        .collect();
    out.sort_by_key(|(_, b)| std::cmp::Reverse(*b));
    out
}

/// Waits until system memory drops back near `baseline`, up to `timeout`.
/// Returns the last reading if it never did.
pub async fn wait_memory_settled(
    baseline: Bytes,
    tolerance: Bytes,
    timeout: Duration,
) -> Result<(), Bytes> {
    let deadline = tokio::time::Instant::now() + timeout;
    loop {
        let used = tokio::task::spawn_blocking(discover::memory_state)
            .await
            .ok()
            .and_then(Result::ok)
            .map(|s| s.used);
        match used {
            Some(used) if used.0 <= baseline.0 + tolerance.0 => return Ok(()),
            None => return Ok(()),
            Some(used) if tokio::time::Instant::now() >= deadline => return Err(used),
            Some(_) => tokio::time::sleep(Duration::from_millis(500)).await,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tree_rss_sums_the_process_and_its_descendants_only() {
        // pid ppid rss(KiB): 10 has children 11 and 12; 12 has child 13; 20 is unrelated.
        let ps = "10 1 100\n11 10 200\n12 10 300\n13 12 400\n20 1 9999\n";
        assert_eq!(tree_rss(ps, 10), Some(Bytes(1000 * 1024)));
        assert_eq!(tree_rss(ps, 12), Some(Bytes(700 * 1024)));
        assert_eq!(tree_rss(ps, 13), Some(Bytes(400 * 1024)));
        assert_eq!(tree_rss(ps, 99), None, "a process that isn't listed");
    }

    #[test]
    fn names_only_big_processes_biggest_first() {
        let ps = "  1024 /usr/libexec/small\n 4194304 /Applications/Big.app/Contents/MacOS/Big\n 3145728 llama-server\n";
        let big = big_processes(ps);
        assert_eq!(big.len(), 2);
        assert_eq!(big[0].0, "Big");
        assert_eq!(big[1], ("llama-server".to_owned(), Bytes(3 << 30)));
    }

    #[tokio::test]
    async fn reads_own_resident_memory() {
        let rss = process_rss(std::process::id()).await;
        assert!(rss.is_some_and(|b| b.0 > 0));
    }
}
