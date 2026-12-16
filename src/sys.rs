//! The few OS calls std doesn't offer. On Unix these are single libc calls
//! (together with the Metal probes, the only `unsafe` in the crate); Windows
//! has no equivalent syscalls exposed the same way, so it shells out to the
//! built-in `taskkill`/`tasklist`, same as this project already does for
//! other OS-specific lookups (e.g. `ps`, `df`).
#![allow(unsafe_code)]

use std::fs::File;
use std::io;

/// Signals shakedown sends to engine processes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Signal {
    /// Ask politely.
    Term,
    /// Force.
    Kill,
}

/// Sends `signal` to `pid`. Fails with `NotFound` when the process is gone
/// (Unix only; every caller discards this error anyway).
#[cfg(unix)]
pub fn send_signal(pid: u32, signal: Signal) -> io::Result<()> {
    let pid = libc::pid_t::try_from(pid)
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "pid out of range"))?;
    if pid <= 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "refusing pid <= 0",
        ));
    }
    let sig = match signal {
        Signal::Term => libc::SIGTERM,
        Signal::Kill => libc::SIGKILL,
    };
    // SAFETY: kill(2) takes plain integers; a positive pid targets one process.
    let rc = unsafe { libc::kill(pid, sig) };
    if rc == 0 {
        return Ok(());
    }
    let err = io::Error::last_os_error();
    match err.raw_os_error() {
        Some(libc::ESRCH) => Err(io::Error::new(io::ErrorKind::NotFound, err)),
        _ => Err(err),
    }
}

/// True while a process with this pid exists (zombies included).
#[cfg(unix)]
pub fn is_alive(pid: u32) -> bool {
    let Ok(pid) = libc::pid_t::try_from(pid) else {
        return false;
    };
    if pid <= 0 {
        return false;
    }
    // SAFETY: signal 0 only checks that the process exists.
    let rc = unsafe { libc::kill(pid, 0) };
    rc == 0 || io::Error::last_os_error().raw_os_error() == Some(libc::EPERM)
}

/// Terminates `pid`. Windows has no remote graceful-terminate signal, so
/// both `Signal::Term` and `Signal::Kill` force-kill immediately; the grace
/// period a caller waits between them (see `EngineProcess::stop`) just has
/// no effect here. Every caller discards this function's error anyway.
#[cfg(windows)]
pub fn send_signal(pid: u32, _signal: Signal) -> io::Result<()> {
    if pid == 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "refusing pid 0",
        ));
    }
    let output = std::process::Command::new("taskkill")
        .args(["/PID", &pid.to_string(), "/F"])
        .output()?;
    if output.status.success() {
        Ok(())
    } else {
        Err(io::Error::other(
            String::from_utf8_lossy(&output.stderr).into_owned(),
        ))
    }
}

/// True while a process with this pid exists.
#[cfg(windows)]
pub fn is_alive(pid: u32) -> bool {
    if pid == 0 {
        return false;
    }
    let Ok(out) = std::process::Command::new("tasklist")
        .args(["/FI", &format!("PID eq {pid}"), "/NH"])
        .output()
    else {
        return false;
    };
    String::from_utf8_lossy(&out.stdout).contains(&pid.to_string())
}

/// Turns off the page cache for reads and writes on `file`, so the SSD probe
/// measures the drive. A no-op off macOS until the Linux probe lands.
pub fn disable_page_cache(file: &File) -> io::Result<()> {
    #[cfg(target_os = "macos")]
    {
        use std::os::fd::AsRawFd;
        // SAFETY: fcntl(F_NOCACHE) on an fd we own; no pointers involved.
        let rc = unsafe { libc::fcntl(file.as_raw_fd(), libc::F_NOCACHE, 1) };
        if rc == -1 {
            return Err(io::Error::last_os_error());
        }
    }
    #[cfg(not(target_os = "macos"))]
    let _ = file;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn own_process_is_alive_and_bad_pids_are_not() {
        assert!(is_alive(std::process::id()));
        assert!(!is_alive(0));
        assert!(!is_alive(u32::MAX));
    }

    #[test]
    fn refuses_to_signal_process_groups() {
        assert!(send_signal(0, Signal::Term).is_err());
    }
}
