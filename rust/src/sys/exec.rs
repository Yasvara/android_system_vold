// Copyright (C) 2026 Yasvara OS
// SPDX-License-Identifier: Apache-2.0

//! Subprocess execution with SELinux `setexeccon`, pipe capture, and timeout supervision.
//!
//! Mirrors `ForkExecvp`, `ForkExecvpTimeout`, `ForkExecvpAsync`, and `ForkTimeout`
//! in `system/vold/Utils.cpp`.

use std::ffi::{c_char, c_int, c_void, CString};
use std::ptr;
use std::time::Duration;

use super::selinux;
use super::{VoldError, VoldResult};

const STDIN_FILENO: c_int = 0;
const STDOUT_FILENO: c_int = 1;
const STDERR_FILENO: c_int = 2;

const O_CLOEXEC: c_int = 0o2000000;
const EINTR: i32 = 4;
const ECHILD: i32 = 10;
const ETIMEDOUT: i32 = 110;
const SIGTERM: c_int = 15;
const EXIT_FAILURE: c_int = 1;

extern "C" {
    fn fork() -> c_int;
    fn execvp(file: *const c_char, argv: *const *const c_char) -> c_int;
    fn _exit(status: c_int) -> !;
    fn abort() -> !;
    fn pipe2(pipefd: *mut c_int, flags: c_int) -> c_int;
    fn dup2(oldfd: c_int, newfd: c_int) -> c_int;
    fn close(fd: c_int) -> c_int;
    fn read(fd: c_int, buf: *mut c_void, count: usize) -> isize;
    fn wait(status: *mut c_int) -> c_int;
    fn waitpid(pid: c_int, status: *mut c_int, options: c_int) -> c_int;
    fn kill(pid: c_int, sig: c_int) -> c_int;
}

#[inline]
const fn wifexited(status: c_int) -> bool {
    (status & 0x7f) == 0
}

#[inline]
const fn wexitstatus(status: c_int) -> c_int {
    (status >> 8) & 0xff
}

/// Converts string arguments into NUL-terminated `CString` storage + NULL-terminated `argv`.
fn build_argv(args: &[String]) -> VoldResult<(Vec<CString>, Vec<*const c_char>)> {
    if args.is_empty() {
        return Err(VoldError::InvalidInput("empty argv".to_string()));
    }
    let mut cstrings = Vec::with_capacity(args.len());
    for arg in args {
        let cs = CString::new(arg.as_str())
            .map_err(|_| VoldError::InvalidInput("NUL byte in exec argument".to_string()))?;
        cstrings.push(cs);
    }
    let mut ptrs: Vec<*const c_char> = Vec::with_capacity(cstrings.len() + 1);
    for cs in &cstrings {
        ptrs.push(cs.as_ptr());
    }
    ptrs.push(ptr::null());
    Ok((cstrings, ptrs))
}

/// Reads all bytes from `fd` into newline-delimited `String` lines (preserving `fgets`
/// semantics of `ReadLinesFromFdAndLog` in `Utils.cpp`), then closes `fd`.
fn read_lines_from_fd(fd: c_int) -> VoldResult<Vec<String>> {
    let mut raw = Vec::with_capacity(4096);
    let mut buf = [0u8; 4096];

    loop {
        let n = unsafe { read(fd, buf.as_mut_ptr() as *mut c_void, buf.len()) };
        if n > 0 {
            raw.extend_from_slice(&buf[..n as usize]);
        } else if n == 0 {
            break;
        } else {
            let err = VoldError::last_errno();
            if err.raw_errno() == Some(EINTR) {
                continue;
            }
            unsafe {
                let _ = close(fd);
            }
            return Err(err);
        }
    }
    unsafe {
        let _ = close(fd);
    }

    let mut lines = Vec::new();
    let mut start = 0usize;
    for (i, &b) in raw.iter().enumerate() {
        if b == b'\n' {
            lines.push(String::from_utf8_lossy(&raw[start..=i]).into_owned());
            start = i + 1;
        }
    }
    if start < raw.len() {
        lines.push(String::from_utf8_lossy(&raw[start..]).into_owned());
    }
    Ok(lines)
}

/// Waits for `pid` with `EINTR` retry and translates `WIFEXITED`/`WEXITSTATUS`.
fn wait_child_status(pid: c_int) -> VoldResult<i32> {
    let mut status: c_int = 0;
    loop {
        let rc = unsafe { waitpid(pid, &mut status, 0) };
        if rc == -1 {
            let err = VoldError::last_errno();
            if err.raw_errno() == Some(EINTR) {
                continue;
            }
            return Err(err);
        }
        break;
    }

    if !wifexited(status) {
        return Err(VoldError::Errno(ECHILD));
    }
    Ok(wexitstatus(status))
}

/// Forks and executes `args` with an optional SELinux `context` (`setexeccon`), capturing
/// stdout (and optionally stderr when `capture_stderr` is true) into `output`.
///
/// Returns `Ok(0)` on clean exit, `Ok(exit_code)` when the child exits with a non-zero code
/// (mirroring AOSP `ForkExecvp` returning `WEXITSTATUS(status)`), or `Err(VoldError)` on
/// fork/pipe/wait/signal failure.
pub fn fork_execvp_full(
    args: &[String],
    mut output: Option<&mut Vec<String>>,
    context: Option<&str>,
    capture_stderr: bool,
) -> VoldResult<i32> {
    let (_cstrings, argv) = build_argv(args)?;
    let c_ctx = match context {
        Some(ctx) => Some(
            CString::new(ctx)
                .map_err(|_| VoldError::InvalidInput("NUL byte in SELinux context".to_string()))?,
        ),
        None => None,
    };

    let mut pipefds: [c_int; 2] = [-1, -1];
    if unsafe { pipe2(pipefds.as_mut_ptr(), O_CLOEXEC) } != 0 {
        return Err(VoldError::last_errno());
    }
    let read_fd = pipefds[0];
    let write_fd = pipefds[1];

    let pid = unsafe { fork() };
    if pid == 0 {
        // Child process: only async-signal-safe calls from here until execvp/_exit.
        if let Some(ref ctx) = c_ctx {
            if selinux::set_exec_con(Some(ctx.as_c_str())).is_err() {
                unsafe { abort() };
            }
        }
        unsafe {
            let _ = close(read_fd);
            if dup2(write_fd, STDOUT_FILENO) == -1 {
                _exit(EXIT_FAILURE);
            }
            if capture_stderr && dup2(write_fd, STDERR_FILENO) == -1 {
                _exit(EXIT_FAILURE);
            }
            let _ = close(write_fd);
            execvp(argv[0], argv.as_ptr());
            _exit(EXIT_FAILURE);
        }
    }

    if pid < 0 {
        let err = VoldError::last_errno();
        unsafe {
            let _ = close(read_fd);
            let _ = close(write_fd);
        }
        return Err(err);
    }

    // Parent process.
    unsafe {
        let _ = close(write_fd);
    }
    let lines = read_lines_from_fd(read_fd)?;
    if let Some(out) = output.as_deref_mut() {
        *out = lines;
    }

    wait_child_status(pid)
}

/// Mirrors `android::vold::ForkExecvp(args, output, context)`.
pub fn fork_execvp(
    args: &[String],
    output: Option<&mut Vec<String>>,
    context: Option<&str>,
) -> VoldResult<i32> {
    fork_execvp_full(args, output, context, false)
}

/// Mirrors `android::vold::ForkExecvpAsync(args, context)` — forks a detached child with
/// closed stdio and optional `setexeccon`, returning the child PID.
pub fn fork_execvp_async(args: &[String], context: Option<&str>) -> VoldResult<i32> {
    let (_cstrings, argv) = build_argv(args)?;
    let c_ctx = match context {
        Some(ctx) => Some(
            CString::new(ctx)
                .map_err(|_| VoldError::InvalidInput("NUL byte in SELinux context".to_string()))?,
        ),
        None => None,
    };

    let pid = unsafe { fork() };
    if pid == 0 {
        unsafe {
            let _ = close(STDIN_FILENO);
            let _ = close(STDOUT_FILENO);
            let _ = close(STDERR_FILENO);
        }
        if let Some(ref ctx) = c_ctx {
            if selinux::set_exec_con(Some(ctx.as_c_str())).is_err() {
                unsafe { abort() };
            }
        }
        unsafe {
            execvp(argv[0], argv.as_ptr());
            _exit(EXIT_FAILURE);
        }
    }
    if pid < 0 {
        return Err(VoldError::last_errno());
    }
    Ok(pid)
}

/// Mirrors `android::vold::ForkExecvpTimeout(args, timeout, context)`.
///
/// Forks a supervisor process that spawns both the target command and a timer child,
/// waits for whichever finishes first, terminates the other, and propagates exit status
/// (or `ETIMEDOUT` = 110 on timeout).
pub fn fork_execvp_timeout(
    args: &[String],
    timeout: Duration,
    context: Option<&str>,
) -> VoldResult<i32> {
    let (_cstrings, argv) = build_argv(args)?;
    let c_ctx = match context {
        Some(ctx) => Some(
            CString::new(ctx)
                .map_err(|_| VoldError::InvalidInput("NUL byte in SELinux context".to_string()))?,
        ),
        None => None,
    };

    let supervisor_pid = unsafe { fork() };
    if supervisor_pid == 0 {
        // Spawn workload child.
        let child_pid = unsafe { fork() };
        if child_pid == 0 {
            unsafe {
                let _ = close(STDIN_FILENO);
                let _ = close(STDOUT_FILENO);
                let _ = close(STDERR_FILENO);
            }
            if let Some(ref ctx) = c_ctx {
                if selinux::set_exec_con(Some(ctx.as_c_str())).is_err() {
                    unsafe { abort() };
                }
            }
            unsafe {
                execvp(argv[0], argv.as_ptr());
                _exit(EXIT_FAILURE);
            }
        }
        if child_pid < 0 {
            unsafe { _exit(EXIT_FAILURE) };
        }

        // Spawn timer child.
        let timer_pid = unsafe { fork() };
        if timer_pid == 0 {
            std::thread::sleep(timeout);
            unsafe { _exit(ETIMEDOUT) };
        }
        if timer_pid < 0 {
            unsafe {
                let _ = kill(child_pid, SIGTERM);
                _exit(EXIT_FAILURE);
            }
        }

        let mut status: c_int = 0;
        let finished = unsafe { wait(&mut status) };
        unsafe {
            if finished == child_pid {
                let _ = kill(timer_pid, SIGTERM);
            } else {
                let _ = kill(child_pid, SIGTERM);
            }
            if !wifexited(status) {
                _exit(ECHILD);
            }
            _exit(wexitstatus(status));
        }
    }

    if supervisor_pid < 0 {
        return Err(VoldError::last_errno());
    }
    wait_child_status(supervisor_pid)
}

/// Mirrors `android::vold::ForkTimeout(func, args, timeout)`.
///
/// Runs `func` inside a forked child supervised by a timeout child; kills whichever
/// finishes second and returns the child's exit code (or `ETIMEDOUT` = 110).
pub fn fork_timeout<F>(timeout: Duration, func: F) -> VoldResult<i32>
where
    F: FnOnce() -> i32,
{
    let supervisor_pid = unsafe { fork() };
    if supervisor_pid == 0 {
        let worker_pid = unsafe { fork() };
        if worker_pid == 0 {
            let rc = func();
            unsafe { _exit(rc) };
        }
        if worker_pid < 0 {
            unsafe { _exit(EXIT_FAILURE) };
        }

        let timer_pid = unsafe { fork() };
        if timer_pid == 0 {
            std::thread::sleep(timeout);
            unsafe { _exit(ETIMEDOUT) };
        }
        if timer_pid < 0 {
            unsafe {
                let _ = kill(worker_pid, SIGTERM);
                _exit(EXIT_FAILURE);
            }
        }

        let mut status: c_int = 0;
        let finished = unsafe { wait(&mut status) };
        unsafe {
            if finished == worker_pid {
                let _ = kill(timer_pid, SIGTERM);
            } else {
                let _ = kill(worker_pid, SIGTERM);
            }
            if !wifexited(status) {
                _exit(ECHILD);
            }
            _exit(wexitstatus(status));
        }
    }

    if supervisor_pid < 0 {
        return Err(VoldError::last_errno());
    }
    wait_child_status(supervisor_pid)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fork_execvp_captures_stdout() {
        let args = vec!["/bin/echo".to_string(), "vold_test_ok".to_string()];
        let mut out = Vec::new();
        let rc = fork_execvp(&args, Some(&mut out), None).expect("fork_execvp");
        assert_eq!(rc, 0);
        assert_eq!(out, vec!["vold_test_ok\n".to_string()]);
    }

    #[test]
    fn fork_timeout_propagates_exit_code() {
        let rc = fork_timeout(Duration::from_secs(2), || 0).expect("fork_timeout");
        assert_eq!(rc, 0);
    }
}
