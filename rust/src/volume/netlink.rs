// Copyright (C) 2026 Yasvara OS
// SPDX-License-Identifier: Apache-2.0

//! Pure Rust `NetlinkManager` and `NetlinkHandler` for Android 17 `vold`.
//!
//! Mirrors `NetlinkManager.cpp` and `NetlinkHandler.cpp`:
//! - Opens an `AF_NETLINK` / `NETLINK_KOBJECT_UEVENT` datagram socket (`SOCK_CLOEXEC`)
//! - Configures `SO_RCVBUFFORCE` (256 KiB) with `SO_RCVBUF` fallback and `SO_PASSCRED`
//! - Binds to multicast group `0xffffffff`
//! - Runs a dedicated listener thread using `poll(2)` + a self-pipe wakeup for clean shutdown
//! - Parses kernel uevents zero-copy via `crate::netlink_parse::parse_uevent`
//! - Dispatches `subsystem == "block"` events to [`BlockEventSink`] (implemented by `VolumeManager`).

#![allow(clippy::all)]
#![allow(unsafe_op_in_unsafe_fn)]

use std::os::unix::io::RawFd;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread::{self, JoinHandle};

use crate::netlink_parse::{
    parse_uevent, VoldUeventInfo, VOLD_UEVENT_ACTION_ADD, VOLD_UEVENT_ACTION_BIND,
    VOLD_UEVENT_ACTION_CHANGE, VOLD_UEVENT_ACTION_MOVE, VOLD_UEVENT_ACTION_OFFLINE,
    VOLD_UEVENT_ACTION_ONLINE, VOLD_UEVENT_ACTION_REMOVE, VOLD_UEVENT_ACTION_UNBIND,
    VOLD_UEVENT_ACTION_UNKNOWN, VOLD_UEVENT_FIELD_NONE,
};

use super::{VolumeError, VolumeResult, EINTR};

// ============================================================================
// Linux Netlink & Poll Constants / Structs
// ============================================================================

const AF_NETLINK: i32 = 16;
const PF_NETLINK: i32 = AF_NETLINK;
const SOCK_DGRAM: i32 = 2;
const SOCK_CLOEXEC: i32 = 0o2000000;
const NETLINK_KOBJECT_UEVENT: i32 = 15;

const SOL_SOCKET: i32 = 1;
const SO_RCVBUF: i32 = 8;
const SO_PASSCRED: i32 = 16;
const SO_RCVBUFFORCE: i32 = 33;

const POLLIN: i16 = 0x0001;

/// Default uevent socket receive buffer size (256 KiB, matching `NetlinkManager.cpp`).
pub const NETLINK_RCVBUF_SIZE: i32 = 256 * 1024;

/// Maximum single kernel uevent datagram buffer size.
pub const NETLINK_MAX_MSG_BYTES: usize = 8192;

#[repr(C)]
struct SockAddrNl {
    nl_family: u16,
    nl_pad: u16,
    nl_pid: u32,
    nl_groups: u32,
}

#[repr(C)]
struct PollFd {
    fd: i32,
    events: i16,
    revents: i16,
}

extern "C" {
    fn socket(domain: i32, ty: i32, protocol: i32) -> i32;
    fn setsockopt(
        sockfd: i32,
        level: i32,
        optname: i32,
        optval: *const u8,
        optlen: u32,
    ) -> i32;
    fn bind(sockfd: i32, addr: *const SockAddrNl, addrlen: u32) -> i32;
    fn recv(sockfd: i32, buf: *mut u8, len: usize, flags: i32) -> isize;
    fn poll(fds: *mut PollFd, nfds: u64, timeout: i32) -> i32;
    fn pipe2(pipefd: *mut i32, flags: i32) -> i32;
    fn write(fd: i32, buf: *const std::ffi::c_void, count: usize) -> isize;
    fn read(fd: i32, buf: *mut std::ffi::c_void, count: usize) -> isize;
    fn close(fd: i32) -> i32;
    fn getpid() -> i32;
}

// ============================================================================
// Parsed NetlinkEvent & Action Enum
// ============================================================================

/// Strongly typed kernel uevent action matching `NetlinkEvent::Action`.
#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum NetlinkAction {
    Unknown = VOLD_UEVENT_ACTION_UNKNOWN,
    Add = VOLD_UEVENT_ACTION_ADD,
    Remove = VOLD_UEVENT_ACTION_REMOVE,
    Change = VOLD_UEVENT_ACTION_CHANGE,
    Move = VOLD_UEVENT_ACTION_MOVE,
    Online = VOLD_UEVENT_ACTION_ONLINE,
    Offline = VOLD_UEVENT_ACTION_OFFLINE,
    Bind = VOLD_UEVENT_ACTION_BIND,
    Unbind = VOLD_UEVENT_ACTION_UNBIND,
}

impl NetlinkAction {
    #[inline]
    pub const fn from_raw(code: i32) -> Self {
        match code {
            VOLD_UEVENT_ACTION_ADD => Self::Add,
            VOLD_UEVENT_ACTION_REMOVE => Self::Remove,
            VOLD_UEVENT_ACTION_CHANGE => Self::Change,
            VOLD_UEVENT_ACTION_MOVE => Self::Move,
            VOLD_UEVENT_ACTION_ONLINE => Self::Online,
            VOLD_UEVENT_ACTION_OFFLINE => Self::Offline,
            VOLD_UEVENT_ACTION_BIND => Self::Bind,
            VOLD_UEVENT_ACTION_UNBIND => Self::Unbind,
            _ => Self::Unknown,
        }
    }
}

/// Owned, validated representation of a Linux kernel uevent parsed via `netlink_parse`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NetlinkEvent {
    pub action: NetlinkAction,
    pub subsystem: String,
    pub devpath: String,
    pub devtype: String,
    pub major: Option<u32>,
    pub minor: Option<u32>,
    pub partn: Option<u32>,
    pub diskseq: u64,
}

impl NetlinkEvent {
    /// Parses a raw NUL-delimited kernel uevent packet using `crate::netlink_parse::parse_uevent`.
    pub fn from_raw_packet(buf: &[u8]) -> Option<Self> {
        let info = parse_uevent(buf)?;
        Some(Self::from_parsed_info(buf, &info))
    }

    /// Converts a zero-copy [`VoldUeventInfo`] + backing buffer into a [`NetlinkEvent`].
    pub fn from_parsed_info(buf: &[u8], info: &VoldUeventInfo) -> Self {
        let slice_str = |off: u32, len: u32| -> String {
            let start = off as usize;
            let end = start.saturating_add(len as usize);
            if len == 0 || end > buf.len() {
                String::new()
            } else {
                String::from_utf8_lossy(&buf[start..end]).into_owned()
            }
        };

        let major = if info.major != VOLD_UEVENT_FIELD_NONE && info.major >= 0 {
            Some(info.major as u32)
        } else {
            None
        };
        let minor = if info.minor != VOLD_UEVENT_FIELD_NONE && info.minor >= 0 {
            Some(info.minor as u32)
        } else {
            None
        };
        let partn = if info.partn != VOLD_UEVENT_FIELD_NONE && info.partn >= 0 {
            Some(info.partn as u32)
        } else {
            None
        };

        Self {
            action: NetlinkAction::from_raw(info.action),
            subsystem: slice_str(info.subsystem_off, info.subsystem_len),
            devpath: slice_str(info.devpath_off, info.devpath_len),
            devtype: slice_str(info.devtype_off, info.devtype_len),
            major,
            minor,
            partn,
            diskseq: info.diskseq,
        }
    }

    /// Returns `true` if this event belongs to the `"block"` subsystem.
    #[inline]
    pub fn is_block_subsystem(&self) -> bool {
        self.subsystem == "block"
    }

    /// Returns `true` if this event is a whole-disk (`DEVTYPE=disk`) block event.
    #[inline]
    pub fn is_disk(&self) -> bool {
        self.is_block_subsystem() && self.devtype == "disk"
    }
}

/// Sink trait implemented by `VolumeManager` (and test doubles) to receive
/// `"block"` subsystem netlink events.
pub trait BlockEventSink: Send + Sync {
    fn handle_block_event(&self, evt: &NetlinkEvent);
}

// ============================================================================
// NetlinkHandler
// ============================================================================

/// Reads raw uevent packets from a netlink socket (or injected packet stream)
/// and dispatches `"block"` subsystem events to a [`BlockEventSink`].
pub struct NetlinkHandler {
    sock_fd: RawFd,
    wake_read_fd: RawFd,
    wake_write_fd: RawFd,
    running: Arc<AtomicBool>,
    sink: Arc<dyn BlockEventSink>,
    thread: Option<JoinHandle<()>>,
}

impl NetlinkHandler {
    /// Creates a new `NetlinkHandler` taking ownership of `sock_fd`.
    pub fn new(sock_fd: RawFd, sink: Arc<dyn BlockEventSink>) -> VolumeResult<Self> {
        if sock_fd < 0 {
            return Err(VolumeError::InvalidInput("negative netlink socket fd".into()));
        }
        let mut fds = [-1i32; 2];
        let rc = unsafe { pipe2(fds.as_mut_ptr(), SOCK_CLOEXEC) };
        if rc != 0 {
            return Err(VolumeError::last_errno());
        }
        Ok(Self {
            sock_fd,
            wake_read_fd: fds[0],
            wake_write_fd: fds[1],
            running: Arc::new(AtomicBool::new(false)),
            sink,
            thread: None,
        })
    }

    /// Starts the background uevent listener thread.
    pub fn start(&mut self) -> VolumeResult<()> {
        if self.running.swap(true, Ordering::AcqRel) {
            return Err(VolumeError::Busy("NetlinkHandler already started".into()));
        }
        let sock_fd = self.sock_fd;
        let wake_read_fd = self.wake_read_fd;
        let running = Arc::clone(&self.running);
        let sink = Arc::clone(&self.sink);

        let handle = thread::Builder::new()
            .name("vold-netlink".to_string())
            .spawn(move || {
                Self::listener_loop(sock_fd, wake_read_fd, &running, sink.as_ref());
            })
            .map_err(|e| {
                self.running.store(false, Ordering::Release);
                VolumeError::Io(format!("failed to spawn netlink listener thread: {}", e))
            })?;

        self.thread = Some(handle);
        Ok(())
    }

    /// Signals the listener thread to stop and joins it cleanly.
    pub fn stop(&mut self) {
        if self.running.swap(false, Ordering::AcqRel) {
            let byte: u8 = 1;
            if self.wake_write_fd >= 0 {
                unsafe {
                    let _ = write(self.wake_write_fd, &byte as *const u8 as *const std::ffi::c_void, 1);
                }
            }
        }
        if let Some(handle) = self.thread.take() {
            let _ = handle.join();
        }
    }

    /// Returns `true` if the listener thread is currently active.
    #[inline]
    pub fn is_running(&self) -> bool {
        self.running.load(Ordering::Acquire)
    }

    /// Synchronous single-packet dispatch helper (also used directly in unit tests).
    pub fn dispatch_packet(packet: &[u8], sink: &dyn BlockEventSink) -> bool {
        let evt = match NetlinkEvent::from_raw_packet(packet) {
            Some(e) => e,
            None => return false,
        };
        Self::on_event(&evt, sink);
        true
    }

    /// Filters parsed events to `subsystem == "block"` and forwards to `sink`.
    pub fn on_event(evt: &NetlinkEvent, sink: &dyn BlockEventSink) {
        if evt.subsystem.is_empty() {
            return;
        }
        if evt.is_block_subsystem() {
            sink.handle_block_event(evt);
        }
    }

    fn listener_loop(
        sock_fd: RawFd,
        wake_read_fd: RawFd,
        running: &AtomicBool,
        sink: &dyn BlockEventSink,
    ) {
        let mut buf = vec![0u8; NETLINK_MAX_MSG_BYTES];
        let mut drain = [0u8; 32];

        while running.load(Ordering::Acquire) {
            let mut pfds = [
                PollFd {
                    fd: sock_fd,
                    events: POLLIN,
                    revents: 0,
                },
                PollFd {
                    fd: wake_read_fd,
                    events: POLLIN,
                    revents: 0,
                },
            ];

            let rc = unsafe { poll(pfds.as_mut_ptr(), 2, -1) };
            if rc < 0 {
                let err = VolumeError::last_errno();
                if err == VolumeError::Errno(EINTR) {
                    continue;
                }
                break;
            }

            if (pfds[1].revents & POLLIN) != 0 {
                unsafe {
                    let _ = read(wake_read_fd, drain.as_mut_ptr() as *mut std::ffi::c_void, drain.len());
                }
                if !running.load(Ordering::Acquire) {
                    break;
                }
            }

            if (pfds[0].revents & POLLIN) != 0 {
                let n = unsafe { recv(sock_fd, buf.as_mut_ptr(), buf.len(), 0) };
                if n > 0 {
                    let len = (n as usize).min(buf.len());
                    Self::dispatch_packet(&buf[..len], sink);
                } else if n < 0 {
                    let err = VolumeError::last_errno();
                    if err == VolumeError::Errno(EINTR) {
                        continue;
                    }
                    break;
                }
            }
        }
    }
}

impl Drop for NetlinkHandler {
    fn drop(&mut self) {
        self.stop();
        if self.sock_fd >= 0 {
            unsafe {
                close(self.sock_fd);
            }
            self.sock_fd = -1;
        }
        if self.wake_read_fd >= 0 {
            unsafe {
                close(self.wake_read_fd);
            }
            self.wake_read_fd = -1;
        }
        if self.wake_write_fd >= 0 {
            unsafe {
                close(self.wake_write_fd);
            }
            self.wake_write_fd = -1;
        }
    }
}

// ============================================================================
// NetlinkManager
// ============================================================================

use std::sync::{Mutex, OnceLock};

static GLOBAL_NETLINK_MANAGER: OnceLock<Mutex<NetlinkManager>> = OnceLock::new();

/// Owns the `NETLINK_KOBJECT_UEVENT` socket and [`NetlinkHandler`] lifecycle.
pub struct NetlinkManager {
    handler: Option<NetlinkHandler>,
}

impl NetlinkManager {
    pub fn instance() -> &'static Mutex<NetlinkManager> {
        GLOBAL_NETLINK_MANAGER.get_or_init(|| Mutex::new(Self::new()))
    }

    pub fn new() -> Self {
        Self { handler: None }
    }

    /// Creates, configures, and binds the `NETLINK_KOBJECT_UEVENT` socket and
    /// starts [`NetlinkHandler`] dispatching block events to `sink`.
    pub fn start(&mut self, sink: Arc<dyn BlockEventSink>) -> VolumeResult<()> {
        if self.handler.is_some() {
            return Err(VolumeError::Busy("NetlinkManager already started".into()));
        }

        let sock = open_uevent_socket()?;
        let mut handler = match NetlinkHandler::new(sock, sink) {
            Ok(h) => h,
            Err(e) => {
                unsafe {
                    close(sock);
                }
                return Err(e);
            }
        };
        handler.start()?;
        self.handler = Some(handler);
        Ok(())
    }

    /// Stops the active [`NetlinkHandler`] and closes the uevent socket.
    pub fn stop(&mut self) {
        if let Some(mut h) = self.handler.take() {
            h.stop();
        }
    }

    /// Returns `true` if the netlink listener is running.
    pub fn is_running(&self) -> bool {
        self.handler.as_ref().is_some_and(|h| h.is_running())
    }
}

impl Default for NetlinkManager {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for NetlinkManager {
    fn drop(&mut self) {
        self.stop();
    }
}

/// Opens and binds a `NETLINK_KOBJECT_UEVENT` socket matching `NetlinkManager.cpp`.
fn open_uevent_socket() -> VolumeResult<RawFd> {
    let sock = unsafe { socket(PF_NETLINK, SOCK_DGRAM | SOCK_CLOEXEC, NETLINK_KOBJECT_UEVENT) };
    if sock < 0 {
        return Err(VolumeError::last_errno());
    }

    let sz = NETLINK_RCVBUF_SIZE;
    let rcvbuf_ok = unsafe {
        setsockopt(
            sock,
            SOL_SOCKET,
            SO_RCVBUFFORCE,
            &sz as *const i32 as *const u8,
            std::mem::size_of::<i32>() as u32,
        ) == 0
            || setsockopt(
                sock,
                SOL_SOCKET,
                SO_RCVBUF,
                &sz as *const i32 as *const u8,
                std::mem::size_of::<i32>() as u32,
            ) == 0
    };
    if !rcvbuf_ok {
        let err = VolumeError::last_errno();
        unsafe {
            close(sock);
        }
        return Err(err);
    }

    let on: i32 = 1;
    let passcred_rc = unsafe {
        setsockopt(
            sock,
            SOL_SOCKET,
            SO_PASSCRED,
            &on as *const i32 as *const u8,
            std::mem::size_of::<i32>() as u32,
        )
    };
    if passcred_rc < 0 {
        let err = VolumeError::last_errno();
        unsafe {
            close(sock);
        }
        return Err(err);
    }

    let nladdr = SockAddrNl {
        nl_family: AF_NETLINK as u16,
        nl_pad: 0,
        nl_pid: unsafe { getpid() as u32 },
        nl_groups: 0xffff_ffff,
    };
    let bind_rc = unsafe {
        bind(
            sock,
            &nladdr as *const SockAddrNl,
            std::mem::size_of::<SockAddrNl>() as u32,
        )
    };
    if bind_rc < 0 {
        let err = VolumeError::last_errno();
        unsafe {
            close(sock);
        }
        return Err(err);
    }

    Ok(sock)
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    struct RecordingSink {
        events: Mutex<Vec<NetlinkEvent>>,
    }

    impl RecordingSink {
        fn new() -> Self {
            Self {
                events: Mutex::new(Vec::new()),
            }
        }
    }

    impl BlockEventSink for RecordingSink {
        fn handle_block_event(&self, evt: &NetlinkEvent) {
            self.events.lock().unwrap().push(evt.clone());
        }
    }

    #[test]
    fn test_dispatch_block_disk_add_event() {
        let sink = RecordingSink::new();
        let pkt = b"add@/devices/platform/soc/1d84000.ufshc/host0/target0:0:0/0:0:0:0/block/sda\0\
ACTION=add\0\
DEVPATH=/devices/platform/soc/1d84000.ufshc/host0/target0:0:0/0:0:0:0/block/sda\0\
SUBSYSTEM=block\0\
MAJOR=8\0\
MINOR=0\0\
DEVTYPE=disk\0\
DISKSEQ=42\0";

        assert!(NetlinkHandler::dispatch_packet(pkt, &sink));
        let events = sink.events.lock().unwrap();
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].action, NetlinkAction::Add);
        assert_eq!(events[0].subsystem, "block");
        assert_eq!(events[0].devtype, "disk");
        assert_eq!(events[0].major, Some(8));
        assert_eq!(events[0].minor, Some(0));
        assert_eq!(events[0].diskseq, 42);
        assert!(events[0].is_disk());
    }

    #[test]
    fn test_non_block_subsystem_filtered_out() {
        let sink = RecordingSink::new();
        let pkt = b"change@/devices/platform/usb\0ACTION=change\0SUBSYSTEM=usb\0DEVTYPE=usb_device\0";
        assert!(NetlinkHandler::dispatch_packet(pkt, &sink));
        assert!(sink.events.lock().unwrap().is_empty());
    }

    #[test]
    fn test_empty_or_malformed_packet_returns_false() {
        let sink = RecordingSink::new();
        assert!(!NetlinkHandler::dispatch_packet(b"", &sink));
        assert!(!NetlinkHandler::dispatch_packet(b"garbage_no_equals", &sink));
        assert!(sink.events.lock().unwrap().is_empty());
    }
}
