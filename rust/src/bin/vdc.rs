// Copyright (C) 2026 Yasvara OS
// SPDX-License-Identifier: Apache-2.0

//! Pure Rust `vdc` CLI binary (`bin/vdc.rs`).
//!
//! Full parity with `src/system/vold/vdc.cpp`:
//! - Logs to `/dev/kmsg` when `getppid() == 1` (invoked by `init`), else `stderr`.
//! - Strips optional leading `--wait` flag (`vold_daemon_rs::vdc_parse_wait_flag`).
//! - Aggressively polls `AServiceManager_checkService("vold")` (5000 x 10ms = 50s).
//! - Dispatches all `cryptfs`, `volume`, `checkpoint`, and `keymaster` commands
//!   against `"vold"` (`android.os.IVold`) using exact `IVold.aidl` transaction codes.

#![allow(clippy::all)]
#![allow(unsafe_op_in_unsafe_fn)]

use std::env;
use std::ffi::{c_char, c_int};
use std::fs::OpenOptions;
use std::io::Write;
use std::process::{self, ExitCode};
use std::thread;
use std::time::Duration;

use vold_rs::service::native_service::{
    VoldClient, TX_ABORT_CHANGES, TX_ABORT_FUSE, TX_COMMIT_CHANGES, TX_CONTROL_ALIASING_SPACE,
    TX_EARLY_BOOT_ENDED, TX_ENCRYPT_FSTAB, TX_FBE_ENABLE, TX_GET_ALIASING_STATE,
    TX_GET_STORAGE_SIZE, TX_INIT_USER0, TX_MARK_BOOT_ATTEMPT, TX_MOUNT_FSTAB, TX_NEEDS_CHECKPOINT,
    TX_NEEDS_ROLLBACK, TX_PREPARE_CHECKPOINT, TX_RESET, TX_RESET_CHECKPOINT, TX_RESTORE_CHECKPOINT,
    TX_RESTORE_CHECKPOINT_PART, TX_SET_STORAGE_BINDING_SEED, TX_SHUTDOWN, TX_START_CHECKPOINT,
    TX_SUPPORTS_BLOCK_CHECKPOINT, TX_SUPPORTS_CHECKPOINT, TX_SUPPORTS_FILE_CHECKPOINT,
};
use vold_rs::service::{BinderRef, VoldBinderStatus};
use vold_rs::vold_daemon_rs::yasvara_vold_vdc_parse_wait_flag;

const EINVAL: i32 = 22;
const ENOTTY: i32 = 25;

extern "C" {
    fn getppid() -> c_int;
}

fn log_msg(is_err: bool, msg: &str) {
    let from_init = unsafe { getppid() == 1 };
    if from_init {
        if let Ok(mut f) = OpenOptions::new().write(true).open("/dev/kmsg") {
            let lvl = if is_err { 3 } else { 6 };
            let _ = writeln!(f, "<{}>vdc: {}", lvl, msg);
            return;
        }
    }
    if is_err {
        let _ = writeln!(std::io::stderr(), "vdc: ERROR: {}", msg);
    } else {
        let _ = writeln!(std::io::stderr(), "vdc: {}", msg);
    }
}

fn usage(progname: &str) {
    log_msg(
        false,
        &format!("Usage: {} [--wait] <system> <subcommand> [args...]", progname),
    );
}

fn parse_bool_strict(s: &str) -> Option<bool> {
    match s {
        "1" | "y" | "yes" | "on" | "true" => Some(true),
        "0" | "n" | "no" | "off" | "false" => Some(false),
        _ => None,
    }
}

fn hex_decode(hex: &str) -> Option<Vec<u8>> {
    let bytes = hex.as_bytes();
    if bytes.len() % 2 != 0 {
        return None;
    }
    let mut out = Vec::with_capacity(bytes.len() / 2);
    for pair in bytes.chunks_exact(2) {
        let hi = (pair[0] as char).to_digit(16)?;
        let lo = (pair[1] as char).to_digit(16)?;
        out.push(((hi << 4) | lo) as u8);
    }
    Some(out)
}

fn get_service_aggressive() -> Option<BinderRef> {
    #[cfg(target_os = "android")]
    {
        const NAME: &[u8] = b"vold\0";
        for _ in 0..5000 {
            let ptr = unsafe {
                vold_rs::service::AServiceManager_checkService(NAME.as_ptr() as *const c_char)
            };
            if let Some(bref) = unsafe { BinderRef::from_owned(ptr) } {
                return Some(bref);
            }
            thread::sleep(Duration::from_millis(10));
        }
        None
    }
    #[cfg(not(target_os = "android"))]
    {
        let _ = Duration::from_millis(10);
        let _ = thread::sleep;
        None
    }
}

fn check_status(cmd: &[String], status: VoldBinderStatus) {
    if status.is_ok() {
        return;
    }
    log_msg(
        true,
        &format!("Command: {} Failed: {}", cmd.join(" "), status),
    );
    process::exit(ENOTTY);
}

#[cfg(target_os = "android")]
fn run_command(args: &[String], client: &VoldClient) -> i32 {
    use vold_rs::service::parcel;

    match (args[0].as_str(), args[1].as_str(), args.len()) {
        ("cryptfs", "enablefilecrypto", _) => {
            check_status(args, client.transact_void(TX_FBE_ENABLE, |_| Ok(())));
            0
        }
        ("cryptfs", "init_user0", _) => {
            check_status(args, client.transact_void(TX_INIT_USER0, |_| Ok(())));
            0
        }
        ("volume", "abort_fuse", _) => {
            check_status(args, client.transact_void(TX_ABORT_FUSE, |_| Ok(())));
            0
        }
        ("volume", "shutdown", _) => {
            check_status(args, client.transact_void(TX_SHUTDOWN, |_| Ok(())));
            0
        }
        ("volume", "reset", _) => {
            check_status(args, client.transact_void(TX_RESET, |_| Ok(())));
            0
        }
        ("volume", "getStorageSize", _) => {
            match client.transact_read(TX_GET_STORAGE_SIZE, |_| Ok(()), |p| unsafe {
                parcel::read_i64(p)
            }) {
                Ok(size) => {
                    log_msg(false, &size.to_string());
                    0
                }
                Err(st) => {
                    check_status(args, st);
                    ENOTTY
                }
            }
        }
        ("cryptfs", "bindkeys", _) => {
            let Ok(seed_hex) = env::var("SEED_VALUE") else {
                log_msg(true, "Empty seed");
                process::exit(EINVAL);
            };
            let Some(seed) = hex_decode(&seed_hex) else {
                log_msg(true, "Extraction of seed failed");
                process::exit(EINVAL);
            };
            check_status(
                args,
                client.transact_void(TX_SET_STORAGE_BINDING_SEED, |p| unsafe {
                    parcel::write_byte_vec(p, &seed)
                }),
            );
            0
        }
        ("cryptfs", "mountFstab", 6) => {
            let Some(is_zoned) = parse_bool_strict(&args[4]) else {
                process::exit(EINVAL);
            };
            let user_devices: Vec<String> = if args[5].is_empty() {
                Vec::new()
            } else {
                args[5].split(' ').map(|s| s.to_string()).collect()
            };
            check_status(
                args,
                client.transact_void(TX_MOUNT_FSTAB, |p| unsafe {
                    parcel::write_string(p, &args[2])?;
                    parcel::write_string(p, &args[3])?;
                    parcel::write_bool(p, is_zoned)?;
                    parcel::write_string_vec(p, &user_devices)
                }),
            );
            0
        }
        ("cryptfs", "encryptFstab", 10) => {
            let Some(should_format) = parse_bool_strict(&args[4]) else {
                process::exit(EINVAL);
            };
            let Some(is_zoned) = parse_bool_strict(&args[6]) else {
                process::exit(EINVAL);
            };
            let Ok(length) = args[7].parse::<i64>() else {
                process::exit(EINVAL);
            };
            let user_devices: Vec<String> = if args[8].is_empty() {
                Vec::new()
            } else {
                args[8].split(' ').map(|s| s.to_string()).collect()
            };
            let device_aliased: Vec<bool> = if args[9].is_empty() {
                Vec::new()
            } else {
                args[9].split(' ').map(|s| s != "0").collect()
            };
            check_status(
                args,
                client.transact_void(TX_ENCRYPT_FSTAB, |p| unsafe {
                    parcel::write_string(p, &args[2])?;
                    parcel::write_string(p, &args[3])?;
                    parcel::write_bool(p, should_format)?;
                    parcel::write_string(p, &args[5])?;
                    parcel::write_bool(p, is_zoned)?;
                    parcel::write_string_vec(p, &user_devices)?;
                    parcel::write_bool_vec(p, &device_aliased)?;
                    parcel::write_i64(p, length)
                }),
            );
            0
        }
        ("checkpoint", "supportsCheckpoint", 2) => {
            match client.transact_read(TX_SUPPORTS_CHECKPOINT, |_| Ok(()), |p| unsafe {
                parcel::read_bool(p)
            }) {
                Ok(v) => i32::from(v),
                Err(st) => {
                    check_status(args, st);
                    ENOTTY
                }
            }
        }
        ("checkpoint", "supportsBlockCheckpoint", 2) => {
            match client.transact_read(TX_SUPPORTS_BLOCK_CHECKPOINT, |_| Ok(()), |p| unsafe {
                parcel::read_bool(p)
            }) {
                Ok(v) => i32::from(v),
                Err(st) => {
                    check_status(args, st);
                    ENOTTY
                }
            }
        }
        ("checkpoint", "supportsFileCheckpoint", 2) => {
            match client.transact_read(TX_SUPPORTS_FILE_CHECKPOINT, |_| Ok(()), |p| unsafe {
                parcel::read_bool(p)
            }) {
                Ok(v) => i32::from(v),
                Err(st) => {
                    check_status(args, st);
                    ENOTTY
                }
            }
        }
        ("checkpoint", "startCheckpoint", 3) => {
            let Ok(retry) = args[2].parse::<i32>() else {
                process::exit(EINVAL);
            };
            check_status(
                args,
                client.transact_void(TX_START_CHECKPOINT, |p| unsafe {
                    parcel::write_i32(p, retry)
                }),
            );
            0
        }
        ("checkpoint", "needsCheckpoint", 2) => {
            match client.transact_read(TX_NEEDS_CHECKPOINT, |_| Ok(()), |p| unsafe {
                parcel::read_bool(p)
            }) {
                Ok(v) => i32::from(v),
                Err(st) => {
                    check_status(args, st);
                    ENOTTY
                }
            }
        }
        ("checkpoint", "needsRollback", 2) => {
            match client.transact_read(TX_NEEDS_ROLLBACK, |_| Ok(()), |p| unsafe {
                parcel::read_bool(p)
            }) {
                Ok(v) => i32::from(v),
                Err(st) => {
                    check_status(args, st);
                    ENOTTY
                }
            }
        }
        ("checkpoint", "commitChanges", 2) => {
            check_status(args, client.transact_void(TX_COMMIT_CHANGES, |_| Ok(())));
            0
        }
        ("checkpoint", "prepareCheckpoint", 2) => {
            check_status(args, client.transact_void(TX_PREPARE_CHECKPOINT, |_| Ok(())));
            0
        }
        ("checkpoint", "restoreCheckpoint", 3) => {
            check_status(
                args,
                client.transact_void(TX_RESTORE_CHECKPOINT, |p| unsafe {
                    parcel::write_string(p, &args[2])
                }),
            );
            0
        }
        ("checkpoint", "restoreCheckpointPart", 4) => {
            let Ok(count) = args[3].parse::<i32>() else {
                process::exit(EINVAL);
            };
            check_status(
                args,
                client.transact_void(TX_RESTORE_CHECKPOINT_PART, |p| unsafe {
                    parcel::write_string(p, &args[2])?;
                    parcel::write_i32(p, count)
                }),
            );
            0
        }
        ("checkpoint", "markBootAttempt", 2) => {
            check_status(args, client.transact_void(TX_MARK_BOOT_ATTEMPT, |_| Ok(())));
            0
        }
        ("checkpoint", "abortChanges", 4) => {
            // Note: preserves exact AOSP vdc.cpp argument parsing behavior.
            let Ok(retry) = args[2].parse::<i32>() else {
                process::exit(EINVAL);
            };
            check_status(
                args,
                client.transact_void(TX_ABORT_CHANGES, |p| unsafe {
                    parcel::write_string(p, &args[2])?;
                    parcel::write_bool(p, retry != 0)
                }),
            );
            0
        }
        ("checkpoint", "resetCheckpoint", _) => {
            check_status(args, client.transact_void(TX_RESET_CHECKPOINT, |_| Ok(())));
            0
        }
        ("keymaster", "earlyBootEnded", _) => {
            check_status(args, client.transact_void(TX_EARLY_BOOT_ENDED, |_| Ok(())));
            0
        }
        ("volume", "controlAliasingSpace", 4) => {
            let Some(allocate) = parse_bool_strict(&args[3]) else {
                process::exit(EINVAL);
            };
            check_status(
                args,
                client.transact_void(TX_CONTROL_ALIASING_SPACE, |p| unsafe {
                    parcel::write_string(p, &args[2])?;
                    parcel::write_bool(p, allocate)
                }),
            );
            0
        }
        ("volume", "getAliasingState", 3) => {
            match client.transact_read(
                TX_GET_ALIASING_STATE,
                |p| unsafe { parcel::write_string(p, &args[2]) },
                |p| unsafe { parcel::read_i32(p) },
            ) {
                Ok(state) => state,
                Err(st) => {
                    check_status(args, st);
                    ENOTTY
                }
            }
        }
        _ => {
            log_msg(true, "Raw commands are no longer supported");
            process::exit(EINVAL);
        }
    }
}

#[cfg(not(target_os = "android"))]
fn run_command(_args: &[String], _client: &VoldClient) -> i32 {
    EINVAL
}

fn main() -> ExitCode {
    let raw_args: Vec<String> = env::args().collect();
    let progname = raw_args
        .first()
        .cloned()
        .unwrap_or_else(|| "vdc".to_string());
    let mut args: Vec<String> = raw_args.into_iter().skip(1).collect();

    if let Some(first) = args.first() {
        if yasvara_vold_vdc_parse_wait_flag(first.as_bytes().as_ptr(), first.len()) {
            args.remove(0);
        }
    }

    if args.len() < 2 {
        usage(&progname);
        return ExitCode::from(5);
    }

    let Some(binder) = get_service_aggressive() else {
        log_msg(true, "Failed to obtain vold Binder");
        return ExitCode::from(EINVAL as u8);
    };

    let client = VoldClient::new(binder);
    let rc = run_command(&args, &client);
    ExitCode::from((rc & 0xff) as u8)
}

#[allow(unused_imports)]
const _: () = {
    let _ = std::ptr::null::<c_char>();
    let _ = parse_bool_strict;
    let _ = hex_decode;
    let _ = check_status;
    let _ = TX_FBE_ENABLE;
    let _ = TX_INIT_USER0;
    let _ = TX_ABORT_FUSE;
    let _ = TX_SHUTDOWN;
    let _ = TX_RESET;
    let _ = TX_GET_STORAGE_SIZE;
    let _ = TX_SET_STORAGE_BINDING_SEED;
    let _ = TX_MOUNT_FSTAB;
    let _ = TX_ENCRYPT_FSTAB;
    let _ = TX_SUPPORTS_CHECKPOINT;
    let _ = TX_SUPPORTS_BLOCK_CHECKPOINT;
    let _ = TX_SUPPORTS_FILE_CHECKPOINT;
    let _ = TX_START_CHECKPOINT;
    let _ = TX_NEEDS_CHECKPOINT;
    let _ = TX_NEEDS_ROLLBACK;
    let _ = TX_COMMIT_CHANGES;
    let _ = TX_PREPARE_CHECKPOINT;
    let _ = TX_RESTORE_CHECKPOINT;
    let _ = TX_RESTORE_CHECKPOINT_PART;
    let _ = TX_MARK_BOOT_ATTEMPT;
    let _ = TX_ABORT_CHANGES;
    let _ = TX_RESET_CHECKPOINT;
    let _ = TX_EARLY_BOOT_ENDED;
    let _ = TX_CONTROL_ALIASING_SPACE;
    let _ = TX_GET_ALIASING_STATE;
};
