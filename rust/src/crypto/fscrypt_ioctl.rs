// Copyright (C) 2026 Yasvara OS
// SPDX-License-Identifier: Apache-2.0

//! 100% native Pure Rust `libfscrypt` and Linux `<linux/fscrypt.h>` / `<linux/blk-crypto.h>`
//! ioctl implementation for Android 17 `vold`.
//!
//! Preserves bit-exact UAPI struct layouts and ioctl command numbers for AArch64 Linux,
//! including SM8735 UFS ICE `wrappedkey_v0` (`__FSCRYPT_ADD_KEY_FLAG_HW_WRAPPED`) and
//! upstream `wrappedkey` (`FSCRYPT_ADD_KEY_FLAG_HW_WRAPPED`), `IV_INO_LBLK_64`, `DIRECT_KEY`,
//! `AES_256_XTS`, `AES_256_CTS`, `ADIANTUM`, and `AES_256_HCTR2`.

use std::ffi::{c_char, c_int, c_ulong, c_void, CString};
use std::mem;
use std::ptr;

use super::{
    CryptoError, CryptoResult, EncryptionOptions, EncryptionPolicy, KeyBuffer, KeyType,
    BLK_CRYPTO_MAX_HW_WRAPPED_KEY_SIZE,
};

// ============================================================================
// Linux <linux/fscrypt.h> Constants
// ============================================================================

pub const FSCRYPT_POLICY_FLAGS_PAD_4: u8 = 0x00;
pub const FSCRYPT_POLICY_FLAGS_PAD_8: u8 = 0x01;
pub const FSCRYPT_POLICY_FLAGS_PAD_16: u8 = 0x02;
pub const FSCRYPT_POLICY_FLAGS_PAD_32: u8 = 0x03;
pub const FSCRYPT_POLICY_FLAGS_PAD_MASK: u8 = 0x03;
pub const FSCRYPT_POLICY_FLAG_DIRECT_KEY: u8 = 0x04;
pub const FSCRYPT_POLICY_FLAG_IV_INO_LBLK_64: u8 = 0x08;
pub const FSCRYPT_POLICY_FLAG_IV_INO_LBLK_32: u8 = 0x10;

pub const FSCRYPT_MODE_AES_256_XTS: u8 = 1;
pub const FSCRYPT_MODE_AES_256_CTS: u8 = 4;
pub const FSCRYPT_MODE_AES_128_CBC: u8 = 5;
pub const FSCRYPT_MODE_AES_128_CTS: u8 = 6;
pub const FSCRYPT_MODE_SM4_XTS: u8 = 7;
pub const FSCRYPT_MODE_SM4_CTS: u8 = 8;
pub const FSCRYPT_MODE_ADIANTUM: u8 = 9;
pub const FSCRYPT_MODE_AES_256_HCTR2: u8 = 10;
/// Legacy Android non-upstream modes.
pub const FSCRYPT_MODE_AES_256_HEH: u8 = 126;
pub const FSCRYPT_MODE_PRIVATE: u8 = 127;

pub const FSCRYPT_POLICY_V1: u8 = 0;
pub const FSCRYPT_POLICY_V2: u8 = 2;

pub const FSCRYPT_KEY_DESCRIPTOR_SIZE: usize = 8;
pub const FSCRYPT_KEY_IDENTIFIER_SIZE: usize = 16;
pub const FSCRYPT_MAX_KEY_SIZE: usize = 64;

pub const FSCRYPT_KEY_SPEC_TYPE_DESCRIPTOR: u32 = 1;
pub const FSCRYPT_KEY_SPEC_TYPE_IDENTIFIER: u32 = 2;

/// Upstream Linux `FSCRYPT_ADD_KEY_FLAG_HW_WRAPPED` (in `fscrypt_add_key_arg.flags`).
pub const FSCRYPT_ADD_KEY_FLAG_HW_WRAPPED: u32 = 0x0000_0001;
/// Legacy Android `wrappedkey_v0` flag (in `fscrypt_add_key_arg.__flags`).
pub const __FSCRYPT_ADD_KEY_FLAG_HW_WRAPPED: u32 = 0x0000_0001;

pub const FSCRYPT_KEY_REMOVAL_STATUS_FLAG_FILES_BUSY: u32 = 0x0000_0001;
pub const FSCRYPT_KEY_REMOVAL_STATUS_FLAG_OTHER_USERS: u32 = 0x0000_0002;

pub const FSCRYPT_KEY_STATUS_ABSENT: u32 = 1;
pub const FSCRYPT_KEY_STATUS_PRESENT: u32 = 2;
pub const FSCRYPT_KEY_STATUS_INCOMPLETELY_REMOVED: u32 = 3;
pub const FSCRYPT_KEY_STATUS_FLAG_ADDED_BY_SELF: u32 = 0x0000_0001;

// ============================================================================
// Linux ioctl Command Encoding (`_IOC`, `_IOR`, `_IOW`, `_IOWR`)
// ============================================================================

const IOC_NRBITS: u32 = 8;
const IOC_TYPEBITS: u32 = 8;
const IOC_SIZEBITS: u32 = 14;

const IOC_NRSHIFT: u32 = 0;
const IOC_TYPESHIFT: u32 = IOC_NRSHIFT + IOC_NRBITS;
const IOC_SIZESHIFT: u32 = IOC_TYPESHIFT + IOC_TYPEBITS;
const IOC_DIRSHIFT: u32 = IOC_SIZESHIFT + IOC_SIZEBITS;

const IOC_WRITE: u32 = 1;
const IOC_READ: u32 = 2;

#[inline]
const fn ioc(dir: u32, ty: u8, nr: u8, size: usize) -> c_ulong {
    (((dir as u32) << IOC_DIRSHIFT)
        | ((ty as u32) << IOC_TYPESHIFT)
        | ((nr as u32) << IOC_NRSHIFT)
        | ((size as u32) << IOC_SIZESHIFT)) as c_ulong
}

#[inline]
const fn ior(ty: u8, nr: u8, size: usize) -> c_ulong {
    ioc(IOC_READ, ty, nr, size)
}

#[inline]
const fn iow(ty: u8, nr: u8, size: usize) -> c_ulong {
    ioc(IOC_WRITE, ty, nr, size)
}

#[inline]
const fn iowr(ty: u8, nr: u8, size: usize) -> c_ulong {
    ioc(IOC_READ | IOC_WRITE, ty, nr, size)
}

// Exact Linux <linux/fscrypt.h> ioctl request numbers
pub const FS_IOC_SET_ENCRYPTION_POLICY: c_ulong =
    ior(b'f', 19, mem::size_of::<FscryptPolicyV1>());
pub const FS_IOC_GET_ENCRYPTION_PWSALT: c_ulong = iow(b'f', 20, 16);
pub const FS_IOC_GET_ENCRYPTION_POLICY: c_ulong =
    iow(b'f', 21, mem::size_of::<FscryptPolicyV1>());
pub const FS_IOC_GET_ENCRYPTION_POLICY_EX: c_ulong = iowr(b'f', 22, 9);
pub const FS_IOC_ADD_ENCRYPTION_KEY: c_ulong =
    iowr(b'f', 23, mem::size_of::<FscryptAddKeyArg>());
pub const FS_IOC_REMOVE_ENCRYPTION_KEY: c_ulong =
    iowr(b'f', 24, mem::size_of::<FscryptRemoveKeyArg>());
pub const FS_IOC_REMOVE_ENCRYPTION_KEY_ALL_USERS: c_ulong =
    iowr(b'f', 25, mem::size_of::<FscryptRemoveKeyArg>());
pub const FS_IOC_GET_ENCRYPTION_KEY_STATUS: c_ulong =
    iowr(b'f', 26, mem::size_of::<FscryptGetKeyStatusArg>());
pub const FS_IOC_GET_ENCRYPTION_NONCE: c_ulong = ior(b'f', 27, 16);

// Exact Linux <linux/blk-crypto.h> ioctl request numbers
pub const BLKCRYPTOIMPORTKEY: c_ulong =
    iowr(0x12, 137, mem::size_of::<BlkCryptoImportKeyArg>());
pub const BLKCRYPTOGENERATEKEY: c_ulong =
    iowr(0x12, 138, mem::size_of::<BlkCryptoGenerateKeyArg>());
pub const BLKCRYPTOPREPAREKEY: c_ulong =
    iowr(0x12, 139, mem::size_of::<BlkCryptoPrepareKeyArg>());

// ============================================================================
// UAPI `#[repr(C)]` Structures (Bit-Exact with Bionic UAPI Headers)
// ============================================================================

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct FscryptPolicyV1 {
    pub version: u8,
    pub contents_encryption_mode: u8,
    pub filenames_encryption_mode: u8,
    pub flags: u8,
    pub master_key_descriptor: [u8; FSCRYPT_KEY_DESCRIPTOR_SIZE],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct FscryptPolicyV2 {
    pub version: u8,
    pub contents_encryption_mode: u8,
    pub filenames_encryption_mode: u8,
    pub flags: u8,
    pub log2_data_unit_size: u8,
    pub __reserved: [u8; 3],
    pub master_key_identifier: [u8; FSCRYPT_KEY_IDENTIFIER_SIZE],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub union FscryptPolicyUnion {
    pub version: u8,
    pub v1: FscryptPolicyV1,
    pub v2: FscryptPolicyV2,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct FscryptGetPolicyExArg {
    pub policy_size: u64,
    pub policy: FscryptPolicyUnion,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub union FscryptKeySpecifierUnion {
    pub __reserved: [u8; 32],
    pub descriptor: [u8; FSCRYPT_KEY_DESCRIPTOR_SIZE],
    pub identifier: [u8; FSCRYPT_KEY_IDENTIFIER_SIZE],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct FscryptKeySpecifier {
    pub r#type: u32,
    pub __reserved: u32,
    pub u: FscryptKeySpecifierUnion,
}

impl Default for FscryptKeySpecifier {
    fn default() -> Self {
        // SAFETY: All-zero representation is valid for this UAPI struct.
        unsafe { mem::zeroed() }
    }
}

/// Fixed header of `struct fscrypt_add_key_arg` (80 bytes), followed in memory
/// by `raw: [u8; raw_size]` inside a `KeyBuffer`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct FscryptAddKeyArg {
    pub key_spec: FscryptKeySpecifier,
    pub raw_size: u32,
    pub key_id: u32,
    /// Upstream `FSCRYPT_ADD_KEY_FLAG_HW_WRAPPED`.
    pub flags: u32,
    pub __reserved: [u32; 6],
    /// Legacy Android `__FSCRYPT_ADD_KEY_FLAG_HW_WRAPPED` (`wrappedkey_v0` on SM8735 UFS ICE).
    pub __flags: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct FscryptRemoveKeyArg {
    pub key_spec: FscryptKeySpecifier,
    pub removal_status_flags: u32,
    pub __reserved: [u32; 5],
}

impl Default for FscryptRemoveKeyArg {
    fn default() -> Self {
        unsafe { mem::zeroed() }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct FscryptGetKeyStatusArg {
    pub key_spec: FscryptKeySpecifier,
    pub __reserved: [u32; 6],
    pub status: u32,
    pub status_flags: u32,
    pub user_count: u32,
    pub __out_reserved: [u32; 13],
}

impl Default for FscryptGetKeyStatusArg {
    fn default() -> Self {
        unsafe { mem::zeroed() }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct BlkCryptoImportKeyArg {
    pub raw_key_ptr: u64,
    pub raw_key_size: u64,
    pub lt_key_ptr: u64,
    pub lt_key_size: u64,
    pub reserved: [u64; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct BlkCryptoGenerateKeyArg {
    pub lt_key_ptr: u64,
    pub lt_key_size: u64,
    pub reserved: [u64; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct BlkCryptoPrepareKeyArg {
    pub lt_key_ptr: u64,
    pub lt_key_size: u64,
    pub eph_key_ptr: u64,
    pub eph_key_size: u64,
    pub reserved: [u64; 4],
}

// Compile-time ABI size assertions matching Linux UAPI headers
const _: () = assert!(mem::size_of::<FscryptPolicyV1>() == 12);
const _: () = assert!(mem::size_of::<FscryptPolicyV2>() == 24);
const _: () = assert!(mem::size_of::<FscryptGetPolicyExArg>() == 32);
const _: () = assert!(mem::size_of::<FscryptKeySpecifier>() == 40);
const _: () = assert!(mem::size_of::<FscryptAddKeyArg>() == 80);
const _: () = assert!(mem::size_of::<FscryptRemoveKeyArg>() == 64);
const _: () = assert!(mem::size_of::<FscryptGetKeyStatusArg>() == 128);
const _: () = assert!(mem::size_of::<BlkCryptoGenerateKeyArg>() == 48);
const _: () = assert!(mem::size_of::<BlkCryptoPrepareKeyArg>() == 64);

// ============================================================================
// POSIX FFI Helpers
// ============================================================================

const O_RDONLY: c_int = 0;
const O_CLOEXEC: c_int = 0x80000;
#[cfg(target_arch = "aarch64")]
const O_DIRECTORY: c_int = 0x4000;
#[cfg(not(target_arch = "aarch64"))]
const O_DIRECTORY: c_int = 0x10000;
#[cfg(target_arch = "aarch64")]
const O_NOFOLLOW: c_int = 0x8000;
#[cfg(not(target_arch = "aarch64"))]
const O_NOFOLLOW: c_int = 0x20000;

const EINVAL: i32 = 22;
const EEXIST: i32 = 17;

#[repr(C)]
struct StatVfs {
    f_bsize: c_ulong,
    f_frsize: c_ulong,
    f_blocks: u64,
    f_bfree: u64,
    f_bavail: u64,
    f_files: u64,
    f_ffree: u64,
    f_favail: u64,
    f_fsid: c_ulong,
    f_flag: c_ulong,
    f_namemax: c_ulong,
    __f_spare: [c_int; 6],
}

extern "C" {
    fn open(pathname: *const c_char, flags: c_int, ...) -> c_int;
    fn close(fd: c_int) -> c_int;
    fn ioctl(fd: c_int, request: c_ulong, ...) -> c_int;
    fn statvfs(path: *const c_char, buf: *mut StatVfs) -> c_int;
    fn getpagesize() -> c_int;
}

struct OwnedFd(c_int);

impl OwnedFd {
    fn open_dir(path: &str, nofollow: bool) -> CryptoResult<Self> {
        let cpath = CString::new(path)
            .map_err(|_| CryptoError::invalid(format!("interior NUL in path: {}", path)))?;
        let mut flags = O_RDONLY | O_DIRECTORY | O_CLOEXEC;
        if nofollow {
            flags |= O_NOFOLLOW;
        }
        let fd = unsafe { open(cpath.as_ptr(), flags) };
        if fd < 0 {
            return Err(CryptoError::last_os(format!("open({}) failed", path)));
        }
        Ok(Self(fd))
    }

    fn open_ro(path: &str) -> CryptoResult<Self> {
        let cpath = CString::new(path)
            .map_err(|_| CryptoError::invalid(format!("interior NUL in path: {}", path)))?;
        let fd = unsafe { open(cpath.as_ptr(), O_RDONLY | O_CLOEXEC) };
        if fd < 0 {
            return Err(CryptoError::last_os(format!("open({}) failed", path)));
        }
        Ok(Self(fd))
    }

    #[inline]
    fn raw(&self) -> c_int {
        self.0
    }
}

impl Drop for OwnedFd {
    fn drop(&mut self) {
        if self.0 >= 0 {
            unsafe {
                close(self.0);
            }
        }
    }
}

fn get_filesystem_block_size(path: &str) -> u64 {
    if let Ok(cpath) = CString::new(path) {
        let mut info: StatVfs = unsafe { mem::zeroed() };
        if unsafe { statvfs(cpath.as_ptr(), &mut info) } == 0 && info.f_bsize > 0 {
            return info.f_bsize as u64;
        }
    }
    let ps = unsafe { getpagesize() };
    if ps > 0 {
        ps as u64
    } else {
        4096
    }
}

// ============================================================================
// Key Specifier & Policy Builders
// ============================================================================

/// Builds `struct fscrypt_key_specifier` for `FS_IOC_REMOVE_ENCRYPTION_KEY` and
/// `FS_IOC_GET_ENCRYPTION_KEY_STATUS`.
pub fn build_key_specifier(policy: &EncryptionPolicy) -> CryptoResult<FscryptKeySpecifier> {
    let mut spec = FscryptKeySpecifier::default();
    match policy.options.version {
        1 => {
            if policy.key_raw_ref.len() != FSCRYPT_KEY_DESCRIPTOR_SIZE {
                return Err(CryptoError::invalid(format!(
                    "invalid v1 key descriptor size: {}",
                    policy.key_raw_ref.len()
                )));
            }
            spec.r#type = FSCRYPT_KEY_SPEC_TYPE_DESCRIPTOR;
            unsafe {
                spec.u
                    .descriptor
                    .copy_from_slice(&policy.key_raw_ref[..FSCRYPT_KEY_DESCRIPTOR_SIZE]);
            }
            Ok(spec)
        }
        2 => {
            if policy.key_raw_ref.len() != FSCRYPT_KEY_IDENTIFIER_SIZE {
                return Err(CryptoError::invalid(format!(
                    "invalid v2 key identifier size: {}",
                    policy.key_raw_ref.len()
                )));
            }
            spec.r#type = FSCRYPT_KEY_SPEC_TYPE_IDENTIFIER;
            unsafe {
                spec.u
                    .identifier
                    .copy_from_slice(&policy.key_raw_ref[..FSCRYPT_KEY_IDENTIFIER_SIZE]);
            }
            Ok(spec)
        }
        v => Err(CryptoError::invalid(format!(
            "invalid fscrypt policy version: {}",
            v
        ))),
    }
}

// ============================================================================
// High-Level Safe Ioctl Wrappers
// ============================================================================

/// Installs an fscrypt master key on `mountpoint` via `FS_IOC_ADD_ENCRYPTION_KEY`.
///
/// For v1 policies, `v1_descriptor` must be `Some([u8; 8])`.
/// For v2 policies, the kernel computes and returns the 16-byte key identifier.
/// The ioctl buffer is allocated inside a zeroize-on-drop `KeyBuffer`.
pub fn add_encryption_key(
    mountpoint: &str,
    options: &EncryptionOptions,
    raw_key: &KeyBuffer,
    v1_descriptor: Option<&[u8]>,
) -> CryptoResult<Vec<u8>> {
    let hdr_size = mem::size_of::<FscryptAddKeyArg>();
    let total_size = hdr_size
        .checked_add(raw_key.len())
        .ok_or_else(|| CryptoError::invalid("key size overflow"))?;
    let mut arg_buf = KeyBuffer::zeroed(total_size);

    let arg = unsafe { &mut *(arg_buf.as_mut_ptr() as *mut FscryptAddKeyArg) };

    match options.version {
        1 => {
            let desc = v1_descriptor.ok_or_else(|| {
                CryptoError::invalid("v1 add_encryption_key requires 8-byte descriptor")
            })?;
            if desc.len() != FSCRYPT_KEY_DESCRIPTOR_SIZE {
                return Err(CryptoError::invalid("v1 descriptor must be 8 bytes"));
            }
            arg.key_spec.r#type = FSCRYPT_KEY_SPEC_TYPE_DESCRIPTOR;
            unsafe {
                arg.key_spec.u.descriptor.copy_from_slice(desc);
            }
        }
        2 => {
            arg.key_spec.r#type = FSCRYPT_KEY_SPEC_TYPE_IDENTIFIER;
        }
        v => {
            return Err(CryptoError::invalid(format!(
                "invalid fscrypt policy version: {}",
                v
            )));
        }
    }

    match options.key_type {
        KeyType::Raw => {}
        KeyType::HwWrappedV0 => {
            // Legacy Android wrappedkey_v0 flag (SM8735 UFS ICE)
            arg.__flags |= __FSCRYPT_ADD_KEY_FLAG_HW_WRAPPED;
        }
        KeyType::HwWrapped => {
            // Upstream Linux wrappedkey flag
            arg.flags |= FSCRYPT_ADD_KEY_FLAG_HW_WRAPPED;
        }
    }

    arg.raw_size = u32::try_from(raw_key.len())
        .map_err(|_| CryptoError::invalid("raw key exceeds u32::MAX"))?;

    unsafe {
        ptr::copy_nonoverlapping(
            raw_key.as_ptr(),
            arg_buf.as_mut_ptr().add(hdr_size),
            raw_key.len(),
        );
    }

    let fd = OwnedFd::open_dir(mountpoint, false)?;
    let rc = unsafe {
        ioctl(
            fd.raw(),
            FS_IOC_ADD_ENCRYPTION_KEY,
            arg_buf.as_mut_ptr() as *mut c_void,
        )
    };
    if rc != 0 {
        return Err(CryptoError::last_os(format!(
            "FS_IOC_ADD_ENCRYPTION_KEY failed on {}",
            mountpoint
        )));
    }

    let out_ref = if arg.key_spec.r#type == FSCRYPT_KEY_SPEC_TYPE_IDENTIFIER {
        unsafe { arg.key_spec.u.identifier.to_vec() }
    } else {
        unsafe { arg.key_spec.u.descriptor.to_vec() }
    };
    Ok(out_ref)
}

/// Removes an fscrypt key via `FS_IOC_REMOVE_ENCRYPTION_KEY`, returning `removal_status_flags`.
pub fn remove_encryption_key(mountpoint: &str, key_spec: FscryptKeySpecifier) -> CryptoResult<u32> {
    let fd = OwnedFd::open_dir(mountpoint, false)?;
    let mut arg = FscryptRemoveKeyArg {
        key_spec,
        ..Default::default()
    };
    let rc = unsafe {
        ioctl(
            fd.raw(),
            FS_IOC_REMOVE_ENCRYPTION_KEY,
            &mut arg as *mut FscryptRemoveKeyArg as *mut c_void,
        )
    };
    if rc != 0 {
        return Err(CryptoError::last_os(format!(
            "FS_IOC_REMOVE_ENCRYPTION_KEY failed on {}",
            mountpoint
        )));
    }
    Ok(arg.removal_status_flags)
}

/// Queries key status via `FS_IOC_GET_ENCRYPTION_KEY_STATUS`, returning `(status, status_flags, user_count)`.
pub fn get_encryption_key_status(
    mountpoint: &str,
    key_spec: FscryptKeySpecifier,
) -> CryptoResult<(u32, u32, u32)> {
    let fd = OwnedFd::open_dir(mountpoint, false)?;
    let mut arg = FscryptGetKeyStatusArg {
        key_spec,
        ..Default::default()
    };
    let rc = unsafe {
        ioctl(
            fd.raw(),
            FS_IOC_GET_ENCRYPTION_KEY_STATUS,
            &mut arg as *mut FscryptGetKeyStatusArg as *mut c_void,
        )
    };
    if rc != 0 {
        return Err(CryptoError::last_os(format!(
            "FS_IOC_GET_ENCRYPTION_KEY_STATUS failed on {}",
            mountpoint
        )));
    }
    Ok((arg.status, arg.status_flags, arg.user_count))
}

/// Returns `true` if `fd` already has an fscrypt v1 or v2 encryption policy set.
fn fscrypt_is_encrypted_fd(fd: c_int) -> bool {
    let mut policy = FscryptPolicyV1::default();
    let rc = unsafe {
        ioctl(
            fd,
            FS_IOC_GET_ENCRYPTION_POLICY,
            &mut policy as *mut FscryptPolicyV1 as *mut c_void,
        )
    };
    if rc == 0 {
        return true;
    }
    std::io::Error::last_os_error().raw_os_error() == Some(EINVAL)
}

/// Retrieves an extended encryption policy via `FS_IOC_GET_ENCRYPTION_POLICY_EX`.
pub fn get_encryption_policy_ex(directory: &str) -> CryptoResult<FscryptGetPolicyExArg> {
    let fd = OwnedFd::open_dir(directory, true)?;
    let mut arg = FscryptGetPolicyExArg {
        policy_size: mem::size_of::<FscryptPolicyUnion>() as u64,
        policy: FscryptPolicyUnion {
            v2: FscryptPolicyV2::default(),
        },
    };
    let rc = unsafe {
        ioctl(
            fd.raw(),
            FS_IOC_GET_ENCRYPTION_POLICY_EX,
            &mut arg as *mut FscryptGetPolicyExArg as *mut c_void,
        )
    };
    if rc != 0 {
        return Err(CryptoError::last_os(format!(
            "FS_IOC_GET_ENCRYPTION_POLICY_EX failed on {}",
            directory
        )));
    }
    Ok(arg)
}

/// Sets or verifies the fscrypt policy on `directory` via `FS_IOC_SET_ENCRYPTION_POLICY`,
/// matching `libfscrypt::EnsurePolicy` bit-for-bit (including `dusize_4k` 4K block size check).
pub fn ensure_policy(policy: &EncryptionPolicy, directory: &str) -> CryptoResult<()> {
    let mut kern_policy: FscryptPolicyUnion = unsafe { mem::zeroed() };

    match policy.options.version {
        1 => {
            if policy.key_raw_ref.len() != FSCRYPT_KEY_DESCRIPTOR_SIZE {
                return Err(CryptoError::invalid(format!(
                    "invalid key descriptor length for v1 policy: {}",
                    policy.key_raw_ref.len()
                )));
            }
            let mut v1 = FscryptPolicyV1 {
                version: FSCRYPT_POLICY_V1,
                contents_encryption_mode: policy.options.contents_mode,
                filenames_encryption_mode: policy.options.filenames_mode,
                flags: policy.options.flags,
                master_key_descriptor: [0u8; FSCRYPT_KEY_DESCRIPTOR_SIZE],
            };
            v1.master_key_descriptor
                .copy_from_slice(&policy.key_raw_ref[..FSCRYPT_KEY_DESCRIPTOR_SIZE]);
            kern_policy.v1 = v1;
        }
        2 => {
            if policy.key_raw_ref.len() != FSCRYPT_KEY_IDENTIFIER_SIZE {
                return Err(CryptoError::invalid(format!(
                    "invalid key identifier length for v2 policy: {}",
                    policy.key_raw_ref.len()
                )));
            }
            let log2_dusize = if policy.options.dusize_4k
                && get_filesystem_block_size(directory) != 4096
            {
                12u8
            } else {
                0u8
            };
            let mut v2 = FscryptPolicyV2 {
                version: FSCRYPT_POLICY_V2,
                contents_encryption_mode: policy.options.contents_mode,
                filenames_encryption_mode: policy.options.filenames_mode,
                flags: policy.options.flags,
                log2_data_unit_size: log2_dusize,
                __reserved: [0u8; 3],
                master_key_identifier: [0u8; FSCRYPT_KEY_IDENTIFIER_SIZE],
            };
            v2.master_key_identifier
                .copy_from_slice(&policy.key_raw_ref[..FSCRYPT_KEY_IDENTIFIER_SIZE]);
            kern_policy.v2 = v2;
        }
        v => {
            return Err(CryptoError::invalid(format!(
                "invalid encryption policy version: {}",
                v
            )));
        }
    }

    let fd = OwnedFd::open_dir(directory, true)?;
    let _already_encrypted = fscrypt_is_encrypted_fd(fd.raw());

    let rc = unsafe {
        ioctl(
            fd.raw(),
            FS_IOC_SET_ENCRYPTION_POLICY,
            &kern_policy as *const FscryptPolicyUnion as *const c_void,
        )
    };
    if rc != 0 {
        let err = std::io::Error::last_os_error().raw_os_error().unwrap_or(5);
        let detail = if err == EEXIST {
            "directory already has a different encryption policy"
        } else {
            "FS_IOC_SET_ENCRYPTION_POLICY failed"
        };
        return Err(CryptoError::os(
            err,
            format!(
                "{} on {} (policy={})",
                detail,
                directory,
                policy.debug_string()
            ),
        ));
    }
    Ok(())
}

/// Generates an upstream Linux hardware-wrapped storage key via `BLKCRYPTOGENERATEKEY`.
pub fn blk_crypto_generate_key(blk_device: &str) -> CryptoResult<KeyBuffer> {
    let fd = OwnedFd::open_ro(blk_device)?;
    let mut key = KeyBuffer::zeroed(BLK_CRYPTO_MAX_HW_WRAPPED_KEY_SIZE);
    let mut arg = BlkCryptoGenerateKeyArg {
        lt_key_ptr: key.as_mut_ptr() as u64,
        lt_key_size: key.len() as u64,
        reserved: [0u64; 4],
    };
    let rc = unsafe {
        ioctl(
            fd.raw(),
            BLKCRYPTOGENERATEKEY,
            &mut arg as *mut BlkCryptoGenerateKeyArg as *mut c_void,
        )
    };
    if rc != 0 {
        return Err(CryptoError::last_os(format!(
            "BLKCRYPTOGENERATEKEY failed on {}",
            blk_device
        )));
    }
    let out_len = usize::try_from(arg.lt_key_size)
        .map_err(|_| CryptoError::invalid("invalid lt_key_size from kernel"))?;
    if out_len > BLK_CRYPTO_MAX_HW_WRAPPED_KEY_SIZE {
        return Err(CryptoError::invalid(
            "kernel returned lt_key_size > BLK_CRYPTO_MAX_HW_WRAPPED_KEY_SIZE",
        ));
    }
    key.resize(out_len, 0);
    Ok(key)
}

/// Prepares an upstream Linux hardware-wrapped storage key for use via `BLKCRYPTOPREPAREKEY`.
pub fn blk_crypto_prepare_key(blk_device: &str, lt_key: &KeyBuffer) -> CryptoResult<KeyBuffer> {
    let fd = OwnedFd::open_ro(blk_device)?;
    let mut eph_key = KeyBuffer::zeroed(BLK_CRYPTO_MAX_HW_WRAPPED_KEY_SIZE);
    let mut arg = BlkCryptoPrepareKeyArg {
        lt_key_ptr: lt_key.as_ptr() as u64,
        lt_key_size: lt_key.len() as u64,
        eph_key_ptr: eph_key.as_mut_ptr() as u64,
        eph_key_size: eph_key.len() as u64,
        reserved: [0u64; 4],
    };
    let rc = unsafe {
        ioctl(
            fd.raw(),
            BLKCRYPTOPREPAREKEY,
            &mut arg as *mut BlkCryptoPrepareKeyArg as *mut c_void,
        )
    };
    if rc != 0 {
        return Err(CryptoError::last_os(format!(
            "BLKCRYPTOPREPAREKEY failed on {}",
            blk_device
        )));
    }
    let out_len = usize::try_from(arg.eph_key_size)
        .map_err(|_| CryptoError::invalid("invalid eph_key_size from kernel"))?;
    if out_len > BLK_CRYPTO_MAX_HW_WRAPPED_KEY_SIZE {
        return Err(CryptoError::invalid(
            "kernel returned eph_key_size > BLK_CRYPTO_MAX_HW_WRAPPED_KEY_SIZE",
        ));
    }
    eph_key.resize(out_len, 0);
    Ok(eph_key)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uapi_ioctl_numbers_and_sizes() {
        assert_eq!(mem::size_of::<FscryptPolicyV1>(), 12);
        assert_eq!(mem::size_of::<FscryptPolicyV2>(), 24);
        assert_eq!(mem::size_of::<FscryptAddKeyArg>(), 80);
        assert_eq!(mem::size_of::<FscryptRemoveKeyArg>(), 64);
        assert_eq!(mem::size_of::<FscryptGetKeyStatusArg>(), 128);
        // Verify standard Linux _IOR/_IOW/_IOWR encodings
        assert_eq!(FS_IOC_SET_ENCRYPTION_POLICY, 0x800c_6613);
        assert_eq!(FS_IOC_GET_ENCRYPTION_POLICY, 0x400c_6615);
        assert_eq!(FS_IOC_GET_ENCRYPTION_POLICY_EX, 0xc009_6616);
        assert_eq!(FS_IOC_ADD_ENCRYPTION_KEY, 0xc050_6617);
        assert_eq!(FS_IOC_REMOVE_ENCRYPTION_KEY, 0xc040_6618);
        assert_eq!(FS_IOC_GET_ENCRYPTION_KEY_STATUS, 0xc080_661a);
    }

    #[test]
    fn build_v2_key_specifier() {
        let mut pol = EncryptionPolicy::default();
        pol.options.version = 2;
        pol.key_raw_ref = vec![0xAA; FSCRYPT_KEY_IDENTIFIER_SIZE];
        let spec = build_key_specifier(&pol).unwrap();
        assert_eq!(spec.r#type, FSCRYPT_KEY_SPEC_TYPE_IDENTIFIER);
        unsafe {
            assert_eq!(spec.u.identifier, [0xAA; FSCRYPT_KEY_IDENTIFIER_SIZE]);
        }
    }
}
