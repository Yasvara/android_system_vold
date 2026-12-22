// Copyright (C) 2026 Yasvara OS
// SPDX-License-Identifier: Apache-2.0

//! Pure Rust on-disk key directory storage for Android 17 `vold` (`KeyStorage.cpp/.h`).
//!
//! Bit-exact on-disk key directory schema:
//! - `version` (`"1"`)
//! - `keymaster_key_blob` / `keymaster_key_blob_upgraded`
//! - `encrypted_key` (`[12-byte GCM nonce || ciphertext || 16-byte GCM tag]`)
//! - `stretching` (`nopassword` | `default_key` | `scrypt:N:r:p`, legacy read support)
//! - `salt` (legacy scrypt salt)
//! - `secdiscardable` (16 KiB random file for secure deletion)
//! - `secdiscardable_hash` (SHA-512 with 128-byte zero-padded personalization prefix)
//!
//! Uses BoringSSL (`libcrypto.so`) FFI for AES-256-GCM, SHA-512, and `EVP_PBE_scrypt`,
//! atomic `tmp_path` + `fsync` + `rename` persistence, and checkpoint-aware deferred
//! Keystore2 blob upgrades.

use std::ffi::{c_char, c_int, c_long, c_uint, c_void, CString};
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
use std::path::Path;
use std::process::Command;
use std::ptr;
use std::sync::Mutex;

use super::keystore2::{AuthorizationSet, KeyPurpose, Keystore, AES_KEY_BYTES, TAG_NONCE};
use super::{zeroize_bytes, CryptoError, CryptoResult, KeyBuffer};

// ============================================================================
// Constants Matching KeyStorage.cpp Bit-for-Bit
// ============================================================================

pub const GCM_NONCE_BYTES: usize = 12;
pub const GCM_MAC_BYTES: usize = 16;
pub const SECDISCARDABLE_BYTES: usize = 1 << 14; // 16384 bytes
pub const SHA512_CBLOCK: usize = 128;
pub const SHA512_DIGEST_LENGTH: usize = 64;

pub const CURRENT_VERSION: &str = "1";
pub const RM_PATH: &str = "/system/bin/rm";
pub const SECDISCARD_PATH: &str = "/system/bin/secdiscard";

pub const HASH_PREFIX_SECDISCARDABLE: &[u8] = b"Android secdiscardable SHA512";
pub const HASH_PREFIX_KEYGEN: &[u8] = b"Android key wrapping key generation SHA512";

pub const FN_ENCRYPTED_KEY: &str = "encrypted_key";
pub const FN_KEYMASTER_KEY_BLOB: &str = "keymaster_key_blob";
pub const FN_KEYMASTER_KEY_BLOB_UPGRADED: &str = "keymaster_key_blob_upgraded";
pub const FN_SECDISCARDABLE: &str = "secdiscardable";
pub const FN_VERSION: &str = "version";
pub const FN_STRETCHING: &str = "stretching";
pub const FN_SALT: &str = "salt";

const EVP_CTRL_GCM_GET_TAG: c_int = 0x10;
const EVP_CTRL_GCM_SET_TAG: c_int = 0x11;

// ============================================================================
// BoringSSL `libcrypto.so` Raw FFI
// ============================================================================

#[repr(C)]
struct EvpCipherCtx {
    _private: [u8; 0],
}

#[repr(C)]
struct EvpCipher {
    _private: [u8; 0],
}

#[repr(C)]
struct Sha512Ctx {
    h: [u64; 8],
    nl: u64,
    nh: u64,
    u: [u8; 128],
    num: c_uint,
    md_len: c_uint,
}

#[cfg(target_os = "android")]
extern "C" {
    fn EVP_CIPHER_CTX_new() -> *mut EvpCipherCtx;
    fn EVP_CIPHER_CTX_free(ctx: *mut EvpCipherCtx);
    fn EVP_aes_256_gcm() -> *const EvpCipher;
    fn EVP_EncryptInit_ex(
        ctx: *mut EvpCipherCtx,
        cipher: *const EvpCipher,
        impl_engine: *mut c_void,
        key: *const u8,
        iv: *const u8,
    ) -> c_int;
    fn EVP_EncryptUpdate(
        ctx: *mut EvpCipherCtx,
        out: *mut u8,
        outl: *mut c_int,
        in_buf: *const u8,
        inl: c_int,
    ) -> c_int;
    fn EVP_EncryptFinal_ex(ctx: *mut EvpCipherCtx, out: *mut u8, outl: *mut c_int) -> c_int;
    fn EVP_DecryptInit_ex(
        ctx: *mut EvpCipherCtx,
        cipher: *const EvpCipher,
        impl_engine: *mut c_void,
        key: *const u8,
        iv: *const u8,
    ) -> c_int;
    fn EVP_DecryptUpdate(
        ctx: *mut EvpCipherCtx,
        out: *mut u8,
        outl: *mut c_int,
        in_buf: *const u8,
        inl: c_int,
    ) -> c_int;
    fn EVP_DecryptFinal_ex(ctx: *mut EvpCipherCtx, out: *mut u8, outl: *mut c_int) -> c_int;
    fn EVP_CIPHER_CTX_ctrl(
        ctx: *mut EvpCipherCtx,
        cmd: c_int,
        arg: c_int,
        ptr: *mut c_void,
    ) -> c_int;

    fn SHA512_Init(c: *mut Sha512Ctx) -> c_int;
    fn SHA512_Update(c: *mut Sha512Ctx, data: *const c_void, len: usize) -> c_int;
    fn SHA512_Final(md: *mut u8, c: *mut Sha512Ctx) -> c_int;

    fn EVP_PBE_scrypt(
        password: *const c_char,
        password_len: usize,
        salt: *const u8,
        salt_len: usize,
        n: u64,
        r: u64,
        p: u64,
        max_mem: usize,
        out_key: *mut u8,
        key_len: usize,
    ) -> c_int;

    fn ERR_get_error() -> u32;
}

extern "C" {
    fn syscall(number: c_long, ...) -> c_long;
    fn fsync(fd: c_int) -> c_int;
    fn open(pathname: *const c_char, flags: c_int, ...) -> c_int;
    fn close(fd: c_int) -> c_int;
    fn mkdir(pathname: *const c_char, mode: u32) -> c_int;
    fn rename(oldpath: *const c_char, newpath: *const c_char) -> c_int;
    fn unlink(pathname: *const c_char) -> c_int;
}

#[cfg(target_arch = "aarch64")]
const SYS_GETRANDOM: c_long = 278;
#[cfg(target_arch = "x86_64")]
const SYS_GETRANDOM: c_long = 318;
#[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
const SYS_GETRANDOM: c_long = 278;

const O_RDONLY: c_int = 0;
const O_CLOEXEC: c_int = 0x80000;
const EINTR: i32 = 4;

// ============================================================================
// CSPRNG Helper
// ============================================================================

/// Fills `buf` with cryptographically secure random bytes via `getrandom(2)`
/// with `/dev/urandom` fallback.
pub fn fill_random_bytes(buf: &mut [u8]) -> CryptoResult<()> {
    let mut filled = 0usize;
    while filled < buf.len() {
        let rc = unsafe {
            syscall(
                SYS_GETRANDOM,
                buf.as_mut_ptr().add(filled) as *mut c_void,
                buf.len() - filled,
                0u32,
            )
        };
        if rc > 0 {
            filled += rc as usize;
        } else {
            let err = std::io::Error::last_os_error().raw_os_error().unwrap_or(5);
            if err == EINTR {
                continue;
            }
            // Fallback to /dev/urandom
            let mut f = File::open("/dev/urandom")
                .map_err(|_| CryptoError::last_os("open(/dev/urandom)"))?;
            f.read_exact(&mut buf[filled..])
                .map_err(|_| CryptoError::last_os("read(/dev/urandom)"))?;
            break;
        }
    }
    Ok(())
}

// ============================================================================
// BoringSSL SHA-512, AES-256-GCM, and EVP_PBE_scrypt Wrappers
// ============================================================================

/// Computes `SHA-512(prefix_padded_to_128_bytes || data)` matching `KeyStorage.cpp::hashWithPrefix`.
pub fn hash_with_prefix(prefix: &[u8], to_hash: &[u8]) -> CryptoResult<[u8; SHA512_DIGEST_LENGTH]> {
    let mut padded_prefix = [0u8; SHA512_CBLOCK];
    let copy_len = prefix.len().min(SHA512_CBLOCK);
    padded_prefix[..copy_len].copy_from_slice(&prefix[..copy_len]);

    #[cfg(target_os = "android")]
    unsafe {
        let mut ctx: Sha512Ctx = std::mem::zeroed();
        if SHA512_Init(&mut ctx) != 1 {
            return Err(CryptoError::openssl(ERR_get_error(), "SHA512_Init"));
        }
        if SHA512_Update(&mut ctx, padded_prefix.as_ptr() as *const c_void, SHA512_CBLOCK) != 1 {
            return Err(CryptoError::openssl(ERR_get_error(), "SHA512_Update prefix"));
        }
        if SHA512_Update(&mut ctx, to_hash.as_ptr() as *const c_void, to_hash.len()) != 1 {
            return Err(CryptoError::openssl(ERR_get_error(), "SHA512_Update data"));
        }
        let mut out = [0u8; SHA512_DIGEST_LENGTH];
        if SHA512_Final(out.as_mut_ptr(), &mut ctx) != 1 {
            return Err(CryptoError::openssl(ERR_get_error(), "SHA512_Final"));
        }
        Ok(out)
    }

    #[cfg(not(target_os = "android"))]
    {
        let _ = (padded_prefix, to_hash);
        Err(CryptoError::openssl(0, "libcrypto SHA512 unavailable on host"))
    }
}

/// Computes `EVP_PBE_scrypt` for legacy key directories containing `stretching = scrypt:N:r:p` + `salt`.
pub fn stretch_scrypt(
    password: &[u8],
    salt: &[u8],
    n: u64,
    r: u64,
    p: u64,
    out_len: usize,
) -> CryptoResult<KeyBuffer> {
    #[cfg(target_os = "android")]
    unsafe {
        let mut out = KeyBuffer::zeroed(out_len);
        // 0 = BoringSSL default max_mem (1 GiB)
        let ok = EVP_PBE_scrypt(
            password.as_ptr() as *const c_char,
            password.len(),
            salt.as_ptr(),
            salt.len(),
            n,
            r,
            p,
            0,
            out.as_mut_ptr(),
            out_len,
        );
        if ok != 1 {
            return Err(CryptoError::openssl(ERR_get_error(), "EVP_PBE_scrypt"));
        }
        Ok(out)
    }
    #[cfg(not(target_os = "android"))]
    {
        let _ = (password, salt, n, r, p, out_len);
        Err(CryptoError::openssl(0, "libcrypto scrypt unavailable on host"))
    }
}

/// Encrypts `plaintext` with AES-256-GCM using `SHA-512(kHashPrefix_keygen || pre_key)[..32]`.
/// Output format: `[12-byte nonce || ciphertext || 16-byte tag]`.
pub fn encrypt_without_keystore(pre_key: &[u8], plaintext: &KeyBuffer) -> CryptoResult<Vec<u8>> {
    let mut full_hash = hash_with_prefix(HASH_PREFIX_KEYGEN, pre_key)?;
    let key = &full_hash[..AES_KEY_BYTES];

    let mut nonce = [0u8; GCM_NONCE_BYTES];
    fill_random_bytes(&mut nonce)?;

    #[cfg(target_os = "android")]
    let res = unsafe {
        let ctx = EVP_CIPHER_CTX_new();
        if ctx.is_null() {
            return Err(CryptoError::openssl(ERR_get_error(), "EVP_CIPHER_CTX_new"));
        }
        struct CtxGuard(*mut EvpCipherCtx);
        impl Drop for CtxGuard {
            fn drop(&mut self) {
                unsafe { EVP_CIPHER_CTX_free(self.0) };
            }
        }
        let _guard = CtxGuard(ctx);

        if EVP_EncryptInit_ex(ctx, EVP_aes_256_gcm(), ptr::null_mut(), key.as_ptr(), nonce.as_ptr())
            != 1
        {
            return Err(CryptoError::openssl(ERR_get_error(), "EVP_EncryptInit_ex"));
        }

        let pt_len = c_int::try_from(plaintext.len())
            .map_err(|_| CryptoError::invalid("plaintext exceeds c_int::MAX"))?;
        let mut out = vec![0u8; GCM_NONCE_BYTES + plaintext.len() + GCM_MAC_BYTES];
        out[..GCM_NONCE_BYTES].copy_from_slice(&nonce);

        let mut outlen: c_int = 0;
        if EVP_EncryptUpdate(
            ctx,
            out.as_mut_ptr().add(GCM_NONCE_BYTES),
            &mut outlen,
            plaintext.as_ptr(),
            pt_len,
        ) != 1
        {
            return Err(CryptoError::openssl(ERR_get_error(), "EVP_EncryptUpdate"));
        }
        if outlen != pt_len {
            return Err(CryptoError::KeyStorage(format!(
                "GCM ciphertext length mismatch: expected {} got {}",
                pt_len, outlen
            )));
        }

        let mut final_len: c_int = 0;
        if EVP_EncryptFinal_ex(
            ctx,
            out.as_mut_ptr().add(GCM_NONCE_BYTES + plaintext.len()),
            &mut final_len,
        ) != 1
        {
            return Err(CryptoError::openssl(ERR_get_error(), "EVP_EncryptFinal_ex"));
        }
        if final_len != 0 {
            return Err(CryptoError::KeyStorage(format!(
                "GCM EncryptFinal non-zero output: {}",
                final_len
            )));
        }

        if EVP_CIPHER_CTX_ctrl(
            ctx,
            EVP_CTRL_GCM_GET_TAG,
            GCM_MAC_BYTES as c_int,
            out.as_mut_ptr().add(GCM_NONCE_BYTES + plaintext.len()) as *mut c_void,
        ) != 1
        {
            return Err(CryptoError::openssl(ERR_get_error(), "EVP_CTRL_GCM_GET_TAG"));
        }
        Ok(out)
    };

    #[cfg(not(target_os = "android"))]
    let res: CryptoResult<Vec<u8>> = {
        let _ = (key, plaintext, nonce);
        Err(CryptoError::openssl(0, "libcrypto AES-GCM unavailable on host"))
    };

    zeroize_bytes(&mut full_hash);
    res
}

/// Decrypts `[12-byte nonce || ciphertext || 16-byte tag]` with AES-256-GCM.
pub fn decrypt_without_keystore(pre_key: &[u8], ciphertext: &[u8]) -> CryptoResult<KeyBuffer> {
    if ciphertext.len() < GCM_NONCE_BYTES + GCM_MAC_BYTES {
        return Err(CryptoError::KeyStorage(format!(
            "GCM ciphertext too small: {}",
            ciphertext.len()
        )));
    }
    let mut full_hash = hash_with_prefix(HASH_PREFIX_KEYGEN, pre_key)?;
    let key = &full_hash[..AES_KEY_BYTES];

    #[cfg(target_os = "android")]
    let res = unsafe {
        let ctx = EVP_CIPHER_CTX_new();
        if ctx.is_null() {
            return Err(CryptoError::openssl(ERR_get_error(), "EVP_CIPHER_CTX_new"));
        }
        struct CtxGuard(*mut EvpCipherCtx);
        impl Drop for CtxGuard {
            fn drop(&mut self) {
                unsafe { EVP_CIPHER_CTX_free(self.0) };
            }
        }
        let _guard = CtxGuard(ctx);

        if EVP_DecryptInit_ex(
            ctx,
            EVP_aes_256_gcm(),
            ptr::null_mut(),
            key.as_ptr(),
            ciphertext.as_ptr(),
        ) != 1
        {
            return Err(CryptoError::openssl(ERR_get_error(), "EVP_DecryptInit_ex"));
        }

        let body_len = ciphertext.len() - GCM_NONCE_BYTES - GCM_MAC_BYTES;
        let body_len_i = c_int::try_from(body_len)
            .map_err(|_| CryptoError::invalid("ciphertext body exceeds c_int::MAX"))?;
        let mut plaintext = KeyBuffer::zeroed(body_len);

        let mut outlen: c_int = 0;
        if EVP_DecryptUpdate(
            ctx,
            plaintext.as_mut_ptr(),
            &mut outlen,
            ciphertext.as_ptr().add(GCM_NONCE_BYTES),
            body_len_i,
        ) != 1
        {
            return Err(CryptoError::openssl(ERR_get_error(), "EVP_DecryptUpdate"));
        }
        if outlen != body_len_i {
            return Err(CryptoError::KeyStorage(format!(
                "GCM plaintext length mismatch: expected {} got {}",
                body_len_i, outlen
            )));
        }

        let mut tag = [0u8; GCM_MAC_BYTES];
        tag.copy_from_slice(&ciphertext[GCM_NONCE_BYTES + body_len..]);
        if EVP_CIPHER_CTX_ctrl(
            ctx,
            EVP_CTRL_GCM_SET_TAG,
            GCM_MAC_BYTES as c_int,
            tag.as_mut_ptr() as *mut c_void,
        ) != 1
        {
            return Err(CryptoError::openssl(ERR_get_error(), "EVP_CTRL_GCM_SET_TAG"));
        }

        let mut final_len: c_int = 0;
        let mut scratch = [0u8; 16];
        if EVP_DecryptFinal_ex(ctx, scratch.as_mut_ptr(), &mut final_len) != 1 {
            return Err(CryptoError::openssl(ERR_get_error(), "EVP_DecryptFinal_ex"));
        }
        if final_len != 0 {
            return Err(CryptoError::KeyStorage(format!(
                "GCM DecryptFinal non-zero output: {}",
                final_len
            )));
        }
        Ok(plaintext)
    };

    #[cfg(not(target_os = "android"))]
    let res: CryptoResult<KeyBuffer> = {
        let _ = (key, ciphertext);
        Err(CryptoError::openssl(0, "libcrypto AES-GCM unavailable on host"))
    };

    zeroize_bytes(&mut full_hash);
    res
}

// ============================================================================
// KeyAuthentication & Storage Binding Seed
// ============================================================================

/// Represents credentials used to wrap/unwrap an on-disk storage key.
#[derive(Clone, Default)]
pub struct KeyAuthentication {
    pub secret: KeyBuffer,
}

impl KeyAuthentication {
    pub fn empty() -> Self {
        Self {
            secret: KeyBuffer::new(),
        }
    }

    pub fn from_secret(secret: &[u8]) -> Self {
        Self {
            secret: KeyBuffer::from_slice(secret),
        }
    }

    #[inline]
    pub fn uses_keystore(&self) -> bool {
        self.secret.is_empty()
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum BindingState {
    Uninitialized,
    InUse,
    NotUsed,
}

struct StorageBindingInfo {
    state: BindingState,
    seed: Vec<u8>,
}

static STORAGE_BINDING_INFO: Mutex<StorageBindingInfo> = Mutex::new(StorageBindingInfo {
    state: BindingState::Uninitialized,
    seed: Vec::new(),
});

/// Sets a platform-provided seed mixed into all key storage encryption keys.
pub fn set_key_storage_binding_seed(seed: &[u8]) -> CryptoResult<()> {
    let mut info = STORAGE_BINDING_INFO
        .lock()
        .map_err(|_| CryptoError::Internal("storage_binding_info lock poisoned".into()))?;
    match info.state {
        BindingState::Uninitialized => {
            info.state = BindingState::InUse;
            info.seed = seed.to_vec();
            let _ = super::metadata_crypt::set_property("vold.storage_seed_bound", "1");
            Ok(())
        }
        BindingState::InUse => Err(CryptoError::KeyStorage(
            "key storage binding seed already set".into(),
        )),
        BindingState::NotUsed => Err(CryptoError::KeyStorage(
            "key storage already in use without binding".into(),
        )),
    }
}

/// Generates `app_id = secdiscardable_hash || auth.secret || [binding_seed]`.
pub fn generate_app_id(
    auth: &KeyAuthentication,
    secdiscardable_hash: &[u8],
) -> CryptoResult<KeyBuffer> {
    let mut app_id = KeyBuffer::from_slice(secdiscardable_hash);
    app_id.extend_from_slice(&auth.secret);

    let mut info = STORAGE_BINDING_INFO
        .lock()
        .map_err(|_| CryptoError::Internal("storage_binding_info lock poisoned".into()))?;
    match info.state {
        BindingState::Uninitialized => {
            info.state = BindingState::NotUsed;
        }
        BindingState::InUse => {
            app_id.extend_from_slice(&info.seed);
        }
        BindingState::NotUsed => {}
    }
    Ok(app_id)
}

// ============================================================================
// Filesystem Durability Helpers (fsync, atomic rename, inode identity)
// ============================================================================

pub fn fsync_directory(dir: &str) -> CryptoResult<()> {
    let cpath = CString::new(dir)
        .map_err(|_| CryptoError::invalid(format!("interior NUL in dir path: {}", dir)))?;
    let fd = unsafe { open(cpath.as_ptr(), O_RDONLY | O_CLOEXEC) };
    if fd < 0 {
        return Err(CryptoError::last_os(format!("open({}) for fsync", dir)));
    }
    let rc = unsafe { fsync(fd) };
    let err = std::io::Error::last_os_error().raw_os_error().unwrap_or(5);
    unsafe { close(fd) };
    if rc != 0 {
        return Err(CryptoError::os(err, format!("fsync({})", dir)));
    }
    Ok(())
}

pub fn fsync_parent_directory(path: &str) -> CryptoResult<()> {
    let parent = Path::new(path)
        .parent()
        .and_then(|p| p.to_str())
        .unwrap_or("/");
    fsync_directory(parent)
}

/// Writes `data` to `filename` with mode `0600` and `fsync`s the file before closing.
pub fn write_bytes_to_file(data: &[u8], filename: &str) -> CryptoResult<()> {
    let mut f = OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .mode(0o600)
        .open(filename)
        .map_err(|_| CryptoError::last_os(format!("open({}) for write", filename)))?;
    f.write_all(data)
        .map_err(|_| CryptoError::last_os(format!("write({})", filename)))?;
    f.sync_all()
        .map_err(|_| CryptoError::last_os(format!("fsync({})", filename)))?;
    Ok(())
}

pub fn read_file_to_bytes(filename: &str) -> CryptoResult<Vec<u8>> {
    fs::read(filename).map_err(|_| CryptoError::last_os(format!("read({})", filename)))
}

fn is_same_file(a: &str, b: &str) -> bool {
    if a == b {
        return true;
    }
    match (fs::metadata(a), fs::metadata(b)) {
        (Ok(ma), Ok(mb)) => ma.dev() == mb.dev() && ma.ino() == mb.ino(),
        _ => false,
    }
}

// ============================================================================
// Secdiscardable Helpers
// ============================================================================

/// Creates a 16 KiB random `secdiscardable` file and returns its personalized SHA-512 hash.
pub fn create_secdiscardable(filename: &str) -> CryptoResult<[u8; SHA512_DIGEST_LENGTH]> {
    let mut buf = KeyBuffer::zeroed(SECDISCARDABLE_BYTES);
    fill_random_bytes(buf.as_mut_slice())?;
    write_bytes_to_file(buf.as_slice(), filename)?;
    hash_with_prefix(HASH_PREFIX_SECDISCARDABLE, buf.as_slice())
}

/// Reads an existing `secdiscardable` file and returns its personalized SHA-512 hash,
/// or an empty `Vec` if the file does not exist (matching `KeyStorage.cpp::readSecdiscardable`).
pub fn read_secdiscardable(filename: &str) -> CryptoResult<Vec<u8>> {
    if Path::new(filename).exists() {
        let mut buf = KeyBuffer::from_vec(read_file_to_bytes(filename)?);
        let hash = hash_with_prefix(HASH_PREFIX_SECDISCARDABLE, buf.as_slice())?;
        buf.clear();
        Ok(hash.to_vec())
    } else {
        Ok(Vec::new())
    }
}

/// Runs `/system/bin/secdiscard -- <file>`.
pub fn run_secdiscard_single(file: &str) -> CryptoResult<()> {
    let status = Command::new(SECDISCARD_PATH)
        .arg("--")
        .arg(file)
        .status()
        .map_err(|_| CryptoError::last_os(format!("exec {} {}", SECDISCARD_PATH, file)))?;
    if !status.success() {
        return Err(CryptoError::KeyStorage(format!(
            "secdiscard failed for {} (status={:?})",
            file,
            status.code()
        )));
    }
    Ok(())
}

// ============================================================================
// Keystore2 Upgrade & Deferred Commit State Machine
// ============================================================================

static KEY_DIRS_TO_COMMIT: Mutex<Vec<String>> = Mutex::new(Vec::new());

fn commit_upgraded_key(keystore: Option<&Keystore>, dir: &str) -> CryptoResult<()> {
    let blob_file = format!("{}/{}", dir, FN_KEYMASTER_KEY_BLOB);
    let upgraded_blob_file = format!("{}/{}", dir, FN_KEYMASTER_KEY_BLOB_UPGRADED);
    let old_blob = read_file_to_bytes(&blob_file)?;

    let c_old = CString::new(upgraded_blob_file.as_str())
        .map_err(|_| CryptoError::invalid("invalid upgraded_blob_file path"))?;
    let c_new = CString::new(blob_file.as_str())
        .map_err(|_| CryptoError::invalid("invalid blob_file path"))?;
    if unsafe { rename(c_old.as_ptr(), c_new.as_ptr()) } != 0 {
        return Err(CryptoError::last_os(format!(
            "rename {} -> {}",
            upgraded_blob_file, blob_file
        )));
    }
    fsync_directory(dir)?;
    if let Some(ks) = keystore {
        let _ = ks.delete_key(&old_blob);
    }
    Ok(())
}

/// Commits all deferred Keystore2 key blob upgrades after checkpoint commit.
pub fn deferred_commit_keystore_keys() {
    let keystore = Keystore::connect().ok();
    if let Ok(mut pending) = KEY_DIRS_TO_COMMIT.lock() {
        for dir in pending.iter() {
            let _ = commit_upgraded_key(keystore.as_ref(), dir);
        }
        pending.clear();
    }
}

/// Atomically renames a key directory while updating any pending deferred-commit entry.
pub fn rename_key_dir(old_name: &str, new_name: &str) -> CryptoResult<()> {
    let mut pending = KEY_DIRS_TO_COMMIT
        .lock()
        .map_err(|_| CryptoError::Internal("key_upgrade_lock poisoned".into()))?;
    let idx = pending.iter().position(|d| is_same_file(old_name, d));

    let c_old = CString::new(old_name).map_err(|_| CryptoError::invalid("invalid old_name"))?;
    let c_new = CString::new(new_name).map_err(|_| CryptoError::invalid("invalid new_name"))?;
    if unsafe { rename(c_old.as_ptr(), c_new.as_ptr()) } != 0 {
        return Err(CryptoError::last_os(format!(
            "rename key dir {} -> {}",
            old_name, new_name
        )));
    }
    if let Some(i) = idx {
        pending[i] = new_name.to_string();
    }
    Ok(())
}

fn cancel_pending_key_commit(dir: &str) {
    if let Ok(mut pending) = KEY_DIRS_TO_COMMIT.lock() {
        if let Some(pos) = pending.iter().position(|d| is_same_file(d, dir)) {
            pending.remove(pos);
        }
    }
}

fn delete_leftover_upgraded_key(keystore: &Keystore, path: &str) {
    if Path::new(path).exists() {
        if let Ok(blob) = read_file_to_bytes(path) {
            let _ = keystore.delete_key(&blob);
        }
        if let Ok(cpath) = CString::new(path) {
            unsafe {
                unlink(cpath.as_ptr());
            }
        }
    }
}

fn generate_key_storage_key(keystore: &Keystore, app_id: &[u8]) -> CryptoResult<KeyBuffer> {
    let base = AuthorizationSet::new()
        .aes_encryption_key((AES_KEY_BYTES * 8) as i32)
        .gcm_mode_min_mac_len((GCM_MAC_BYTES * 8) as i32)
        .application_id(app_id)
        .no_auth_required();
    let with_rollback = base.clone().rollback_resistance();
    match keystore.generate_key(&with_rollback) {
        Ok(k) => Ok(k),
        Err(_) => keystore.generate_key(&base),
    }
}

fn begin_params(app_id: &[u8]) -> AuthorizationSet {
    AuthorizationSet::new()
        .gcm_mode_mac_len((GCM_MAC_BYTES * 8) as i32)
        .application_id(app_id)
}

fn begin_keystore_op(
    keystore: &Keystore,
    dir: &str,
    key_params: &AuthorizationSet,
    op_params: &AuthorizationSet,
) -> CryptoResult<(super::keystore2::KeystoreOperation, Option<AuthorizationSet>)> {
    let mut in_params = key_params.clone();
    in_params.extend_from(op_params);

    let blob_file = format!("{}/{}", dir, FN_KEYMASTER_KEY_BLOB);
    let upgraded_blob_file = format!("{}/{}", dir, FN_KEYMASTER_KEY_BLOB_UPGRADED);

    let mut pending = KEY_DIRS_TO_COMMIT
        .lock()
        .map_err(|_| CryptoError::Internal("key_upgrade_lock poisoned".into()))?;
    let already_upgraded = pending.iter().any(|d| is_same_file(dir, d));
    let blob = if already_upgraded {
        read_file_to_bytes(&upgraded_blob_file)?
    } else {
        delete_leftover_upgraded_key(keystore, &upgraded_blob_file);
        read_file_to_bytes(&blob_file)?
    };

    let (op, out_params) = keystore.begin(&blob, &in_params)?;
    if let Some(upgraded) = op.upgraded_blob() {
        if already_upgraded {
            return Err(CryptoError::KeyStorage(format!(
                "already-upgraded key {} still requires upgrade",
                upgraded_blob_file
            )));
        }
        write_bytes_to_file(upgraded, &upgraded_blob_file)?;
        if super::metadata_crypt::cp_needs_checkpoint() {
            pending.push(dir.to_string());
        } else {
            commit_upgraded_key(Some(keystore), dir)?;
        }
    }
    Ok((op, out_params))
}

fn encrypt_with_keystore_key(
    keystore: &Keystore,
    dir: &str,
    key_params: &AuthorizationSet,
    message: &KeyBuffer,
) -> CryptoResult<Vec<u8>> {
    let op_params = AuthorizationSet::new().purpose(KeyPurpose::Encrypt);
    let (mut op, out_params) = begin_keystore_op(keystore, dir, key_params, &op_params)?;
    let nonce = out_params
        .as_ref()
        .and_then(|p| p.get_blob_tag(TAG_NONCE))
        .ok_or_else(|| CryptoError::KeyStorage("GCM encryption returned no nonce".into()))?;
    if nonce.len() != GCM_NONCE_BYTES {
        return Err(CryptoError::KeyStorage(format!(
            "wrong nonce length: expected {} got {}",
            GCM_NONCE_BYTES,
            nonce.len()
        )));
    }
    let mut body = Vec::new();
    op.update_completely(message.as_slice(), &mut body)?;
    let mac = op.finish()?;
    if mac.len() != GCM_MAC_BYTES {
        return Err(CryptoError::KeyStorage(format!(
            "wrong mac length: expected {} got {}",
            GCM_MAC_BYTES,
            mac.len()
        )));
    }
    let mut ciphertext = Vec::with_capacity(GCM_NONCE_BYTES + body.len() + GCM_MAC_BYTES);
    ciphertext.extend_from_slice(nonce);
    ciphertext.extend_from_slice(&body);
    ciphertext.extend_from_slice(&mac);
    Ok(ciphertext)
}

fn decrypt_with_keystore_key(
    keystore: &Keystore,
    dir: &str,
    key_params: &AuthorizationSet,
    ciphertext: &[u8],
) -> CryptoResult<KeyBuffer> {
    if ciphertext.len() < GCM_NONCE_BYTES + GCM_MAC_BYTES {
        return Err(CryptoError::KeyStorage(format!(
            "keystore GCM ciphertext too small: {}",
            ciphertext.len()
        )));
    }
    let nonce = &ciphertext[..GCM_NONCE_BYTES];
    let body_and_mac = &ciphertext[GCM_NONCE_BYTES..];
    let op_params = AuthorizationSet::new()
        .nonce(nonce)
        .purpose(KeyPurpose::Decrypt);
    let (mut op, _out_params) = begin_keystore_op(keystore, dir, key_params, &op_params)?;
    let mut plaintext_vec = Vec::with_capacity(body_and_mac.len());
    op.update_completely(body_and_mac, &mut plaintext_vec)?;
    let mut tail = op.finish()?;
    if !tail.is_empty() {
        plaintext_vec.extend_from_slice(&tail);
        zeroize_bytes(&mut tail);
    }
    Ok(KeyBuffer::from_vec(plaintext_vec))
}

// ============================================================================
// Public KeyStorage API: storeKeyAtomically, retrieveKey, destroyKey
// ============================================================================

fn store_key_in_dir(dir: &str, auth: &KeyAuthentication, key: &KeyBuffer) -> CryptoResult<()> {
    let cdir = CString::new(dir).map_err(|_| CryptoError::invalid("invalid key dir"))?;
    loop {
        if unsafe { mkdir(cdir.as_ptr(), 0o700) } == 0 {
            break;
        }
        let err = std::io::Error::last_os_error().raw_os_error().unwrap_or(5);
        if err == EINTR {
            continue;
        }
        return Err(CryptoError::os(err, format!("mkdir({})", dir)));
    }

    write_bytes_to_file(CURRENT_VERSION.as_bytes(), &format!("{}/{}", dir, FN_VERSION))?;

    let secdiscardable_hash: Vec<u8> = if auth.uses_keystore() {
        create_secdiscardable(&format!("{}/{}", dir, FN_SECDISCARDABLE))?.to_vec()
    } else {
        Vec::new()
    };

    let app_id = generate_app_id(auth, &secdiscardable_hash)?;
    let encrypted_key = if auth.uses_keystore() {
        let keystore = Keystore::connect()?;
        let ks_key = generate_key_storage_key(&keystore, &app_id)?;
        write_bytes_to_file(&ks_key, &format!("{}/{}", dir, FN_KEYMASTER_KEY_BLOB))?;
        let key_params = begin_params(&app_id);
        encrypt_with_keystore_key(&keystore, dir, &key_params, key)?
    } else {
        encrypt_without_keystore(&app_id, key)?
    };

    write_bytes_to_file(&encrypted_key, &format!("{}/{}", dir, FN_ENCRYPTED_KEY))?;
    fsync_directory(dir)?;
    Ok(())
}

/// Atomically creates a key directory at `tmp_path`, `fsync`s all files and directory,
/// renames `tmp_path` -> `key_path`, and `fsync`s the parent directory.
pub fn store_key_atomically(
    key_path: &str,
    tmp_path: &str,
    auth: &KeyAuthentication,
    key: &KeyBuffer,
) -> CryptoResult<()> {
    if Path::new(key_path).exists() {
        return Err(CryptoError::KeyStorage(format!(
            "key directory already exists: {}",
            key_path
        )));
    }
    if Path::new(tmp_path).exists() {
        let _ = destroy_key(tmp_path);
    }
    store_key_in_dir(tmp_path, auth, key)?;
    rename_key_dir(tmp_path, key_path)?;
    fsync_parent_directory(key_path)?;
    Ok(())
}

/// Retrieves and decrypts the key stored in `dir`, supporting current v1 directories
/// (and legacy `stretching` = `scrypt:N:r:p` + `salt` if present).
pub fn retrieve_key(dir: &str, auth: &KeyAuthentication) -> CryptoResult<KeyBuffer> {
    let version_bytes = read_file_to_bytes(&format!("{}/{}", dir, FN_VERSION))?;
    if version_bytes.as_slice() != CURRENT_VERSION.as_bytes() {
        return Err(CryptoError::KeyStorage(format!(
            "version mismatch in {}: expected '{}' got '{}'",
            dir,
            CURRENT_VERSION,
            String::from_utf8_lossy(&version_bytes)
        )));
    }

    let secdiscardable_hash = read_secdiscardable(&format!("{}/{}", dir, FN_SECDISCARDABLE))?;

    // Optional legacy scrypt stretching support if `stretching` + `salt` files exist
    let effective_auth = maybe_apply_legacy_stretching(dir, auth)?;
    let app_id = generate_app_id(&effective_auth, &secdiscardable_hash)?;
    let encrypted_message = read_file_to_bytes(&format!("{}/{}", dir, FN_ENCRYPTED_KEY))?;

    if effective_auth.uses_keystore() {
        let keystore = Keystore::connect()?;
        let key_params = begin_params(&app_id);
        decrypt_with_keystore_key(&keystore, dir, &key_params, &encrypted_message)
    } else {
        decrypt_without_keystore(&app_id, &encrypted_message)
    }
}

fn maybe_apply_legacy_stretching(
    dir: &str,
    auth: &KeyAuthentication,
) -> CryptoResult<KeyAuthentication> {
    let stretching_path = format!("{}/{}", dir, FN_STRETCHING);
    if !Path::new(&stretching_path).exists() || auth.uses_keystore() {
        return Ok(auth.clone());
    }
    let raw = read_file_to_bytes(&stretching_path)?;
    let text = std::str::from_utf8(&raw)
        .map_err(|_| CryptoError::KeyStorage("invalid UTF-8 in stretching file".into()))?
        .trim();
    if text == "nopassword" || text == "default_key" {
        return Ok(auth.clone());
    }
    if let Some(rest) = text.strip_prefix("scrypt:") {
        let parts: Vec<&str> = rest.split(':').collect();
        if parts.len() == 3 {
            let n_log: u32 = parts[0]
                .parse()
                .map_err(|_| CryptoError::KeyStorage("invalid scrypt N".into()))?;
            let r_log: u32 = parts[1]
                .parse()
                .map_err(|_| CryptoError::KeyStorage("invalid scrypt r".into()))?;
            let p_log: u32 = parts[2]
                .parse()
                .map_err(|_| CryptoError::KeyStorage("invalid scrypt p".into()))?;
            if n_log >= 32 || r_log >= 32 || p_log >= 32 {
                return Err(CryptoError::KeyStorage("scrypt parameter shift overflow".into()));
            }
            let salt = read_file_to_bytes(&format!("{}/{}", dir, FN_SALT))?;
            let stretched = stretch_scrypt(
                &auth.secret,
                &salt,
                1u64 << n_log,
                1u64 << r_log,
                1u64 << p_log,
                AES_KEY_BYTES,
            )?;
            return Ok(KeyAuthentication { secret: stretched });
        }
    }
    Ok(auth.clone())
}

/// Securely destroys the key directory: cancels pending commit, deletes Keystore2 blobs,
/// invokes `/system/bin/secdiscard`, and recursively deletes `dir`.
pub fn destroy_key(dir: &str) -> CryptoResult<()> {
    let mut first_err: Option<CryptoError> = None;
    cancel_pending_key_commit(dir);

    let mut secdiscard_files = vec![format!("{}/{}", dir, FN_ENCRYPTED_KEY)];
    let secdiscardable = format!("{}/{}", dir, FN_SECDISCARDABLE);
    if Path::new(&secdiscardable).exists() {
        secdiscard_files.push(secdiscardable);
    }

    for fn_blob in [FN_KEYMASTER_KEY_BLOB, FN_KEYMASTER_KEY_BLOB_UPGRADED] {
        let blob_file = format!("{}/{}", dir, fn_blob);
        if Path::new(&blob_file).exists() {
            if let Ok(blob) = read_file_to_bytes(&blob_file) {
                match Keystore::connect().and_then(|ks| ks.delete_key(&blob)) {
                    Ok(()) => {}
                    Err(e) => {
                        if first_err.is_none() {
                            first_err = Some(e);
                        }
                    }
                }
            }
            secdiscard_files.push(blob_file);
        }
    }

    let sec_status = Command::new(SECDISCARD_PATH)
        .arg("--")
        .args(&secdiscard_files)
        .status();
    if !matches!(sec_status, Ok(s) if s.success()) && first_err.is_none() {
        first_err = Some(CryptoError::KeyStorage(format!(
            "secdiscard failed for {}",
            dir
        )));
    }

    let rm_status = Command::new(RM_PATH).arg("-rf").arg(dir).status();
    if !matches!(rm_status, Ok(s) if s.success()) {
        // Fallback to std::fs::remove_dir_all if /system/bin/rm unavailable (e.g. recovery/host)
        if let Err(e) = fs::remove_dir_all(dir) {
            if first_err.is_none() {
                first_err = Some(CryptoError::KeyStorage(format!(
                    "failed to remove key dir {}: {}",
                    dir, e
                )));
            }
        }
    }

    match first_err {
        Some(e) => Err(e),
        None => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn schema_constants_match_aosp() {
        assert_eq!(GCM_NONCE_BYTES, 12);
        assert_eq!(GCM_MAC_BYTES, 16);
        assert_eq!(SECDISCARDABLE_BYTES, 16384);
        assert_eq!(CURRENT_VERSION, "1");
        assert_eq!(FN_ENCRYPTED_KEY, "encrypted_key");
        assert_eq!(FN_KEYMASTER_KEY_BLOB, "keymaster_key_blob");
        assert_eq!(FN_KEYMASTER_KEY_BLOB_UPGRADED, "keymaster_key_blob_upgraded");
        assert_eq!(FN_SECDISCARDABLE, "secdiscardable");
        assert_eq!(FN_VERSION, "version");
        assert_eq!(FN_STRETCHING, "stretching");
        assert_eq!(FN_SALT, "salt");
    }

    #[test]
    fn key_authentication_uses_keystore_when_empty() {
        assert!(KeyAuthentication::empty().uses_keystore());
        assert!(!KeyAuthentication::from_secret(b"synthetic_secret").uses_keystore());
    }
}
