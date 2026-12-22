// Copyright (C) 2026 Yasvara OS
// SPDX-License-Identifier: Apache-2.0

//! Pure Rust storage key generation, preparation, HKDF-SHA512 derivation,
//! and kernel fscrypt keyring management (`KeyUtil.cpp/.h`).
//!
//! Uses BoringSSL (`libcrypto.so`) `HKDF` + `EVP_sha512()` + `SHA512`, Keystore2
//! `TAG_STORAGE_KEY` (`wrappedkey_v0` for SM8735 UFS ICE), upstream `BLKCRYPTO*`
//! ioctls (`wrappedkey`), and `FS_IOC_ADD_ENCRYPTION_KEY` /
//! `FS_IOC_REMOVE_ENCRYPTION_KEY` / `FS_IOC_GET_ENCRYPTION_KEY_STATUS`.

use std::ffi::{c_int, c_uint, c_void};
use std::path::Path;
use std::sync::Mutex;
use std::thread;
use std::time::Duration;

use super::fscrypt_ioctl::{
    add_encryption_key, blk_crypto_generate_key, blk_crypto_prepare_key, build_key_specifier,
    get_encryption_key_status, remove_encryption_key, FscryptKeySpecifier,
    FSCRYPT_KEY_DESCRIPTOR_SIZE, FSCRYPT_KEY_REMOVAL_STATUS_FLAG_FILES_BUSY,
    FSCRYPT_KEY_REMOVAL_STATUS_FLAG_OTHER_USERS, FSCRYPT_KEY_STATUS_INCOMPLETELY_REMOVED,
    FSCRYPT_MAX_KEY_SIZE,
};
use super::key_storage::{
    fill_random_bytes, retrieve_key as ks_retrieve_key, store_key_atomically, KeyAuthentication,
    SHA512_DIGEST_LENGTH,
};
use super::keystore2::{AuthorizationSet, Keystore, AES_KEY_BYTES};
use super::metadata_crypt::get_userdata_block_device_path;
use super::{
    bytes_to_hex_lower, zeroize_bytes, CryptoError, CryptoResult, EncryptionOptions,
    EncryptionPolicy, KeyBuffer, KeyType,
};

// ============================================================================
// BoringSSL HKDF-SHA512 & SHA-512 FFI
// ============================================================================

#[repr(C)]
struct EvpMd {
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
    fn EVP_sha512() -> *const EvpMd;
    fn HKDF(
        out_key: *mut u8,
        out_len: usize,
        digest: *const EvpMd,
        secret: *const u8,
        secret_len: usize,
        salt: *const u8,
        salt_len: usize,
        info: *const u8,
        info_len: usize,
    ) -> c_int;
    fn SHA512_Init(c: *mut Sha512Ctx) -> c_int;
    fn SHA512_Update(c: *mut Sha512Ctx, data: *const c_void, len: usize) -> c_int;
    fn SHA512_Final(md: *mut u8, c: *mut Sha512Ctx) -> c_int;
    fn ERR_get_error() -> u32;
}

/// Global mutex serializing kernel fscrypt keyring ioctls (prevents evict/reinstall races).
static FSCRYPT_KEYRING_MUTEX: Mutex<()> = Mutex::new(());

// ============================================================================
// KeyGeneration Descriptor
// ============================================================================

/// Description of how to generate a storage key when needed (`KeyUtil.h`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KeyGeneration {
    pub keysize: usize,
    pub allow_gen: bool,
    pub key_type: KeyType,
}

impl KeyGeneration {
    /// Returns a `KeyGeneration` with `allow_gen = false` (mirrors `neverGen()`).
    pub const fn never_gen() -> Self {
        Self {
            keysize: 0,
            allow_gen: false,
            key_type: KeyType::Raw,
        }
    }

    pub const fn new(keysize: usize, allow_gen: bool, key_type: KeyType) -> Self {
        Self {
            keysize,
            allow_gen,
            key_type,
        }
    }
}

// ============================================================================
// HKDF-SHA512 & AppId Key Derivation (BoringSSL)
// ============================================================================

/// Derives `out_len` bytes using BoringSSL `HKDF(EVP_sha512(), secret, salt, info)`.
pub fn hkdf_sha512(
    secret: &[u8],
    salt: &[u8],
    info: &[u8],
    out_len: usize,
) -> CryptoResult<KeyBuffer> {
    if out_len == 0 {
        return Err(CryptoError::invalid("HKDF out_len must be > 0"));
    }
    #[cfg(target_os = "android")]
    unsafe {
        let mut out = KeyBuffer::zeroed(out_len);
        let ok = HKDF(
            out.as_mut_ptr(),
            out_len,
            EVP_sha512(),
            secret.as_ptr(),
            secret.len(),
            salt.as_ptr(),
            salt.len(),
            info.as_ptr(),
            info.len(),
        );
        if ok != 1 {
            return Err(CryptoError::openssl(ERR_get_error(), "HKDF-SHA512"));
        }
        Ok(out)
    }
    #[cfg(not(target_os = "android"))]
    {
        let _ = (secret, salt, info);
        Err(CryptoError::openssl(
            0,
            "libcrypto HKDF-SHA512 unavailable on host",
        ))
    }
}

/// Derives an application-bound key from `(secret, salt, info)` via HKDF-SHA512.
pub fn generate_app_id_key(
    secret: &[u8],
    salt: &[u8],
    info: &[u8],
    out_len: usize,
) -> CryptoResult<KeyBuffer> {
    hkdf_sha512(secret, salt, info, out_len)
}

/// Computes the 8-byte v1 fscrypt key descriptor as the first 8 bytes of
/// `SHA-512(SHA-512(key))`, matching `KeyUtil.cpp::generateKeyRef`.
fn generate_v1_key_ref(key_slice: &[u8]) -> CryptoResult<Vec<u8>> {
    #[cfg(target_os = "android")]
    unsafe {
        let mut ctx: Sha512Ctx = std::mem::zeroed();
        let mut ref1 = [0u8; SHA512_DIGEST_LENGTH];
        let mut ref2 = [0u8; SHA512_DIGEST_LENGTH];

        if SHA512_Init(&mut ctx) != 1
            || SHA512_Update(&mut ctx, key_slice.as_ptr() as *const c_void, key_slice.len()) != 1
            || SHA512_Final(ref1.as_mut_ptr(), &mut ctx) != 1
        {
            zeroize_bytes(&mut ref1);
            return Err(CryptoError::openssl(ERR_get_error(), "SHA512 round 1"));
        }
        if SHA512_Init(&mut ctx) != 1
            || SHA512_Update(&mut ctx, ref1.as_ptr() as *const c_void, ref1.len()) != 1
            || SHA512_Final(ref2.as_mut_ptr(), &mut ctx) != 1
        {
            zeroize_bytes(&mut ref1);
            zeroize_bytes(&mut ref2);
            return Err(CryptoError::openssl(ERR_get_error(), "SHA512 round 2"));
        }
        let desc = ref2[..FSCRYPT_KEY_DESCRIPTOR_SIZE].to_vec();
        zeroize_bytes(&mut ref1);
        zeroize_bytes(&mut ref2);
        Ok(desc)
    }
    #[cfg(not(target_os = "android"))]
    {
        let _ = key_slice;
        Err(CryptoError::openssl(
            0,
            "libcrypto SHA512 unavailable on host",
        ))
    }
}

// ============================================================================
// Storage Key Generation & Preparation (Raw, HwWrappedV0, HwWrapped)
// ============================================================================

fn generate_raw_storage_key(size: usize) -> CryptoResult<KeyBuffer> {
    let mut key = KeyBuffer::zeroed(size);
    fill_random_bytes(key.as_mut_slice())?;
    Ok(key)
}

/// Generates a KeyMint `TAG_STORAGE_KEY` wrapped key (`wrappedkey_v0` for SM8735 UFS ICE).
fn generate_v0_wrapped_storage_key() -> CryptoResult<KeyBuffer> {
    let keystore = Keystore::connect()?;
    let params = AuthorizationSet::new()
        .aes_encryption_key((AES_KEY_BYTES * 8) as i32)
        .storage_key();
    keystore.generate_key(&params)
}

/// Generates an upstream `BLKCRYPTOGENERATEKEY` hardware-wrapped storage key.
fn generate_wrapped_storage_key() -> CryptoResult<KeyBuffer> {
    let blk_device = get_userdata_block_device_path()?;
    blk_crypto_generate_key(&blk_device)
}

/// Generates a storage key according to `gen` (`KeyUtil.cpp::generateStorageKey`).
pub fn generate_storage_key(gen: KeyGeneration) -> CryptoResult<KeyBuffer> {
    if !gen.allow_gen {
        return Err(CryptoError::invalid(
            "generating storage key is not allowed (neverGen)",
        ));
    }
    match gen.key_type {
        KeyType::Raw => generate_raw_storage_key(gen.keysize),
        KeyType::HwWrappedV0 => {
            if gen.keysize != FSCRYPT_MAX_KEY_SIZE {
                return Err(CryptoError::invalid(format!(
                    "cannot generate a wrappedkey_v0 of {} bytes (must be {})",
                    gen.keysize, FSCRYPT_MAX_KEY_SIZE
                )));
            }
            generate_v0_wrapped_storage_key()
        }
        KeyType::HwWrapped => {
            if gen.keysize != FSCRYPT_MAX_KEY_SIZE {
                return Err(CryptoError::invalid(format!(
                    "cannot generate a wrappedkey of {} bytes (must be {})",
                    gen.keysize, FSCRYPT_MAX_KEY_SIZE
                )));
            }
            generate_wrapped_storage_key()
        }
    }
}

/// Converts a long-term persistent storage key `lt_key` into the runtime `kernel_key`
/// suitable for `FS_IOC_ADD_ENCRYPTION_KEY` or `dm-default-key`.
pub fn prepare_key_for_use(lt_key: &KeyBuffer, key_type: KeyType) -> CryptoResult<KeyBuffer> {
    match key_type {
        KeyType::Raw => Ok(lt_key.clone()),
        KeyType::HwWrappedV0 => {
            let keystore = Keystore::connect()?;
            keystore.export_key(lt_key)
        }
        KeyType::HwWrapped => {
            let blk_device = get_userdata_block_device_path()?;
            blk_crypto_prepare_key(&blk_device, lt_key)
        }
    }
}

// ============================================================================
// Kernel Keyring Install / Evict / Retrieve
// ============================================================================

/// Installs a prepared `kernel_key` on `mountpoint` via `FS_IOC_ADD_ENCRYPTION_KEY`
/// and returns the resulting `EncryptionPolicy`.
pub fn install_key(
    mountpoint: &str,
    options: &EncryptionOptions,
    kernel_key: &KeyBuffer,
) -> CryptoResult<EncryptionPolicy> {
    let _guard = FSCRYPT_KEYRING_MUTEX
        .lock()
        .map_err(|_| CryptoError::Internal("fscrypt_keyring_mutex poisoned".into()))?;

    let v1_desc = match options.version {
        1 => {
            // Matching KeyUtil.cpp: for v1 wrapped keys, only the first half is stable per boot.
            let half = kernel_key.len() / 2;
            Some(generate_v1_key_ref(&kernel_key[..half])?)
        }
        2 => None,
        v => {
            return Err(CryptoError::invalid(format!(
                "invalid fscrypt policy version: {}",
                v
            )));
        }
    };

    let key_raw_ref = add_encryption_key(mountpoint, options, kernel_key, v1_desc.as_deref())?;
    Ok(EncryptionPolicy {
        options: *options,
        key_raw_ref,
    })
}

/// Asynchronous busy-file cleanup worker mirroring `KeyUtil.cpp::waitForBusyFiles`
/// (exponential backoff: 3200 ms -> 6400 -> 12800 -> 25600 -> 51200 ms).
fn wait_for_busy_files(key_spec: FscryptKeySpecifier, _ref_hex: String, mountpoint: String) {
    let mut wait_ms: u64 = 3200;
    while wait_ms <= 51200 {
        thread::sleep(Duration::from_millis(wait_ms));
        let Ok(_guard) = FSCRYPT_KEYRING_MUTEX.lock() else {
            return;
        };
        match get_encryption_key_status(&mountpoint, key_spec) {
            Ok((status, _, _)) => {
                if status != FSCRYPT_KEY_STATUS_INCOMPLETELY_REMOVED {
                    return;
                }
            }
            Err(_) => return,
        }
        match remove_encryption_key(&mountpoint, key_spec) {
            Ok(flags) => {
                if (flags & FSCRYPT_KEY_REMOVAL_STATUS_FLAG_OTHER_USERS) != 0 {
                    // Unexpected, continue waiting/exit
                } else if (flags & FSCRYPT_KEY_REMOVAL_STATUS_FLAG_FILES_BUSY) == 0 {
                    return;
                }
            }
            Err(_) => return,
        }
        wait_ms *= 2;
    }
}

/// Evicts a file-based encryption key from `mountpoint`, spawning a detached
/// busy-file cleanup thread if open file handles remain.
pub fn evict_key(mountpoint: &str, policy: &EncryptionPolicy) -> CryptoResult<()> {
    let _guard = FSCRYPT_KEYRING_MUTEX
        .lock()
        .map_err(|_| CryptoError::Internal("fscrypt_keyring_mutex poisoned".into()))?;

    let spec = build_key_specifier(policy)?;
    let flags = remove_encryption_key(mountpoint, spec)?;
    if (flags & FSCRYPT_KEY_REMOVAL_STATUS_FLAG_OTHER_USERS) == 0
        && (flags & FSCRYPT_KEY_REMOVAL_STATUS_FLAG_FILES_BUSY) != 0
    {
        let ref_hex = bytes_to_hex_lower(&policy.key_raw_ref);
        let mp = mountpoint.to_string();
        let _ = thread::Builder::new()
            .name("vold_evict_busy".to_string())
            .spawn(move || wait_for_busy_files(spec, ref_hex, mp));
    }
    Ok(())
}

/// Retrieves an on-disk key from `dir` using `auth`.
pub fn retrieve_key(dir: &str, auth: &KeyAuthentication) -> CryptoResult<KeyBuffer> {
    ks_retrieve_key(dir, auth)
}

/// Retrieves an existing key from `key_path`, or generates and atomically stores a new one
/// if `gen.allow_gen` is true (`KeyUtil.cpp::retrieveOrGenerateKey`).
pub fn retrieve_or_generate_key(
    key_path: &str,
    tmp_path: &str,
    auth: &KeyAuthentication,
    gen: KeyGeneration,
) -> CryptoResult<KeyBuffer> {
    if Path::new(key_path).exists() {
        ks_retrieve_key(key_path, auth)
    } else {
        if !gen.allow_gen {
            return Err(CryptoError::KeyStorage(format!(
                "no key found in {}",
                key_path
            )));
        }
        let key = generate_storage_key(gen)?;
        store_key_atomically(key_path, tmp_path, auth, &key)?;
        Ok(key)
    }
}

/// Convenience helper: retrieves (or generates if `gen.allow_gen`) a key from `key_path`,
/// prepares it for kernel use (ephemeral hardware-wrapping if `HwWrappedV0`/`HwWrapped`),
/// and installs it onto `mountpoint`.
pub fn retrieve_and_install_key(
    key_path: &str,
    tmp_path: &str,
    auth: &KeyAuthentication,
    mountpoint: &str,
    options: &EncryptionOptions,
    allow_gen: bool,
) -> CryptoResult<EncryptionPolicy> {
    let gen = if allow_gen {
        KeyGeneration::new(FSCRYPT_MAX_KEY_SIZE, true, options.key_type)
    } else {
        KeyGeneration::never_gen()
    };
    let lt_key = retrieve_or_generate_key(key_path, tmp_path, auth, gen)?;
    let kernel_key = prepare_key_for_use(&lt_key, options.key_type)?;
    install_key(mountpoint, options, &kernel_key)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn never_gen_rejects_generation() {
        let res = generate_storage_key(KeyGeneration::never_gen());
        assert!(res.is_err());
    }

    #[test]
    fn wrapped_key_rejects_non_64_byte_size() {
        let res = generate_storage_key(KeyGeneration::new(32, true, KeyType::HwWrappedV0));
        assert!(res.is_err());
        let res2 = generate_storage_key(KeyGeneration::new(32, true, KeyType::HwWrapped));
        assert!(res2.is_err());
    }
}
