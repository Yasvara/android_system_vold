//! Iterative, dirfd-based directory tree sizing and deletion for Yasvara OS 17 `vold`.
//!
//! Replaces recursive `calculate_dir_size` / `delete_dir_contents` in `system/vold/Utils.cpp`
//! using an explicit heap stack of `DIR*` handles with `openat(..., O_NOFOLLOW)`,
//! `fstatat(..., AT_SYMLINK_NOFOLLOW)`, and `unlinkat(..., AT_REMOVEDIR)`.
//!
//! Zero external crates; pure Rust `std` + raw `extern "C"` libc declarations.

use std::ffi::{c_char, c_int, c_void};
use std::io::Error as IoError;
use std::mem::MaybeUninit;
use std::panic::{catch_unwind, AssertUnwindSafe};

// ---------------------------------------------------------------------------
// Platform-specific libc ABI definitions (Linux glibc & Android bionic)
// ---------------------------------------------------------------------------

const O_RDONLY: c_int = 0;
const O_CLOEXEC: c_int = 0o2000000;

#[cfg(any(target_arch = "aarch64", target_arch = "arm"))]
const O_DIRECTORY: c_int = 0o40000;
#[cfg(any(target_arch = "aarch64", target_arch = "arm"))]
const O_NOFOLLOW: c_int = 0o100000;

#[cfg(not(any(target_arch = "aarch64", target_arch = "arm")))]
const O_DIRECTORY: c_int = 0o200000;
#[cfg(not(any(target_arch = "aarch64", target_arch = "arm")))]
const O_NOFOLLOW: c_int = 0o400000;

const AT_SYMLINK_NOFOLLOW: c_int = 0x100;
const AT_REMOVEDIR: c_int = 0x200;

const S_IFMT: u32 = 0o170000;
const S_IFDIR: u32 = 0o040000;

const DT_UNKNOWN: u8 = 0;
const DT_DIR: u8 = 4;

const ENOENT: c_int = 2;
const EINTR: c_int = 4;
const EIO: c_int = 5;
const EINVAL: c_int = 22;

#[repr(C)]
struct Timespec {
    tv_sec: i64,
    tv_nsec: i64,
}

#[cfg(target_arch = "x86_64")]
#[repr(C)]
struct Stat {
    st_dev: u64,
    st_ino: u64,
    st_nlink: u64,
    st_mode: u32,
    st_uid: u32,
    st_gid: u32,
    __pad0: u32,
    st_rdev: u64,
    st_size: i64,
    st_blksize: i64,
    st_blocks: i64,
    st_atim: Timespec,
    st_mtim: Timespec,
    st_ctim: Timespec,
    __pad3: [i64; 3],
}

#[cfg(any(target_arch = "aarch64", target_arch = "riscv64"))]
#[repr(C)]
struct Stat {
    st_dev: u64,
    st_ino: u64,
    st_mode: u32,
    st_nlink: u32,
    st_uid: u32,
    st_gid: u32,
    st_rdev: u64,
    __pad1: u64,
    st_size: i64,
    st_blksize: i32,
    __pad2: i32,
    st_blocks: i64,
    st_atim: Timespec,
    st_mtim: Timespec,
    st_ctim: Timespec,
    __unused4: u32,
    __unused5: u32,
}

#[repr(C)]
struct Dirent {
    d_ino: u64,
    d_off: i64,
    d_reclen: u16,
    d_type: u8,
    d_name: [u8; 256],
}

#[repr(C)]
struct Dir {
    _private: [u8; 0],
}

extern "C" {
    fn open(path: *const c_char, oflag: c_int, ...) -> c_int;
    fn openat(dirfd: c_int, path: *const c_char, oflag: c_int, ...) -> c_int;
    fn close(fd: c_int) -> c_int;
    fn fdopendir(fd: c_int) -> *mut Dir;
    fn closedir(dirp: *mut Dir) -> c_int;
    fn readdir(dirp: *mut Dir) -> *mut Dirent;
    fn dirfd(dirp: *mut Dir) -> c_int;
    fn fstat(fd: c_int, buf: *mut Stat) -> c_int;
    fn fstatat(dirfd: c_int, path: *const c_char, buf: *mut Stat, flags: c_int) -> c_int;
    fn unlinkat(dirfd: c_int, path: *const c_char, flags: c_int) -> c_int;
    fn rmdir(path: *const c_char) -> c_int;
    fn strlen(s: *const c_char) -> usize;
}

// ---------------------------------------------------------------------------
// Internal helpers
// ---------------------------------------------------------------------------

#[inline]
fn last_errno() -> c_int {
    IoError::last_os_error().raw_os_error().unwrap_or(EIO)
}

#[inline]
fn retry_eintr<F: FnMut() -> c_int>(mut f: F) -> c_int {
    loop {
        let rc = f();
        if rc < 0 && last_errno() == EINTR {
            continue;
        }
        return rc;
    }
}

/// Exact match with `stat_size()` in `system/vold/Utils.cpp`:
/// counts allocated 512-byte blocks (`st_blocks * 512`) and rounds up to `st_blksize`.
#[inline]
fn stat_size(st: &Stat) -> u64 {
    let blksize = st.st_blksize as i64;
    let mut size = (st.st_blocks as i64).saturating_mul(512);
    if blksize > 0 {
        size = size.saturating_add(blksize - 1) & !(blksize - 1);
    }
    if size < 0 {
        0
    } else {
        size as u64
    }
}

/// Checks if a NUL-terminated C string is "." or ".." without scanning past NUL.
#[inline]
unsafe fn is_dot_or_dotdot_raw(name: *const u8) -> bool {
    if name.is_null() {
        return false;
    }
    if *name != b'.' {
        return false;
    }
    let b1 = *name.add(1);
    if b1 == 0 {
        return true;
    }
    b1 == b'.' && *name.add(2) == 0
}

/// Copies a NUL-terminated C string into an owned NUL-terminated byte buffer.
/// Handles arbitrary non-UTF-8 POSIX filenames.
#[inline]
unsafe fn copy_cstr_bytes(ptr: *const c_char) -> Vec<u8> {
    let len = strlen(ptr);
    let mut buf = Vec::with_capacity(len + 1);
    buf.extend_from_slice(std::slice::from_raw_parts(ptr as *const u8, len));
    buf.push(0);
    buf
}

/// RAII wrapper around `DIR*` ensuring `closedir()` (and its underlying fd) always runs.
struct DirHandle {
    dir: *mut Dir,
    dfd: c_int,
}

impl DirHandle {
    /// Takes ownership of `fd`. On failure, closes `fd` and returns `Err(errno)`.
    unsafe fn from_fd(fd: c_int) -> Result<Self, c_int> {
        let dir = fdopendir(fd);
        if dir.is_null() {
            let err = last_errno();
            close(fd);
            return Err(err);
        }
        let dfd = dirfd(dir);
        if dfd < 0 {
            let err = last_errno();
            closedir(dir);
            return Err(err);
        }
        Ok(Self { dir, dfd })
    }
}

impl Drop for DirHandle {
    fn drop(&mut self) {
        if !self.dir.is_null() {
            unsafe {
                closedir(self.dir);
            }
            self.dir = std::ptr::null_mut();
        }
    }
}

struct DeleteFrame {
    handle: DirHandle,
    parent_dfd: Option<c_int>,
    name_in_parent: Option<Vec<u8>>,
}

/// Iterative stack-based implementation of `GetTreeBytes`.
unsafe fn get_tree_bytes_impl(path_cstr: *const u8) -> u64 {
    if path_cstr.is_null() {
        return u64::MAX;
    }

    let root_fd = retry_eintr(|| {
        open(
            path_cstr as *const c_char,
            O_RDONLY | O_DIRECTORY | O_CLOEXEC,
        )
    });
    if root_fd < 0 {
        return u64::MAX;
    }

    let mut total: u64 = 0;
    let mut st = MaybeUninit::<Stat>::uninit();
    if fstat(root_fd, st.as_mut_ptr()) == 0 {
        total = total.saturating_add(stat_size(&st.assume_init()));
    }

    let root_handle = match DirHandle::from_fd(root_fd) {
        Ok(h) => h,
        Err(_) => return u64::MAX,
    };

    let mut stack: Vec<DirHandle> = Vec::with_capacity(16);
    stack.push(root_handle);

    while let Some(frame) = stack.last_mut() {
        let de = readdir(frame.dir);
        if de.is_null() {
            stack.pop();
            continue;
        }

        let name_u8 = (*de).d_name.as_ptr();
        if is_dot_or_dotdot_raw(name_u8) {
            continue;
        }
        let name_c = name_u8 as *const c_char;
        let d_type = (*de).d_type;

        let mut entry_st = MaybeUninit::<Stat>::uninit();
        let stat_ok = fstatat(
            frame.dfd,
            name_c,
            entry_st.as_mut_ptr(),
            AT_SYMLINK_NOFOLLOW,
        ) == 0;

        let is_dir = if stat_ok {
            let s = entry_st.assume_init();
            total = total.saturating_add(stat_size(&s));
            d_type == DT_DIR || (d_type == DT_UNKNOWN && (s.st_mode & S_IFMT) == S_IFDIR)
        } else {
            d_type == DT_DIR
        };

        if is_dir {
            let subfd = retry_eintr(|| {
                openat(
                    frame.dfd,
                    name_c,
                    O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC,
                )
            });
            if subfd >= 0 {
                if let Ok(sub_handle) = DirHandle::from_fd(subfd) {
                    stack.push(sub_handle);
                }
            }
        }
    }

    total
}

/// Iterative post-order stack-based implementation of `DeleteDirContents` / `DeleteDirContentsAndDir`.
unsafe fn delete_dir_contents_impl(path_cstr: *const u8, delete_self: bool) -> i32 {
    if path_cstr.is_null() {
        return -EINVAL;
    }

    let root_fd = retry_eintr(|| {
        open(
            path_cstr as *const c_char,
            O_RDONLY | O_DIRECTORY | O_CLOEXEC,
        )
    });
    if root_fd < 0 {
        let err = last_errno();
        return if err == ENOENT { 0 } else { -err };
    }

    let root_handle = match DirHandle::from_fd(root_fd) {
        Ok(h) => h,
        Err(err) => return -err,
    };

    let mut result: i32 = 0;
    let mut stack: Vec<DeleteFrame> = Vec::with_capacity(16);
    stack.push(DeleteFrame {
        handle: root_handle,
        parent_dfd: None,
        name_in_parent: None,
    });

    while let Some(frame) = stack.last_mut() {
        let de = readdir(frame.handle.dir);
        if de.is_null() {
            // Finished all entries in this directory: close its DIR* first, then unlinkat from parent.
            let done = stack.pop().unwrap();
            let parent_dfd = done.parent_dfd;
            let name_in_parent = done.name_in_parent;
            drop(done.handle);

            if let (Some(p_dfd), Some(name_buf)) = (parent_dfd, name_in_parent) {
                let rc = retry_eintr(|| {
                    unlinkat(p_dfd, name_buf.as_ptr() as *const c_char, AT_REMOVEDIR)
                });
                if rc < 0 {
                    let err = last_errno();
                    if err != ENOENT {
                        result = -err;
                    }
                }
            }
            continue;
        }

        let name_u8 = (*de).d_name.as_ptr();
        if is_dot_or_dotdot_raw(name_u8) {
            continue;
        }
        let name_c = name_u8 as *const c_char;
        let d_type = (*de).d_type;

        let is_dir = if d_type == DT_DIR {
            true
        } else if d_type == DT_UNKNOWN {
            let mut st = MaybeUninit::<Stat>::uninit();
            fstatat(
                frame.handle.dfd,
                name_c,
                st.as_mut_ptr(),
                AT_SYMLINK_NOFOLLOW,
            ) == 0
                && (st.assume_init().st_mode & S_IFMT) == S_IFDIR
        } else {
            false
        };

        if is_dir {
            let parent_dfd = frame.handle.dfd;
            let subfd = retry_eintr(|| {
                openat(
                    parent_dfd,
                    name_c,
                    O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC,
                )
            });
            if subfd < 0 {
                let err = last_errno();
                if err != ENOENT {
                    result = -err;
                }
                continue;
            }
            let name_buf = copy_cstr_bytes(name_c);
            match DirHandle::from_fd(subfd) {
                Ok(sub_handle) => {
                    stack.push(DeleteFrame {
                        handle: sub_handle,
                        parent_dfd: Some(parent_dfd),
                        name_in_parent: Some(name_buf),
                    });
                }
                Err(err) => {
                    result = -err;
                }
            }
        } else {
            let rc = retry_eintr(|| unlinkat(frame.handle.dfd, name_c, 0));
            if rc < 0 {
                let err = last_errno();
                if err != ENOENT {
                    result = -err;
                }
            }
        }
    }

    if result < 0 {
        return result;
    }

    if delete_self {
        let rc = retry_eintr(|| rmdir(path_cstr as *const c_char));
        if rc < 0 {
            let err = last_errno();
            if err != ENOENT {
                return -err;
            }
        }
    }

    0
}

// ---------------------------------------------------------------------------
// Exported C ABI FFI entrypoints (never unwind across FFI)
// ---------------------------------------------------------------------------

/// Computes total allocated bytes in a directory tree using `st_blocks * 512`
/// rounded up to `st_blksize` (matching `GetTreeBytes` / `stat_size` in `Utils.cpp`).
///
/// Returns `u64::MAX` (`(uint64_t)-1`) if `path_cstr` is null or cannot be opened.
#[no_mangle]
pub extern "C" fn yasvara_vold_get_tree_bytes(path_cstr: *const u8) -> u64 {
    catch_unwind(AssertUnwindSafe(|| unsafe { get_tree_bytes_impl(path_cstr) }))
        .unwrap_or(u64::MAX)
}

/// Recursively deletes all contents of `path_cstr` iteratively using `openat` + `unlinkat`.
/// If `delete_self` is true, also removes `path_cstr` itself via `rmdir`.
///
/// Returns `0` on success (including when `path_cstr` does not exist / `ENOENT`),
/// or `-errno` on error.
#[no_mangle]
pub extern "C" fn yasvara_vold_delete_dir_contents(path_cstr: *const u8, delete_self: bool) -> i32 {
    catch_unwind(AssertUnwindSafe(|| unsafe {
        delete_dir_contents_impl(path_cstr, delete_self)
    }))
    .unwrap_or(-EIO)
}

/// Returns `true` iff `name` is a non-null NUL-terminated string equal to `"."` or `".."`.
#[no_mangle]
pub extern "C" fn yasvara_vold_is_dot_or_dotdot(name: *const u8) -> bool {
    catch_unwind(AssertUnwindSafe(|| unsafe { is_dot_or_dotdot_raw(name) })).unwrap_or(false)
}

// Silence unused import warning when c_void is not needed directly.
const _: *const c_void = std::ptr::null();

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::CString;
    use std::fs::{self, File};
    use std::io::Write;
    use std::os::unix::fs::symlink;
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEST_COUNTER: AtomicU64 = AtomicU64::new(0);

    struct TempDir {
        path: PathBuf,
    }

    impl TempDir {
        fn new(label: &str) -> Self {
            let id = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
            let pid = std::process::id();
            let path = PathBuf::from(format!("/tmp/yasvara_vold_fs_walk_{}_{}_{}", label, pid, id));
            let _ = fs::remove_dir_all(&path);
            fs::create_dir_all(&path).expect("failed to create temp test dir");
            Self { path }
        }

        fn path(&self) -> &Path {
            &self.path
        }

        fn cstr(&self) -> CString {
            CString::new(self.path.to_str().unwrap()).unwrap()
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    fn write_bytes(path: &Path, len: usize) {
        let mut f = File::create(path).expect("create file");
        let chunk = vec![0xA5u8; len];
        f.write_all(&chunk).expect("write file");
        f.sync_data().ok();
    }

    #[test]
    fn test_is_dot_or_dotdot() {
        assert!(!yasvara_vold_is_dot_or_dotdot(std::ptr::null()));

        let dot = CString::new(".").unwrap();
        let dotdot = CString::new("..").unwrap();
        let dotdotdot = CString::new("...").unwrap();
        let empty = CString::new("").unwrap();
        let hidden = CString::new(".hidden").unwrap();
        let dot_a = CString::new(".a").unwrap();
        let dotdot_a = CString::new("..a").unwrap();
        let normal = CString::new("file.txt").unwrap();

        assert!(yasvara_vold_is_dot_or_dotdot(dot.as_ptr() as *const u8));
        assert!(yasvara_vold_is_dot_or_dotdot(dotdot.as_ptr() as *const u8));
        assert!(!yasvara_vold_is_dot_or_dotdot(dotdotdot.as_ptr() as *const u8));
        assert!(!yasvara_vold_is_dot_or_dotdot(empty.as_ptr() as *const u8));
        assert!(!yasvara_vold_is_dot_or_dotdot(hidden.as_ptr() as *const u8));
        assert!(!yasvara_vold_is_dot_or_dotdot(dot_a.as_ptr() as *const u8));
        assert!(!yasvara_vold_is_dot_or_dotdot(dotdot_a.as_ptr() as *const u8));
        assert!(!yasvara_vold_is_dot_or_dotdot(normal.as_ptr() as *const u8));
    }

    #[test]
    fn test_get_tree_bytes_null_and_missing() {
        assert_eq!(yasvara_vold_get_tree_bytes(std::ptr::null()), u64::MAX);

        let missing = CString::new("/tmp/yasvara_vold_nonexistent_path_999999").unwrap();
        assert_eq!(
            yasvara_vold_get_tree_bytes(missing.as_ptr() as *const u8),
            u64::MAX
        );
    }

    #[test]
    fn test_get_tree_bytes_empty_and_nested_files() {
        let dir = TempDir::new("tree_bytes");
        let empty_bytes = yasvara_vold_get_tree_bytes(dir.cstr().as_ptr() as *const u8);
        assert_ne!(empty_bytes, u64::MAX);

        // Create nested directories and files
        let sub = dir.path().join("a/b/c");
        fs::create_dir_all(&sub).unwrap();
        write_bytes(&dir.path().join("root.bin"), 16 * 1024);
        write_bytes(&sub.join("deep.bin"), 32 * 1024);

        let total = yasvara_vold_get_tree_bytes(dir.cstr().as_ptr() as *const u8);
        assert_ne!(total, u64::MAX);
        // Allocated blocks for 16 KiB + 32 KiB should be at least 48 KiB (unless FS compresses,
        // so check >= 4096 and strictly > empty_bytes; on tmpfs/ext4 it's >= 49152).
        assert!(
            total > empty_bytes,
            "expected total ({}) > empty_bytes ({})",
            total,
            empty_bytes
        );
        assert!(
            total >= 48 * 1024,
            "expected at least 48 KiB allocated, got {}",
            total
        );
    }

    #[test]
    fn test_get_tree_bytes_does_not_follow_symlinks() {
        let target = TempDir::new("symlink_target");
        // Write a large 512 KiB file in target directory outside walked tree
        write_bytes(&target.path().join("huge.bin"), 512 * 1024);

        let walked = TempDir::new("symlink_walked");
        write_bytes(&walked.path().join("small.bin"), 4096);
        symlink(target.path(), walked.path().join("link_to_dir")).unwrap();
        symlink(
            target.path().join("huge.bin"),
            walked.path().join("link_to_file"),
        )
        .unwrap();

        let bytes = yasvara_vold_get_tree_bytes(walked.cstr().as_ptr() as *const u8);
        assert_ne!(bytes, u64::MAX);
        assert!(
            bytes < 256 * 1024,
            "symlinks must not be followed; got {} bytes",
            bytes
        );
    }

    #[test]
    fn test_delete_dir_contents_keep_self() {
        let dir = TempDir::new("del_keep_self");
        fs::create_dir_all(dir.path().join("d1/d2/d3")).unwrap();
        write_bytes(&dir.path().join("top.txt"), 128);
        write_bytes(&dir.path().join("d1/mid.txt"), 256);
        write_bytes(&dir.path().join("d1/d2/d3/leaf.txt"), 512);

        let rc = yasvara_vold_delete_dir_contents(dir.cstr().as_ptr() as *const u8, false);
        assert_eq!(rc, 0);
        assert!(dir.path().exists(), "root dir must remain when delete_self=false");
        assert!(
            fs::read_dir(dir.path()).unwrap().next().is_none(),
            "root dir must be empty"
        );
    }

    #[test]
    fn test_delete_dir_contents_delete_self() {
        let dir = TempDir::new("del_self");
        fs::create_dir_all(dir.path().join("nested/empty")).unwrap();
        write_bytes(&dir.path().join("nested/file.dat"), 1024);

        let rc = yasvara_vold_delete_dir_contents(dir.cstr().as_ptr() as *const u8, true);
        assert_eq!(rc, 0);
        assert!(!dir.path().exists(), "root dir must be removed when delete_self=true");
    }

    #[test]
    fn test_delete_dir_contents_does_not_follow_symlinks() {
        let victim = TempDir::new("symlink_victim");
        let precious = victim.path().join("precious.txt");
        write_bytes(&precious, 2048);

        let dir = TempDir::new("del_symlink_guard");
        fs::create_dir_all(dir.path().join("sub")).unwrap();
        symlink(victim.path(), dir.path().join("sub/dir_link")).unwrap();
        symlink(&precious, dir.path().join("file_link")).unwrap();

        let rc = yasvara_vold_delete_dir_contents(dir.cstr().as_ptr() as *const u8, true);
        assert_eq!(rc, 0);
        assert!(!dir.path().exists());
        assert!(victim.path().exists(), "symlink target dir must NOT be deleted");
        assert!(precious.exists(), "symlink target file must NOT be deleted");
    }

    #[test]
    fn test_delete_dir_contents_empty_and_missing_and_null() {
        // Null pointer -> -EINVAL
        assert_eq!(
            yasvara_vold_delete_dir_contents(std::ptr::null(), false),
            -EINVAL
        );

        // Missing path -> 0 (matches Utils.cpp ENOENT -> OK)
        let missing = CString::new("/tmp/yasvara_vold_missing_del_999999").unwrap();
        assert_eq!(
            yasvara_vold_delete_dir_contents(missing.as_ptr() as *const u8, true),
            0
        );

        // Empty directory with delete_self=false and delete_self=true
        let empty = TempDir::new("del_empty");
        assert_eq!(
            yasvara_vold_delete_dir_contents(empty.cstr().as_ptr() as *const u8, false),
            0
        );
        assert!(empty.path().exists());

        assert_eq!(
            yasvara_vold_delete_dir_contents(empty.cstr().as_ptr() as *const u8, true),
            0
        );
        assert!(!empty.path().exists());
    }

    #[test]
    fn test_deep_nesting_iterative() {
        let dir = TempDir::new("deep_nest");
        let mut cur = dir.path().to_path_buf();
        for i in 0..64 {
            cur.push(format!("lvl_{}", i));
        }
        fs::create_dir_all(&cur).unwrap();
        write_bytes(&cur.join("bottom.bin"), 8192);

        let bytes = yasvara_vold_get_tree_bytes(dir.cstr().as_ptr() as *const u8);
        assert_ne!(bytes, u64::MAX);
        assert!(bytes >= 8192);

        let rc = yasvara_vold_delete_dir_contents(dir.cstr().as_ptr() as *const u8, true);
        assert_eq!(rc, 0);
        assert!(!dir.path().exists());
    }
}
