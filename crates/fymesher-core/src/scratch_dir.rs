//! FYM-FIX318c: where the big scratch files go (the retry snapshot of `clean`). A scratch file on a RAM-backed file
//! system (tmpfs) saves no memory, so the system temp directory is used only when a disk holds it:
//!
//! 1. [`ENV`], when set and not empty;
//! 2. else the system temp directory, when it is not memory backed;
//! 3. else the output's directory ([`set_output_dir`]);
//! 4. else (no output known: library use) the system temp directory.

use std::path::{Path, PathBuf};
use std::sync::Mutex;

/// Environment override of the scratch directory.
pub const ENV: &str = "FYMESHER_SCRATCH_DIR";

static OUTPUT_DIR: Mutex<Option<PathBuf>> = Mutex::new(None);

/// The directory the run writes into (the output file's parent, or an output directory). One that does not exist yet
/// stands for its nearest existing ancestor; an empty path is the current directory.
pub fn set_output_dir(dir: &Path) {
    let found = dir.ancestors().find(|a| a.is_dir()).filter(|a| !a.as_os_str().is_empty());
    *OUTPUT_DIR.lock().unwrap_or_else(|e| e.into_inner()) = Some(found.unwrap_or(Path::new(".")).to_path_buf());
}

/// The directory for a scratch file written now.
pub(crate) fn resolve() -> PathBuf {
    let env = std::env::var_os(ENV).filter(|v| !v.is_empty()).map(PathBuf::from);
    let out = OUTPUT_DIR.lock().unwrap_or_else(|e| e.into_inner()).clone();
    choose(env, std::env::temp_dir(), out, memory_backed)
}

/// The rule of the module head, without the process state.
fn choose(env: Option<PathBuf>, temp: PathBuf, output: Option<PathBuf>, in_memory: impl Fn(&Path) -> bool) -> PathBuf {
    match env {
        Some(d) => d,
        None if !in_memory(&temp) => temp,
        None => output.unwrap_or(temp),
    }
}

/// Is `dir` on tmpfs / ramfs? By the file system type of the mount that holds its device (not by its path).
/// `false` when that cannot be read, and outside Linux.
fn memory_backed(dir: &Path) -> bool {
    #[cfg(target_os = "linux")]
    {
        use std::os::linux::fs::MetadataExt;
        let (Ok(meta), Ok(mounts)) = (std::fs::metadata(dir), std::fs::read_to_string("/proc/self/mountinfo")) else {
            return false;
        };
        let d = meta.st_dev();
        let (major, minor) = major_minor(d);
        memory_device(&mounts, &format!("{major}:{minor}"))
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = dir;
        false
    }
}

/// The Linux `dev_t` layout (glibc `gnu_dev_major` / `gnu_dev_minor`).
#[cfg(target_os = "linux")]
fn major_minor(d: u64) -> (u64, u64) {
    (((d >> 8) & 0xfff) | ((d >> 32) & 0xffff_f000), (d & 0xff) | ((d >> 12) & 0xffff_ff00))
}

/// `mountinfo` lines read `id parent major:minor root point options [tags] - fstype source super_options`.
#[cfg(target_os = "linux")]
fn memory_device(mountinfo: &str, dev: &str) -> bool {
    mountinfo.lines().any(|l| {
        let Some((head, tail)) = l.split_once(" - ") else { return false };
        head.split(' ').nth(2) == Some(dev) && matches!(tail.split(' ').next(), Some("tmpfs" | "ramfs" | "devtmpfs"))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fix318c_the_chooser_never_takes_a_memory_backed_temp_dir_when_the_output_is_known() {
        let p = |s: &str| PathBuf::from(s);
        let tmpfs = |d: &Path| d == Path::new("/ram");
        let on = |env: Option<&str>, temp: &str, out: Option<&str>| choose(env.map(p), p(temp), out.map(p), tmpfs);
        assert_eq!(on(None, "/ram", Some("/disk/out")), p("/disk/out"));
        assert_eq!(on(None, "/disk/tmp", Some("/disk/out")), p("/disk/tmp"));
        // the override wins, whatever it is on
        assert_eq!(on(Some("/ram"), "/disk/tmp", Some("/disk/out")), p("/ram"));
        assert_eq!(on(Some("/x"), "/ram", None), p("/x"));
        // no output known
        assert_eq!(on(None, "/ram", None), p("/ram"));
    }

    /// FYM-FIX328: a major of 4096 and more has bits above 44, which are no part of the minor.
    #[cfg(target_os = "linux")]
    #[test]
    fn fix328_the_minor_takes_no_bit_of_a_big_major() {
        // glibc `makedev`
        let makedev = |major: u64, minor: u64| {
            ((major & 0xfff) << 8) | ((major & 0xffff_f000) << 32) | (minor & 0xff) | ((minor & 0xffff_ff00) << 12)
        };
        for (major, minor) in [(0, 29), (259, 2), (4096, 0), (4097, 0x12345), (0x000a_bcde, 0xffff_ffff), (0xffff_ffff, 7)] {
            assert_eq!(major_minor(makedev(major, minor)), (major, minor), "{major}:{minor}");
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn fix318c_memory_backed_reads_the_file_system_type_not_the_path() {
        let table = "30 1 0:29 / /data rw shared:4 - tmpfs tmpfs rw\n\
                     31 1 259:2 / /tmp rw,nosuid - xfs /dev/nvme0n1p2 rw\n\
                     32 1 0:49 / /mnt/r rw - ramfs none rw\n";
        assert!(memory_device(table, "0:29"));
        assert!(memory_device(table, "0:49"));
        assert!(!memory_device(table, "259:2"), "a disk mounted on /tmp");
        assert!(!memory_device(table, "0:2"), "a prefix of 0:29");
        // the live system: /dev/shm is tmpfs wherever it exists; procfs is not
        if Path::new("/dev/shm").is_dir() {
            assert!(memory_backed(Path::new("/dev/shm")));
        }
        assert!(!memory_backed(Path::new("/proc")));
        assert!(!memory_backed(Path::new("/no/such/dir")));
    }
}
