//! FYM-FIX343: the CLI builds rayon's global pool itself, once, before any parallel work. Left to rayon's lazy start,
//! a many-core machine under an address-space cap (`prlimit --as`, `ulimit -v`) died with exit 101.
//!
//! Each worker costs address space: a glibc malloc arena (64 MiB reserved) and its stack (2 MiB, or RUST_MIN_STACK).
//! Measured, `voxel` on a 3k-triangle mesh, peak: 4,379 MiB at 64 threads and 6,491 MiB at 96; 161 and 226 MiB with
//! MALLOC_ARENA_MAX=1. So with a limit set, the pool may use at most half of it; the other half is for the work:
//! threads = min(requested, max(1, limit / 2 / (64 MiB + stack))). With no limit the requested count stands.
//!
//! rayon allows one attempt to build the global pool, so the workers are spawned first and handed to it only when all
//! of them exist. A count that cannot be spawned is halved; if not even one thread starts, the calling thread works.

use std::sync::mpsc;

const ARENA_BYTES: u64 = 64 << 20;
const DEFAULT_STACK_BYTES: u64 = 2 << 20;

/// The note to print when the pool is smaller than requested.
pub(crate) fn start() -> Option<String> {
    let want = requested();
    let limit = std::fs::read_to_string("/proc/self/limits").ok().and_then(|s| address_space_limit(&s));
    let stack = env_usize("RUST_MIN_STACK").map_or(DEFAULT_STACK_BYTES, |b| b as u64);
    let used = build(limit.map_or(want, |l| fitting(want, l, stack)))?;
    let why = match limit {
        Some(l) => format!("address-space limit {} MiB", l >> 20),
        None => "more could not be started".to_string(),
    };
    (used < want).then(|| format!("note: threads: using {used} of {want} ({why})"))
}

/// rayon's own default count: RAYON_NUM_THREADS (or the old RAYON_RS_NUM_CPUS), else the available parallelism.
fn requested() -> usize {
    let cores = || std::thread::available_parallelism().map_or(1, |n| n.get());
    let n = match env_usize("RAYON_NUM_THREADS") {
        Some(0) => cores(),
        Some(n) => n,
        None => env_usize("RAYON_RS_NUM_CPUS").filter(|&n| n > 0).unwrap_or_else(cores),
    };
    n.min(rayon::max_num_threads())
}

fn env_usize(name: &str) -> Option<usize> {
    std::env::var(name).ok()?.parse().ok()
}

/// The soft "Max address space" of `/proc/self/limits`, in bytes; None when unlimited.
fn address_space_limit(limits: &str) -> Option<u64> {
    let line = limits.lines().find_map(|l| l.strip_prefix("Max address space"))?;
    line.split_whitespace().next()?.parse().ok()
}

fn fitting(want: usize, limit: u64, stack: u64) -> usize {
    let fit = (limit / 2 / ARENA_BYTES.saturating_add(stack)).max(1);
    want.min(usize::try_from(fit).unwrap_or(usize::MAX))
}

/// Build the global pool with `n` threads or fewer; the count used, None if a pool already existed.
fn build(mut n: usize) -> Option<usize> {
    loop {
        match spawn(n) {
            Ok(workers) => {
                let mut workers = workers.into_iter();
                return rayon::ThreadPoolBuilder::new()
                    .num_threads(n)
                    .spawn_handler(|thread| {
                        let worker = workers.next().ok_or(std::io::ErrorKind::Other)?;
                        worker.send(thread).map_err(|_| std::io::ErrorKind::Other.into())
                    })
                    .build_global()
                    .ok()
                    .map(|()| n);
            }
            Err(started) if n > 1 => n = (started / 2).max(1),
            Err(_) => {
                return rayon::ThreadPoolBuilder::new().num_threads(1).use_current_thread().build_global().ok().map(|()| 1);
            }
        }
    }
}

/// `n` waiting threads, or the number that started before one failed (those are joined first, freeing their space).
fn spawn(n: usize) -> Result<Vec<mpsc::SyncSender<rayon::ThreadBuilder>>, usize> {
    let mut senders = Vec::new();
    let mut handles = Vec::new();
    for _ in 0..n {
        let (tx, rx) = mpsc::sync_channel::<rayon::ThreadBuilder>(1);
        let worker = std::thread::Builder::new().spawn(move || {
            if let Ok(thread) = rx.recv() {
                thread.run();
            }
        });
        match worker {
            Ok(h) => {
                senders.push(tx);
                handles.push(h);
            }
            Err(_) => {
                let started = handles.len();
                drop((tx, senders));
                for h in handles {
                    let _ = h.join();
                }
                return Err(started);
            }
        }
    }
    Ok(senders)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_rule_gives_half_the_limit_to_the_pool() {
        let fit = |limit: u64| fitting(96, limit, DEFAULT_STACK_BYTES);
        assert_eq!([2, 6, 12, 18].map(|g| fit(g * 1_000_000_000)), [14, 43, 86, 96]);
        assert_eq!(fit(1), 1);
        assert_eq!(fitting(4, u64::MAX, u64::MAX), 1);
        assert_eq!(address_space_limit("Max address space         2000000000           unlimited            bytes"), Some(2_000_000_000));
        assert_eq!(address_space_limit("Max address space         unlimited            unlimited            bytes"), None);
    }
}
