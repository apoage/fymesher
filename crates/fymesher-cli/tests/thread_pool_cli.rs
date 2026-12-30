//! FYM-FIX343: the thread pool starts under an address-space cap, or when threads cannot be spawned, with fewer
//! threads instead of exit 101. Every run sets RAYON_NUM_THREADS, so the result does not depend on the core count.
//! Needs `timeout` (coreutils) and `prlimit` (util-linux), as on the CI runner. Linux only.
#![cfg(target_os = "linux")]
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

/// `voxel` on the quickstart icosphere, under `prlimit --as` when `cap` is given.
fn voxel(tag: &str, cap: Option<&str>, envs: &[(&str, &str)]) -> (Output, PathBuf) {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("thread_pool_cli_tests");
    std::fs::create_dir_all(&dir).unwrap();
    let out = dir.join(format!("{tag}.obj"));
    let _ = std::fs::remove_file(&out);
    let mut c = Command::new("timeout");
    c.arg("300");
    if let Some(bytes) = cap {
        c.args(["prlimit", &format!("--as={bytes}")]);
    }
    c.arg(env!("CARGO_BIN_EXE_fymesher")).arg("voxel");
    c.arg(Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/quickstart/icosphere.obj"));
    c.arg("-o").arg(&out).args(["--faces", "400"]);
    c.env_remove("RUST_MIN_STACK").envs(envs.iter().copied());
    (c.output().expect("timeout + prlimit must be installed"), out)
}

/// Exit 0; the stderr lines that name a thread count.
fn thread_notes(o: &Output) -> Vec<String> {
    let err = String::from_utf8_lossy(&o.stderr);
    assert_eq!(o.status.code(), Some(0), "exit {:?}: {err}", o.status.code());
    err.lines().filter(|l| l.starts_with("note: threads:")).map(str::to_string).collect()
}

/// 1024 stacks of 2 MiB alone are over the 1 GB cap. Half the cap / (64 MiB arena + 2 MiB stack) = 7 threads.
#[test]
fn address_space_cap_lowers_the_thread_count() {
    let (capped, a) = voxel("capped", Some("1000000000"), &[("RAYON_NUM_THREADS", "1024")]);
    let notes = thread_notes(&capped);
    assert_eq!(notes.len(), 1, "{notes:?}");
    assert!(notes[0].contains("using 7 of 1024"), "{notes:?}");
    let (free, b) = voxel("one_thread", None, &[("RAYON_NUM_THREADS", "1")]);
    assert_eq!(thread_notes(&free), Vec::<String>::new());
    assert_eq!(std::fs::read(a).unwrap(), std::fs::read(b).unwrap(), "output bytes changed with the thread count");
}

/// No thread can be spawned (a 1 EiB stack): the calling thread alone does the work.
#[test]
fn no_spawnable_thread_runs_on_the_calling_thread() {
    let (o, _) = voxel("no_spawn", None, &[("RAYON_NUM_THREADS", "8"), ("RUST_MIN_STACK", "1152921504606846976")]);
    let notes = thread_notes(&o);
    assert_eq!(notes.len(), 1, "{notes:?}");
    assert!(notes[0].contains("using 1 of 8"), "{notes:?}");
}

/// RAYON_NUM_THREADS stays the upper limit, and a count that fits is not changed: no note.
#[test]
fn a_count_that_fits_is_unchanged() {
    for (tag, cap) in [("fits_free", None), ("fits_capped", Some("1000000000"))] {
        let (o, _) = voxel(tag, cap, &[("RAYON_NUM_THREADS", "2")]);
        assert_eq!(thread_notes(&o), Vec::<String>::new(), "{tag}");
    }
}
