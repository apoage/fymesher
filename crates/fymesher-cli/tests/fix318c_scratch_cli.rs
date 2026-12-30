//! FYM-FIX318c: the retry snapshot of a closed-input `clean` leaves nothing behind in the scratch directory, after a
//! successful run, after a refused one (exit 3) and after a cancelled one. Debug-build hooks: run in a debug build.
#![cfg(debug_assertions)]

use std::path::{Path, PathBuf};
use std::process::Command;

use fymesher_core::primitives::icosphere;
use fymesher_core::io;

fn bin() -> PathBuf {
    std::env::var_os("FYMESHER_BIN").map(PathBuf::from).unwrap_or_else(|| PathBuf::from(env!("CARGO_BIN_EXE_fymesher")))
}

fn entries(d: &Path) -> Vec<String> {
    let mut v: Vec<String> = std::fs::read_dir(d).unwrap().map(|e| e.unwrap().file_name().to_string_lossy().into_owned()).collect();
    v.sort();
    v
}

#[test]
fn fix318c_no_scratch_file_is_left_behind() {
    let t = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
    let root = std::env::temp_dir().join(format!("fym_fix318c_{}_{t}", std::process::id()));
    let (scratch, work) = (root.join("scratch"), root.join("work"));
    std::fs::create_dir_all(&scratch).unwrap();
    std::fs::create_dir_all(&work).unwrap();
    let inp = work.join("in.obj");
    io::save(&inp, &icosphere(1.0, 3)).unwrap(); // closed: the snapshot is taken
    let out = work.join("out.obj");

    let run = |env: &[(&str, &str)]| {
        let mut c = Command::new(bin());
        c.arg("clean").arg(&inp).arg("-o").arg(&out).env("FYMESHER_SCRATCH_DIR", &scratch);
        c.arg("--progress").arg(format!("append:{}", root.join("progress.jsonl").display())); // cancel fires at a tick
        c.envs(env.iter().copied());
        c.output().expect("spawn fymesher")
    };
    for (env, code) in [
        (&[][..], 0),
        (&[("FYMESHER_DEBUG_TEST_FORCE_OPEN", "1")][..], 3),
        (&[("FYMESHER_DEBUG_TEST_CANCEL_AT_STAGE", "clean")][..], 130),
    ] {
        let o = run(env);
        assert_eq!(o.status.code(), Some(code), "{env:?}: {}", String::from_utf8_lossy(&o.stderr));
        assert_eq!(entries(&scratch), Vec::<String>::new(), "{env:?}");
    }
    assert_eq!(entries(&work), ["in.obj", "out.obj"]);
    let _ = std::fs::remove_dir_all(&root);
}
