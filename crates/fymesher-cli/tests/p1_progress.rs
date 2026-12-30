//! FYM-P1: the progress + cancel protocol of the CLI (docs/API.md "FYM-P1 additions").
//!
//! - cancel: a 1.3 M-face decimate gets SIGTERM 0.5 s into its decimate stage and exits 130 within 1.5 s from the
//!   decimate loop's own checkpoint (`via: checkpoint`, not the watchdog), with no output file and no temp file left;
//!   without `--progress` the same signal 0.5 s after the start also exits 130 within 1.5 s;
//! - the last event is always `done` / `error` with the exit code (also on the error path);
//! - no events without the flag; the output mesh is byte-identical with and without `--progress`.

use serde_json::Value;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

fn dir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("fym_p1_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    std::fs::canonicalize(&d).unwrap() // FYM-E1: canonical once, so paths built from it compare with the canonical ones the CLI uses
}

fn bin() -> &'static str {
    env!("CARGO_BIN_EXE_fymesher")
}

fn events(p: &Path) -> Vec<Value> {
    std::fs::read_to_string(p).unwrap_or_default().lines().filter_map(|l| serde_json::from_str(l).ok()).collect()
}

/// A 1.31 M-face sphere (icosphere level 8), written once per test binary run.
fn big_mesh() -> PathBuf {
    static P: std::sync::OnceLock<PathBuf> = std::sync::OnceLock::new();
    P.get_or_init(|| {
        let d = dir("big");
        let p = d.join("ico8.obj");
        let m = fymesher_core::primitives::icosphere(1.0, 8);
        assert!(m.n_faces() >= 1_000_000);
        fymesher_core::io::save(&p, &m).unwrap();
        p
    })
    .clone()
}

fn small_mesh() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/quickstart/icosphere.obj")
}

fn term(pid: u32) {
    let ok = Command::new("kill").arg("-TERM").arg(pid.to_string()).status().unwrap();
    assert!(ok.success());
}

/// Wait for the child with a deadline; returns (exit code, elapsed since `t0`).
fn wait_until(child: &mut std::process::Child, t0: Instant, limit: Duration) -> (Option<i32>, Duration) {
    loop {
        if let Some(st) = child.try_wait().unwrap() {
            return (st.code(), t0.elapsed());
        }
        if t0.elapsed() > limit {
            let _ = child.kill();
            let _ = child.wait();
            return (None, t0.elapsed());
        }
        std::thread::sleep(Duration::from_millis(5));
    }
}

#[cfg(unix)]
#[test]
fn p1_cancel_in_the_decimate_loop_exits_130_within_1_5_s_and_leaves_nothing() {
    let d = dir("cancel");
    let tmp = d.join("tmp");
    std::fs::create_dir_all(&tmp).unwrap();
    let (out, ev) = (d.join("out.obj"), d.join("events.jsonl"));
    let mut child = Command::new(bin())
        .args(["decimate"])
        .arg(big_mesh())
        .arg("-o")
        .arg(&out)
        .args(["--target-faces", "1000", "--progress"])
        .arg(&ev)
        .env("TMPDIR", &tmp)
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    // wait for the decimate stage (the load of 1.3 M faces comes first), then 0.5 s into it
    let t_wait = Instant::now();
    loop {
        if events(&ev).iter().any(|e| e["stage"] == "decimate") {
            break;
        }
        assert!(child.try_wait().unwrap().is_none(), "the run ended before its decimate stage");
        assert!(t_wait.elapsed() < Duration::from_secs(600), "no decimate stage within 600 s");
        std::thread::sleep(Duration::from_millis(20));
    }
    std::thread::sleep(Duration::from_millis(500));
    assert!(child.try_wait().unwrap().is_none(), "the decimate finished within 0.5 s: the test mesh is too small");
    let t0 = Instant::now();
    term(child.id());
    let (code, dt) = wait_until(&mut child, t0, Duration::from_secs(10));
    assert_eq!(code, Some(130), "exit code after SIGTERM");
    assert!(dt <= Duration::from_millis(1500), "cancel took {dt:?}");
    assert!(!out.exists(), "partial output left: {}", out.display());
    assert_eq!(std::fs::read_dir(&tmp).unwrap().count(), 0, "temp files left in TMPDIR");
    let evs = events(&ev);
    let last = evs.last().unwrap();
    assert_eq!(last["event"], "error", "{last}");
    assert_eq!(last["reason"], "cancelled");
    assert_eq!(last["exit_code"], 130);
    assert_eq!(last["via"], "checkpoint", "the decimate loop must stop at its own checkpoint, not the watchdog: {last}");
    assert_eq!(last["stage"], "decimate");
    eprintln!("cancel latency {:.0} ms (event latency_ms {})", dt.as_secs_f64() * 1e3, last["latency_ms"]);
    let _ = std::fs::remove_dir_all(&d);
}

#[cfg(unix)]
#[test]
fn p1_cancel_without_progress_flag_exits_130_and_removes_the_output() {
    let d = dir("cancel_plain");
    let out = d.join("out.obj");
    let mut child = Command::new(bin())
        .args(["decimate"])
        .arg(big_mesh())
        .arg("-o")
        .arg(&out)
        .args(["--target-faces", "1000"])
        .env_remove("FYMESHER_PROGRESS")
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    std::thread::sleep(Duration::from_millis(500));
    assert!(child.try_wait().unwrap().is_none(), "finished within 0.5 s");
    let t0 = Instant::now();
    term(child.id());
    let (code, dt) = wait_until(&mut child, t0, Duration::from_secs(10));
    assert_eq!(code, Some(130));
    assert!(dt <= Duration::from_millis(1500), "cancel took {dt:?}");
    assert!(!out.exists());
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn p1_error_path_ends_with_an_error_event_and_the_exit_code() {
    let d = dir("err");
    let ev = d.join("events.jsonl");
    let o = Command::new(bin())
        .args(["decimate", "/nonexistent/in.obj", "-o"])
        .arg(d.join("o.obj"))
        .args(["--target-faces", "10", "--progress"])
        .arg(&ev)
        .output()
        .unwrap();
    assert_eq!(o.status.code(), Some(2));
    let evs = events(&ev);
    let last = evs.last().expect("no events on the error path");
    assert_eq!(last["event"], "error");
    assert_eq!(last["exit_code"], 2);
    assert!(last["reason"].as_str().unwrap().contains("not found"), "{last}");
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn p1_success_ends_with_done_and_the_output_is_byte_identical_without_the_flag() {
    let d = dir("ident");
    let (a, b, ev) = (d.join("a.obj"), d.join("b.obj"), d.join("ev.jsonl"));
    let run = |out: &Path, extra: &[&std::ffi::OsStr]| {
        let o = Command::new(bin())
            .arg("decimate")
            .arg(small_mesh())
            .arg("-o")
            .arg(out)
            .args(["--target-faces", "200"])
            .args(extra)
            .env_remove("FYMESHER_PROGRESS")
            .output()
            .unwrap();
        assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
        o
    };
    let oa = run(&a, &[]);
    let ob = run(&b, &["--progress".as_ref(), ev.as_os_str()]);
    assert_eq!(std::fs::read(&a).unwrap(), std::fs::read(&b).unwrap(), "output differs with --progress");
    assert!(oa.stderr == ob.stderr, "stderr differs with a file sink");
    let evs = events(&ev);
    assert_eq!(evs.first().unwrap()["event"], "start");
    let last = evs.last().unwrap();
    assert_eq!(last["event"], "done");
    assert_eq!(last["exit_code"], 0);
    assert_eq!(last["overall"], 1.0);
    for e in &evs {
        for k in ["t", "cmd", "stage", "stage_index", "stage_count", "fraction", "overall", "eta_s", "detail", "event"] {
            assert!(e.get(k).is_some(), "event without '{k}': {e}");
        }
        assert_eq!(e["cmd"], "decimate");
        assert_eq!(e["stage_count"], 3);
    }
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn p1_no_events_without_the_flag_and_bad_targets_are_refused() {
    // stderr: identical bytes with the flag absent and the env unset (no event lines)
    let o = Command::new(bin()).arg("info").arg(small_mesh()).env_remove("FYMESHER_PROGRESS").output().unwrap();
    assert!(o.status.success());
    assert!(!String::from_utf8_lossy(&o.stderr).contains("\"event\""));
    // the env var is honoured like the flag
    let d = dir("env");
    let ev = d.join("ev.jsonl");
    let o = Command::new(bin()).arg("info").arg(small_mesh()).env("FYMESHER_PROGRESS", &ev).output().unwrap();
    assert!(o.status.success());
    assert_eq!(events(&ev).last().unwrap()["event"], "done");
    for bad in ["stdout", "fd:1", "fd:987"] {
        let o = Command::new(bin()).args(["info", "--progress", bad]).arg(small_mesh()).output().unwrap();
        assert_eq!(o.status.code(), Some(2), "--progress {bad}");
    }
    let _ = std::fs::remove_dir_all(&d);
}

fn med_mesh() -> PathBuf {
    static P: std::sync::OnceLock<PathBuf> = std::sync::OnceLock::new();
    P.get_or_init(|| {
        let d = dir("med");
        let p = d.join("ico6.obj");
        let m = fymesher_core::primitives::icosphere(1.0, 6); // 81,920 tris
        fymesher_core::io::save(&p, &m).unwrap();
        p
    })
    .clone()
}

#[cfg(unix)]
mod unix_pipe {
    extern "C" {
        fn pipe(fds: *mut i32) -> i32;
        fn fcntl(fd: i32, cmd: i32, ...) -> i32;
        fn write(fd: i32, buf: *const core::ffi::c_void, count: usize) -> isize;
        fn read(fd: i32, buf: *mut core::ffi::c_void, count: usize) -> isize;
        fn close(fd: i32) -> i32;
    }
    const F_GETFD: i32 = 1;
    const F_SETFD: i32 = 2;
    const FD_CLOEXEC: i32 = 1;
    const F_GETFL: i32 = 3;
    const F_SETFL: i32 = 4;
    const O_NONBLOCK: i32 = 0o4000;

    /// Create an OS pipe where `r_fd` has `FD_CLOEXEC` set and `w_fd` is inheritable by a child (`FD_CLOEXEC` clear).
    pub fn make_inheritable_write_pipe() -> (i32, i32) {
        let mut fds = [0i32; 2];
        assert_eq!(unsafe { pipe(fds.as_mut_ptr()) }, 0, "pipe() failed");
        unsafe {
            let r_fl = fcntl(fds[0], F_GETFD);
            fcntl(fds[0], F_SETFD, r_fl | FD_CLOEXEC);
            let w_fl = fcntl(fds[1], F_GETFD);
            fcntl(fds[1], F_SETFD, w_fl & !FD_CLOEXEC);
        }
        (fds[0], fds[1])
    }

    /// Fill `w_fd`'s kernel pipe buffer completely until `EAGAIN`, then restore blocking mode on `w_fd`.
    pub fn fill_pipe_buffer_then_set_blocking(w_fd: i32) {
        let buf = [b' '; 4096];
        unsafe {
            let fl = fcntl(w_fd, F_GETFL);
            assert_eq!(fcntl(w_fd, F_SETFL, fl | O_NONBLOCK), 0);
            for _ in 0..512 {
                if write(w_fd, buf.as_ptr().cast(), buf.len()) <= 0 {
                    break;
                }
            }
            assert_eq!(fcntl(w_fd, F_SETFL, fl & !O_NONBLOCK), 0);
        }
    }

    pub fn read_one_byte(r_fd: i32) -> bool {
        let mut b = 0u8;
        unsafe { read(r_fd, (&mut b as *mut u8).cast(), 1) == 1 }
    }

    pub fn close_fd(fd: i32) {
        unsafe {
            close(fd);
        }
    }
}

#[cfg(unix)]
#[test]
fn p1v_two_processes_same_out_dir_one_cancelled_keeps_other_files() {
    let d = dir("shared_dir");
    let shared = d.join("shared_out");
    let ev2 = d.join("ev2.jsonl");
    // Process 2 starts BEFORE `shared` exists; it loads 1.31 M faces before creating `shared`.
    let mut p2 = Command::new(bin())
        .arg("quad")
        .arg(big_mesh())
        .arg("--out")
        .arg(&shared)
        .args(["--budgets", "500", "--progress"])
        .arg(&ev2)
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    let t_wait = Instant::now();
    loop {
        if !events(&ev2).is_empty() {
            break;
        }
        assert!(p2.try_wait().unwrap().is_none(), "p2 exited early");
        assert!(t_wait.elapsed() < Duration::from_secs(60));
        std::thread::sleep(Duration::from_millis(10));
    }
    // Process 1 writes its outputs into the same `shared` directory and finishes cleanly.
    let p1 = Command::new(bin())
        .arg("field")
        .arg(small_mesh())
        .arg("--out")
        .arg(&shared)
        .output()
        .unwrap();
    assert!(p1.status.success(), "p1 failed: {}", String::from_utf8_lossy(&p1.stderr));
    let keep_report = shared.join("field_report.json");
    let before_bytes = std::fs::read(&keep_report).expect("p1 must write field_report.json");

    // Cancel Process 2: Process 1's files in `shared` MUST remain untouched!
    let t0 = Instant::now();
    term(p2.id());
    let (code, _) = wait_until(&mut p2, t0, Duration::from_secs(10));
    assert_eq!(code, Some(130));
    assert!(keep_report.is_file(), "cancelled sibling deleted Process 1's files in shared_out!");
    assert_eq!(std::fs::read(&keep_report).unwrap(), before_bytes);
    let _ = std::fs::remove_dir_all(&d);
}

#[cfg(unix)]
#[test]
fn p1v_preexisting_out_dir_removes_new_partial_files_keeps_existing() {
    let d = dir("pre_dir");
    let existing = d.join("existing_out");
    std::fs::create_dir_all(&existing).unwrap();
    let sentinel = existing.join("keep.txt");
    std::fs::write(&sentinel, b"sentinel_untouched").unwrap();
    let ev = d.join("ev.jsonl");
    // `field --predecimate` writes `work.glb` right after predecimation, then solves the cross-field.
    let mut child = Command::new(bin())
        .arg("field")
        .arg(med_mesh())
        .arg("--out")
        .arg(&existing)
        .args(["--predecimate", "25000", "--params", r#"{"eig_iters":400}"#, "--progress"])
        .arg(&ev)
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    let work_glb = existing.join("work.glb");
    let t_wait = Instant::now();
    loop {
        if work_glb.is_file() {
            break;
        }
        assert!(child.try_wait().unwrap().is_none(), "field finished before work.glb was observed");
        assert!(t_wait.elapsed() < Duration::from_secs(120));
        std::thread::sleep(Duration::from_millis(10));
    }
    let t0 = Instant::now();
    term(child.id());
    let (code, _) = wait_until(&mut child, t0, Duration::from_secs(10));
    assert_eq!(code, Some(130));
    assert_eq!(std::fs::read(&sentinel).unwrap(), b"sentinel_untouched", "pre-existing file in out dir modified");
    assert!(!work_glb.exists(), "partial file work.glb created by cancelled run was left behind in pre-existing dir");
    let _ = std::fs::remove_dir_all(&d);
}

#[cfg(unix)]
#[test]
fn p1v_preexisting_output_file_symlinks_same_input_and_sigterm_twice() {
    let d = dir("del_cases");
    // 1. Pre-existing output file: must remain byte-identical on cancel.
    let pre = d.join("pre.obj");
    let pre_bytes = b"# pre-existing user file - must remain byte-identical\nv 0 0 0\n";
    std::fs::write(&pre, pre_bytes).unwrap();
    let ev = d.join("ev_pre.jsonl");
    let mut child = Command::new(bin())
        .arg("decimate")
        .arg(big_mesh())
        .arg("-o")
        .arg(&pre)
        .args(["--target-faces", "1000", "--progress"])
        .arg(&ev)
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    let t_wait = Instant::now();
    loop {
        if events(&ev).iter().any(|e| e["stage"] == "decimate") {
            break;
        }
        assert!(child.try_wait().unwrap().is_none());
        assert!(t_wait.elapsed() < Duration::from_secs(120));
        std::thread::sleep(Duration::from_millis(20));
    }
    let t0 = Instant::now();
    term(child.id());
    let (code, _) = wait_until(&mut child, t0, Duration::from_secs(10));
    assert_eq!(code, Some(130));
    assert_eq!(std::fs::read(&pre).unwrap(), pre_bytes, "pre-existing output file was deleted or modified on cancel");

    // 1b. Cancel DURING the final write (after `.fymesher-tmp-*` is written on disk, before atomic rename):
    // pre-existing file must STILL be byte-identical and `.fymesher-tmp-*` must be cleaned up!
    #[cfg(debug_assertions)]
    {
        let ev_w = d.join("ev_pre_write.jsonl");
        let mut cw = Command::new(bin())
            .arg("decimate")
            .arg(small_mesh())
            .arg("-o")
            .arg(&pre)
            .args(["--target-faces", "100", "--progress"])
            .arg(&ev_w)
            .env("FYMESHER_DEBUG_TEST_PAUSE_BEFORE_RENAME_MS", "3000")
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .unwrap();
        let tw = Instant::now();
        loop {
            let has_tmp = std::fs::read_dir(&d)
                .unwrap()
                .filter_map(|e| e.ok())
                .any(|e| e.file_name().to_string_lossy().starts_with(".fymesher-tmp-"));
            if has_tmp {
                break;
            }
            assert!(cw.try_wait().unwrap().is_none(), "decimate exited before atomic temp appeared");
            assert!(tw.elapsed() < Duration::from_secs(30));
            std::thread::sleep(Duration::from_millis(10));
        }
        let t0w = Instant::now();
        term(cw.id());
        let (code_w, _) = wait_until(&mut cw, t0w, Duration::from_secs(5));
        assert_eq!(code_w, Some(130));
        assert_eq!(
            std::fs::read(&pre).unwrap(),
            pre_bytes,
            "pre-existing output file corrupted when cancelled mid-write!"
        );
        let leftover_tmps: Vec<_> = std::fs::read_dir(&d)
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.file_name().to_string_lossy().starts_with(".fymesher-tmp-"))
            .collect();
        assert!(leftover_tmps.is_empty(), "atomic temp left behind after mid-write cancel: {leftover_tmps:?}");
    }

    // 2. Symlink output (existing target + dangling target): refused, link and target untouched.
    let target = d.join("target.obj");
    std::fs::write(&target, b"target_untouched").unwrap();
    let link = d.join("link.obj");
    std::os::unix::fs::symlink(&target, &link).unwrap();
    let o_link = Command::new(bin())
        .arg("decimate")
        .arg(small_mesh())
        .arg("-o")
        .arg(&link)
        .args(["--target-faces", "100"])
        .output()
        .unwrap();
    assert_eq!(o_link.status.code(), Some(2));
    assert!(std::fs::symlink_metadata(&link).unwrap().file_type().is_symlink());
    assert_eq!(std::fs::read(&target).unwrap(), b"target_untouched");

    let dang_target = d.join("dang_target.obj");
    let dang = d.join("dang.obj");
    std::os::unix::fs::symlink(&dang_target, &dang).unwrap();
    let o_dang = Command::new(bin())
        .arg("decimate")
        .arg(small_mesh())
        .arg("-o")
        .arg(&dang)
        .args(["--target-faces", "100"])
        .output()
        .unwrap();
    assert_eq!(o_dang.status.code(), Some(2));
    assert!(std::fs::symlink_metadata(&dang).unwrap().file_type().is_symlink());
    assert!(!dang_target.exists());

    // 3. Output equal to input path: refused before any write, input byte-identical.
    let inp_copy = d.join("inp_copy.obj");
    let inp_bytes = std::fs::read(small_mesh()).unwrap();
    std::fs::write(&inp_copy, &inp_bytes).unwrap();
    let o_same = Command::new(bin())
        .arg("decimate")
        .arg(&inp_copy)
        .arg("-o")
        .arg(&inp_copy)
        .args(["--target-faces", "100"])
        .output()
        .unwrap();
    assert_eq!(o_same.status.code(), Some(2));
    assert_eq!(std::fs::read(&inp_copy).unwrap(), inp_bytes);

    // 4. SIGTERM twice: still exits 130 cleanly with terminal cancelled event and no partial output.
    let out2 = d.join("out_twice.obj");
    let ev2 = d.join("ev_twice.jsonl");
    let mut child2 = Command::new(bin())
        .arg("decimate")
        .arg(big_mesh())
        .arg("-o")
        .arg(&out2)
        .args(["--target-faces", "1000", "--progress"])
        .arg(&ev2)
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    let t_wait = Instant::now();
    loop {
        if events(&ev2).iter().any(|e| e["stage"] == "decimate") {
            break;
        }
        assert!(child2.try_wait().unwrap().is_none());
        assert!(t_wait.elapsed() < Duration::from_secs(120));
        std::thread::sleep(Duration::from_millis(20));
    }
    let t0 = Instant::now();
    term(child2.id());
    std::thread::sleep(Duration::from_millis(15));
    let _ = Command::new("kill").arg("-TERM").arg(child2.id().to_string()).status();
    let (code2, _) = wait_until(&mut child2, t0, Duration::from_secs(10));
    assert_eq!(code2, Some(130));
    assert!(!out2.exists());
    assert_eq!(events(&ev2).last().unwrap()["reason"], "cancelled");

    let _ = std::fs::remove_dir_all(&d);
}

#[cfg(unix)]
#[test]
fn p1v_slow_reader_full_blocking_pipe_does_not_block_mesher() {
    let d = dir("slow_pipe");
    let out = d.join("out.obj");
    let (r_fd, w_fd) = unix_pipe::make_inheritable_write_pipe();
    unix_pipe::fill_pipe_buffer_then_set_blocking(w_fd);
    let mut child = Command::new(bin())
        .arg("decimate")
        .arg(small_mesh())
        .arg("-o")
        .arg(&out)
        .args(["--target-faces", "120", "--progress"])
        .arg(format!("fd:{w_fd}"))
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    unix_pipe::close_fd(w_fd);
    // Reader NEVER reads from `r_fd` while `fymesher` runs!
    let t0 = Instant::now();
    let (code, dt) = wait_until(&mut child, t0, Duration::from_secs(6));
    unix_pipe::close_fd(r_fd);
    assert_eq!(code, Some(0), "mesher blocked on full progress pipe (dt={dt:?})");
    assert!(out.is_file() && std::fs::metadata(&out).unwrap().len() > 20);
    let _ = std::fs::remove_dir_all(&d);
}

#[cfg(unix)]
#[test]
fn p1v_closed_progress_pipe_epipe_does_not_kill_or_stall_run() {
    use std::io::Read;
    let d = dir("epipe");
    let out = d.join("out.obj");
    let (r_fd, w_fd) = unix_pipe::make_inheritable_write_pipe();
    let mut child = Command::new(bin())
        .arg("decimate")
        .arg(med_mesh())
        .arg("-o")
        .arg(&out)
        .args(["--target-faces", "200", "--progress"])
        .arg(format!("fd:{w_fd}"))
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    unix_pipe::close_fd(w_fd);
    // Read 1 byte of the first event, then close the read end immediately so all remaining writes hit EPIPE.
    assert!(unix_pipe::read_one_byte(r_fd));
    unix_pipe::close_fd(r_fd);
    let t0 = Instant::now();
    let (code, dt) = wait_until(&mut child, t0, Duration::from_secs(30));
    let mut err_s = String::new();
    if let Some(mut se) = child.stderr.take() {
        let _ = se.read_to_string(&mut err_s);
    }
    assert_eq!(code, Some(0), "EPIPE on progress pipe killed or stalled run (dt={dt:?}): {err_s}");
    assert!(!err_s.contains("internal error"), "EPIPE panicked background progress writer: {err_s}");
    assert!(out.is_file() && fymesher_core::io::load(&out).unwrap().n_faces() > 0);
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn p1v_watertight_exit_3_writes_done_terminal_event_with_exit_code_3() {
    use fymesher_core::primitives::{cube, icosphere};
    use fymesher_core::TriMesh;
    let d = dir("wt3");
    let moved = |m: &TriMesh, off: [f64; 3], sc: f64| {
        TriMesh::new(
            m.positions.iter().map(|p| [p[0] * sc + off[0], p[1] * sc + off[1], p[2] * sc + off[2]]).collect(),
            m.triangles.clone(),
        )
    };
    let a = moved(&cube(), [0.0, 0.0, 0.0], 4.0);
    let b = moved(&icosphere(0.6, 3), [2.0, 0.0, 0.0], 1.0);
    let mut pos = a.positions;
    let mut tri = a.triangles;
    let off = pos.len() as u32;
    pos.extend_from_slice(&b.positions);
    tri.extend(b.triangles.iter().map(|t| [t[0] + off, t[1] + off, t[2] + off]));
    let inp = d.join("in.obj");
    fymesher_core::io::save(&inp, &TriMesh::new(pos, tri)).unwrap();
    let rec = d.join("drop.json");
    std::fs::write(
        &rec,
        r#"{"recipe":1,"id":"p1v-wt3","load":{"weld":{"mode":"exact"}},"steps":[
         {"do":"run","id":"vis","module":"analysis.visibility"},
         {"do":"run","id":"drop","module":"topo.drop_hidden","inputs":{"vis":"vis"}},
         {"do":"save","id":"out","path":"out.obj"}]}"#,
    )
    .unwrap();
    let out_dir = d.join("out");
    let ev = d.join("ev.jsonl");
    let o = Command::new(bin())
        .arg("run")
        .arg(&rec)
        .arg(&inp)
        .arg("-o")
        .arg(&out_dir)
        .arg("--progress")
        .arg(&ev)
        .output()
        .unwrap();
    assert_eq!(o.status.code(), Some(3), "expected watertight exit 3: {}", String::from_utf8_lossy(&o.stderr));
    assert!(out_dir.join("out.obj").is_file());
    let evs = events(&ev);
    assert_eq!(evs.first().unwrap()["event"], "start");
    let last = evs.last().expect("missing terminal event on exit 3");
    assert_eq!(last["event"], "done", "{last}");
    assert_eq!(last["exit_code"], 3, "{last}");
    assert_eq!(last["overall"], 1.0, "{last}");
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn p1v_remesh_and_quad_stream_overall_and_stages_are_monotone() {
    let d = dir("monotone");
    let inp = d.join("ico5.obj");
    fymesher_core::io::save(&inp, &fymesher_core::primitives::icosphere(1.0, 5)).unwrap(); // 20,480 tris

    let ev_rem = d.join("ev_rem.jsonl");
    let o_rem = Command::new(bin())
        .arg("remesh")
        .arg(&inp)
        .arg("-o")
        .arg(d.join("rem.obj"))
        .args(["--target-faces", "250", "--budget-iterations", "3", "--progress"])
        .arg(&ev_rem)
        .output()
        .unwrap();
    assert!(o_rem.status.success(), "{}", String::from_utf8_lossy(&o_rem.stderr));
    let evs_r = events(&ev_rem);
    assert_eq!(evs_r.first().unwrap()["event"], "start");
    assert_eq!(evs_r.last().unwrap()["event"], "done");
    for w in evs_r.windows(2) {
        assert!(
            w[0]["stage_index"].as_u64().unwrap() <= w[1]["stage_index"].as_u64().unwrap(),
            "remesh stage_index decreased: {} -> {}",
            w[0],
            w[1]
        );
        assert!(
            w[0]["overall"].as_f64().unwrap() <= w[1]["overall"].as_f64().unwrap(),
            "remesh overall decreased: {} -> {}",
            w[0],
            w[1]
        );
    }

    // Use a mesh > 60k faces (med_mesh = 81,920 tris) so `make_work_for` runs BOTH predecimate and working_copy!
    let ev_q = d.join("ev_quad.jsonl");
    let o_q = Command::new(bin())
        .arg("quad")
        .arg(med_mesh())
        .arg("--out")
        .arg(d.join("qout"))
        .args(["--budgets", "300", "--progress"])
        .arg(&ev_q)
        .output()
        .unwrap();
    assert!(matches!(o_q.status.code(), Some(0) | Some(3)), "{}", String::from_utf8_lossy(&o_q.stderr));
    let evs_q = events(&ev_q);
    assert_eq!(evs_q.first().unwrap()["event"], "start");
    assert_eq!(evs_q.last().unwrap()["event"], "done");
    for w in evs_q.windows(2) {
        assert!(
            w[0]["stage_index"].as_u64().unwrap() <= w[1]["stage_index"].as_u64().unwrap(),
            "quad stage_index decreased: {} -> {}",
            w[0],
            w[1]
        );
        assert!(
            w[0]["overall"].as_f64().unwrap() <= w[1]["overall"].as_f64().unwrap(),
            "quad overall decreased: {} -> {}",
            w[0],
            w[1]
        );
    }
    for e in &evs_q {
        if e["stage"] == "decimate" || e["stage"] == "decimate.work" {
            assert_eq!(
                e["stage_index"], 1,
                "quad decimate stage had wrong stage_index (hijacked by working_copy features): {e}"
            );
        }
    }
    let _ = std::fs::remove_dir_all(&d);
}

#[cfg(debug_assertions)]
#[test]
fn p1v_panic_exit_101_writes_error_terminal_event() {
    let d = dir("panic101");
    let ev = d.join("ev.jsonl");
    let o = Command::new(bin())
        .arg("info")
        .arg(small_mesh())
        .arg("--progress")
        .arg(&ev)
        .env("FYMESHER_DEBUG_TEST_PANIC", "synthetic p1v panic")
        .output()
        .unwrap();
    assert_eq!(o.status.code(), Some(101), "{}", String::from_utf8_lossy(&o.stderr));
    let evs = events(&ev);
    assert_eq!(evs.first().unwrap()["event"], "start");
    let last = evs.last().expect("panic exit 101 must write terminal error event");
    assert_eq!(last["event"], "error", "{last}");
    assert_eq!(last["exit_code"], 101, "{last}");
    assert!(
        last["reason"].as_str().unwrap().contains("internal error: synthetic p1v panic"),
        "{last}"
    );
    let _ = std::fs::remove_dir_all(&d);
}

#[cfg(all(unix, debug_assertions))]
#[test]
fn p1v_watchdog_stops_uncheckpointed_stage_and_chdir_keeps_initial_cwd() {
    let d = dir("watchdog_chdir");
    let cwd_a = d.join("cwd_a");
    let cwd_b = d.join("cwd_b");
    std::fs::create_dir_all(cwd_a.join("rel")).unwrap();
    std::fs::create_dir_all(cwd_b.join("rel")).unwrap();
    // Plant a decoy file at the same relative path inside `cwd_b` (must NEVER be touched after chdir!)
    let decoy_b = cwd_b.join("rel").join("out.obj");
    std::fs::write(&decoy_b, b"decoy_in_new_cwd").unwrap();
    // Pre-create `cwd_a/rel/out.obj` AFTER `setup` registers `rel/out.obj`? Wait: `setup` runs in `cwd_a` BEFORE
    // `FYMESHER_DEBUG_TEST_CHDIR` switches to `cwd_b`! So `rel/out.obj` does not exist in `cwd_a` at `setup` time,
    // gets registered against `INITIAL_CWD` (`cwd_a`), then we write a partial file at `cwd_a/rel/out.obj` while
    // `fymesher` stalls in `cwd_b`, then send SIGTERM so the watchdog cleans up!
    let target_a = cwd_a.join("rel").join("out.obj");
    let ev = d.join("ev.jsonl");
    let mut child = Command::new(bin())
        .current_dir(&cwd_a)
        .args(["decimate"])
        .arg(small_mesh())
        .args(["-o", "rel/out.obj", "--target-faces", "100", "--progress"])
        .arg(&ev)
        .env("FYMESHER_DEBUG_TEST_CHDIR", &cwd_b)
        .env("FYMESHER_DEBUG_TEST_STALL_MS", "5000")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    let t_wait = Instant::now();
    loop {
        if !events(&ev).is_empty() {
            break;
        }
        assert!(child.try_wait().unwrap().is_none());
        assert!(t_wait.elapsed() < Duration::from_secs(10));
        std::thread::sleep(Duration::from_millis(10));
    }
    // Simulate a partial file written at the registered relative path in the original cwd before cancel.
    std::fs::write(&target_a, b"partial").unwrap();
    let t0 = Instant::now();
    term(child.id());
    let (code, dt) = wait_until(&mut child, t0, Duration::from_secs(3));
    assert_eq!(code, Some(130), "watchdog failed to stop stalled stage");
    assert!(dt <= Duration::from_millis(1500), "watchdog took {dt:?}");
    let evs = events(&ev);
    let last = evs.last().unwrap();
    assert_eq!(last["event"], "error");
    assert_eq!(last["reason"], "cancelled");
    assert_eq!(last["via"], "watchdog", "expected watchdog stop, got: {last}");
    assert!(!target_a.exists(), "registered relative path in initial cwd was not removed after chdir");
    assert_eq!(
        std::fs::read(&decoy_b).unwrap(),
        b"decoy_in_new_cwd",
        "cleanup after chdir deleted file in the new cwd!"
    );
    let _ = std::fs::remove_dir_all(&d);
}

/// FYM-FIX213: a caller that ignores SIGCHLD passes that on over exec; the kernel would then reap a solver child and its
/// exit code would be lost. The CLI must run with the default action (read from the running, stalled process).
#[cfg(all(target_os = "linux", debug_assertions))]
#[test]
fn fix213_inherited_sigchld_ignore_is_reset() {
    use std::os::unix::process::CommandExt as _;
    extern "C" {
        fn signal(signum: i32, handler: usize) -> usize;
    }
    let d = dir("sigchld");
    let mut cmd = Command::new(bin());
    // SAFETY: signal(2) is async-signal-safe
    unsafe {
        cmd.pre_exec(|| {
            signal(17, 1); // SIGCHLD, SIG_IGN
            Ok(())
        });
    }
    let mut child = cmd
        .arg("decimate")
        .arg(small_mesh())
        .arg("-o")
        .arg(d.join("out.obj"))
        .args(["--target-faces", "100"])
        .env("FYMESHER_DEBUG_TEST_STALL_MS", "5000")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    let mask = |key: &str| {
        let s = std::fs::read_to_string(format!("/proc/{}/status", child.id())).unwrap();
        let v = s.lines().find_map(|l| l.strip_prefix(key)).unwrap().trim();
        u64::from_str_radix(v, 16).unwrap()
    };
    let bit = |sig: u32| 1u64 << (sig - 1);
    let t0 = Instant::now();
    // the SIGTERM handler is caught = the CLI has installed its signal handling
    while mask("SigCgt:") & bit(15) == 0 && t0.elapsed() < Duration::from_secs(10) {
        std::thread::sleep(Duration::from_millis(10));
    }
    let (caught, ignored) = (mask("SigCgt:"), mask("SigIgn:"));
    let _ = child.kill();
    let _ = child.wait();
    let _ = std::fs::remove_dir_all(&d);
    assert_ne!(caught & bit(15), 0, "the CLI never installed its SIGTERM handler");
    assert_eq!(ignored & bit(17), 0, "SIGCHLD is still ignored: SigIgn {ignored:#x}");
}
