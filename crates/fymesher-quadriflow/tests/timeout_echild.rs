//! With SIGCHLD ignored the kernel reaps the killed solver itself, so the wait after the group kill returns ECHILD.
//! That must still report the timeout. One test only: the disposition is process-wide.
#![cfg(target_os = "linux")]

use std::os::unix::fs::PermissionsExt;
use std::time::{Duration, Instant};

use fymesher_core::primitives::icosphere;
use fymesher_core::Error;
use fymesher_quadriflow::{solve_once, QuadriflowParams};

extern "C" {
    fn signal(signum: i32, handler: usize) -> usize;
    fn kill(pid: i32, sig: i32) -> i32;
}

/// PIDs of the running (non-zombie) processes that carry `tag` in their environment, except this one.
fn survivors(tag: &str) -> Vec<i32> {
    let want = format!("FYM_QF_TAG={tag}");
    std::fs::read_dir("/proc")
        .unwrap()
        .filter_map(|e| e.ok()?.file_name().to_str()?.parse::<i32>().ok())
        .filter(|&pid| pid != std::process::id() as i32)
        .filter(|pid| {
            std::fs::read(format!("/proc/{pid}/environ")).is_ok_and(|env| env.split(|&b| b == 0).any(|v| v == want.as_bytes()))
        })
        .filter(|pid| {
            std::fs::read_to_string(format!("/proc/{pid}/stat"))
                .is_ok_and(|s| s.rsplit_once(')').is_some_and(|(_, rest)| !rest.trim_start().starts_with('Z')))
        })
        .collect()
}

#[test]
fn timeout_is_reported_and_leaves_no_survivor_when_sigchld_is_ignored() {
    let dir = std::env::temp_dir().join(format!("fym-qf-echild-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let exe = dir.join("qf_hang");
    std::fs::write(&exe, "#!/bin/sh\n: > \"${0%/*}/started\"\nsleep 30 &\nsleep 30\n").unwrap();
    std::fs::set_permissions(&exe, std::fs::Permissions::from_mode(0o755)).unwrap();
    let tag = dir.display().to_string();
    std::env::set_var("FYM_QF_TAG", &tag);
    // SAFETY: SIGCHLD (17 on Linux) = SIG_IGN (1); this binary runs no other test.
    unsafe { signal(17, 1) };

    let m = icosphere(1.0, 1);
    let p = QuadriflowParams { timeout_s: 1, ..Default::default() };
    let own = solve_once(&exe, &m, Some(10), &p, None).map(|x| x.1);
    let started_own = std::fs::remove_file(dir.join("started")).is_ok();
    let deadline = Instant::now() + Duration::from_millis(500);
    let router = solve_once(&exe, &m, Some(10), &QuadriflowParams::default(), Some(deadline)).map(|x| x.1);
    let started_router = dir.join("started").exists();

    // SIGKILL is delivered asynchronously to the rest of the group: give it a moment.
    let end = Instant::now() + Duration::from_secs(3);
    let mut left = survivors(&tag);
    while !left.is_empty() && Instant::now() < end {
        std::thread::sleep(Duration::from_millis(5));
        left = survivors(&tag);
    }
    for &pid in &left {
        // SAFETY: a positive PID that carries this test's own tag.
        unsafe { kill(pid, 9) };
    }
    let _ = std::fs::remove_dir_all(&dir);

    assert!(started_own && started_router, "the solver never started");
    assert_eq!(left.len(), 0, "survivors: {left:?}");
    match own {
        Err(Error::External { msg, .. }) => assert!(msg.contains("killed after timeout_s = 1 s"), "{msg}"),
        r => panic!("want the timeout message, got {r:?}"),
    }
    assert!(matches!(router, Err(Error::Timeout { .. })), "{router:?}");
}
