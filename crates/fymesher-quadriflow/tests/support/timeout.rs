//! Only the disposable, exact-test process may adopt or wait for orphans.
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Duration, Instant};

extern "C" {
    fn prctl(option: i32, ...) -> i32;
    fn waitpid(pid: i32, status: *mut i32, options: i32) -> i32;
    fn kill(pid: i32, sig: i32) -> i32;
}

pub fn run_isolated() -> bool {
    const TEST: &str = "failures_map_to_external_errors_and_timeouts_kill";
    const FLAG: &str = "FYM_QF_ISOLATED_TIMEOUT";
    if std::env::var_os(FLAG).is_some() {
        assert!(std::env::args().skip(1).eq(["--exact", TEST, "--nocapture"]));
        // SAFETY: Linux PR_SET_CHILD_SUBREAPER, scalar arguments only.
        assert_eq!(unsafe { prctl(36, 1usize, 0usize, 0usize, 0usize) }, 0);
        return false;
    }
    let status = Command::new(std::env::current_exe().unwrap())
        .args(["--exact", TEST, "--nocapture"])
        .env(FLAG, "1")
        .status()
        .unwrap();
    assert!(status.success(), "isolated timeout fixture: {status}");
    true
}

pub fn fixture(dir: &Path) -> PathBuf {
    // Record the kernel's parent and group before timeout, not just shell $!.
    super::script(
        dir,
        "qf_hang",
        r#"sleep 30 &
child=$!
read -r pid comm state parent group rest < /proc/$child/stat || exit 1
printf '%s %s %s %s\n' "$$" "$pid" "$parent" "$group" > "${0%/*}/ready"
wait "$child""#,
    )
}

fn poll(pid: i32) -> std::io::Result<Option<i32>> {
    let mut status = 0;
    // SAFETY: writable status, Linux WNOHANG. Only this process waits for the fixture.
    match unsafe { waitpid(pid, &mut status, 1) } {
        -1 => Err(std::io::Error::last_os_error()),
        0 => Ok(None),
        _ => Ok(Some(status)),
    }
}

pub fn check(dir: &Path) -> bool {
    let ready = dir.join("ready");
    let ids = std::fs::read_to_string(&ready).expect("nested process not ready before timeout");
    std::fs::remove_file(ready).unwrap();
    let [leader, child, parent, group]: [i32; 4] = ids
        .split_whitespace()
        .map(|s| s.parse().unwrap())
        .collect::<Vec<_>>()
        .try_into()
        .unwrap();
    assert!(child > 1 && leader > 1 && child != leader && parent == leader && group == leader);
    let start = Instant::now();
    let mut timely = true;
    loop {
        if let Some(status) = poll(child).expect("expected adoption of the distinct sleep") {
            assert_eq!(status, 9, "expected SIGKILL, not natural exit");
            eprintln!("distinct same-group sleep reaped: SIGKILL, timely={timely}");
            return timely;
        }
        if timely && start.elapsed() >= Duration::from_millis(500) {
            timely = false;
            eprintln!("live nested survivor before emergency cleanup");
            // SAFETY: positive, unreaped child confirmed by waitpid above; no other waiter.
            assert_eq!(unsafe { kill(child, 9) }, 0);
        }
        assert!(start.elapsed() < Duration::from_secs(3), "fixture cleanup stalled");
        std::thread::sleep(Duration::from_millis(5));
    }
}

pub fn control(dir: &Path) -> std::thread::JoinHandle<()> {
    let echo = super::echo_exe(dir);
    let body = std::fs::read_to_string(echo).unwrap();
    let exe = super::script(
        dir,
        "control",
        &format!("dir=${{0%/*}}\n: > \"$dir/started\"\nwhile [ ! -f \"$dir/release\" ]; do sleep 0.05; done\n{body}"),
    );
    let handle = std::thread::spawn(move || {
        let p = super::QuadriflowParams {
            timeout_s: 8,
            ..Default::default()
        };
        assert!(super::solve_once(&exe, &super::icosphere(1.0, 1), Some(10), &p, None).is_ok());
    });
    let start = Instant::now();
    while !dir.join("started").exists() {
        assert!(start.elapsed() < Duration::from_secs(3));
        std::thread::sleep(Duration::from_millis(5));
    }
    handle
}

pub fn assert_empty() {
    assert_eq!(poll(-1).unwrap_err().raw_os_error(), Some(10), "expected ECHILD");
}
