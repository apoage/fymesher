//! A stdout write error supersedes the budget latch in both the process and progress stream.
#![cfg(target_os = "linux")]

use serde_json::Value;
use std::process::Command;

#[test]
fn progress_stdout_budget() {
    let d = std::env::temp_dir().join(format!("fym_progress_budget_{}", std::process::id()));
    std::fs::create_dir(&d).unwrap();
    // Two closed tetrahedra cannot fit a four-face target with --keep-components.
    let input = d.join("in.obj");
    std::fs::write(&input, concat!(
        "v 0 0 0\nv 1 0 0\nv 0 1 0\nv 0 0 1\nf 1 3 2\nf 1 2 4\nf 2 3 4\nf 3 1 4\n",
        "v 3 0 0\nv 4 0 0\nv 3 1 0\nv 3 0 1\nf 5 7 6\nf 5 6 8\nf 6 7 8\nf 7 5 8\n",
    )).unwrap();
    for (tag, expected) in [("control", 4), ("full", 2)] {
        let out = d.join(format!("{tag}.obj"));
        let events = d.join(format!("{tag}.jsonl"));
        let mut cmd = Command::new(std::env::var_os("FYMESHER_BIN").unwrap_or_else(|| env!("CARGO_BIN_EXE_fymesher").into()));
        cmd.arg("decimate").arg(&input).arg("-o").arg(&out)
            .args(["--target-faces", "4", "--keep-components", "--progress"]).arg(&events);
        if tag == "full" {
            cmd.stdout(std::fs::OpenOptions::new().write(true).open("/dev/full").unwrap());
        }
        let o = cmd.output().unwrap();
        let err = String::from_utf8_lossy(&o.stderr);
        assert_eq!(o.status.code(), Some(expected), "{err}");
        assert!(out.exists() && err.contains("target_faces 4 not reached"), "{err}");
        assert_eq!(err.contains("cannot write stdout"), tag == "full");
        let log = std::fs::read_to_string(events).unwrap();
        let last: Value = serde_json::from_str(log.lines().last().unwrap()).unwrap();
        assert_eq!(last["exit_code"], expected, "{last}");
        if tag == "full" {
            assert_eq!(last["event"], "error");
            assert_eq!(last["reason"], "cannot write stdout");
        } else {
            assert_eq!(serde_json::from_slice::<Value>(&o.stdout).unwrap()["budget_missed"], true);
            assert_eq!(last["event"], "done");
            assert!(last.get("reason").is_none());
        }
    }
    std::fs::remove_dir_all(d).unwrap();
}
