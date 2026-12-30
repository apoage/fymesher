//! FYM-D4: `FYMESHER_DECIMATE_TIES` is a diagnostic that changes output bytes, so `fymesher decimate` says so: one
//! stderr line and `tie_order` + `tie_order_source` in the JSON report's `stats`. Unset: no line, no keys.

use std::path::PathBuf;
use std::process::Command;

use serde_json::Value;

fn bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_fymesher"))
}

fn test_dir(tag: &str) -> PathBuf {
    let t = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
    let d = std::env::temp_dir().join(format!("fym_d4_env_{tag}_{}_{t}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    d
}

#[test]
fn d4_cli_decimate_announces_and_records_the_tie_env() {
    let d = test_dir("decimate");
    let input = d.join("grid.obj");
    fymesher_core::io::save_obj(&input, &fymesher_core::primitives::grid(30)).unwrap();
    let run = |env: Option<&str>, out: &str| {
        let mut c = Command::new(bin());
        c.args(["decimate", input.to_str().unwrap(), "-o", d.join(out).to_str().unwrap(), "--target-faces", "200"]);
        c.env_remove("FYMESHER_DECIMATE_TIES");
        if let Some(v) = env {
            c.env("FYMESHER_DECIMATE_TIES", v);
        }
        let o = c.output().unwrap();
        assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
        let js: Value = serde_json::from_slice(&o.stdout).unwrap();
        (String::from_utf8_lossy(&o.stderr).to_string(), js)
    };
    let (err, js) = run(None, "a.obj");
    assert!(!err.contains("FYMESHER_DECIMATE_TIES"), "{err}");
    assert!(js["stats"].get("tie_order").is_none(), "{js}");
    let (err, js) = run(Some("key"), "b.obj");
    assert_eq!(err.matches("FYMESHER_DECIMATE_TIES=key forces the decimate tie order").count(), 1, "{err}");
    assert_eq!(js["stats"]["tie_order"], "key", "{js}");
    assert_eq!(js["stats"]["tie_order_source"], "env FYMESHER_DECIMATE_TIES", "{js}");
    let (err, js) = run(Some("bogus"), "c.obj");
    assert!(err.contains("is not key or length: ignored"), "{err}");
    assert!(js["stats"].get("tie_order").is_none(), "{js}");
    let _ = std::fs::remove_dir_all(&d);
}
