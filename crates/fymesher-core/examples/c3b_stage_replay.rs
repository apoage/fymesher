//! FYM-C3b diagnosis aid: replay the last step of `clean close: outer` (the fill self-crossing resolution, then
//! `skin.outer`, then the opt-in guard) on a dump that `clean` wrote with `FYMESHER_CLOSE_STAGE_DUMP=<path>`, so the
//! opt-in switches can be compared without re-running the visibility passes. Prints one JSON object (the close
//! report's fields, the result's topology, seconds, peak RSS) and writes the result when an output path is given.
//!
//! Usage: `cargo run --release -p fymesher-core --example c3b_stage_replay -- <dump> <resolve 0|1> <arrangement 0|1>
//! [out.glb]`. Set `FYMESHER_CLOSE_CHECK=1` for the per-stage defect lines on stderr.

use fymesher_core::clean::{close_stage_replay, CleanParams};
use std::path::Path;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 4 {
        eprintln!("usage: c3b_stage_replay <dump> <resolve 0|1> <arrangement 0|1> [out.glb]");
        std::process::exit(2);
    }
    let p = CleanParams {
        close: "outer".into(),
        close_resolve_fill_crossings: a[2] == "1",
        close_skin_arrangement: a[3] == "1",
        ..Default::default()
    };
    let t = std::time::Instant::now();
    let log = |s: &str| eprintln!("[{:9.1}s] {s}", t.elapsed().as_secs_f64());
    let (m, cs) = match close_stage_replay(Path::new(&a[1]), &p, &log) {
        Ok(x) => x,
        Err(e) => {
            eprintln!("replay failed: {e}");
            std::process::exit(2);
        }
    };
    let secs = t.elapsed().as_secs_f64();
    let topo = fymesher_core::watertight::topo_summary(&m);
    if let Some(o) = a.get(4) {
        if let Err(e) = fymesher_core::io::save(Path::new(o), &m) {
            eprintln!("write failed: {e}");
        }
    }
    let hwm = std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|t| t.lines().find(|l| l.starts_with("VmHWM")).map(|l| l.split_whitespace().nth(1).unwrap_or("0").to_string()))
        .unwrap_or_default();
    let j = serde_json::json!({
        "faces": m.n_faces(),
        "topology": topo,
        "close": cs,
        "seconds": secs,
        "peak_rss_kb": hwm,
    });
    println!("{}", serde_json::to_string_pretty(&j).unwrap_or_default());
}
