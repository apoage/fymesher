//! FYM-L1b-1 memory check (M4): an `Asset` holding a large mesh adds no second copy. Measurement, not a gate:
//! `#[ignore]`d, run ONE mode per process and compare the printed peak RSS (VmHWM):
//!
//! ```text
//! python3 scripts/perf/double_shell_ico.py $TMPDIR/ds 8          # 2.6 M tris
//! FYMESHER_MEM_MESH=$TMPDIR/ds/<file>.obj FYMESHER_MEM_MODE=plain \
//!   cargo test --locked --release -p fymesher-core --test framework_memory -- --ignored --nocapture
//! ... FYMESHER_MEM_MODE=asset ...                                  # must be within 3 % of plain
//! ```

use std::path::Path;

use fymesher_core::asset::{AnalysisKind, Asset, Provenance, RefName, Scope};

fn vm_hwm_kb() -> u64 {
    let s = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    s.lines()
        .find(|l| l.starts_with("VmHWM:"))
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|v| v.parse().ok())
        .unwrap_or(0)
}

#[test]
#[ignore = "measurement: needs FYMESHER_MEM_MESH and FYMESHER_MEM_MODE, one mode per process"]
fn asset_holds_the_loaded_mesh_without_a_second_copy() {
    let (Ok(path), Ok(mode)) = (std::env::var("FYMESHER_MEM_MESH"), std::env::var("FYMESHER_MEM_MODE")) else {
        eprintln!("FYMESHER_MEM_MESH / FYMESHER_MEM_MODE not set: nothing measured");
        return;
    };
    let m = fymesher_core::io::load(Path::new(&path)).expect("load");
    let (faces, verts) = (m.n_faces(), m.n_verts());
    let digest = match mode.as_str() {
        "plain" => m.positions.iter().map(|p| p[0]).sum::<f64>() + m.triangles.len() as f64,
        "asset" => {
            let mut a = Asset::from_mesh(m, Provenance::Generated);
            a.pin_ref(RefName("source".into()));
            let _ = a.surface_hash();
            let _ = a.base(&Scope::Main, AnalysisKind::BaseMeasures).expect("base");
            let t = a.tri().expect("tri");
            t.positions.iter().map(|p| p[0]).sum::<f64>() + t.triangles.len() as f64
        }
        other => panic!("FYMESHER_MEM_MODE must be plain or asset, got {other}"),
    };
    println!("mem mode={mode} faces={faces} verts={verts} digest={digest} vm_hwm_kb={}", vm_hwm_kb());
}
