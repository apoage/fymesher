//! FYM-GM4 / FYM-GM4b: the generated-mesh consolidation recipe (recipes/gallery/generated_consolidate.json, opt-in)
//! ends CLOSED on the CLI path a user runs (`fymesher run <recipe> fixture.obj`), on a small synthetic that carries the
//! three opening causes measured on the owner's hi-res reference: an OPEN skin whose rim loop sits on a fold (a spike
//! through the cut, FYM-C1's `near_fold` class), an INVERTED closed component (a tiny inside-out sphere) and a
//! NON-MANIFOLD fan (a fin on a body edge). The recipe as it was on main before FYM-GM4 (kept here verbatim) leaves this
//! fixture open: that is the red half. FYM-GM4's in-process version of this test was not red (see
//! `crates/fymesher-core/tests/gm4_recipe_closed.rs` for why the two paths differ).

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use fymesher_core::primitives::icosphere;
use fymesher_core::{io, TriMesh};
use serde_json::Value;

/// The consolidation recipe on main before FYM-GM4.
const BEFORE: &str = r#"{"recipe": 1, "id": "generated-consolidate-before-gm4", "load": {"weld": {"mode": "raw"}},
  "steps": [
    {"do": "run", "id": "zip", "module": "weld.components"},
    {"do": "run", "id": "skin", "module": "skin.outer"},
    {"do": "run", "id": "clean", "module": "clean.t210", "params": {"inner_parts": "drop", "keep_closed": true}},
    {"do": "run", "id": "self_shell", "module": "skin.self_shell"},
    {"do": "save", "path": "consolidated.glb"}
  ]}"#;

fn bin() -> PathBuf {
    std::env::var_os("FYMESHER_BIN").map(PathBuf::from).unwrap_or_else(|| PathBuf::from(env!("CARGO_BIN_EXE_fymesher")))
}

fn test_dir(tag: &str) -> PathBuf {
    let d = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("gm4_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn run_cli(args: &[&str]) -> Output {
    Command::new("timeout").arg("300").arg(bin()).args(args).output().unwrap()
}

/// Icosphere (r 1, 4 subdivisions) with its cap (face centroid z > 0.6) cut off; the highest vertex not on the cut
/// pulled to (0, 0, 0.65), so its fan stands up through the hole; a tiny inside-out sphere (r 0.025) beside it; a fin
/// triangle on the body edge nearest the equator at +x (three faces on that edge). The cut cap's vertices stay
/// (unreferenced).
pub fn fixture() -> TriMesh {
    let s = icosphere(1.0, 4);
    let cz = |t: &[u32; 3]| (s.positions[t[0] as usize][2] + s.positions[t[1] as usize][2] + s.positions[t[2] as usize][2]) / 3.0;
    let (kept, cut): (Vec<[u32; 3]>, Vec<[u32; 3]>) = s.triangles.iter().copied().partition(|t| cz(t) <= 0.6);
    let on_cut: std::collections::HashSet<u32> = cut.iter().flatten().copied().collect();
    let used: std::collections::HashSet<u32> = kept.iter().flatten().copied().collect();
    let top = *used
        .iter()
        .filter(|v| !on_cut.contains(*v))
        .max_by(|a, b| s.positions[**a as usize][2].total_cmp(&s.positions[**b as usize][2]).then(b.cmp(a)))
        .unwrap();
    let mut pos = s.positions.clone();
    pos[top as usize] = [0.0, 0.0, 0.65];
    let mut tris = kept.clone();
    let mut best: Option<(f64, u32, u32)> = None;
    for t in &kept {
        for (x, y) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
            let (px, py) = (pos[x as usize], pos[y as usize]);
            let key = (px[2] + py[2]).abs() - 0.001 * (px[0] + py[0]);
            if best.is_none_or(|b| key < b.0) {
                best = Some((key, x, y));
            }
        }
    }
    let small = icosphere(1.0, 2);
    let off = pos.len() as u32;
    pos.extend(small.positions.iter().map(|p| [p[0] * 0.025 + 2.0, p[1] * 0.025, p[2] * 0.025]));
    tris.extend(small.triangles.iter().map(|t| [t[0] + off, t[2] + off, t[1] + off]));
    let (_, x, y) = best.unwrap();
    let (px, py) = (pos[x as usize], pos[y as usize]);
    pos.push([(px[0] + py[0]) / 2.0 * 1.03, (px[1] + py[1]) / 2.0 * 1.03, (px[2] + py[2]) / 2.0]);
    tris.push([y, x, (pos.len() - 1) as u32]);
    TriMesh::new(pos, tris)
}

fn run_recipe(d: &Path, recipe: &Path, input: &Path, tag: &str) -> Value {
    let out = d.join(tag);
    let o = run_cli(&["run", recipe.to_str().unwrap(), input.to_str().unwrap(), "-o", out.to_str().unwrap()]);
    assert_eq!(o.status.code(), Some(0), "{tag}: {}", String::from_utf8_lossy(&o.stderr));
    let j: Value = serde_json::from_slice(&o.stdout).unwrap();
    j["watertight_check"].clone()
}

#[test]
fn gm4_consolidation_recipe_ends_closed_on_the_cli() {
    let d = test_dir("recipe_closed");
    let fx = d.join("fixture.obj");
    io::save(&fx, &fixture()).unwrap();
    let before = d.join("before.json");
    std::fs::write(&before, BEFORE).unwrap();
    let b = run_recipe(&d, &before, &fx, "before");
    assert_eq!(b["watertight"], false, "the pre-GM4 recipe leaves this fixture open: {b}");
    assert!(b["boundary_edges"].as_u64().unwrap() > 0, "{b}");
    let gallery = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../recipes/gallery/generated_consolidate.json");
    let a = run_recipe(&d, &gallery, &fx, "after");
    assert_eq!(a["watertight"], true, "{a}");
    assert_eq!((a["boundary_edges"].as_u64(), a["nonmanifold_edges"].as_u64()), (Some(0), Some(0)), "{a}");
    let _ = std::fs::remove_dir_all(&d);
}
