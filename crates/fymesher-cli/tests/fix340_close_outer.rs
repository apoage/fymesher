//! FYM-FIX340: `close: outer` re-indexes the vertices (`skin.outer`), and the table of the input's parts has to
//! follow. Before, both fixtures exited 101 with `index out of bounds` and wrote nothing.

use std::path::{Path, PathBuf};
use std::process::Command;

fn tmp(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("fym_fix340_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn fixture(name: &str) -> String {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/fix340").join(name).to_string_lossy().into_owned()
}

/// Runs the CLI in `dir`, which must exit 0: (stdout JSON or null, stderr).
#[track_caller]
fn run(dir: &Path, args: &[&str]) -> (serde_json::Value, String) {
    let o = Command::new(env!("CARGO_BIN_EXE_fymesher")).current_dir(dir).args(args).output().unwrap();
    let err = String::from_utf8_lossy(&o.stderr).into_owned();
    assert_eq!(o.status.code(), Some(0), "{args:?}\n{err}");
    (serde_json::from_slice(&o.stdout).unwrap_or_default(), err)
}

/// `out` is ONE closed outer shell, and none of its vertices lies where `hidden` says.
#[track_caller]
fn one_closed_shell(dir: &Path, out: &str, hidden: impl Fn([f64; 3]) -> bool) {
    let (info, _) = run(dir, &["info", out]);
    assert_eq!(info["watertight"]["watertight"], true, "{}", info["watertight"]);
    assert_eq!(info["watertight"]["components"], 1, "{}", info["watertight"]);
    let m = fymesher_core::io::load(&dir.join(out)).unwrap();
    assert_eq!(m.positions.iter().filter(|&&p| hidden(p)).count(), 0, "vertices of a hidden surface are left");
}

fn dist(a: [f64; 3], b: [f64; 3]) -> f64 {
    a.iter().zip(&b).map(|(x, y)| (x - y) * (x - y)).sum::<f64>().sqrt()
}

/// D1's double shell: the inner skin (r 0.485) is gone (seen on the half away from the big sphere).
fn inner_skin(p: [f64; 3]) -> bool {
    p[0] < -1.4 && dist(p, [-1.4, 0.0, 0.0]) < 0.49
}

fn parts(parts_in: usize, parts_kept: usize) -> serde_json::Value {
    let dropped = parts_in - parts_kept;
    serde_json::json!({"parts_in": parts_in, "parts_kept": parts_kept, "dropped": dropped, "small": 0, "max_faces": 64})
}

#[test]
fn clean_close_outer_merges_the_parts_and_the_double_shell() {
    let d = tmp("d1");
    let input = fixture("c_abds.glb");
    let (j, _) = run(&d, &["clean", &input, "-o", "out.glb", "--params", r#"{"close":"outer"}"#]);
    one_closed_shell(&d, "out.glb", inner_skin);
    // only the inner skin of the double shell is gone; the parts merged into one shell are kept
    assert_eq!(j["parts_dropped"], parts(4, 3));
}

/// The opt-in close switches re-index through the self-crossing arrangement as well.
#[test]
fn clean_close_outer_with_the_optin_switches() {
    let d = tmp("optin");
    let input = fixture("c_abds.glb");
    let p = r#"{"close":"outer","close_resolve_fill_crossings":true,"close_skin_arrangement":true}"#;
    let (j, _) = run(&d, &["clean", &input, "-o", "out.glb", "--params", p]);
    one_closed_shell(&d, "out.glb", inner_skin);
    assert_eq!(j["parts_dropped"], parts(4, 3));
}

/// The same clean with attribute tables carried (`builtin:clean --attributes`).
#[test]
fn builtin_clean_close_outer_with_attributes() {
    let d = tmp("attrs");
    let input = fixture("c_abds.glb");
    let (j, err) = run(&d, &["run", "builtin:clean", &input, "-o", "out", "--attributes", "--set", "clean.close=outer"]);
    one_closed_shell(&d, "out/out.glb", inner_skin);
    assert_eq!(j["clean"][0]["parts_dropped"], parts(4, 3), "{j} {err}");
}

/// D2: the recipe's contract is one outer skin, ending closed, with buried parts removed.
#[test]
fn consolidate_recipe_on_open_parts_with_a_buried_part() {
    let d = tmp("d2");
    let recipe = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../recipes/gallery/generated_consolidate.json");
    let input = fixture("g_ab_inner_open.glb");
    let (j, err) = run(&d, &["run", recipe.to_str().unwrap(), &input, "-o", "out"]);
    // the buried sphere (r 0.45 at z 0.1, inside the r 1 sphere) leaves nothing behind
    one_closed_shell(&d, "out/consolidated.glb", |p| dist(p, [0.0, 0.0, 0.1]) < 0.6);
    let clean = j["steps"].as_array().unwrap().iter().find(|s| s["step"] == "clean").unwrap();
    assert_eq!(clean["report"]["detail"]["parts_dropped"], parts(3, 2), "{err}");
}
