//! FYM-BH1 budget honesty: a command that writes a mesh with more faces than its face budget x (1 + tolerance) never
//! exits 0. It exits 4 (EXIT_BUDGET_MISSED), the output IS written, the stdout report carries `budget_missed: true` and
//! `budget_check.missed[]` (`reached`, `budget`, `tolerance`, `stop_reason`), one stderr line names the budget;
//! `--allow-over-budget` turns the exit into 0 (fields kept). One test per budget path; every fixture is generated.
//! Red on main 8be3a782: each over-budget run below exits 0 (pin main's CLI with FYMESHER_BIN to see it).

use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};

use fymesher_core::io;
use serde_json::Value;

const EXIT_BUDGET_MISSED: i32 = 4;

/// The CLI under test; `FYMESHER_BIN` pins a copied binary (the shared cargo target dir can be rewritten mid-test).
fn bin() -> PathBuf {
    std::env::var_os("FYMESHER_BIN").map(PathBuf::from).unwrap_or_else(|| PathBuf::from(env!("CARGO_BIN_EXE_fymesher")))
}

fn test_dir(tag: &str) -> PathBuf {
    let t = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
    let d = std::env::temp_dir().join(format!("fym_bh1_{tag}_{}_{t}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn s(p: &Path) -> String {
    p.to_str().unwrap().to_string()
}

fn cli(args: &[String]) -> Output {
    Command::new(bin()).args(args).stdin(Stdio::null()).output().expect("spawn fymesher")
}

fn args(a: &[&str]) -> Vec<String> {
    a.iter().map(|x| x.to_string()).collect()
}

/// Ten disjoint closed tetrahedra (40 faces, 40 vertices): no decimation reaches 4 faces under the pre-FYM-DC1 settings
/// (`DC1_LEGACY`; stalls at 20); the DC1 default (`--stall-recovery on`) reaches 4 (see `tori_obj` for a default stall).
fn tets_obj(p: &Path) {
    let mut t = String::new();
    for k in 0..10 {
        let x = 3.0 * k as f64;
        for v in [[x, 0.0, 0.0], [x + 1.0, 0.0, 0.0], [x, 1.0, 0.0], [x, 0.0, 1.0]] {
            t += &format!("v {} {} {}\n", v[0], v[1], v[2]);
        }
    }
    for k in 0..10 {
        let o = 4 * k + 1;
        for f in [[o, o + 2, o + 1], [o, o + 1, o + 3], [o, o + 3, o + 2], [o + 1, o + 2, o + 3]] {
            t += &format!("f {} {} {}\n", f[0], f[1], f[2]);
        }
    }
    std::fs::write(p, t).unwrap();
}

/// The over-budget contract: exit 4, the file written with `faces` faces > budget x (1 + tol), the report fields, one
/// stderr line naming the budget. Returns the report.
fn assert_missed(o: &Output, written: &Path, budget: u64, what: &str) -> Value {
    let err = String::from_utf8_lossy(&o.stderr).to_string();
    let faces = io::load(written).map(|m| m.n_faces()).unwrap_or(0);
    assert!(faces > 0, "{what}: the output must still be written ({}): {err}", written.display());
    assert_eq!(o.status.code(), Some(EXIT_BUDGET_MISSED), "{what}: {faces} faces written for a budget of {budget}: {err}");
    let j: Value = serde_json::from_slice(&o.stdout).unwrap_or_else(|e| panic!("{what}: stdout is not JSON ({e}): {err}"));
    assert_eq!(j["budget_missed"], true, "{what}: {j}");
    let row = &j["budget_check"]["missed"][0];
    assert_eq!(row["budget"].as_u64(), Some(budget), "{what}: {j}");
    let reached = row["reached"].as_u64().unwrap();
    let tol = row["tolerance"].as_f64().unwrap();
    assert!(reached as f64 > budget as f64 * (1.0 + tol), "{what}: {row}");
    assert!(row["stop_reason"].as_str().is_some_and(|r| !r.is_empty()), "{what}: {row}");
    assert_eq!(j["budget_check"]["allow_over_budget"], false);
    let lines: Vec<&str> = err.lines().filter(|l| l.contains("budget missed")).collect();
    assert_eq!(lines.len(), 1, "{what}: one stderr line: {err}");
    assert!(lines[0].contains(&format!("budget of {budget}")) && lines[0].contains("--allow-over-budget"), "{what}: {err}");
    j
}

/// `--allow-over-budget`: exit 0, the fields still say so, a `warning:` line.
fn assert_allowed(o: &Output, what: &str) {
    let err = String::from_utf8_lossy(&o.stderr).to_string();
    assert_eq!(o.status.code(), Some(0), "{what} --allow-over-budget: {err}");
    let j: Value = serde_json::from_slice(&o.stdout).unwrap();
    assert_eq!(j["budget_missed"], true, "{what}: {j}");
    assert_eq!(j["budget_check"]["allow_over_budget"], true, "{what}: {j}");
    assert!(err.contains("warning: budget missed") && err.contains("accepted: --allow-over-budget"), "{what}: {err}");
}

// ---------------------------------------------------------------------------------------------- run --attributes (E10)

/// An 8 x 8 grid whose every cell is its own UV chart and material (64 charts): the keep-UV floor is ~124 faces, far
/// above a budget of 30 (the game prop case in small: 74,596 faces for 12,000). Taken from FYM-STR2 sentinels.rs (E10).
fn chart_per_cell_obj(p: &Path) {
    let n = 8;
    let mut t = String::new();
    for j in 0..=n {
        for i in 0..=n {
            t += &format!("v {} {} 0\n", i as f64 / n as f64, j as f64 / n as f64);
        }
    }
    let vid = |i: usize, j: usize| j * (n + 1) + i + 1;
    let mut vt = 0;
    for j in 0..n {
        for i in 0..n {
            t += &format!("usemtl m{}\n", j * n + i);
            let mut c = Vec::new();
            for (ii, jj) in [(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)] {
                t += &format!("vt {} {}\n", ii as f64 / n as f64, jj as f64 / n as f64);
                vt += 1;
                c.push(format!("{}/{}", vid(ii, jj), vt));
            }
            t += &format!("f {} {} {}\nf {} {} {}\n", c[0], c[1], c[2], c[0], c[2], c[3]);
        }
    }
    std::fs::write(p, t).unwrap();
}

/// FYM-STR2 E10 (was #[ignore]d, red on main: `exit 0 with 124 faces written for a budget of 30`): a keep-UV decimate
/// whose budget cannot be met must not exit 0 above target x 1.1.
#[test]
fn str2_e10_a_missed_keep_uv_budget_never_exits_0() {
    let root = test_dir("e10");
    let i = root.join("charts.obj");
    chart_per_cell_obj(&i);
    let rec = root.join("recipe.json");
    std::fs::write(
        &rec,
        serde_json::json!({"recipe": 1, "id": "str2_keep_uv", "load": {"weld": {"mode": "raw"}}, "steps": [
            {"do": "run", "id": "decimate", "module": "decimate.qem",
             "params": {"target_faces": 30, "attributes": {"seam_mode": "slide"}}},
            {"do": "save", "id": "save", "path": "out.glb"}]})
        .to_string(),
    )
    .unwrap();
    let out = root.join("r");
    let o = cli(&args(&["run", &s(&rec), &s(&i), "-o", &s(&out), "--attributes"]));
    let err = String::from_utf8_lossy(&o.stderr).to_string();
    let faces = io::load(&out.join("out.glb")).map(|m| m.n_faces()).unwrap_or(0);
    assert!(
        !(o.status.code() == Some(0) && faces as f64 > 30.0 * 1.1),
        "exit 0 with {faces} faces written for a budget of 30: {err}"
    );
    assert!(o.status.code() != Some(0) && err.contains("30"), "the message names the budget: {err}");
    // FYM-BH1: the exact contract
    let j = assert_missed(&o, &out.join("out.glb"), 30, "run --attributes keep-UV");
    assert!(j["budget_check"]["missed"][0]["stop_reason"].as_str().unwrap().starts_with("keep-UV floor"), "{j}");
    let out2 = root.join("r2");
    assert_allowed(&cli(&args(&["run", &s(&rec), &s(&i), "-o", &s(&out2), "--attributes", "--allow-over-budget"])), "run --attributes");
}

// ---------------------------------------------------------------------------------------------- decimate

/// FYM-DC1 made stall recovery the default of plain `decimate`, so disjoint tets no longer stall above a budget (the
/// default takes 10 tets to 4 faces). The over-budget contract is tested on BOTH settings: the pre-DC1 settings on the
/// 10 tets (the deterministic stall: 20 faces for a budget of 4), and the DC1 default on 7 torus fixtures whose stall
/// floor is read from the run itself (exit 4 iff `budget_missed` iff over the limit; at least one of them stalls).
#[test]
fn bh1_decimate_plain_above_budget_exits_4_and_writes_the_mesh() {
    let root = test_dir("dec");
    let i = root.join("tets.obj");
    tets_obj(&i);
    let mut legacy = args(&["decimate", &s(&i), "-o", &s(&root.join("d.obj")), "--target-faces", "4", "--allow-volume-loss"]);
    legacy.extend(DC1_LEGACY.iter().map(|x| x.to_string()));
    let o = cli(&legacy);
    assert_missed(&o, &root.join("d.obj"), 4, "decimate (pre-DC1 settings)");
    assert_eq!(io::load(&root.join("d.obj")).unwrap().n_faces(), 20, "the pre-DC1 stall on 10 tets");
    let mut legacy_allow = args(&["decimate", &s(&i), "-o", &s(&root.join("d2.obj")), "--target-faces", "4", "--allow-over-budget", "--allow-volume-loss"]);
    legacy_allow.extend(DC1_LEGACY.iter().map(|x| x.to_string()));
    assert_allowed(&cli(&legacy_allow), "decimate (pre-DC1 settings)");

    // DC1 default: 10 tets reach 4 (on budget, exit 0, no budget fields)
    let ok = cli(&args(&["decimate", &s(&i), "-o", &s(&root.join("d3.obj")), "--target-faces", "4", "--allow-volume-loss"]));
    assert_accepted(&ok, &root.join("d3.obj"), 4, "decimate tets (DC1 default) @ 4");

    // DC1 default on the torus fixtures @ 4: the contract on every run, `--allow-over-budget` on every miss, and at
    // least one miss (otherwise this path is not exercised; the fixtures would need a new probe).
    let mut misses = 0;
    for (n, gap) in TORI_FIXTURES {
        let tag = format!("decimate (DC1 default) {n} toruses gap {gap}");
        let r = default_decimate(&root, *n, *gap, 4);
        if assert_bh1_contract(&tag, 4, r) {
            misses += 1;
            let allow = args(&["decimate", &s(&root.join(format!("tori_{n}_g{gap}.obj"))), "-o", &s(&root.join(format!("allow_{n}_g{gap}.obj"))), "--target-faces", "4", "--allow-over-budget", "--allow-volume-loss"]);
            assert_allowed(&cli(&allow), &tag);
        }
    }
    assert!(misses >= 1, "none of the DC1-default torus fixtures stalled above a budget of 4; the plain default path is not exercised");
}

/// `--weights` with every vertex locked: nothing can collapse (40 faces for a budget of 4). (`--work` has no
/// over-budget fixture: on these inputs it either reaches the target or drops the parts as confetti.)
#[test]
fn bh1_decimate_weights_locked_stall_exits_4() {
    let root = test_dir("decw");
    let i = root.join("tets.obj");
    tets_obj(&i);
    let w = root.join("weights.json");
    std::fs::write(&w, serde_json::json!({"locked": vec![true; 40]}).to_string()).unwrap();
    let o = cli(&args(&["decimate", &s(&i), "-o", &s(&root.join("d.obj")), "--target-faces", "4", "--weights", &s(&w)]));
    assert_missed(&o, &root.join("d.obj"), 4, "decimate --weights");
}

#[test]
fn bh1_decimate_controls_locked_stall_exits_4() {
    let root = test_dir("decc");
    let i = root.join("tets.obj");
    tets_obj(&i);
    let c = root.join("controls.json");
    std::fs::write(&c, serde_json::json!({"version": 1, "locked_vertices": (0..40).collect::<Vec<u32>>()}).to_string()).unwrap();
    let o = cli(&args(&["decimate", &s(&i), "-o", &s(&root.join("d.obj")), "--target-faces", "4", "--controls", &s(&c)]));
    let j = assert_missed(&o, &root.join("d.obj"), 4, "decimate --controls");
    assert_eq!(j["controls"]["budget_reached"], false, "{j}");
}

// ---------------------------------------------------------------------------------------------- remesh / voxel / run

fn thin_torus_obj(p: &Path) {
    let (nu, nv) = (160usize, 12usize);
    let mut t = String::new();
    for i in 0..nu {
        for j in 0..nv {
            let (u, v) = (std::f64::consts::TAU * i as f64 / nu as f64, std::f64::consts::TAU * j as f64 / nv as f64);
            let w = 1.0 + 0.05 * v.cos();
            t.push_str(&format!("v {} {} {}\n", w * u.cos(), w * u.sin(), 0.05 * v.sin()));
        }
    }
    for i in 0..nu {
        for j in 0..nv {
            let (a, b) = (i * nv + j + 1, ((i + 1) % nu) * nv + j + 1);
            let (c, d) = (((i + 1) % nu) * nv + (j + 1) % nv + 1, i * nv + (j + 1) % nv + 1);
            t.push_str(&format!("f {a} {b} {c}\nf {a} {c} {d}\n"));
        }
    }
    std::fs::write(p, t).unwrap();
}

#[test]
fn bh1_remesh_target_faces_above_budget_exits_4() {
    let root = test_dir("rem");
    let i = root.join("tets.obj");
    tets_obj(&i);
    // With re-runs disabled (--budget-iterations 0), legacy stalls at 40 faces and exits 4 without recovery.
    let o = cli(&args(&["remesh", &s(&i), "-o", &s(&root.join("r.obj")), "--target-faces", "4", "--budget-iterations", "0"]));
    let j0 = assert_missed(&o, &root.join("r.obj"), 4, "remesh --target-faces --budget-iterations 0");
    assert!(j0.get("budget_recovery").is_none(), "{j0}");

    // With default flags (recovery enabled), a thin torus still hits the genus-1 link-condition floor and exits 4.
    let torus = root.join("thin_torus.obj");
    thin_torus_obj(&torus);
    let ot = cli(&args(&["remesh", &s(&torus), "-o", &s(&root.join("tt.obj")), "--target-faces", "40"]));
    let jt = assert_missed(&ot, &root.join("tt.obj"), 40, "remesh thin_torus default");
    assert_eq!(jt["budget_recovery"]["adopted"], true, "{jt}");
    assert_eq!(jt["budget_recovery"]["kind"], "guarded-scale-filter-and-retire", "{jt}");
}

#[test]
fn bh1_voxel_faces_and_budgets_above_budget_exit_4() {
    let root = test_dir("vox");
    let i = root.join("tets.obj");
    tets_obj(&i);
    let o = cli(&args(&["voxel", &s(&i), "-o", &s(&root.join("v.glb")), "--faces", "4"]));
    assert_missed(&o, &root.join("v.glb"), 4, "voxel --faces");
    let o = cli(&args(&["voxel", &s(&i), "-o", &s(&root.join("lods")), "--budgets", "4"]));
    let j = assert_missed(&o, &root.join("lods").join("lod0.glb"), 4, "voxel --budgets");
    assert_eq!(j["budget_check"]["missed"][0]["what"], "lod0", "{j}");
}

#[test]
fn bh1_run_builtin_decimate_above_the_recipe_tolerance_exits_4() {
    let root = test_dir("run");
    let i = root.join("tets.obj");
    tets_obj(&i);
    let out = root.join("r");
    let o = cli(&args(&["run", "builtin:decimate", &s(&i), "-o", &s(&out), "--set", "budget.tris=4", "--set", "decimate.allow_volume_loss=true"]));
    let j = assert_missed(&o, &out.join("out.glb"), 4, "run builtin:decimate");
    // builtin:decimate's budget block: tolerance 1.02 -> 2 %
    assert!((j["budget_check"]["missed"][0]["tolerance"].as_f64().unwrap() - 0.02).abs() < 1e-9, "{j}");
    assert_allowed(&cli(&args(&["run", "builtin:decimate", &s(&i), "-o", &s(&root.join("r2")), "--set", "budget.tris=4", "--set", "decimate.allow_volume_loss=true", "--allow-over-budget"])), "run");
}

// ------------------------------------------------------------------------------- FYM-BH1v: tolerance boundaries & precedence

/// `n` disjoint closed tetrahedra (`4 * n` faces; plain `decimate` under the pre-DC1 settings stalls at `2 * n` faces,
/// the DC1 default reaches any budget).
fn n_tets_obj(p: &Path, n: usize) {
    let mut t = String::new();
    for k in 0..n {
        let x = 3.0 * k as f64;
        for v in [[x, 0.0, 0.0], [x + 1.0, 0.0, 0.0], [x, 1.0, 0.0], [x, 0.0, 1.0]] {
            t += &format!("v {} {} {}\n", v[0], v[1], v[2]);
        }
    }
    for k in 0..n {
        let o = 4 * k + 1;
        for f in [[o, o + 2, o + 1], [o, o + 1, o + 3], [o, o + 3, o + 2], [o + 1, o + 2, o + 3]] {
            t += &format!("f {} {} {}\n", f[0], f[1], f[2]);
        }
    }
    std::fs::write(p, t).unwrap();
}

/// `n` disjoint closed unit cubes arranged on a 4-column XY grid (gap 2.0, compact bbox so `voxel` and `quad` keep every
/// component separate).
fn grid_cubes_obj(p: &Path, n: usize) {
    let mut t = String::new();
    for k in 0..n {
        let (x, y) = (3.0 * (k % 4) as f64, 3.0 * (k / 4) as f64);
        for v in [
            [x, y, 0.0],
            [x + 1.0, y, 0.0],
            [x + 1.0, y + 1.0, 0.0],
            [x, y + 1.0, 0.0],
            [x, y, 1.0],
            [x + 1.0, y, 1.0],
            [x + 1.0, y + 1.0, 1.0],
            [x, y + 1.0, 1.0],
        ] {
            t += &format!("v {} {} {}\n", v[0], v[1], v[2]);
        }
    }
    for k in 0..n {
        let o = 8 * k + 1;
        for f in [
            [o, o + 2, o + 1],
            [o, o + 3, o + 2],
            [o + 4, o + 5, o + 6],
            [o + 4, o + 6, o + 7],
            [o, o + 1, o + 5],
            [o, o + 5, o + 4],
            [o + 2, o + 3, o + 7],
            [o + 2, o + 7, o + 6],
            [o + 1, o + 2, o + 6],
            [o + 1, o + 6, o + 5],
            [o + 3, o, o + 4],
            [o + 3, o + 4, o + 7],
        ] {
            t += &format!("f {} {} {}\n", f[0], f[1], f[2]);
        }
    }
    std::fs::write(p, t).unwrap();
}

/// `n` disjoint closed toruses on a row (16 x 8 quads each: 128 vertices and 256 faces per torus). Under the FYM-DC1
/// default (`--stall-recovery on`) plain `decimate` takes tets, cubes, plates and single toruses to any budget, and
/// on these toruses the recovery's stall floor is NUMERICALLY FRAGILE (two files of the same geometry within 4e-11 gave
/// 28 faces and 4 faces), so tests must not pin a face count here: they read the CLI's own `stats.faces_out` and check
/// the BH1 contract against it (exit 4 iff `budget_missed` iff `faces_out > limit`), and only require that SOME of the
/// fixtures stall above a budget of 4 (probes: 4-20 toruses at gap 3-10 stall at 14-56 faces or collapse to 4).
fn tori_obj(p: &Path, n: usize, gap: f64) {
    let (nu, nv, r) = (16usize, 8usize, 0.3f64);
    let mut t = String::new();
    for k in 0..n {
        let ox = gap * k as f64;
        for i in 0..nu {
            let u = 2.0 * std::f64::consts::PI * i as f64 / nu as f64;
            for j in 0..nv {
                let v = 2.0 * std::f64::consts::PI * j as f64 / nv as f64;
                t += &format!("v {} {} {}\n", ox + (1.0 + r * v.cos()) * u.cos(), (1.0 + r * v.cos()) * u.sin(), r * v.sin());
            }
        }
    }
    for k in 0..n {
        let b = nu * nv * k;
        for i in 0..nu {
            for j in 0..nv {
                let a = b + i * nv + j;
                let (v0, v1, v2, v3) = (a + 1, b + i * nv + (j + 1) % nv + 1, b + ((i + 1) % nu) * nv + j + 1, b + ((i + 1) % nu) * nv + (j + 1) % nv + 1);
                t += &format!("f {v0} {v2} {v1}\nf {v1} {v2} {v3}\n");
            }
        }
    }
    std::fs::write(p, t).unwrap();
}

/// The DC1-default stall fixtures: (toruses, gap). Every one of them is a closed 2-manifold of `n` components.
const TORI_FIXTURES: &[(usize, f64)] = &[(4, 3.0), (6, 3.0), (8, 4.0), (10, 3.0), (12, 4.0), (16, 6.0), (20, 10.0)];

/// Plain `decimate` under the DC1 default at `--target-faces 4`: (exit code, faces written, `budget_missed`, stderr).
fn default_decimate(root: &Path, n: usize, gap: f64, target: usize) -> (i32, usize, bool, String) {
    let i = root.join(format!("tori_{n}_g{gap}.obj"));
    if !i.is_file() {
        tori_obj(&i, n, gap);
    }
    let out = root.join(format!("out_{n}_g{gap}_{target}.obj"));
    let o = cli(&args(&["decimate", &s(&i), "-o", &s(&out), "--target-faces", &target.to_string(), "--allow-volume-loss"]));
    let j: Value = serde_json::from_slice(&o.stdout).unwrap_or(Value::Null);
    let faces = io::load(&out).map(|m| m.n_faces()).unwrap_or(0);
    let missed = j["budget_missed"] == true;
    (o.status.code().unwrap_or(-1), faces, missed, String::from_utf8_lossy(&o.stderr).to_string())
}

/// The BH1 contract on one DC1-default plain run: written mesh, exit 4 iff `budget_missed` iff over the limit, the
/// stderr line exactly on a miss, none on a hit.
fn assert_bh1_contract(tag: &str, budget: usize, r: (i32, usize, bool, String)) -> bool {
    let (code, faces, missed, err) = r;
    let over = faces as f64 > budget as f64 * 1.1 + 1e-9;
    assert!(faces > 0, "{tag}: the output must be written: {err}");
    assert_eq!(code, if missed { EXIT_BUDGET_MISSED } else { 0 }, "{tag}: {faces} faces for a budget of {budget}: {err}");
    assert_eq!(missed, over, "{tag}: budget_missed must say whether {faces} > {budget} x 1.1: {err}");
    assert_eq!(err.lines().filter(|l| l.contains("budget missed")).count(), usize::from(missed), "{tag}: {err}");
    if missed {
        assert!(err.contains(&format!("budget of {budget}")) && err.contains("--allow-over-budget"), "{tag}: {err}");
    }
    missed
}

/// The pre-FYM-DC1 plain `decimate` settings (`fymesher decimate` before DC1 stalled on disjoint tets; the DC1 default
/// recovers past that stall).
const DC1_LEGACY: &[&str] = &["--crease-deg", "35", "--crease-weight", "100", "--max-normal-turn-deg", "60", "--stall-recovery", "off"];

/// An open connected triangle strip with `n` triangles and `n + 2` vertices (and UVs so `--attributes` accepts it).
fn open_strip_obj(p: &Path, n: usize) {
    let mut t = String::new();
    for i in 0..=(n + 1) {
        let x = (i / 2) as f64;
        let y = (i % 2) as f64;
        t += &format!("v {x} {y} 0\nvt {} {y}\n", x / (n.max(1) as f64));
    }
    for i in 0..n {
        let (a, b, c) = if i.is_multiple_of(2) { (i + 1, i + 2, i + 3) } else { (i + 1, i + 3, i + 2) };
        t += &format!("f {a}/{a} {b}/{b} {c}/{c}\n");
    }
    std::fs::write(p, t).unwrap();
}

fn assert_accepted(o: &Output, written: &Path, want_faces: usize, what: &str) {
    let err = String::from_utf8_lossy(&o.stderr).to_string();
    assert_eq!(o.status.code(), Some(0), "{what}: expected exit 0 at {want_faces} faces: {err}");
    let faces = io::load(written).unwrap().n_faces();
    assert_eq!(faces, want_faces, "{what}: written face count");
    let j: Value = serde_json::from_slice(&o.stdout).unwrap();
    assert!(j.get("budget_missed").is_none() && j.get("budget_check").is_none(), "{what}: no miss keys on accept: {j}");
    assert!(!err.contains("budget missed"), "{what}: no budget missed stderr on accept: {err}");
}

/// FYM-BH1v Target 3: exact tolerance boundary (`budget x (1 + tol)` accepted -> exit 0, one face more refused -> exit 4)
/// for every budget-taking command (`decimate`, `remesh`, `quad`, `voxel`, `run`, `run --attributes`), plus multi-step
/// recipe intermediate working-copy steps not triggering false misses when the final mesh meets its budget.
#[test]
fn bh1v_tolerance_boundary_per_command() {
    let root = test_dir("bound");
    let (s102, s103, s110, s111) = (root.join("s102.obj"), root.join("s103.obj"), root.join("s110.obj"), root.join("s111.obj"));
    open_strip_obj(&s102, 102);
    open_strip_obj(&s103, 103);
    open_strip_obj(&s110, 110);
    open_strip_obj(&s111, 111);

    // 1. decimate (tol 10 %): 110 vs 111 at --target-faces 100 (controls locked), plus plain QEM 22 at 20 vs 12 at 10.
    let (c110, c111) = (root.join("c110.json"), root.join("c111.json"));
    std::fs::write(&c110, serde_json::json!({"version": 1, "locked_vertices": (0..112).collect::<Vec<u32>>()}).to_string()).unwrap();
    std::fs::write(&c111, serde_json::json!({"version": 1, "locked_vertices": (0..113).collect::<Vec<u32>>()}).to_string()).unwrap();
    let d110 = root.join("dec110.obj");
    let o = cli(&args(&["decimate", &s(&s110), "-o", &s(&d110), "--target-faces", "100", "--controls", &s(&c110)]));
    assert_accepted(&o, &d110, 110, "decimate 110 @ 100");
    let d111 = root.join("dec111.obj");
    let o = cli(&args(&["decimate", &s(&s111), "-o", &s(&d111), "--target-faces", "100", "--controls", &s(&c111)]));
    let j = assert_missed(&o, &d111, 100, "decimate 111 @ 100");
    assert_eq!((j["budget_check"]["missed"][0]["limit"].as_u64(), j["budget_check"]["missed"][0]["reached"].as_u64()), (Some(110), Some(111)));

    // plain QEM, pre-DC1 settings on 11 tets (22 faces): 22 @ 20 accepted (limit 22), 6 tets (12 faces) @ 10 refused
    // (limit 11); and under the DC1 default on the torus fixtures: the stall floor F is read from a run at target 4,
    // then F @ ceil(F / 1.1) is the exact boundary (limit F -> exit 0) and one budget less is refused (limit < F).
    let (t11, t6) = (root.join("t11.obj"), root.join("t6.obj"));
    n_tets_obj(&t11, 11);
    n_tets_obj(&t6, 6);
    let dp_ok = root.join("dec_plain_ok.obj");
    let mut leg_ok = args(&["decimate", &s(&t11), "-o", &s(&dp_ok), "--target-faces", "20", "--allow-volume-loss"]);
    leg_ok.extend(DC1_LEGACY.iter().map(|x| x.to_string()));
    assert_accepted(&cli(&leg_ok), &dp_ok, 22, "decimate plain 22 @ 20 (pre-DC1 settings)");
    let dp_bad = root.join("dec_plain_bad.obj");
    let mut leg_bad = args(&["decimate", &s(&t6), "-o", &s(&dp_bad), "--target-faces", "10", "--allow-volume-loss"]);
    leg_bad.extend(DC1_LEGACY.iter().map(|x| x.to_string()));
    let j = assert_missed(&cli(&leg_bad), &dp_bad, 10, "decimate plain 12 @ 10 (pre-DC1 settings)");
    assert_eq!((j["budget_check"]["missed"][0]["limit"].as_u64(), j["budget_check"]["missed"][0]["reached"].as_u64()), (Some(11), Some(12)));

    let mut boundaries = 0;
    for (n, gap) in TORI_FIXTURES {
        let (code, floor, _, err) = default_decimate(&root, *n, *gap, 4);
        assert_eq!(code, if floor > 4 { EXIT_BUDGET_MISSED } else { 0 }, "{n} toruses gap {gap}: {err}");
        if floor <= 4 {
            continue; // collapsed to the budget: no boundary to test on this fixture
        }
        let t_hi = (floor as f64 / 1.1).ceil() as usize; // the smallest budget whose limit is the floor itself
        let tag = format!("decimate (DC1 default) {n} toruses gap {gap}, floor {floor}");
        // exact boundary: F faces at budget ceil(F / 1.1) -> limit F -> accepted (exit 0, no budget fields)
        assert!(!assert_bh1_contract(&format!("{tag}: {floor} @ {t_hi} accepted"), t_hi, default_decimate(&root, *n, *gap, t_hi)));
        // one budget less -> limit < F -> refused (exit 4, the report names limit and reached = F)
        let refus = default_decimate(&root, *n, *gap, t_hi - 1);
        let (refus_faces, refus_missed) = (refus.1, refus.2);
        assert!(assert_bh1_contract(&format!("{tag}: {floor} @ {} refused", t_hi - 1), t_hi - 1, refus));
        assert_eq!(refus_faces, floor, "{tag}: the stall floor is the same run to run");
        assert!(refus_missed, "{tag}: one budget less must be a miss");
        let j: Value = serde_json::from_slice(&cli(&args(&["decimate", &s(&root.join(format!("tori_{n}_g{gap}.obj"))), "-o", &s(&root.join(format!("lim_{n}_g{gap}.obj"))), "--target-faces", &(t_hi - 1).to_string(), "--allow-volume-loss"])).stdout).unwrap();
        let limit = j["budget_check"]["missed"][0]["limit"].as_u64().unwrap() as usize;
        assert_eq!((j["budget_check"]["missed"][0]["reached"].as_u64().unwrap() as usize, limit < floor), (floor, true), "{tag}: {j}");
        boundaries += 1;
    }
    assert!(boundaries >= 1, "no DC1-default torus fixture stalled; the exact boundary is not exercised on the default path");

    // 2. remesh --target-faces (tol 10 %): 110 vs 111 at --target-faces 100 (--iterations 0 --budget-iterations 0).
    let (r110, r111) = (root.join("rem110.obj"), root.join("rem111.obj"));
    let o = cli(&args(&["remesh", &s(&s110), "-o", &s(&r110), "--target-faces", "100", "--iterations", "0", "--budget-iterations", "0"]));
    assert_accepted(&o, &r110, 110, "remesh 110 @ 100");
    let o = cli(&args(&["remesh", &s(&s111), "-o", &s(&r111), "--target-faces", "100", "--iterations", "0", "--budget-iterations", "0"]));
    let j = assert_missed(&o, &r111, 100, "remesh 111 @ 100");
    assert_eq!((j["budget_check"]["missed"][0]["limit"].as_u64(), j["budget_check"]["missed"][0]["reached"].as_u64()), (Some(110), Some(111)));

    // 3. quad --budgets (tol = quad::BUDGET_TOL = 10 %): probe 1 unit cube's ring-collapse floor `c` at top=100 per cube,
    // then test 11 cubes (`11 * c == (10 * c) * 1.10`: exact boundary, exit 0) vs `k` cubes where `(k * c) % 11 == 1`
    // (`k * c == B * 1.10 + 1`: one triangle over, exit 4; `--allow-over-budget`: exit 0).
    let c1 = root.join("c1.obj");
    grid_cubes_obj(&c1, 1);
    let q_probe = cli(&args(&["quad", &s(&c1), "--out", &s(&root.join("qp")), "--budgets", "100,2", "--allow-over-budget"]));
    assert_eq!(q_probe.status.code(), Some(0), "{}", String::from_utf8_lossy(&q_probe.stderr));
    let pj: Value = serde_json::from_slice(&q_probe.stdout).unwrap();
    let per_cube = pj["lods"][1]["tris"].as_u64().unwrap() as usize;
    assert!(per_cube >= 2 && !per_cube.is_multiple_of(11), "unexpected per-cube floor {per_cube}: {pj}");
    let c11 = root.join("c11.obj");
    grid_cubes_obj(&c11, 11);
    let b_ok = 10 * per_cube;
    let top_ok = 100 * 11;
    let q_ok_dir = root.join("q_ok");
    let o = cli(&args(&["quad", &s(&c11), "--out", &s(&q_ok_dir), "--budgets", &format!("{top_ok},{b_ok}")]));
    assert_accepted(&o, &q_ok_dir.join("lod1_v01.glb"), 11 * per_cube, "quad exact 1.10x");
    let k_bad = (1..=10).find(|&k| (k * per_cube) % 11 == 1).expect("invertible mod 11");
    let c_bad = root.join("c_bad.obj");
    grid_cubes_obj(&c_bad, k_bad);
    let t_bad = k_bad * per_cube;
    let b_bad = 10 * ((t_bad - 1) / 11);
    let top_bad = 100 * k_bad;
    let q_bad_dir = root.join("q_bad");
    let o = cli(&args(&["quad", &s(&c_bad), "--out", &s(&q_bad_dir), "--budgets", &format!("{top_bad},{b_bad}")]));
    let j = assert_missed(&o, &q_bad_dir.join("lod1_v01.glb"), b_bad as u64, "quad +1 over 1.10x");
    assert_eq!(
        (j["budget_check"]["missed"][0]["limit"].as_u64(), j["budget_check"]["missed"][0]["reached"].as_u64()),
        (Some((t_bad - 1) as u64), Some(t_bad as u64)),
    );
    assert_allowed(
        &cli(&args(&["quad", &s(&c_bad), "--out", &s(&root.join("q_allow")), "--budgets", &format!("{top_bad},{b_bad}"), "--allow-over-budget"])),
        "quad --allow-over-budget",
    );

    // 4. voxel --faces (tol 10 %): 11 cubes -> 22 faces at --faces 20 (exact 20 * 1.10, exit 0); 6 cubes -> 12 faces at
    // --faces 10 (10 * 1.10 = 11, 12 = 11 + 1 -> exit 4) and at --faces 11 (limit 12 -> exit 0).
    let v_ok = root.join("vox22.glb");
    assert_accepted(&cli(&args(&["voxel", &s(&c11), "-o", &s(&v_ok), "--faces", "20"])), &v_ok, 22, "voxel 22 @ 20");
    let c6 = root.join("c6.obj");
    grid_cubes_obj(&c6, 6);
    let v_bad = root.join("vox12_bad.glb");
    let j = assert_missed(&cli(&args(&["voxel", &s(&c6), "-o", &s(&v_bad), "--faces", "10"])), &v_bad, 10, "voxel 12 @ 10");
    assert_eq!((j["budget_check"]["missed"][0]["limit"].as_u64(), j["budget_check"]["missed"][0]["reached"].as_u64()), (Some(11), Some(12)));
    let v_ok11 = root.join("vox12_ok.glb");
    assert_accepted(&cli(&args(&["voxel", &s(&c6), "-o", &s(&v_ok11), "--faces", "11"])), &v_ok11, 12, "voxel 12 @ 11");

    // 5. run (plain recipe, tol 2 % from budget.tolerance = 1.02): 102 vs 103 at budget.tris = 100; plus multi-step
    // intermediate oversampled `voxel.remesh` -> `decimate.qem` reaching budget.tris = 100 must exit 0.
    let rec_run = root.join("rec_run.json");
    std::fs::write(
        &rec_run,
        serde_json::json!({"recipe": 1, "id": "bh1v_run_bound", "budget": {"tris": 100, "tolerance": 1.02},
            "load": {"weld": {"mode": "exact"}},
            "steps": [{"do": "run", "id": "rem", "module": "remesh.tri",
                       "params": {"target_faces": "$budget.tris", "iterations": 0, "budget_iterations": 0}},
                      {"do": "save", "id": "out", "path": "out.obj"}]})
        .to_string(),
    )
    .unwrap();
    let ro102 = root.join("run102");
    assert_accepted(&cli(&args(&["run", &s(&rec_run), &s(&s102), "-o", &s(&ro102)])), &ro102.join("out.obj"), 102, "run 102 @ 100 (2%)");
    let ro103 = root.join("run103");
    let j = assert_missed(&cli(&args(&["run", &s(&rec_run), &s(&s103), "-o", &s(&ro103)])), &ro103.join("out.obj"), 100, "run 103 @ 100 (2%)");
    assert_eq!((j["budget_check"]["missed"][0]["limit"].as_u64(), j["budget_check"]["missed"][0]["reached"].as_u64()), (Some(102), Some(103)));

    let ico = root.join("ico.obj");
    io::save(&ico, &fymesher_core::primitives::icosphere(1.0, 2)).unwrap();
    let rec_multi = root.join("rec_multi.json");
    std::fs::write(
        &rec_multi,
        serde_json::json!({"recipe": 1, "id": "bh1v_multistep", "budget": {"tris": 100, "tolerance": 1.02},
            "load": {"weld": {"mode": "exact"}},
            "steps": [{"do": "run", "id": "vox", "module": "voxel.remesh",
                       "params": {"target_faces": "$budget.tris", "oversample": 8.0}},
                      {"do": "run", "id": "dec", "module": "decimate.qem",
                       "params": {"target_faces": "$budget.tris"}},
                      {"do": "save", "id": "out", "path": "out.glb"}]})
        .to_string(),
    )
    .unwrap();
    let ro_multi = root.join("run_multi");
    let om = cli(&args(&["run", &s(&rec_multi), &s(&ico), "-o", &s(&ro_multi)]));
    assert_eq!(om.status.code(), Some(0), "multi-step oversampled voxel->decimate must exit 0: {}", String::from_utf8_lossy(&om.stderr));
    let jm: Value = serde_json::from_slice(&om.stdout).unwrap();
    assert!(jm.get("budget_missed").is_none() && io::load(&ro_multi.join("out.glb")).unwrap().n_faces() <= 102, "{jm}");

    // 6. run --attributes: 102 vs 103 with 2 % budget block, and 110 vs 111 without budget block (10 % default).
    let mk_attr_rec = |with_budget: bool, locked_n: u32| {
        let mut r = serde_json::json!({"recipe": 1, "id": "bh1v_attr_bound", "load": {"weld": {"mode": "raw"}},
            "steps": [{"do": "run", "id": "dec", "module": "decimate.qem",
                       "params": {"target_faces": 100, "controls": {"version": 1, "locked_vertices": (0..locked_n).collect::<Vec<u32>>()}}},
                      {"do": "save", "id": "out", "path": "out.obj"}]});
        if with_budget {
            r["budget"] = serde_json::json!({"tris": 100, "tolerance": 1.02});
        }
        r.to_string()
    };
    let ra102 = root.join("ra102.json");
    std::fs::write(&ra102, mk_attr_rec(true, 104)).unwrap();
    assert_accepted(
        &cli(&args(&["run", &s(&ra102), &s(&s102), "-o", &s(&root.join("ao102")), "--attributes"])),
        &root.join("ao102/out.obj"),
        102,
        "run --attributes 102 @ 100 (2%)",
    );
    let ra103 = root.join("ra103.json");
    std::fs::write(&ra103, mk_attr_rec(true, 105)).unwrap();
    let j = assert_missed(
        &cli(&args(&["run", &s(&ra103), &s(&s103), "-o", &s(&root.join("ao103")), "--attributes"])),
        &root.join("ao103/out.obj"),
        100,
        "run --attributes 103 @ 100 (2%)",
    );
    assert_eq!((j["budget_check"]["missed"][0]["limit"].as_u64(), j["budget_check"]["missed"][0]["reached"].as_u64()), (Some(102), Some(103)));

    let ra110 = root.join("ra110.json");
    std::fs::write(&ra110, mk_attr_rec(false, 112)).unwrap();
    assert_accepted(
        &cli(&args(&["run", &s(&ra110), &s(&s110), "-o", &s(&root.join("ao110")), "--attributes"])),
        &root.join("ao110/out.obj"),
        110,
        "run --attributes 110 @ 100 (10%)",
    );
    let ra111 = root.join("ra111.json");
    std::fs::write(&ra111, mk_attr_rec(false, 113)).unwrap();
    let j = assert_missed(
        &cli(&args(&["run", &s(&ra111), &s(&s111), "-o", &s(&root.join("ao111")), "--attributes"])),
        &root.join("ao111/out.obj"),
        100,
        "run --attributes 111 @ 100 (10%)",
    );
    assert_eq!((j["budget_check"]["missed"][0]["limit"].as_u64(), j["budget_check"]["missed"][0]["reached"].as_u64()), (Some(110), Some(111)));
}

/// FYM-BH1v Target 4: an output that is BOTH over budget AND breaks the watertight rule exits 3 (watertight wins),
/// writes the mesh, and carries both `watertight_check` and `budget_check` / `budget_missed` in the report;
/// `--allow-open` alone -> exit 4; `--allow-over-budget` alone -> exit 3; both together -> exit 0.
#[test]
fn bh1v_watertight_precedence_matrix() {
    use fymesher_core::primitives::{cube, icosphere};
    use fymesher_core::watertight::topo_summary;
    use fymesher_core::TriMesh;

    let root = test_dir("prec");
    let moved = |m: &TriMesh, d: [f64; 3], scale: f64| -> TriMesh {
        TriMesh::new(m.positions.iter().map(|p| [p[0] * scale + d[0], p[1] * scale + d[1], p[2] * scale + d[2]]).collect(), m.triangles.clone())
    };
    let mut pos = Vec::new();
    let mut tri = Vec::new();
    let mut push_mesh = |m: TriMesh| {
        let off = pos.len() as u32;
        pos.extend(m.positions);
        tri.extend(m.triangles.into_iter().map(|t| [t[0] + off, t[1] + off, t[2] + off]));
    };
    // Closed box with a closed sphere half sunk into its +x face (`topo.drop_hidden` opens it), plus 10 separated closed
    // cubes far in +y so `decimate.qem` stalls well above `target_faces: 4`.
    push_mesh(moved(&cube(), [0.0, 0.0, 0.0], 4.0));
    push_mesh(moved(&icosphere(0.6, 2), [2.0, 0.0, 0.0], 1.0));
    for k in 0..10 {
        push_mesh(moved(&cube(), [3.0 * k as f64, 15.0, 0.0], 0.5));
    }
    let inp_mesh = TriMesh::new(pos, tri);
    assert!(topo_summary(&inp_mesh).watertight, "input must be closed watertight");
    let inp = root.join("closed_in.obj");
    io::save(&inp, &inp_mesh).unwrap();

    let rec = root.join("drop_and_stall.json");
    std::fs::write(
        &rec,
        serde_json::json!({"recipe": 1, "id": "bh1v_precedence", "load": {"weld": {"mode": "exact"}},
            "steps": [{"do": "run", "id": "vis", "module": "analysis.visibility"},
                      {"do": "run", "id": "drop", "module": "topo.drop_hidden", "inputs": {"vis": "vis"}},
                      {"do": "run", "id": "dec", "module": "decimate.qem", "params": {"target_faces": 4}},
                      {"do": "save", "id": "out", "path": "out.obj"}]})
        .to_string(),
    )
    .unwrap();

    for (tag, extra, want_rc, want_allow_open, want_allow_budget) in [
        ("neither", &[][..], 3, false, false),
        ("allow_open", &["--allow-open"][..], 4, true, false),
        ("allow_budget", &["--allow-over-budget"][..], 3, false, true),
        ("both", &["--allow-open", "--allow-over-budget"][..], 0, true, true),
    ] {
        let out = root.join(tag);
        let mut full = args(&["run", &s(&rec), &s(&inp), "-o", &s(&out)]);
        full.extend(extra.iter().map(|x| x.to_string()));
        let o = cli(&full);
        let err = String::from_utf8_lossy(&o.stderr).to_string();
        assert_eq!(o.status.code(), Some(want_rc), "{tag}: expected exit {want_rc}: {err}");
        let written = io::load(&out.join("out.obj")).unwrap();
        assert!(written.n_faces() > 4 && !topo_summary(&written).watertight, "{tag}: written mesh is open and over budget");
        let j: Value = serde_json::from_slice(&o.stdout).unwrap();
        assert_eq!(j["watertight_check"]["opened"], true, "{tag}: {j}");
        assert_eq!(j["watertight_check"]["allow_open"], want_allow_open, "{tag}: {j}");
        assert_eq!(j["budget_missed"], true, "{tag}: {j}");
        assert_eq!(j["budget_check"]["allow_over_budget"], want_allow_budget, "{tag}: {j}");
        assert_eq!(j["budget_check"]["missed"][0]["budget"], 4, "{tag}: {j}");
        assert!(err.contains("watertight rule broken") && err.contains("budget missed"), "{tag}: both stderr lines: {err}");
    }
}

#[test]
fn fix282_remesh_exit4_explains_locked_features_and_components() {
    let root = test_dir("fix282_remesh_exit4");

    // Multi-component locked-feature mesh (10 disjoint closed tetrahedra, 40 faces), recovery disabled.
    let tets = root.join("tets.obj");
    tets_obj(&tets);
    let o = cli(&args(&["remesh", &s(&tets), "-o", &s(&root.join("tets_r.obj")), "--target-faces", "4", "--budget-iterations", "0"]));
    let j = assert_missed(&o, &root.join("tets_r.obj"), 4, "remesh multi-comp");
    let err = String::from_utf8_lossy(&o.stderr);
    let reason = j["budget_check"]["missed"][0]["stop_reason"].as_str().unwrap();
    for hay in [reason, err.as_ref()] {
        assert!(hay.contains("feature/boundary edges"), "missing feature/boundary cause: {hay}");
        assert!(hay.contains("10 components kept"), "missing component count: {hay}");
        assert!(hay.contains("--guarded"), "missing --guarded guidance: {hay}");
    }

    // Single-component locked-feature mesh (cube, 12 faces, 12 90-deg creases, 8 corners), recovery disabled.
    let cube_p = root.join("cube.obj");
    io::save(&cube_p, &fymesher_core::primitives::cube()).unwrap();
    let o2 = cli(&args(&["remesh", &s(&cube_p), "-o", &s(&root.join("cube_r.obj")), "--target-faces", "4", "--budget-iterations", "0"]));
    let j2 = assert_missed(&o2, &root.join("cube_r.obj"), 4, "remesh single-comp cube");
    let reason2 = j2["budget_check"]["missed"][0]["stop_reason"].as_str().unwrap();
    assert!(reason2.contains("feature/boundary edges"), "cube missing feature/boundary cause: {reason2}");
    assert!(!reason2.contains("components kept"), "cube must not report multi-component count: {reason2}");
    assert!(reason2.contains("--guarded"), "cube missing --guarded guidance: {reason2}");

    // Default recovery that still misses (thin torus @ 40): stop_reason and stderr name the recovery that ran.
    let torus = root.join("thin_torus.obj");
    thin_torus_obj(&torus);
    let o3 = cli(&args(&["remesh", &s(&torus), "-o", &s(&root.join("tt_r.obj")), "--target-faces", "40"]));
    let j3 = assert_missed(&o3, &root.join("tt_r.obj"), 40, "remesh thin_torus recovery miss");
    let err3 = String::from_utf8_lossy(&o3.stderr);
    let reason3 = j3["budget_check"]["missed"][0]["stop_reason"].as_str().unwrap();
    for hay in [reason3, err3.as_ref()] {
        assert!(hay.contains("guarded-scale-filter-and-retire"), "missing recovery name: {hay}");
        assert!(hay.contains("legacy loop (88 faces) missed"), "missing legacy face count: {hay}");
        assert!(hay.contains("still more than 10 % over"), "missing over-budget reason: {hay}");
    }
}

fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

fn noisy_multipart_obj(p: &Path) {
    use fymesher_core::primitives::icosphere;
    let mut m = icosphere(1.0, 4);
    for (i, pos) in m.positions.iter_mut().enumerate() {
        let mut h = (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        h ^= h >> 30;
        h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
        let s = 1.0 + 0.03 * (((h >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0);
        *pos = [pos[0] * s, pos[1] * s, pos[2] * s];
    }
    for k in 0..20 {
        let crumb = icosphere(0.005, 0);
        let off = m.positions.len() as u32;
        m.positions.extend(crumb.positions.iter().map(|pos| [pos[0] + 2.0 + 0.05 * k as f64, pos[1], pos[2]]));
        m.triangles.extend(crumb.triangles.iter().map(|t| [t[0] + off, t[1] + off, t[2] + off]));
    }
    io::save(p, &m).unwrap();
}

#[test]
#[ignore = "needs external bench cache (~/.cache/fymesher-bench/raw/khr-chair-damask/ChairDamaskPurplegold.glb)"]
fn fix283_remesh_default_recovers_chair_damask() {
    let home = std::env::var_os("HOME").expect("HOME must be set for external bench cache test");
    let chair = PathBuf::from(home).join(".cache/fymesher-bench/raw/khr-chair-damask/ChairDamaskPurplegold.glb");
    assert!(chair.is_file(), "external bench asset {} is missing", chair.display());
    let root = test_dir("fix283_chair");
    let out = root.join("r.glb");
    let o = cli(&args(&["remesh", &s(&chair), "-o", &s(&out), "--target-faces", "3000"]));
    let err = String::from_utf8_lossy(&o.stderr);
    assert_eq!(o.status.code(), Some(0), "chair repro should recover to exit 0: {err}");
    let faces = io::load(&out).unwrap().n_faces();
    assert!((2700..=3300).contains(&faces), "chair recovered faces {faces} outside 2700..=3300: {err}");
    let j: Value = serde_json::from_slice(&o.stdout).unwrap();
    assert!(j.get("budget_missed").is_none() && j.get("pipeline").is_none() && j.get("repair").is_none(), "{j}");
    let rec = &j["budget_recovery"];
    assert_eq!(rec["kind"], "guarded-scale-filter-and-retire", "{j}");
    assert_eq!(rec["adopted"], true, "{j}");
    // Reserving faces for small parts (74630d27) changed this chair from 4950 -> 3110
    // to 4875 -> 3082, reducing flat or missing parts from two to one.
    assert_eq!(rec["legacy_faces"], 4875, "{j}");
    assert_eq!(faces, 3082, "{j}");
    assert!(j["flattened_parts"]["count"].as_u64().is_some_and(|n| n <= 1), "{j}");
    assert_eq!(rec["recovered_faces"], faces as u64, "{j}");
    assert_eq!(rec["components_retired"], 35, "{j}");
    assert_eq!(rec["features"], "dihedral", "{j}");
    assert_eq!(rec["feature_angle"], 40.0, "{j}");
    assert!(err.contains("guarded-scale-filter-and-retire"), "stderr must name recovery: {err}");
    assert!(!err.contains("budget missed"), "exit-0 recovery must not report budget missed: {err}");
}

#[test]
fn fix283_remesh_default_recovers_synthetic_multipart() {
    let root = test_dir("fix283_synth");

    // 1. 10 equal disjoint closed tetrahedra (40 faces) @ 4: reaching the budget would delete 9 of them (90 % of the
    // area), so the recovery is rejected (FYM-FIX292): all parts kept, exit 4.
    let tets = root.join("tets.obj");
    tets_obj(&tets);
    let tets_out = root.join("tets_r.obj");
    let o = cli(&args(&["remesh", &s(&tets), "-o", &s(&tets_out), "--target-faces", "4"]));
    let j = assert_missed(&o, &tets_out, 4, "tets");
    assert_eq!(j["topology"]["components"], 10, "{j}");
    assert_eq!(j["budget_recovery"]["kind"], "guarded-scale-filter-and-retire", "{j}");
    assert_eq!(j["budget_recovery"]["adopted"], false, "{j}");
    assert_eq!(j["budget_recovery"]["legacy_faces"], 40, "{j}");
    assert_eq!(j["budget_recovery"]["components_retired"], 9, "{j}");

    // 2. Noisy icosphere (5120 faces) + 20 crumbs @ 300: recovers with explicit --features voting --feature-angle 35 too.
    let noisy = root.join("noisy.obj");
    noisy_multipart_obj(&noisy);
    let noisy_out = root.join("noisy_r.obj");
    let o2 = cli(&args(&["remesh", &s(&noisy), "-o", &s(&noisy_out), "--target-faces", "300", "--features", "voting", "--feature-angle", "35"]));
    let err2 = String::from_utf8_lossy(&o2.stderr);
    assert_eq!(o2.status.code(), Some(0), "noisy multipart should recover to exit 0: {err2}");
    let f2 = io::load(&noisy_out).unwrap().n_faces();
    assert!((270..=330).contains(&f2), "noisy multipart faces {f2} outside 270..=330: {err2}");
    let j2: Value = serde_json::from_slice(&o2.stdout).unwrap();
    assert_eq!(j2["budget_recovery"]["adopted"], true, "{j2}");
    assert_eq!(j2["budget_recovery"]["components_retired"], 20, "{j2}");
    assert_eq!(j2["budget_recovery"]["features"], "voting", "{j2}");
    assert_eq!(j2["budget_recovery"]["feature_angle"], 35.0, "{j2}");
    assert!(err2.contains("guarded-scale-filter-and-retire") && !err2.contains("budget missed"), "{err2}");
}

#[test]
fn fix283_remesh_default_exit0_stays_byte_identical() {
    let root = test_dir("fix283_exit0");
    let inp = root.join("ico3.obj");
    io::save(&inp, &fymesher_core::primitives::icosphere(1.0, 3)).unwrap();
    let out = root.join("ico3_r.obj");
    let o = cli(&args(&["remesh", &s(&inp), "-o", &s(&out), "--target-faces", "600"]));
    let err = String::from_utf8_lossy(&o.stderr);
    assert_eq!(o.status.code(), Some(0), "{err}");
    assert!(err.is_empty(), "already-exit-0 case must not print recovery notes: {err}");
    let j: Value = serde_json::from_slice(&o.stdout).unwrap();
    for key in ["budget_recovery", "budget_missed", "budget_check", "pipeline", "repair", "qem_trimmed", "orientation_check"] {
        assert!(j.get(key).is_none(), "unexpected key {key} on legacy exit-0 output: {j}");
    }
    let h = fnv1a_64(&std::fs::read(&out).unwrap());
    // Baseline recorded from main ec7c29b2 during red-first run.
    assert_eq!(format!("{h:016x}"), "33d97dbf4a275a52", "output bytes changed from main ec7c29b2");
}

// ------------------------------------------------------------------------ FYM-FIX292: recovery never deletes real parts

/// Disjoint closed axis-aligned cubes (12 faces each), one per `(x, y, side)`.
fn cubes_obj(p: &Path, cubes: &[(f64, f64, f64)]) {
    let mut t = String::new();
    for (k, &(ox, oy, s)) in cubes.iter().enumerate() {
        for i in 0..8u32 {
            let (x, y, z) = ((i & 1) as f64, ((i >> 1) & 1) as f64, ((i >> 2) & 1) as f64);
            t += &format!("v {} {} {}\n", ox + x * s, oy + y * s, z * s);
        }
        for [a, b, c, d] in [[0, 2, 3, 1], [4, 5, 7, 6], [0, 1, 5, 4], [2, 6, 7, 3], [0, 4, 6, 2], [1, 3, 7, 5]] {
            let o = 8 * k + 1;
            t += &format!("f {} {} {}\nf {} {} {}\n", o + a, o + b, o + c, o + a, o + c, o + d);
        }
    }
    std::fs::write(p, t).unwrap();
}

/// `n` cubes of side `side` on a 10-wide grid with pitch 2, starting at `y = y0`.
fn cube_grid(n: usize, side: f64, y0: f64) -> Vec<(f64, f64, f64)> {
    (0..n).map(|i| (2.0 * (i % 10) as f64, 2.0 * (i / 10) as f64 + y0, side)).collect()
}

fn remesh_to(input: &Path, out: &Path, tf: &str) -> Output {
    cli(&args(&["remesh", &s(input), "-o", &s(out), "--target-faces", tf]))
}

#[test]
fn fix292_remesh_recovery_rejects_deleting_real_parts() {
    let root = test_dir("fix292_cubes");
    let i = root.join("cubes.obj");
    cubes_obj(&i, &cube_grid(100, 1.0, 0.0));

    // Within 10 % of the budget: no recovery, untouched.
    let o = remesh_to(&i, &root.join("r1091.obj"), "1091");
    let err = String::from_utf8_lossy(&o.stderr);
    assert_eq!(o.status.code(), Some(0), "{err}");
    let j: Value = serde_json::from_slice(&o.stdout).unwrap();
    assert!(j.get("budget_recovery").is_none(), "{j}");
    assert_eq!(j["topology"]["components"], 100, "{j}");

    // Just over the budget (32 cubes would go) and far over it (69 would go): rejected, all parts kept, exit 4.
    for (tf, retired, share) in [(1090u64, 32u64, "32.0 %"), (500, 69, "69.0 %")] {
        let out = root.join(format!("r{tf}.obj"));
        let o = remesh_to(&i, &out, &tf.to_string());
        let j = assert_missed(&o, &out, tf, "remesh 100 cubes");
        assert_eq!(j["topology"]["components"], 100, "{j}");
        let rec = &j["budget_recovery"];
        assert_eq!(rec["adopted"], false, "{j}");
        assert_eq!(rec["components_retired"], retired, "{j}");
        let why = rec["rejected_reason"].as_str().unwrap();
        assert!(why.contains(share) && why.contains("--guarded"), "{why}");

        let again = root.join(format!("r{tf}_again.obj"));
        remesh_to(&i, &again, &tf.to_string());
        assert_eq!(std::fs::read(&out).unwrap(), std::fs::read(&again).unwrap(), "tf {tf}: two runs differ");
    }
}

#[test]
fn fix292_remesh_recovery_still_retires_crumbs() {
    let root = test_dir("fix292_crumbs");
    let i = root.join("crumbs.obj");
    // one cube of side 10 (area 600) + 100 crumbs of side 0.1 (area 6 in total, 1 % of the input)
    let mut cubes = vec![(0.0, 0.0, 10.0)];
    cubes.extend(cube_grid(100, 0.1, 20.0));
    cubes_obj(&i, &cubes);
    let o = remesh_to(&i, &root.join("r.obj"), "500");
    let err = String::from_utf8_lossy(&o.stderr);
    assert_eq!(o.status.code(), Some(0), "{err}");
    let j: Value = serde_json::from_slice(&o.stdout).unwrap();
    assert_eq!(j["budget_recovery"]["adopted"], true, "{j}");
    assert_eq!(j["budget_recovery"]["components_retired"], 100, "{j}");
    assert_eq!(j["topology"]["components"], 1, "{j}");
}

// ------------------------------------------------------------- FYM-FIX312: the legacy loop never flattens parts silently

/// One icosphere of radius 1 plus `n` icospheres of radius `r` (subdivision 3) on a ring of radius 2.
fn moons_obj(p: &Path, n: usize, r: f64) {
    let mut m = fymesher_core::primitives::icosphere(1.0, 5);
    for k in 0..n {
        let a = std::f64::consts::TAU * k as f64 / n as f64;
        let moon = fymesher_core::primitives::icosphere(r, 3);
        let off = m.positions.len() as u32;
        m.positions.extend(moon.positions.iter().map(|q| [q[0] + 2.0 * a.cos(), q[1] + 2.0 * a.sin(), q[2]]));
        m.triangles.extend(moon.triangles.iter().map(|t| t.map(|v| v + off)));
    }
    io::save(p, &m).unwrap();
}

/// The number of closed, not flat parts of positive volume in a written mesh.
fn solid_parts(p: &Path) -> usize {
    let mut m = io::load(p).unwrap();
    m.weld(0.0);
    let c = fymesher_core::decimate::PartCensus::of(&m.positions, &m.triangles);
    (0..c.n_parts()).filter(|&k| c.guarded(k) && c.volume[k] > 0.0).count()
}

#[test]
fn fix312_remesh_default_does_not_flatten_small_spheres_silently() {
    let root = test_dir("fix312_moons");
    let i = root.join("moons.obj");
    moons_obj(&i, 30, 0.1);
    let out = root.join("r.obj");
    let o = remesh_to(&i, &out, "1000");
    let err = String::from_utf8_lossy(&o.stderr);
    let solid = solid_parts(&out);
    assert!(
        solid == 31 || o.status.code() == Some(EXIT_BUDGET_MISSED),
        "{solid} of 31 parts have volume, exit {:?}: {err}",
        o.status.code()
    );
}

/// 100 small spheres at 100 faces: the recovery is refused and the legacy output is 100 two-face pillows: say so.
#[test]
fn fix312_remesh_default_refuses_flattened_parts() {
    let root = test_dir("fix312_pillows");
    let i = root.join("balls.obj");
    let ball = fymesher_core::primitives::icosphere(1.0, 2);
    let mut m = ball.clone();
    for k in 1..100 {
        let off = m.positions.len() as u32;
        m.positions.extend(ball.positions.iter().map(|q| [q[0] + 3.0 * (k % 10) as f64, q[1] + 3.0 * (k / 10) as f64, q[2]]));
        m.triangles.extend(ball.triangles.iter().map(|t| t.map(|v| v + off)));
    }
    io::save(&i, &m).unwrap();
    for (name, extra) in [("plain", &[][..]), ("allow", &["--allow-over-budget"][..]), ("norerun", &["--budget-iterations", "0"][..])] {
        let out = root.join(format!("{name}.obj"));
        let mut a = args(&["remesh", &s(&i), "-o", &s(&out), "--target-faces", "100"]);
        a.extend(extra.iter().map(|x| x.to_string()));
        let o = cli(&a);
        let err = String::from_utf8_lossy(&o.stderr);
        assert_eq!(o.status.code(), Some(EXIT_BUDGET_MISSED), "{name}: {err}");
        let lines: Vec<&str> = err.lines().filter(|l| l.contains("came out flat")).collect();
        assert_eq!(lines.len(), 1, "{name}: {err}");
        assert!(lines[0].starts_with("fymesher: ") && lines[0].contains(" % of the input surface area"), "{name}: {err}");
        let j: Value = serde_json::from_slice(&o.stdout).unwrap();
        assert!(j["flattened_parts"]["area_share"].as_f64().unwrap() > 0.05, "{name}: {j}");
    }
}

/// Flat parts below 5 % of the area: one note, exit 0.
#[test]
fn fix312_remesh_default_notes_small_flattened_parts_once() {
    let root = test_dir("fix312_small");
    let i = root.join("moons.obj");
    moons_obj(&i, 3, 0.05);
    let out = root.join("r.obj");
    let o = remesh_to(&i, &out, "600");
    let err = String::from_utf8_lossy(&o.stderr);
    assert_eq!(o.status.code(), Some(0), "{err}");
    assert_eq!(err.lines().filter(|l| l.contains("came out flat")).count(), 1, "{err}");
    let j: Value = serde_json::from_slice(&o.stdout).unwrap();
    assert_eq!(j["flattened_parts"]["count"], 3, "{j}");
}

/// F5: an adopted recovery names the area share of what it retired.
#[test]
fn fix312_adopted_recovery_names_the_retired_area_share() {
    let root = test_dir("fix312_share");
    let i = root.join("crumbs.obj");
    let mut cubes = vec![(0.0, 0.0, 10.0)];
    cubes.extend(cube_grid(100, 0.1, 20.0));
    cubes_obj(&i, &cubes);
    let o = remesh_to(&i, &root.join("r.obj"), "500");
    let err = String::from_utf8_lossy(&o.stderr);
    assert!(err.contains("100 component(s) retired, 1.0 % of the input surface area"), "{err}");
    let j: Value = serde_json::from_slice(&o.stdout).unwrap();
    let share = j["budget_recovery"]["retired_area_share"].as_f64().unwrap_or_else(|| panic!("{j}"));
    assert!((share - 6.0 / 606.0).abs() < 1e-9, "{share}");
}
