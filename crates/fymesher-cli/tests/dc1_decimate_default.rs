//! FYM-DC1: the defaults of plain `fymesher decimate` (crease planes above 60 deg, crease / boundary weight 0.5,
//! normal-turn guard 90 deg, stall recovery on), measured against Blender's Decimate COLLAPSE
//! (docs/research/dc1/DC1_DECIMATE_DEFAULT.md). One test per changed behaviour:
//! - the report names the QEM settings it ran with, and they are the new defaults;
//! - the default run is byte-identical to the same settings passed as flags, and every one of the four flags reaches
//!   the QEM (changing it alone changes the output);
//! - on a bumpy closed surface (a scan-like input) the new default is closer to the input than the pre-DC1 settings;
//! - on a closed high-genus input where strict QEM stalls, the default reaches the budget and stays closed;
//!   `--stall-recovery off` stops above the budget (the pre-DC1 behaviour).

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use fymesher_core::primitives::icosphere;
use fymesher_core::{io, TriMesh};
use serde_json::Value;

fn bin() -> PathBuf {
    std::env::var_os("FYMESHER_BIN").map(PathBuf::from).unwrap_or_else(|| PathBuf::from(env!("CARGO_BIN_EXE_fymesher")))
}

fn test_dir(tag: &str) -> PathBuf {
    let t = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
    let d = std::env::temp_dir().join(format!("fym_dc1_{tag}_{}_{t}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn s(p: &Path) -> &str {
    p.to_str().unwrap()
}

fn run(args: &[&str]) -> Output {
    Command::new(bin()).args(args).output().expect("spawn fymesher")
}

fn json_ok(o: &Output) -> Value {
    assert!(
        o.status.success(),
        "exit {:?}\nstdout: {}\nstderr: {}",
        o.status.code(),
        String::from_utf8_lossy(&o.stdout),
        String::from_utf8_lossy(&o.stderr)
    );
    serde_json::from_slice(&o.stdout).expect("stdout is JSON")
}

/// `fymesher decimate <inp> -o <dir>/<name> --target-faces <n> <extra>`: (report, output bytes).
fn decimate(dir: &Path, inp: &Path, name: &str, n: usize, extra: &[&str]) -> (Value, Vec<u8>) {
    let out = dir.join(name);
    let nn = n.to_string();
    // FYM-FIX319: these tests are about the QEM settings, not the volume bound
    let mut args = vec!["decimate", s(inp), "-o", s(&out), "--target-faces", nn.as_str(), "--allow-volume-loss"];
    args.extend_from_slice(extra);
    let j = json_ok(&run(&args));
    (j, std::fs::read(&out).unwrap())
}

/// FYM-BH1 + FYM-DC1: a `--stall-recovery off` run that stalls above `n * 1.1` writes the mesh, sets `budget_missed`, and exits 4.
fn decimate_over_budget(dir: &Path, inp: &Path, name: &str, n: usize, extra: &[&str]) -> (Value, Vec<u8>) {
    let out = dir.join(name);
    let nn = n.to_string();
    // FYM-FIX319: these tests are about the QEM settings, not the volume bound
    let mut args = vec!["decimate", s(inp), "-o", s(&out), "--target-faces", nn.as_str(), "--allow-volume-loss"];
    args.extend_from_slice(extra);
    let o = run(&args);
    assert_eq!(
        o.status.code(),
        Some(4),
        "expected exit 4 on over-budget stall, got {:?}\nstdout: {}\nstderr: {}",
        o.status.code(),
        String::from_utf8_lossy(&o.stdout),
        String::from_utf8_lossy(&o.stderr)
    );
    let j: Value = serde_json::from_slice(&o.stdout).expect("stdout is JSON");
    assert_eq!(j["budget_missed"].as_bool(), Some(true), "{j}");
    (j, std::fs::read(&out).unwrap())
}

/// A closed, scan-like surface: an icosphere with deterministic radial bumps of several frequencies (dihedral angles
/// between neighbouring faces spread over 0-60 deg, like a scan's noise).
fn bumpy_sphere() -> TriMesh {
    let m = icosphere(1.0, 5);
    let pos = m
        .positions
        .iter()
        .map(|p| {
            let (x, y, z) = (p[0], p[1], p[2]);
            let r = 1.0
                + 0.06 * (7.0 * x).sin() * (5.0 * y).cos()
                + 0.03 * (19.0 * z + 1.0).sin()
                + 0.012 * (53.0 * x + 31.0 * y).sin() * (47.0 * z).cos();
            [x * r, y * r, z * r]
        })
        .collect();
    TriMesh::new(pos, m.triangles.clone())
}

/// A closed perforated plate: the boundary of a (2k+1) x (2k+1) x 1 block of unit voxels with the k x k cells at odd
/// (i, j) removed (so no two removed cells touch: the surface is a closed 2-manifold of genus k*k), every voxel face
/// split into s x s quads (two triangles each), vertices welded by their integer grid coordinates.
fn perforated_plate(k: usize, sub: usize) -> TriMesh {
    let n = 2 * k + 1;
    let filled = |i: i64, j: i64, l: i64| -> bool {
        if i < 0 || j < 0 || l != 0 || i >= n as i64 || j >= n as i64 {
            return false;
        }
        !(i % 2 == 1 && j % 2 == 1)
    };
    let mut pos: Vec<[f64; 3]> = Vec::new();
    let mut ids: std::collections::HashMap<[i64; 3], u32> = std::collections::HashMap::new();
    let mut vid = |g: [i64; 3], pos: &mut Vec<[f64; 3]>| -> u32 {
        *ids.entry(g).or_insert_with(|| {
            pos.push([g[0] as f64 / sub as f64, g[1] as f64 / sub as f64, g[2] as f64 / sub as f64]);
            (pos.len() - 1) as u32
        })
    };
    let mut tris: Vec<[u32; 3]> = Vec::new();
    let s_ = sub as i64;
    for i in 0..n as i64 {
        for j in 0..n as i64 {
            if !filled(i, j, 0) {
                continue;
            }
            // 6 face directions: (axis, sign)
            for axis in 0..3 {
                for sign in [-1i64, 1] {
                    let mut nb = [i, j, 0i64];
                    nb[axis] += sign;
                    if filled(nb[0], nb[1], nb[2]) {
                        continue;
                    }
                    // the face lies at coordinate c on `axis`; (u, v) are the other two axes, ordered so the quad
                    // winds outward (normal = sign * e_axis)
                    let (ua, va) = match axis {
                        0 => (1, 2),
                        1 => (2, 0),
                        _ => (0, 1),
                    };
                    let base = [i * s_, j * s_, 0];
                    let c = if sign > 0 { base[axis] + s_ } else { base[axis] };
                    let corner = |a: i64, b: i64| -> [i64; 3] {
                        let mut g = [0i64; 3];
                        g[axis] = c;
                        g[ua] = base[ua] + a;
                        g[va] = base[va] + b;
                        g
                    };
                    for a in 0..s_ {
                        for b in 0..s_ {
                            let p00 = vid(corner(a, b), &mut pos);
                            let p10 = vid(corner(a + 1, b), &mut pos);
                            let p11 = vid(corner(a + 1, b + 1), &mut pos);
                            let p01 = vid(corner(a, b + 1), &mut pos);
                            if sign > 0 {
                                tris.push([p00, p10, p11]);
                                tris.push([p00, p11, p01]);
                            } else {
                                tris.push([p00, p11, p10]);
                                tris.push([p00, p01, p11]);
                            }
                        }
                    }
                }
            }
        }
    }
    TriMesh::new(pos, tris)
}

fn write(dir: &Path, name: &str, m: &TriMesh) -> PathBuf {
    let p = dir.join(name);
    io::save_obj(&p, m).unwrap();
    p
}

/// Mean two-sided distance of `cand` to `reference` (`fymesher dist`).
fn mean_dist(reference: &Path, cand: &Path) -> f64 {
    let j = json_ok(&run(&["dist", s(reference), s(cand), "--samples", "50000"]));
    let a = j["distance"]["cand_to_ref"]["mean"].as_f64().unwrap_or_else(|| panic!("no cand_to_ref mean in {j}"));
    let b = j["distance"]["ref_to_cand"]["mean"].as_f64().unwrap_or_else(|| panic!("no ref_to_cand mean in {j}"));
    0.5 * (a + b)
}

const LEGACY: &[&str] = &["--crease-deg", "35", "--crease-weight", "100", "--max-normal-turn-deg", "60", "--stall-recovery", "off"];
const NEW_EXPLICIT: &[&str] = &["--crease-deg", "60", "--crease-weight", "0.5", "--max-normal-turn-deg", "90", "--stall-recovery", "on"];

#[test]
fn dc1_report_names_the_new_default_qem_settings() {
    let d = test_dir("report");
    let inp = write(&d, "bumpy.obj", &bumpy_sphere());
    let (j, _) = decimate(&d, &inp, "a.obj", 800, &[]);
    let q = &j["qem"];
    assert_eq!(q["crease_deg"].as_f64(), Some(60.0), "{j}");
    assert_eq!(q["crease_weight"].as_f64(), Some(0.5), "{j}");
    assert_eq!(q["max_normal_turn_deg"].as_f64(), Some(90.0), "{j}");
    assert_eq!(q["stall_recovery"].as_bool(), Some(true), "{j}");
    let (j2, _) = decimate(&d, &inp, "b.obj", 800, LEGACY);
    assert_eq!(j2["qem"]["crease_weight"].as_f64(), Some(100.0), "{j2}");
    assert_eq!(j2["qem"]["stall_recovery"].as_bool(), Some(false), "{j2}");
    std::fs::remove_dir_all(&d).ok();
}

#[test]
fn dc1_default_equals_explicit_flags_and_every_flag_reaches_the_qem() {
    let d = test_dir("flags");
    let bumpy = write(&d, "bumpy.obj", &bumpy_sphere());
    let (_, def) = decimate(&d, &bumpy, "def.obj", 600, &[]);
    let (_, exp) = decimate(&d, &bumpy, "exp.obj", 600, NEW_EXPLICIT);
    assert!(def == exp, "default output differs from the same settings passed as flags");
    // each flag alone, moved back to its pre-DC1 value, changes the output (it reaches the QEM)
    for (k, (flag, val)) in [("--crease-deg", "35"), ("--max-normal-turn-deg", "20")].iter().enumerate() {
        let (_, o) = decimate(&d, &bumpy, &format!("f{k}.obj"), 600, &[flag, val]);
        assert!(o != def, "{flag} {val} did not change the output");
    }
    // the bumpy sphere has no edge above 60 deg, so the weight is compared where creases exist (35 deg)
    let (_, c35) = decimate(&d, &bumpy, "c35.obj", 600, &["--crease-deg", "35"]);
    let (_, c35w) = decimate(&d, &bumpy, "c35w.obj", 600, &["--crease-deg", "35", "--crease-weight", "100"]);
    assert!(c35 != c35w, "--crease-weight 100 did not change the output");
    let plate = write(&d, "plate.obj", &perforated_plate(4, 3));
    let (j_on, on) = decimate(&d, &plate, "p_on.obj", 150, &[]);
    let (j_off, off) = decimate_over_budget(&d, &plate, "p_off.obj", 150, &["--stall-recovery", "off"]);
    assert!(on != off, "--stall-recovery off did not change the output: {j_on} / {j_off}");
    std::fs::remove_dir_all(&d).ok();
}

#[test]
fn dc1_default_is_closer_to_a_scan_like_input_than_the_pre_dc1_settings() {
    let d = test_dir("quality");
    let inp = write(&d, "bumpy.obj", &bumpy_sphere());
    let n = bumpy_sphere().n_faces() / 50; // 2 %
    let (_, _) = decimate(&d, &inp, "new.obj", n, &[]);
    let (_, _) = decimate(&d, &inp, "old.obj", n, LEGACY);
    let e_new = mean_dist(&inp, &d.join("new.obj"));
    let e_old = mean_dist(&inp, &d.join("old.obj"));
    assert!(e_new < 0.95 * e_old, "new default mean distance {e_new} is not below the pre-DC1 {e_old}");
    std::fs::remove_dir_all(&d).ok();
}

#[test]
fn dc1_stall_recovery_reaches_the_budget_on_a_closed_high_genus_input_and_keeps_it_closed() {
    let d = test_dir("stall");
    let m = perforated_plate(4, 3); // genus 16
    let inp = write(&d, "plate.obj", &m);
    let target = 150;
    let (off, _) = decimate_over_budget(&d, &inp, "off.obj", target, &["--stall-recovery", "off"]);
    let f_off = off["stats"]["faces_out"].as_u64().unwrap() as usize;
    assert!(f_off > target, "fixture: strict QEM must stall above {target} here (got {f_off}): {off}");
    let (on, _) = decimate(&d, &inp, "on.obj", target, &[]);
    let f_on = on["stats"]["faces_out"].as_u64().unwrap() as usize;
    assert!(f_on <= target, "default did not reach the budget {target}: {f_on} ({on})");
    assert_eq!(on["watertight_check"]["input_watertight"].as_bool(), Some(true), "{on}");
    assert_eq!(on["watertight_check"]["watertight"].as_bool(), Some(true), "closed input must stay closed: {on}");
    std::fs::remove_dir_all(&d).ok();
}

/// Open upper hemisphere of `bumpy_sphere` (compacted vertices, wavy boundary rim where `crease_weight` applies at
/// the default `--crease-deg 60`).
fn bumpy_dome() -> TriMesh {
    let m = bumpy_sphere();
    let mut map = vec![u32::MAX; m.positions.len()];
    let mut pos = Vec::new();
    let mut tris = Vec::new();
    for &t in &m.triangles {
        if t.iter().all(|&v| m.positions[v as usize][2] >= -0.05) {
            let nt = t.map(|v| {
                let slot = &mut map[v as usize];
                if *slot == u32::MAX {
                    *slot = pos.len() as u32;
                    pos.push(m.positions[v as usize]);
                }
                *slot
            });
            tris.push(nt);
        }
    }
    TriMesh::new(pos, tris)
}

#[test]
fn dc1v_plain_cli_and_weights_use_new_defaults() {
    use fymesher_core::drivers::decimate::{self as drv, DecimateMode};
    let d = test_dir("dc1v_defaults");

    // 1. Open curved dome (boundary edges act at the default --crease-deg 60): plain_cli(), plain CLI, and --weights
    //    all use CLI_CREASE_WEIGHT = 0.5 and differ from --crease-weight 100.
    let dome = bumpy_dome();
    let dome_p = write(&d, "dome.obj", &dome);
    let dome_loaded = io::load(&dome_p).unwrap();
    let drv_dome = drv::decimate(dome_loaded, 400, DecimateMode::plain_cli());
    let drv_dome_p = write(&d, "drv_dome.obj", &drv_dome.mesh);
    let drv_dome_bytes = std::fs::read(&drv_dome_p).unwrap();
    let (_, def_dome_bytes) = decimate(&d, &dome_p, "def_dome.obj", 400, &[]);
    let (_, w100_dome_bytes) = decimate(&d, &dome_p, "w100_dome.obj", 400, &["--crease-weight", "100"]);
    assert!(drv_dome_bytes == def_dome_bytes, "DecimateMode::plain_cli() differs from plain CLI default");
    assert!(def_dome_bytes != w100_dome_bytes, "default --crease-weight 0.5 did not differ from 100 on boundary dome");

    let ones_dome = d.join("ones_dome.json");
    std::fs::write(&ones_dome, serde_json::json!({ "face_weights": vec![1.0f32; dome.n_faces()] }).to_string()).unwrap();
    let (_, wt_dome_bytes) = decimate(&d, &dome_p, "wt_dome.obj", 400, &["--weights", s(&ones_dome)]);
    assert!(wt_dome_bytes == def_dome_bytes, "--weights unit weights differed from plain CLI default");
    assert!(wt_dome_bytes != w100_dome_bytes, "--weights path did not use default --crease-weight 0.5");

    // 2. Closed genus-16 perforated plate: plain_cli() and --weights both run stall recovery by default and stay closed.
    let plate = perforated_plate(4, 3);
    let plate_p = write(&d, "plate.obj", &plate);
    let plate_loaded = io::load(&plate_p).unwrap();
    let drv_plate = drv::decimate(plate_loaded, 150, DecimateMode::plain_cli());
    assert!(drv_plate.mesh.n_faces() <= 150, "plain_cli() did not reach 150 faces: {}", drv_plate.mesh.n_faces());
    assert!(fymesher_core::watertight::topo_summary(&drv_plate.mesh).watertight, "plain_cli() opened closed plate");
    let drv_plate_p = write(&d, "drv_plate.obj", &drv_plate.mesh);
    let (_, def_plate_bytes) = decimate(&d, &plate_p, "def_plate.obj", 150, &[]);
    assert!(std::fs::read(&drv_plate_p).unwrap() == def_plate_bytes, "plain_cli() plate differs from CLI default");

    let ones_plate = d.join("ones_plate.json");
    std::fs::write(&ones_plate, serde_json::json!({ "face_weights": vec![1.0f32; plate.n_faces()] }).to_string()).unwrap();
    let (j_wt_on, _) = decimate(&d, &plate_p, "wt_plate_on.obj", 150, &["--weights", s(&ones_plate)]);
    let (j_wt_off, _) = decimate_over_budget(&d, &plate_p, "wt_plate_off.obj", 150, &["--weights", s(&ones_plate), "--stall-recovery", "off"]);
    assert!(j_wt_on["stats"]["faces_out"].as_u64().unwrap() <= 150, "{j_wt_on}");
    assert_eq!(j_wt_on["watertight_check"]["watertight"].as_bool(), Some(true), "{j_wt_on}");
    assert!(j_wt_off["stats"]["faces_out"].as_u64().unwrap() > 150, "{j_wt_off}");

    std::fs::remove_dir_all(&d).ok();
}
