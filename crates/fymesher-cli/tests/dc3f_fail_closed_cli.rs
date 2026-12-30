//! FYM-DC3f: `fymesher decimate --keep-components` fails closed. A missed budget is NOT an invalid output: it exits 4
//! with the mesh written (FYM-BH1; `--allow-over-budget` -> 0, same bytes). An output that would lose, open or flip a
//! closed part (through the f32 weld of seam inputs or the f32 precision of a GLB) is refused before anything is
//! written (exit 2). The flag off keeps the default bytes.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use serde_json::Value;

fn bin() -> PathBuf {
    std::env::var_os("FYMESHER_BIN").map(PathBuf::from).unwrap_or_else(|| PathBuf::from(env!("CARGO_BIN_EXE_fymesher")))
}

fn test_dir(tag: &str) -> PathBuf {
    let t = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
    let d = std::env::temp_dir().join(format!("fym_dc3f_{tag}_{}_{t}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn s(p: &Path) -> &str {
    p.to_str().unwrap()
}

fn decimate(inp: &Path, out: &Path, n: usize, extra: &[&str]) -> Output {
    let nn = n.to_string();
    let mut args = vec!["decimate", s(inp), "-o", s(out), "--target-faces", nn.as_str()];
    args.extend_from_slice(extra);
    Command::new(bin()).args(&args).output().expect("spawn fymesher")
}

fn json(o: &Output) -> Value {
    serde_json::from_slice(&o.stdout).unwrap_or_else(|e| panic!("stdout is JSON ({e}): {}", String::from_utf8_lossy(&o.stdout)))
}

fn err(o: &Output) -> String {
    String::from_utf8_lossy(&o.stderr).into_owned()
}

/// n tori R=1 r=0.3, 16 x 8 quads, x offset 4 (the FYM-DC2 fixture)
fn write_tori(p: &Path, n: usize) {
    let (nu, nv) = (16usize, 8usize);
    let mut o = String::new();
    for k in 0..n {
        for i in 0..nu {
            let u = 2.0 * std::f64::consts::PI * i as f64 / nu as f64;
            for j in 0..nv {
                let v = 2.0 * std::f64::consts::PI * j as f64 / nv as f64;
                let c = [4.0 * k as f64 + (1.0 + 0.3 * v.cos()) * u.cos(), (1.0 + 0.3 * v.cos()) * u.sin(), 0.3 * v.sin()];
                o += &format!("v {:.11e} {:.11e} {:.11e}\n", c[0], c[1], c[2]);
            }
        }
    }
    for k in 0..n {
        let base = k * nu * nv + 1;
        for i in 0..nu {
            for j in 0..nv {
                let a = base + i * nv + j;
                let b = base + i * nv + (j + 1) % nv;
                let c = base + ((i + 1) % nu) * nv + j;
                let d = base + ((i + 1) % nu) * nv + (j + 1) % nv;
                o += &format!("f {a} {c} {b}\nf {b} {c} {d}\n");
            }
        }
    }
    std::fs::write(p, o).unwrap();
}

/// outward tetrahedron faces over 4 corner ids (1-based)
fn tet_faces(b: usize) -> [[usize; 3]; 4] {
    [[b + 1, b + 2, b + 3], [b, b + 3, b + 2], [b, b + 1, b + 3], [b, b + 2, b + 1]]
}

/// The minimum budget feasible with every part kept is an exit-4 miss (written, `budget_missed`), not an error;
/// `--allow-over-budget` gives exit 0 and the same bytes; within the 10 % band there is no miss although
/// `target_met` (exact) stays false.
#[test]
fn dc3f_missed_budget_exits_4_with_the_mesh_written() {
    let dir = test_dir("exit4");
    let inp = dir.join("tori3.obj");
    write_tori(&inp, 3);
    let out4 = dir.join("k4.obj");
    let o = decimate(&inp, &out4, 4, &["--allow-volume-loss", "--keep-components"]);
    assert_eq!(o.status.code(), Some(4), "missed budget = BH1 exit 4: {}", err(&o));
    assert!(out4.exists(), "exit 4 writes the mesh");
    let j = json(&o);
    let kc = &j["keep_components"];
    assert_eq!(j["budget_missed"], true, "{j}");
    assert_eq!(kc["target_met"], false, "{kc}");
    assert_eq!(kc["closed_parts_out"], 3, "{kc}");
    assert_eq!(kc["closed_parts_out_closed"], 3, "{kc}");
    assert_eq!(kc["closed_parts_out_sign_lost"], 0, "{kc}");
    assert_eq!(kc["output_check"]["parts_checked"], 3, "{kc}");
    let faces = kc["faces_out"].as_u64().unwrap() as usize;
    assert_eq!(j["budget_check"]["missed"][0]["reached"], faces, "{j}");
    let e = err(&o);
    assert_eq!(e.matches("exit 4").count(), 1, "one BH1 line: {e}");

    let out0 = dir.join("k0.obj");
    let o = decimate(&inp, &out0, 4, &["--allow-volume-loss", "--keep-components", "--allow-over-budget"]);
    assert_eq!(o.status.code(), Some(0), "{}", err(&o));
    assert_eq!(json(&o)["budget_missed"], true);
    assert_eq!(std::fs::read(&out4).unwrap(), std::fs::read(&out0).unwrap(), "--allow-over-budget changes only the exit code");

    // a budget just under the guarded minimum: inside the tolerance band no miss is reported, target_met stays exact
    let t = faces * 10 / 11 + 1; // faces <= t * 1.1, t < faces
    assert!(t < faces && faces as f64 <= t as f64 * 1.1, "t={t} faces={faces}");
    let outb = dir.join("band.obj");
    let o = decimate(&inp, &outb, t, &["--allow-volume-loss", "--keep-components"]);
    assert_eq!(o.status.code(), Some(0), "within the band: {}", err(&o));
    let j = json(&o);
    assert!(j.get("budget_missed").is_none(), "{j}");
    if j["keep_components"]["faces_out"].as_u64().unwrap() as usize > t {
        assert_eq!(j["keep_components"]["target_met"], false, "{j}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// A unit tetrahedron at 1e8 is fine in f64 (OBJ keeps it) but every corner rounds to one f32 point in a GLB: the
/// written part would be flat. Refused before writing (exit 2, no file), the OBJ output is kept.
#[test]
fn dc3f_glb_precision_loss_is_refused_before_writing() {
    let dir = test_dir("f32");
    let inp = dir.join("far.obj");
    let a = 1e8f64;
    let mut o = String::new();
    for p in [[a, a, a], [a + 1.0, a, a], [a, a + 1.0, a], [a, a, a + 1.0]] {
        o += &format!("v {} {} {}\n", p[0], p[1], p[2]);
    }
    for f in tet_faces(1) {
        o += &format!("f {} {} {}\n", f[0], f[1], f[2]);
    }
    std::fs::write(&inp, o).unwrap();
    let glb = dir.join("far.glb");
    let r = decimate(&inp, &glb, 4, &["--keep-components"]);
    assert_eq!(r.status.code(), Some(2), "refused: {}", err(&r));
    assert!(!glb.exists(), "nothing written");
    assert!(err(&r).contains("--keep-components") && err(&r).contains("f32"), "{}", err(&r));
    let obj = dir.join("far_out.obj");
    let r = decimate(&inp, &obj, 4, &["--keep-components"]);
    assert_eq!(r.status.code(), Some(0), "f64 OBJ keeps the part: {}", err(&r));
    assert!(obj.exists());
    let _ = std::fs::remove_dir_all(&dir);
}

/// GPT-DC3v finding 3: a tetrahedron with per-face index seams (corner copies 1 f64 ULP apart, one f32 point) plus a
/// tiny closed tetrahedron inside one f32 cell. The decimator's f32 weld drops the tiny part's faces; that loss of a
/// closed part must not be written silently.
#[test]
fn dc3f_part_lost_in_the_f32_weld_is_refused() {
    let dir = test_dir("weld");
    let inp = dir.join("seam.obj");
    let corners = [[0.0f64, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let mut o = String::new();
    let mut nv = 0usize;
    for (fi, f) in tet_faces(0).iter().enumerate() {
        for &c in f {
            // face fi's copy of corner c: shifted by fi ULPs on x (distinct f64, identical f32)
            let mut p = corners[c];
            for _ in 0..fi {
                p[0] = f64::from_bits(p[0].to_bits() + 1);
            }
            o += &format!("v {:?} {:?} {:?}\n", p[0], p[1], p[2]);
        }
        o += &format!("f {} {} {}\n", nv + 1, nv + 2, nv + 3);
        nv += 3;
    }
    let t = 5.0f64;
    let e = 1e-9;
    for p in [[t, t, t], [t + e, t, t], [t, t + e, t], [t, t, t + e]] {
        o += &format!("v {:?} {:?} {:?}\n", p[0], p[1], p[2]);
    }
    for f in tet_faces(nv + 1) {
        o += &format!("f {} {} {}\n", f[0], f[1], f[2]);
    }
    std::fs::write(&inp, o).unwrap();
    let out = dir.join("seam_out.obj");
    let r = decimate(&inp, &out, 4, &["--keep-components"]);
    assert_eq!(r.status.code(), Some(2), "refused: {}\n{}", err(&r), String::from_utf8_lossy(&r.stdout));
    assert!(!out.exists(), "nothing written");
    assert!(err(&r).contains("--keep-components"), "{}", err(&r));
    let _ = std::fs::remove_dir_all(&dir);
}

/// Every unsupported mode is refused with exit 2 before any I/O (also `--prepass auto`); `--prepass off` is accepted.
#[test]
fn dc3f_refusals_exit_2_and_prepass_off_is_accepted() {
    let dir = test_dir("refuse");
    let inp = dir.join("tori3.obj");
    write_tori(&inp, 3);
    for (i, pp) in ["on", "auto"].iter().enumerate() {
        let out = dir.join(format!("p{i}.obj"));
        let o = decimate(&inp, &out, 192, &["--keep-components", "--prepass", pp]);
        assert_eq!(o.status.code(), Some(2), "--prepass {pp}: {}", err(&o));
        assert!(err(&o).contains("--prepass"), "{}", err(&o));
        assert!(!out.exists());
    }
    let out = dir.join("off.obj");
    let o = decimate(&inp, &out, 192, &["--keep-components", "--prepass", "off"]);
    assert_eq!(o.status.code(), Some(0), "{}", err(&o));
    assert!(out.exists());
    let _ = std::fs::remove_dir_all(&dir);
}

/// A closed part with (near) zero volume (two back-to-back triangles: WT1-closed, flat) has no orientation to protect:
/// refused before decimating instead of guessing.
#[test]
fn dc3f_flat_closed_part_is_refused() {
    let dir = test_dir("flat");
    let inp = dir.join("flat.obj");
    write_tori(&inp, 1);
    let mut o = std::fs::read_to_string(&inp).unwrap();
    o += "v 10 0 0\nv 11 0 0\nv 10 1 0\nf 129 130 131\nf 129 131 130\n";
    std::fs::write(&inp, o).unwrap();
    let out = dir.join("flat_out.obj");
    let r = decimate(&inp, &out, 64, &["--keep-components"]);
    assert_eq!(r.status.code(), Some(2), "{}", err(&r));
    assert!(err(&r).contains("flat"), "{}", err(&r));
    assert!(!out.exists());
    // the flag off: unchanged behaviour (no refusal)
    let r = decimate(&inp, &out, 64, &[]);
    assert_ne!(r.status.code(), Some(2), "{}", err(&r));
    let _ = std::fs::remove_dir_all(&dir);
}
