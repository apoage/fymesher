//! FYM-RM1f: orientation regressions of the RM1 candidate (14f70624, audit FYM-RM1x section 4).
//! * Default path (no --guarded): input that needs repair is refused (exit 2, nothing written), as before RM1; a
//!   consistently wound input (also an inside-out one) is remeshed as before.
//! * `--guarded`: the input repair runs, a component the repair re-wound into an EXPOSED inside-out shell is reversed
//!   (enclosed cavities are kept), and the output's closed shells are compared with their source shells
//!   (`orientation_check`): a changed orientation exits 3 with the output written.
//!
//! Red on 14f70624 (pin its CLI with FYMESHER_BIN): sphere_flip_major / minor exit 0 by default; sphere_flip_major
//! --guarded writes an inside-out sphere (volume < 0); there is no `orientation_check` member.
//!
//! Every fixture is generated (UV sphere 48 x 24, the audit's mk_flip.py layout).

use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};

use fymesher_core::io;
use fymesher_core::watertight::topo_summary;
use serde_json::Value;

fn bin() -> PathBuf {
    std::env::var_os("FYMESHER_BIN").map(PathBuf::from).unwrap_or_else(|| PathBuf::from(env!("CARGO_BIN_EXE_fymesher")))
}

fn test_dir(tag: &str) -> PathBuf {
    let t = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
    let d = std::env::temp_dir().join(format!("fym_rm1f_{tag}_{}_{t}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// One UV sphere (radius r, centre c) as OBJ v/f lines; faces whose unit-sphere centroid z satisfies `flip` are
/// reversed relative to OUTWARD; `inward` reverses the whole sphere first.
struct Sphere {
    r: f64,
    c: [f64; 3],
    inward: bool,
    flip: fn(f64) -> bool,
}

fn none(_: f64) -> bool {
    false
}
fn major(z: f64) -> bool {
    z > -0.3
}
fn minor(z: f64) -> bool {
    z > 0.3
}

fn obj(spheres: &[Sphere]) -> String {
    let (nu, nv) = (48usize, 24usize);
    let mut unit = vec![[0.0, 0.0, 1.0]];
    for i in 1..nv {
        let th = std::f64::consts::PI * i as f64 / nv as f64;
        for j in 0..nu {
            let ph = std::f64::consts::TAU * j as f64 / nu as f64;
            unit.push([th.sin() * ph.cos(), th.sin() * ph.sin(), th.cos()]);
        }
    }
    unit.push([0.0, 0.0, -1.0]);
    let idx = |i: usize, j: usize| 1 + (i - 1) * nu + (j % nu);
    let mut f: Vec<[usize; 3]> = Vec::new();
    for j in 0..nu {
        f.push([0, idx(1, j), idx(1, j + 1)]);
    }
    for i in 1..nv - 1 {
        for j in 0..nu {
            let (a, b, c, d) = (idx(i, j), idx(i + 1, j), idx(i + 1, j + 1), idx(i, j + 1));
            f.push([a, b, c]);
            f.push([a, c, d]);
        }
    }
    let s = unit.len() - 1;
    for j in 0..nu {
        f.push([s, idx(nv - 1, j + 1), idx(nv - 1, j)]);
    }
    let mut out = String::new();
    let mut off = 1;
    for sp in spheres {
        for p in &unit {
            out += &format!("v {:.9} {:.9} {:.9}\n", sp.c[0] + sp.r * p[0], sp.c[1] + sp.r * p[1], sp.c[2] + sp.r * p[2]);
        }
        for t in &f {
            let zc = (unit[t[0]][2] + unit[t[1]][2] + unit[t[2]][2]) / 3.0;
            let rev = sp.inward ^ (sp.flip)(zc);
            let g = if rev { [t[0], t[2], t[1]] } else { *t };
            out += &format!("f {} {} {}\n", g[0] + off, g[1] + off, g[2] + off);
        }
        off += unit.len();
    }
    out
}

const O: [f64; 3] = [0.0, 0.0, 0.0];

fn remesh(dir: &Path, name: &str, spheres: &[Sphere], extra: &[&str], env: Option<(&str, &str)>) -> (Output, PathBuf) {
    let inp = dir.join(format!("{name}.obj"));
    std::fs::write(&inp, obj(spheres)).unwrap();
    let out = dir.join(format!("{name}_out.obj"));
    let mut c = Command::new(bin());
    c.args(["remesh", inp.to_str().unwrap(), "-o", out.to_str().unwrap(), "--target-faces", "400"]).args(extra);
    if let Some((k, v)) = env {
        c.env(k, v);
    }
    (c.stdin(Stdio::null()).output().expect("spawn fymesher"), out)
}

fn report(o: &Output) -> Value {
    serde_json::from_slice(&o.stdout).unwrap_or_else(|e| panic!("stdout JSON: {e}: {}", String::from_utf8_lossy(&o.stderr)))
}

fn volume(p: &Path) -> f64 {
    topo_summary(&io::load(p).unwrap()).volume
}

fn ok(o: &Output) {
    assert_eq!(o.status.code(), Some(0), "stderr: {}", String::from_utf8_lossy(&o.stderr));
}

#[test]
fn rm1f_default_refuses_inconsistent_input_as_before_rm1() {
    let d = test_dir("default");
    for (name, flip) in [("major", major as fn(f64) -> bool), ("minor", minor)] {
        let (o, out) = remesh(&d, name, &[Sphere { r: 1.0, c: O, inward: false, flip }], &[], None);
        assert_eq!(o.status.code(), Some(2), "{name}: {}", String::from_utf8_lossy(&o.stderr));
        assert!(String::from_utf8_lossy(&o.stderr).contains("inconsistent edges"), "{name}");
        assert!(!out.exists(), "{name}: nothing may be written");
    }
    // a consistently wound inside-out input is not a repair case: remeshed as before RM1 (inside-out, exit 0, no
    // orientation_check member: the default report keeps its bytes)
    let (o, out) = remesh(&d, "inv", &[Sphere { r: 1.0, c: O, inward: true, flip: none }], &[], None);
    ok(&o);
    assert!(volume(&out) < 0.0);
    assert!(report(&o).get("orientation_check").is_none());
}

#[test]
fn rm1f_guarded_sphere_flip_major_comes_out_outward() {
    let d = test_dir("major");
    let (o, out) = remesh(&d, "major", &[Sphere { r: 1.0, c: O, inward: false, flip: major }], &["--guarded"], None);
    ok(&o);
    let v = report(&o);
    assert!(v["repair"]["orientation_flipped_tris"].as_u64().unwrap() > 0, "{v}");
    assert_eq!(v["orientation_check"]["repair_shells_reoriented"], 1, "{v}");
    assert_eq!(v["orientation_check"]["new_inside_out"], 0, "{v}");
    assert!(volume(&out) > 0.0, "the area-majority repair must not leave the sphere inside-out");
}

#[test]
fn rm1f_guarded_sphere_flip_minor_control() {
    let d = test_dir("minor");
    let (o, out) = remesh(&d, "minor", &[Sphere { r: 1.0, c: O, inward: false, flip: minor }], &["--guarded"], None);
    ok(&o);
    let v = report(&o);
    assert_eq!(v["orientation_check"]["repair_shells_reoriented"], 0, "{v}");
    assert_eq!(v["orientation_check"]["closed_shells"], 1, "{v}");
    assert!(volume(&out) > 0.0);
    // --no-repair keeps the refusal on the guarded path
    let (o2, out2) = remesh(&d, "minor_nr", &[Sphere { r: 1.0, c: O, inward: false, flip: minor }], &["--guarded", "--no-repair"], None);
    assert_eq!(o2.status.code(), Some(2));
    assert!(!out2.exists());
}

#[test]
fn rm1f_guarded_pre_inverted_input_is_inherited_not_repaired() {
    let d = test_dir("preinv");
    let (o, out) = remesh(&d, "inv", &[Sphere { r: 1.0, c: O, inward: true, flip: none }], &["--guarded"], None);
    ok(&o);
    let v = report(&o);
    assert_eq!(v["orientation_check"]["inherited_inside_out"], 1, "{v}");
    assert_eq!(v["orientation_check"]["new_inside_out"], 0, "{v}");
    assert!(volume(&out) < 0.0, "a consistent inside-out input is kept as it is (the pre-RM1 behaviour)");
}

#[test]
fn rm1f_guarded_genuine_nested_cavity_is_kept() {
    let d = test_dir("cavity");
    // consistent: outer outward, inner cavity inward
    let s = [Sphere { r: 1.0, c: O, inward: false, flip: none }, Sphere { r: 0.4, c: O, inward: true, flip: none }];
    let (o, out) = remesh(&d, "cav", &s, &["--guarded"], None);
    ok(&o);
    let v = report(&o);
    assert_eq!(v["orientation_check"]["closed_shells"], 2, "{v}");
    assert_eq!(v["orientation_check"]["inherited_inside_out"], 1, "{v}");
    assert_eq!(v["orientation_check"]["shells"][0]["enclosed"], true, "{v}");
    assert_eq!(v["watertight_check"]["watertight"], true, "{v}");
    let vol = volume(&out);
    assert!(vol > 0.0 && vol < 4.0, "outer minus cavity: {vol}");
    // the cavity needs repair (a minority of its faces wound outward): the repair re-winds it inward and the outward
    // pass must NOT flip it (it is enclosed)
    let s2 = [Sphere { r: 1.0, c: O, inward: false, flip: none }, Sphere { r: 0.4, c: O, inward: true, flip: minor }];
    let (o2, out2) = remesh(&d, "cav_rep", &s2, &["--guarded"], None);
    ok(&o2);
    let v2 = report(&o2);
    assert_eq!(v2["orientation_check"]["repair_shells_reoriented"], 0, "{v2}");
    assert_eq!(v2["orientation_check"]["inherited_inside_out"], 1, "{v2}");
    let vol2 = volume(&out2);
    assert!(vol2 > 0.0 && vol2 < 4.0, "the cavity stays a cavity: {vol2}");
}

#[test]
fn rm1f_guarded_exposed_shell_controls() {
    let d = test_dir("exposed");
    // two outward spheres side by side: both positive, nothing reported
    let s = [Sphere { r: 1.0, c: O, inward: false, flip: none }, Sphere { r: 0.8, c: [3.0, 0.0, 0.0], inward: false, flip: none }];
    let (o, _) = remesh(&d, "pair", &s, &["--guarded"], None);
    ok(&o);
    let v = report(&o);
    assert_eq!(v["orientation_check"]["closed_shells"], 2, "{v}");
    assert_eq!(v["orientation_check"]["negative_shells"], 0, "{v}");
    // an exposed inside-out shell that the input already had (consistent): inherited, exit 0 (not a new inversion)
    let s2 = [Sphere { r: 1.0, c: O, inward: false, flip: none }, Sphere { r: 0.8, c: [3.0, 0.0, 0.0], inward: true, flip: none }];
    let (o2, _) = remesh(&d, "pair_inv", &s2, &["--guarded"], None);
    ok(&o2);
    let v2 = report(&o2);
    assert_eq!(v2["orientation_check"]["inherited_inside_out"], 1, "{v2}");
    assert_eq!(v2["orientation_check"]["shells"][0]["enclosed"], false, "{v2}");
    // the second sphere needs repair and its area majority is reversed: it is reversed to outward, the first is kept
    let s3 = [Sphere { r: 1.0, c: O, inward: false, flip: none }, Sphere { r: 0.8, c: [3.0, 0.0, 0.0], inward: false, flip: major }];
    let (o3, _) = remesh(&d, "pair_major", &s3, &["--guarded"], None);
    ok(&o3);
    let v3 = report(&o3);
    assert_eq!(v3["orientation_check"]["repair_shells_reoriented"], 1, "{v3}");
    assert_eq!(v3["orientation_check"]["negative_shells"], 0, "{v3}");
}

// FYM-RM1h (review GPT-RM1fr finding 4): the hook is compiled out without debug assertions (drivers/remesh.rs), so the
// hook tests run only in a debug test build; a release test build checks instead that the hook is inert. Pinning
// FYMESHER_BIN to a CLI of the other profile breaks this pairing (the test cannot tell the CLI's profile).
#[cfg(all(target_os = "linux", debug_assertions))]
#[test]
fn progress_stdout_orientation() {
    let d = test_dir("progress");
    let input = d.join("in.obj");
    std::fs::write(&input, obj(&[Sphere { r: 1.0, c: O, inward: false, flip: none }])).unwrap();
    for (tag, expected) in [("control", 3), ("full", 2)] {
        let out = d.join(format!("{tag}.obj"));
        let events = d.join(format!("{tag}.jsonl"));
        let mut cmd = Command::new(bin());
        cmd.arg("remesh").arg(&input).arg("-o").arg(&out)
            .args(["--target-faces", "400", "--guarded", "--allow-open", "--progress"]).arg(&events)
            .env("FYMESHER_DEBUG_TEST_INVERT_OUTPUT", "1");
        if tag == "full" {
            cmd.stdout(std::fs::OpenOptions::new().write(true).open("/dev/full").unwrap());
        }
        let o = cmd.output().unwrap();
        let err = String::from_utf8_lossy(&o.stderr);
        assert_eq!(o.status.code(), Some(expected), "{err}");
        assert!(out.exists() && err.contains("orientation check failed"), "{err}");
        assert_eq!(err.contains("cannot write stdout"), tag == "full");
        let log = std::fs::read_to_string(events).unwrap();
        let last: Value = serde_json::from_str(log.lines().last().unwrap()).unwrap();
        assert_eq!(last["exit_code"], expected, "{last}");
        if tag == "full" {
            assert_eq!(last["event"], "error");
            assert_eq!(last["reason"], "cannot write stdout");
        } else {
            assert_eq!(report(&o)["orientation_check"]["new_inside_out"], 1);
            assert_eq!(last["event"], "done");
            assert!(last.get("reason").is_none());
        }
    }
    std::fs::remove_dir_all(d).unwrap();
}

#[cfg(debug_assertions)]
#[test]
fn rm1f_guarded_rejects_an_output_shell_that_turned_inside_out() {
    // debug-build hook: the driver reverses its whole output before the check (proves the CLI wiring of exit 3)
    let d = test_dir("hook");
    let (o, out) = remesh(&d, "ok", &[Sphere { r: 1.0, c: O, inward: false, flip: none }], &["--guarded"],
        Some(("FYMESHER_DEBUG_TEST_INVERT_OUTPUT", "1")));
    assert_eq!(o.status.code(), Some(3), "stderr: {}", String::from_utf8_lossy(&o.stderr));
    assert!(out.exists(), "the output IS written");
    assert!(String::from_utf8_lossy(&o.stderr).contains("orientation check failed"));
    let v = report(&o);
    assert_eq!(v["orientation_check"]["new_inside_out"], 1, "{v}");
    assert_eq!(v["orientation_check"]["shells"][0]["verdict"], "new_inside_out", "{v}");
    assert!(volume(&out) < 0.0, "the report matches the written file");
    // --allow-open does not accept it (it is not an opening)
    let (o2, _) = remesh(&d, "ok2", &[Sphere { r: 1.0, c: O, inward: false, flip: none }], &["--guarded", "--allow-open"],
        Some(("FYMESHER_DEBUG_TEST_INVERT_OUTPUT", "1")));
    assert_eq!(o2.status.code(), Some(3));
    // without --guarded the hook does nothing (the default path has no orientation guard)
    let (o3, out3) = remesh(&d, "ok3", &[Sphere { r: 1.0, c: O, inward: false, flip: none }], &[],
        Some(("FYMESHER_DEBUG_TEST_INVERT_OUTPUT", "1")));
    ok(&o3);
    assert!(volume(&out3) > 0.0);
}

// ---- FYM-RM1g (review GPT-RM1fr finding 1): a parent the repair wound inward around a cavity that also needed repair ----

#[test]
fn rm1g_guarded_parent_repaired_inward_keeps_its_repaired_cavity() {
    // outer outward with its area majority reversed (the repair winds it INWARD), inner genuine cavity (inward) with a
    // minority reversed. 56783a85 (predicted, from the helper's logic): both reversed -> outer + nested solid, volume
    // ~ outer + inner (> 4.19), repair_shells_reoriented 2, inherited_inside_out 0, exit 0 (the check compares with the
    // corrupted repair). Expected: only the outer is reversed, the cavity stays one.
    let d = test_dir("rm1g_pair");
    let s = [Sphere { r: 1.0, c: O, inward: false, flip: major }, Sphere { r: 0.4, c: O, inward: true, flip: minor }];
    let (o, out) = remesh(&d, "pair_rep", &s, &["--guarded"], None);
    ok(&o);
    let v = report(&o);
    assert_eq!(v["orientation_check"]["repair_shells_reoriented"], 1, "{v}");
    assert_eq!(v["orientation_check"]["inherited_inside_out"], 1, "{v}");
    assert_eq!(v["orientation_check"]["new_inside_out"], 0, "{v}");
    assert_eq!(v["watertight_check"]["watertight"], true, "{v}");
    let vol = volume(&out);
    assert!(vol > 0.0 && vol < 4.0, "outer minus cavity: {vol}");
}

#[test]
fn rm1g_guarded_intersecting_repaired_shell_is_refused() {
    // a re-wound inside-out sphere half inside an outward one: the nesting is unresolved, so the guarded remesh refuses
    // (exit 2, nothing written) instead of guessing; 56783a85 decided it from ONE probe point (largest face), exit 0
    let d = test_dir("rm1g_cross");
    let s = [Sphere { r: 1.0, c: O, inward: false, flip: none }, Sphere { r: 1.0, c: [0.5, 0.0, 0.0], inward: false, flip: major }];
    let (o, out) = remesh(&d, "cross", &s, &["--guarded"], None);
    assert_eq!(o.status.code(), Some(2), "stderr: {}", String::from_utf8_lossy(&o.stderr));
    assert!(String::from_utf8_lossy(&o.stderr).contains("nesting is ambiguous"), "{}", String::from_utf8_lossy(&o.stderr));
    assert!(!out.exists());
}

// ---- FYM-RM1h (review GPT-RM1fr finding 4): release coverage and the advice printed on a combined failure ----

#[cfg(not(debug_assertions))]
#[test]
fn rm1h_release_build_ignores_the_debug_inversion_hook() {
    let d = test_dir("hook_rel");
    let (o, out) = remesh(&d, "ok", &[Sphere { r: 1.0, c: O, inward: false, flip: none }], &["--guarded"],
        Some(("FYMESHER_DEBUG_TEST_INVERT_OUTPUT", "1")));
    ok(&o);
    assert!(volume(&out) > 0.0, "a release CLI must not contain the test hook");
    assert_eq!(report(&o)["orientation_check"]["new_inside_out"], 0);
}

/// The thin torus of tests/cli.rs (`rm1_thin_torus_obj`, R = 1, r = 0.05, 160 x 12 quads): guarded at 40 faces it
/// stops above 44 faces (exit 4, FYM-BH1).
fn thin_torus_obj() -> String {
    let (nu, nv) = (160usize, 12usize);
    let mut s = String::new();
    for i in 0..nu {
        for j in 0..nv {
            let (u, v) = (std::f64::consts::TAU * i as f64 / nu as f64, std::f64::consts::TAU * j as f64 / nv as f64);
            let w = 1.0 + 0.05 * v.cos();
            s.push_str(&format!("v {} {} {}\n", w * u.cos(), w * u.sin(), 0.05 * v.sin()));
        }
    }
    for i in 0..nu {
        for j in 0..nv {
            let (a, b) = (i * nv + j + 1, ((i + 1) % nu) * nv + j + 1);
            let (c, e) = (((i + 1) % nu) * nv + (j + 1) % nv + 1, i * nv + (j + 1) % nv + 1);
            s.push_str(&format!("f {a} {b} {c}\nf {a} {c} {e}\n"));
        }
    }
    s
}

#[cfg(debug_assertions)]
#[test]
fn rm1h_combined_orientation_and_budget_failure_gives_exit_3_and_no_false_advice() {
    // exit 3 (orientation + watertight via the debug hook) wins over exit 4 (budget miss), FYM-WT1 / BH1 precedence.
    // Before RM1h stderr still said "exit 4; pass --allow-over-budget to accept it" and "pass --allow-open to accept
    // it", though neither flag (nor both) clears the orientation exit 3.
    let d = test_dir("combined");
    let inp = d.join("torus.obj");
    std::fs::write(&inp, thin_torus_obj()).unwrap();
    for (tag, extra) in [("none", &[][..]), ("ob", &["--allow-over-budget"][..]), ("ao", &["--allow-open"][..]),
                         ("both", &["--allow-over-budget", "--allow-open"][..])] {
        let out = d.join(format!("torus_{tag}.obj"));
        let o = Command::new(bin())
            .args(["remesh", inp.to_str().unwrap(), "-o", out.to_str().unwrap(), "--target-faces", "40", "--guarded"])
            .args(extra)
            .env("FYMESHER_DEBUG_TEST_INVERT_OUTPUT", "1")
            .stdin(Stdio::null())
            .output()
            .unwrap();
        let err = String::from_utf8_lossy(&o.stderr).to_string();
        assert_eq!(o.status.code(), Some(3), "{tag}: {err}");
        assert!(out.exists(), "{tag}: written");
        let v = report(&o);
        assert_eq!(v["budget_missed"], true, "{tag}: the budget miss is still reported: {v}");
        assert_eq!(v["orientation_check"]["new_inside_out"], 1, "{tag}: {v}");
        assert!(err.contains("orientation check failed"), "{tag}: {err}");
        assert!(!err.contains("pass --allow-over-budget to accept it"), "{tag}: exit 4 advice under exit 3: {err}");
        assert!(!err.contains("pass --allow-open to accept it"), "{tag}: --allow-open cannot clear exit 3 here: {err}");
        assert!(err.contains("exit 3"), "{tag}: {err}");
    }
}
