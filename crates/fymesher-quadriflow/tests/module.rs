//! `quad.quadriflow` with stand-in executables (shell scripts): flag pass-through, unit-box round trip, budget retry,
//! failure / timeout mapping, router + writer. The real upstream binary is measured by
//! scripts/quadriflow/acceptance.py (not a cargo gate: it needs the out-of-tree build).
#![cfg(unix)]

use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use fymesher_core::asset::{Asset, Provenance};
use fymesher_core::primitives::icosphere;
use fymesher_core::registry::Registry;
use fymesher_core::router::{execute, parse_recipe_str, plan_recipe, ExecOpts};
use fymesher_core::{Error, TriMesh};
use fymesher_quadriflow::{
    find_executable, find_executable_with, next_request, read_poly_obj, solve, solve_once, upstream_args, BoxMap, QuadriflowParams, ENV_BIN,
    MAX_OUTPUT_OBJ_BYTES, MODULES, WRITERS,
};
use serde_json::json;

static N: AtomicU64 = AtomicU64::new(0);
static ENV_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[cfg(target_os = "linux")]
#[path = "support/timeout.rs"]
mod timeout;

fn tmp(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("fym-qf-test-{}-{tag}-{}", std::process::id(), N.fetch_add(1, Ordering::Relaxed)));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn script(dir: &Path, name: &str, body: &str) -> PathBuf {
    let p = dir.join(name);
    std::fs::write(&p, format!("#!/bin/sh\n{body}\n")).unwrap();
    std::fs::set_permissions(&p, std::fs::Permissions::from_mode(0o755)).unwrap();
    p
}

/// Parses `-i in -o out -f F`, logs the argv to `$dir/argv.txt`, writes a strip of `F * 4 / 5` quads
/// (reaches 80 % of any request, like QuadriFlow's typical undershoot).
fn strip_exe(dir: &Path) -> PathBuf {
    let body = format!(
        r#"echo "$@" >> '{log}'
out=""; f=10
while [ $# -gt 0 ]; do case "$1" in -o) out="$2"; shift;; -f) f="$2"; shift;; esac; shift; done
n=$(( f * 4 / 5 )); [ $n -lt 1 ] && n=1
i=0; : > "$out"
while [ $i -le $n ]; do echo "v $i 0 0" >> "$out"; echo "v $i 1 0" >> "$out"; i=$((i+1)); done
i=0
while [ $i -lt $n ]; do a=$((2*i+1)); echo "f $a $((a+2)) $((a+3)) $((a+1))" >> "$out"; i=$((i+1)); done"#,
        log = dir.join("argv.txt").display()
    );
    script(dir, "qf_strip", &body)
}

/// Echoes the input vertices as output vertices and one quad on the first 4; copies the input to `$dir/seen.obj`.
fn echo_exe(dir: &Path) -> PathBuf {
    let body = format!(
        r#"in=""; out=""
while [ $# -gt 0 ]; do case "$1" in -i) in="$2"; shift;; -o) out="$2"; shift;; esac; shift; done
cp "$in" '{seen}'
grep '^v ' "$in" > "$out"; echo "f 1 2 3 4" >> "$out""#,
        seen = dir.join("seen.obj").display()
    );
    script(dir, "qf_echo", &body)
}

fn obj_positions(p: &Path) -> Vec<[f64; 3]> {
    read_poly_obj(&std::fs::read_to_string(p).unwrap(), None).unwrap().positions
}

fn mesh() -> TriMesh {
    let mut m = icosphere(1.0, 1);
    for p in &mut m.positions {
        *p = [p[0] * 1000.0 + 5000.0, p[1] * 1000.0 - 20.0, p[2] * 1000.0 + 0.125];
    }
    m
}

#[test]
fn flags_are_the_upstream_set() {
    let p = QuadriflowParams { target_faces: Some(2500), seed: 1, preserve_boundary: true, ..Default::default() };
    let a = upstream_args(Path::new("i.obj"), Path::new("o.obj"), p.target(), &p);
    assert_eq!(a, ["-i", "i.obj", "-o", "o.obj", "-f", "2500", "-seed", "1", "-boundary"]);
    let p = QuadriflowParams { preserve_sharp: true, ..Default::default() };
    let a = upstream_args(Path::new("i.obj"), Path::new("o.obj"), p.target(), &p);
    assert_eq!(a, ["-i", "i.obj", "-o", "o.obj", "-seed", "0", "-sharp"], "no -f without a target");
    let p = QuadriflowParams { target_tris: Some(5001), ..Default::default() };
    assert_eq!(p.target(), Some(2501), "target_tris rounds up to quads");
}

#[test]
fn default_solve_is_one_pass_through_without_rescale() {
    let d = tmp("pass");
    let exe = echo_exe(&d);
    let mut m = mesh();
    // Sub-f32-ulp f64 value (f32 rounds 1.0 + 1.235e-13 to 1.0) proves shortest round-trip f64 I/O both ways.
    m.positions[0][2] = 1.0 + 1.235e-13;
    assert_ne!(m.positions[0][2] as f32 as f64, m.positions[0][2]);
    let p = QuadriflowParams { target_faces: Some(10), ..Default::default() };
    let (pm, recs, best) = solve(&exe, &m, &p, None).unwrap();
    assert_eq!((recs.len(), best), (1, 0));
    // the solver saw the input text bit-exactly (shortest round-trip f64) and its output is read back unchanged
    let seen = obj_positions(&d.join("seen.obj"));
    assert_eq!(seen, m.positions);
    assert_eq!(pm.positions, m.positions);
    assert_eq!(pm.faces, vec![vec![0, 1, 2, 3]]);
}

#[test]
fn normalize_solves_in_unit_box_and_maps_back() {
    let d = tmp("norm");
    let exe = echo_exe(&d);
    let m = mesh();
    let p = QuadriflowParams { target_faces: Some(10), normalize: true, ..Default::default() };
    let (pm, _, _) = solve(&exe, &m, &p, None).unwrap();
    let seen = obj_positions(&d.join("seen.obj"));
    let side = (0..3)
        .map(|k| {
            let lo = seen.iter().map(|q| q[k]).fold(f64::INFINITY, f64::min);
            let hi = seen.iter().map(|q| q[k]).fold(f64::NEG_INFINITY, f64::max);
            assert!(lo >= -0.5 - 1e-12 && hi <= 0.5 + 1e-12, "axis {k}: [{lo}, {hi}] not in the unit box");
            hi - lo
        })
        .fold(0.0, f64::max);
    assert!((side - 1.0).abs() < 1e-12, "longest side {side}");
    let b = BoxMap::of(&m);
    assert!((b.scale - 2000.0).abs() < 1e-9, "{b:?}");
    for (a, o) in pm.positions.iter().zip(&m.positions) {
        for k in 0..3 {
            assert!((a[k] - o[k]).abs() <= 1e-9 * b.scale, "{a:?} vs {o:?}");
        }
    }
}

#[test]
fn next_request_is_proportional_and_clamped() {
    assert_eq!(next_request(100, 80, 100), 125);
    assert_eq!(next_request(100, 125, 100), 80);
    assert_eq!(next_request(100, 1, 100), 400, "clamped to 4 x target");
    assert_eq!(next_request(100, 100_000, 100), 25, "clamped to target / 4");
}

#[test]
fn budget_retry_lands_within_tolerance_and_is_bounded() {
    let d = tmp("retry");
    let exe = strip_exe(&d);
    let m = icosphere(1.0, 1);
    // no retry: 80 of 100 (miss 20 %)
    let p0 = QuadriflowParams { target_faces: Some(100), ..Default::default() };
    let (pm, recs, _) = solve(&exe, &m, &p0, None).unwrap();
    assert_eq!((pm.faces.len(), recs.len()), (80, 1));
    // retry: request 125 -> 100 quads, stops there (2 solves, not 3)
    let p1 = QuadriflowParams { budget_retries: 2, ..p0.clone() };
    let (pm, recs, best) = solve(&exe, &m, &p1, None).unwrap();
    assert_eq!(pm.faces.len(), 100);
    assert_eq!(recs.iter().map(|r| r.requested).collect::<Vec<_>>(), vec![Some(100), Some(125)]);
    assert_eq!(best, 1);
    let argv = std::fs::read_to_string(d.join("argv.txt")).unwrap();
    assert_eq!(argv.lines().count(), 3, "1 + 2 solves logged: {argv}");
    // solve 0 misses (82 -> 65, 20.7 % > 5 %), solve 1 requests 103 -> 82 (0 % <= 5 %) and stops after 2 solves
    let p_hit = QuadriflowParams { target_faces: Some(82), budget_retries: 2, budget_tol: 0.05, ..Default::default() };
    let (pm_hit, recs_hit, best_hit) = solve(&exe, &m, &p_hit, None).unwrap();
    assert_eq!((pm_hit.faces.len(), recs_hit.len(), best_hit), (82, 2, 1));
    // when solve 0 already lands within budget_tol (80 vs target 100: miss 20 % <= 25 %), stops at 1 solve
    let p_wide = QuadriflowParams { target_faces: Some(100), budget_retries: 2, budget_tol: 0.25, ..Default::default() };
    let (pm_w, recs_w, best_w) = solve(&exe, &m, &p_wide, None).unwrap();
    assert_eq!((pm_w.faces.len(), recs_w.len(), best_w), (80, 1, 0), "within tol on solve 0 must not retry");
    // a tighter tolerance never exceeds 1 + budget_retries solves
    let p2 = QuadriflowParams { budget_tol: 0.001, target_faces: Some(97), budget_retries: 2, ..Default::default() };
    let (_, recs, _) = solve(&exe, &m, &p2, None).unwrap();
    assert!(recs.len() <= 3, "{recs:?}");
}

#[test]
fn failures_map_to_external_errors_and_timeouts_kill() {
    #[cfg(target_os = "linux")]
    if timeout::run_isolated() {
        return;
    }
    let d = tmp("fail");
    let m = icosphere(1.0, 1);
    let p = QuadriflowParams { target_faces: Some(10), ..Default::default() };
    let crash = script(&d, "qf_crash", "echo 'Initialize...'; exit 3");
    match solve_once(&crash, &m, Some(10), &p, None) {
        Err(Error::External { code: Some(3), msg, .. }) => assert!(msg.contains("clean.t210") && msg.contains("Initialize"), "{msg}"),
        r => panic!("want External(3), got {:?}", r.map(|x| x.1)),
    }
    // Non-zero exit AFTER writing a valid quad OBJ must still fail (kills ignored-exit-status mutant).
    let crash_wrote = script(
        &d,
        "qf_crash_wrote",
        r#"while [ $# -gt 0 ]; do [ "$1" = -o ] && printf 'v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nf 1 2 3 4\n' > "$2"; shift; done; exit 7"#,
    );
    assert!(matches!(solve_once(&crash_wrote, &m, Some(10), &p, None), Err(Error::External { code: Some(7), .. })));
    // Exits 0 without creating output.obj
    let no_file = script(&d, "qf_nofile", "exit 0");
    assert!(matches!(solve_once(&no_file, &m, Some(10), &p, None), Err(Error::External { .. })));
    // Exits 0 with empty output.obj (0 faces)
    let empty = script(&d, "qf_empty", r#"while [ $# -gt 0 ]; do [ "$1" = -o ] && : > "$2"; shift; done"#);
    assert!(matches!(solve_once(&empty, &m, Some(10), &p, None), Err(Error::External { .. })));
    // Truncated / garbage / non-finite / non-UTF8 OBJs
    for (name, cmd_write) in [
        ("qf_oob", r#"printf 'v 0 0 0\nf 1 2 3 4\n' > "$out""#),
        ("qf_trunc_v", r#"printf 'v 1.0 2.0\n' > "$out""#),
        ("qf_trunc_f", r#"printf 'v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2\n' > "$out""#),
        ("qf_nan", r#"printf 'v NaN 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nf 1 2 3 4\n' > "$out""#),
        ("qf_inf", r#"printf 'v inf 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nf 1 2 3 4\n' > "$out""#),
        ("qf_garb", r#"printf 'v 0 0 0\nf foo bar baz\n' > "$out""#),
        ("qf_bin", r#"printf '\377\376\000v 0 0 0\n' > "$out""#),
    ] {
        let s = script(&d, name, &format!(r#"out=""; while [ $# -gt 0 ]; do [ "$1" = -o ] && out="$2"; shift; done; {cmd_write}"#));
        assert!(matches!(solve_once(&s, &m, Some(10), &p, None), Err(Error::Invalid(_))), "accepted {name}");
    }
    // Huge sparse output OBJ (> MAX_OUTPUT_OBJ_BYTES = 512 MiB) refused without reading into memory
    let huge_len = MAX_OUTPUT_OBJ_BYTES + 1;
    let huge = script(
        &d,
        "qf_huge",
        &format!(r#"out=""; while [ $# -gt 0 ]; do [ "$1" = -o ] && out="$2"; shift; done; truncate -s {huge_len} "$out""#),
    );
    match solve_once(&huge, &m, Some(10), &p, None) {
        Err(Error::External { msg, .. }) => assert!(msg.contains("above the") && msg.contains("byte limit"), "{msg}"),
        r => panic!("want huge-file External error, got {:?}", r.map(|x| x.1)),
    }
    // Symlink planted at output.obj refused
    let sym = script(
        &d,
        "qf_sym",
        r#"out=""; while [ $# -gt 0 ]; do [ "$1" = -o ] && out="$2"; shift; done; ln -s /etc/hosts "$out""#,
    );
    assert!(matches!(solve_once(&sym, &m, Some(10), &p, None), Err(Error::External { .. })));
    // Solver that hangs (stub script that sleeps without exec)
    #[cfg(not(target_os = "linux"))]
    let hang = script(&d, "qf_hang", "sleep 30");
    #[cfg(target_os = "linux")]
    let hang = timeout::fixture(&d);
    #[cfg(target_os = "linux")]
    let control = timeout::control(&d);
    let t0 = std::time::Instant::now();
    let pt = QuadriflowParams { timeout_s: 1, ..p.clone() };
    let own = solve_once(&hang, &m, Some(10), &pt, None);
    #[cfg(target_os = "linux")]
    let own_killed = timeout::check(&d);
    let dl = std::time::Instant::now() + std::time::Duration::from_millis(300);
    let router = solve_once(&hang, &m, Some(10), &p, Some(dl));
    #[cfg(target_os = "linux")]
    let router_killed = timeout::check(&d);
    #[cfg(target_os = "linux")]
    {
        std::fs::write(d.join("release"), "").unwrap();
        control.join().unwrap();
        timeout::assert_empty();
    }
    assert!(matches!(own, Err(Error::External { .. })));
    assert!(matches!(router, Err(Error::Timeout { .. })));
    assert!(t0.elapsed().as_secs() < 10, "hung child was not killed");
    #[cfg(target_os = "linux")]
    assert!(own_killed && router_killed, "nested survivor: own_killed={own_killed}, router_killed={router_killed}");
}

#[test]
fn parallel_solves_use_unique_temp_dirs_and_clean_up() {
    let d = tmp("parallel");
    let sc_log = d.join("sc_dirs.txt");
    // Slow echo stub (~150 ms) logs its working directory (Scratch.0) so we can verify uniqueness and cleanup.
    let exe = script(
        &d,
        "qf_slow_echo",
        &format!(
            r#"pwd >> '{log}'
in=""; out=""
while [ $# -gt 0 ]; do case "$1" in -i) in="$2"; shift;; -o) out="$2"; shift;; esac; shift; done
sleep 0.15
grep '^v ' "$in" > "$out"
echo "f 1 2 3 4" >> "$out""#,
            log = sc_log.display()
        ),
    );
    let mut m1 = icosphere(1.0, 1);
    m1.positions[0] = [11.0, 22.0, 33.0];
    let mut m2 = icosphere(2.0, 1);
    m2.positions[0] = [44.0, 55.0, 66.0];
    let bar = std::sync::Arc::new(std::sync::Barrier::new(2));
    let (exe1, exe2) = (exe.clone(), exe.clone());
    let (b1, b2) = (bar.clone(), bar.clone());
    let (m1c, m2c) = (m1.clone(), m2.clone());
    let h1 = std::thread::spawn(move || {
        b1.wait();
        solve_once(&exe1, &m1c, Some(10), &QuadriflowParams::default(), None)
    });
    let h2 = std::thread::spawn(move || {
        b2.wait();
        solve_once(&exe2, &m2c, Some(10), &QuadriflowParams::default(), None)
    });
    let (pm1, _) = h1.join().unwrap().unwrap();
    let (pm2, _) = h2.join().unwrap().unwrap();
    assert_eq!(pm1.positions, m1.positions);
    assert_eq!(pm2.positions, m2.positions);
    let logged: Vec<PathBuf> = std::fs::read_to_string(&sc_log)
        .unwrap()
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(PathBuf::from)
        .collect();
    assert_eq!(logged.len(), 2, "expected 2 scratch dirs logged, got {logged:?}");
    assert_ne!(logged[0], logged[1], "parallel solves collided on the same scratch dir");
    let base = std::env::temp_dir().canonicalize().unwrap_or_else(|_| std::env::temp_dir());
    for sc in &logged {
        assert!(sc.starts_with(&base) || sc.starts_with(std::env::temp_dir()), "scratch dir {sc:?} not under TMPDIR");
        assert!(!sc.exists(), "leftover scratch dir was not removed on drop: {sc:?}");
    }
}

#[test]
fn params_are_validated() {
    let reg = Registry::builtin().try_with(&MODULES).unwrap();
    let md = reg.get("quad.quadriflow").unwrap();
    md.parse_params(&md.default_params()).unwrap();
    for bad in [
        json!({"target_faces": 10, "target_tris": 20}),
        json!({"target_faces": 0}),
        json!({"budget_retries": 3, "target_faces": 10}),
        json!({"budget_retries": 1}),
        json!({"budget_tol": 0.0}),
        json!({"timeout_s": 0}),
        json!({"nope": 1}),
    ] {
        assert!(md.parse_params(&bad).is_err(), "accepted {bad}");
    }
}

/// Router + writer + executable discovery in one test (serialised with `ENV_LOCK`).
#[test]
fn router_runs_module_and_writer_writes_quad_dir() {
    let _g = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let d = tmp("router");
    let exe = strip_exe(&d);
    let reg = Registry::builtin().try_with(&MODULES).unwrap().try_with_io(&[], &WRITERS).unwrap();
    let rec = parse_recipe_str(
        r#"{"recipe":1,"id":"qf","budget":{"tris":200},"steps":[
            {"do":"run","id":"qf","module":"quad.quadriflow","params":{"target_tris":"$budget.tris","seed":1,"budget_retries":2}},
            {"do":"save","id":"out","path":"quad","what":"artefact:quadriflow_dir","writer":"quad.quadriflow_dir"}]}"#,
    )
    .unwrap();
    let plan = plan_recipe(&rec, &reg).unwrap();
    let out = d.join("out");
    let mut a = Asset::from_mesh(icosphere(1.0, 2), Provenance::Synthetic);
    // 1. Missing executable path
    std::env::set_var(ENV_BIN, d.join("missing"));
    let e = execute(&plan, &mut a, &reg, ExecOpts { out_dir: Some(&out), ..ExecOpts::default() }).err().unwrap();
    assert!(e.to_string().contains("is not a file"), "{e}");
    assert!(!out.exists(), "failed run must not create out_dir");
    // 2. Directory path
    std::env::set_var(ENV_BIN, &d);
    let e = find_executable().err().unwrap();
    assert!(e.to_string().contains("is not a file"), "{e}");
    // 3. Non-executable file
    let non_exec = d.join("not_exec");
    std::fs::write(&non_exec, "#!/bin/sh\nexit 0\n").unwrap();
    std::fs::set_permissions(&non_exec, std::fs::Permissions::from_mode(0o644)).unwrap();
    std::env::set_var(ENV_BIN, &non_exec);
    let e = find_executable().err().unwrap();
    assert!(e.to_string().contains("is not executable"), "{e}");
    // 4. Unset ENV_BIN and empty PATH
    let e = find_executable_with(None, Some(d.join("empty_path_dir").into_os_string())).err().unwrap();
    assert!(e.to_string().contains("no QuadriFlow executable"), "{e}");
    // 5. PATH lookup skips non-executable file in first dir and picks executable in second dir
    let (p1, p2) = (d.join("path1"), d.join("path2"));
    std::fs::create_dir_all(&p1).unwrap();
    std::fs::create_dir_all(&p2).unwrap();
    std::fs::write(p1.join("quadriflow"), "not exec").unwrap();
    std::fs::set_permissions(p1.join("quadriflow"), std::fs::Permissions::from_mode(0o644)).unwrap();
    let p2_qf = script(&p2, "quadriflow", "exit 0");
    assert_eq!(find_executable_with(None, Some(std::env::join_paths([&p1, &p2]).unwrap())).unwrap(), p2_qf);
    // 6. Valid run through router + writer
    std::env::set_var(ENV_BIN, &exe);
    let mut a = Asset::from_mesh(icosphere(1.0, 2), Provenance::Synthetic);
    let s = execute(&plan, &mut a, &reg, ExecOpts { out_dir: Some(&out), ..ExecOpts::default() }).unwrap();
    std::env::remove_var(ENV_BIN);
    let r = s.steps[0].report.as_ref().unwrap();
    assert_eq!((r.faces_out, r.counts["solves"], r.counts["budget_hit"]), (100, 2, 1), "{r:?}");
    let q = out.join("quad");
    let pm = read_poly_obj(&std::fs::read_to_string(q.join("lod0_quads_v01.obj")).unwrap(), None).unwrap();
    assert_eq!(pm.faces.len(), 100);
    assert!(q.join("lod0_v01.glb").is_file());
    let rep: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(q.join("quadriflow_report.json")).unwrap()).unwrap();
    assert_eq!(rep["report"]["solves"].as_array().unwrap().len(), 2);
    assert_eq!(rep["report"]["params"]["seed"], 1);
}

/// recipes/gallery/quad_quadriflow.json plans against a registry with this crate's module and writer, and its
/// params are the opt-in extras (budget.tris / 2 quads, unit box, 2 retries).
#[test]
fn gallery_recipe_plans() {
    let p = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../recipes/gallery/quad_quadriflow.json");
    let rec = parse_recipe_str(&std::fs::read_to_string(&p).unwrap()).unwrap();
    let reg = Registry::builtin().try_with(&MODULES).unwrap().try_with_io(&[], &WRITERS).unwrap();
    plan_recipe(&rec, &reg).unwrap();
    let v: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&p).unwrap()).unwrap();
    let qp = &v["steps"][1]["params"];
    assert_eq!((qp["normalize"].as_bool(), qp["budget_retries"].as_u64()), (Some(true), Some(2)));
    assert!(plan_recipe(&rec, &Registry::builtin()).is_err(), "without the crate the recipe must not plan");
}

/// FYM-T44 (red first): a held write fd makes `exec` fail with ETXTBSY; a concurrent test thread that writes a stub
/// script while another thread forks leaves such an fd in the forked child for a moment (the load-sensitive failure
/// `spawn: Text file busy`). `solve_once` retries that transient error a bounded number of times.
#[test]
fn spawn_retries_a_transient_text_file_busy() {
    use std::io::Write as _;
    let d = tmp("etxtbsy");
    let exe = echo_exe(&d);
    // keep a write fd open on the stub for ~150 ms, as a forked child of another thread would
    let holder = std::fs::OpenOptions::new().append(true).open(&exe).unwrap();
    let h = std::thread::spawn(move || {
        let mut holder = holder;
        holder.write_all(b"\n").unwrap();
        std::thread::sleep(std::time::Duration::from_millis(150));
    });
    let p = QuadriflowParams { target_faces: Some(10), ..Default::default() };
    let r = solve_once(&exe, &mesh(), Some(10), &p, None);
    h.join().unwrap();
    r.expect("ETXTBSY is transient and must be retried");
}

/// FYM-T44 (red first): tests share one process environment; a test that rewrites `PATH` leaves every concurrently
/// running stub script without `cp` / `grep` (`0 vertices`). `find_executable_with` takes the values as arguments.
#[test]
fn no_test_rewrites_the_process_path() {
    let src = include_str!("module.rs");
    let needle = ["set_var(\"", "PATH\""].concat();
    let own = src.matches(needle.as_str()).count();
    assert_eq!(own, 0, "a test rewrites the process PATH (use find_executable_with)");
}
