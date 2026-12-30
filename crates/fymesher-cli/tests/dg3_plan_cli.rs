//! FYM-DG3: `fymesher diagnose`'s plan must not destroy and must not name a step that does nothing. Every emitted
//! step is RUN on a fixture of each class (chained: step k reads step k-1's output) and the output is diagnosed again:
//! the findings the step says it addresses must get fewer, and a deliberate inner part must still be there.

use serde_json::Value;
use std::path::{Path, PathBuf};
use std::process::Command;

type M = (Vec<[f64; 3]>, Vec<[u32; 3]>);

fn dir(name: &str) -> PathBuf {
    let d = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("dg3_cli").join(name);
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn sphere(c: [f64; 3], r: f64, stacks: usize, slices: usize) -> M {
    let mut p = vec![[c[0], c[1], c[2] + r]];
    for i in 1..stacks {
        let th = std::f64::consts::PI * i as f64 / stacks as f64;
        for j in 0..slices {
            let ph = 2.0 * std::f64::consts::PI * j as f64 / slices as f64;
            p.push([c[0] + r * th.sin() * ph.cos(), c[1] + r * th.sin() * ph.sin(), c[2] + r * th.cos()]);
        }
    }
    p.push([c[0], c[1], c[2] - r]);
    let s = (p.len() - 1) as u32;
    let ring = |i: usize, j: usize| (1 + (i - 1) * slices + j % slices) as u32;
    let mut t = Vec::new();
    for j in 0..slices {
        t.push([0, ring(1, j), ring(1, j + 1)]);
    }
    for i in 1..stacks - 1 {
        for j in 0..slices {
            t.push([ring(i, j), ring(i + 1, j), ring(i + 1, j + 1)]);
            t.push([ring(i, j), ring(i + 1, j + 1), ring(i, j + 1)]);
        }
    }
    for j in 0..slices {
        t.push([ring(stacks - 1, j), s, ring(stacks - 1, j + 1)]);
    }
    (p, t)
}

fn box_at(lo: [f64; 3], hi: [f64; 3]) -> M {
    let v = [[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.], [0., 0., 1.], [1., 0., 1.], [1., 1., 1.], [0., 1., 1.]];
    let f = [[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5], [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]];
    (v.iter().map(|q| [0, 1, 2].map(|k| lo[k] + q[k] * (hi[k] - lo[k]))).collect(), f.to_vec())
}

fn flip(mut m: M) -> M {
    for t in &mut m.1 {
        t.swap(1, 2);
    }
    m
}

fn join(a: &M, b: &M) -> M {
    let off = a.0.len() as u32;
    let mut m = a.clone();
    m.0.extend(&b.0);
    m.1.extend(b.1.iter().map(|t| t.map(|v| v + off)));
    m
}

/// A closed thin-walled bowl of ONE component: outer hemisphere r_out, inner hemisphere r_in, rim ring; every face
/// wound so its normal points out of the wall (a generated bowl's geometry: layers reads it as a self offset shell).
fn bowl(r_out: f64, r_in: f64, stacks: usize, slices: usize) -> M {
    let mut p: Vec<[f64; 3]> = Vec::new();
    let ring_of = |r: f64, p: &mut Vec<[f64; 3]>| -> (Vec<Vec<u32>>, u32) {
        let mut rings = Vec::new();
        for i in 0..stacks {
            let th = std::f64::consts::FRAC_PI_2 + std::f64::consts::FRAC_PI_2 * i as f64 / stacks as f64;
            let mut ring = Vec::new();
            for j in 0..slices {
                let ph = 2.0 * std::f64::consts::PI * j as f64 / slices as f64;
                p.push([r * th.sin() * ph.cos(), r * th.sin() * ph.sin(), r * th.cos()]);
                ring.push((p.len() - 1) as u32);
            }
            rings.push(ring);
        }
        p.push([0.0, 0.0, -r]);
        (rings, (p.len() - 1) as u32)
    };
    let (ro, po) = ring_of(r_out, &mut p);
    let (ri, pi) = ring_of(r_in, &mut p);
    let mut t: Vec<([u32; 3], u8)> = Vec::new(); // (face, 0 = outer, 1 = inner, 2 = rim)
    for (rings, pole, kind) in [(&ro, po, 0u8), (&ri, pi, 1u8)] {
        for i in 0..stacks - 1 {
            for j in 0..slices {
                let (a, b, c, d) = (rings[i][j], rings[i][(j + 1) % slices], rings[i + 1][j], rings[i + 1][(j + 1) % slices]);
                t.push(([a, c, d], kind));
                t.push(([a, d, b], kind));
            }
        }
        for j in 0..slices {
            t.push(([rings[stacks - 1][j], pole, rings[stacks - 1][(j + 1) % slices]], kind));
        }
    }
    for j in 0..slices {
        let (a, b, c, d) = (ro[0][j], ro[0][(j + 1) % slices], ri[0][j], ri[0][(j + 1) % slices]);
        t.push(([a, b, d], 2));
        t.push(([a, d, c], 2));
    }
    let tris = t
        .into_iter()
        .map(|(f, kind)| {
            let (a, b, c) = (p[f[0] as usize], p[f[1] as usize], p[f[2] as usize]);
            let u = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
            let v = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
            let n = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
            let g = [(a[0] + b[0] + c[0]) / 3.0, (a[1] + b[1] + c[1]) / 3.0, (a[2] + b[2] + c[2]) / 3.0];
            let want = match kind {
                0 => g,
                1 => [-g[0], -g[1], -g[2]],
                _ => [0.0, 0.0, 1.0],
            };
            if n[0] * want[0] + n[1] * want[1] + n[2] * want[2] < 0.0 {
                [f[0], f[2], f[1]]
            } else {
                f
            }
        })
        .collect();
    (p, tris)
}

fn write_obj(d: &Path, name: &str, m: &M) -> PathBuf {
    let p = d.join(name);
    let mut s = String::new();
    for q in &m.0 {
        s += &format!("v {} {} {}\n", q[0], q[1], q[2]);
    }
    for t in &m.1 {
        s += &format!("f {} {} {}\n", t[0] + 1, t[1] + 1, t[2] + 1);
    }
    std::fs::write(&p, s).unwrap();
    p
}

fn shell_words(s: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let (mut quoted, mut any) = (false, false);
    for ch in s.chars() {
        match ch {
            '\'' => {
                quoted = !quoted;
                any = true;
            }
            ' ' if !quoted => {
                if any {
                    out.push(std::mem::take(&mut cur));
                    any = false;
                }
            }
            _ => {
                cur.push(ch);
                any = true;
            }
        }
    }
    if any {
        out.push(cur);
    }
    out
}

fn diagnose(input: &Path) -> Value {
    let o = Command::new(env!("CARGO_BIN_EXE_fymesher")).arg("diagnose").arg(input).output().unwrap();
    assert_eq!(o.status.code(), Some(0), "diagnose {}: {}", input.display(), String::from_utf8_lossy(&o.stderr));
    serde_json::from_slice(&o.stdout).unwrap()
}

fn count(r: &Value, finding: &str) -> u64 {
    r["verdict"]["findings"].as_array().unwrap().iter().find(|f| f["finding"] == finding).map(|f| f["count"].as_u64().unwrap()).unwrap_or(0)
}

/// Run `command` (`<in>` = input) in `d`; return the mesh it wrote (the `-o` file, or the one .glb in the `-o` dir).
fn run_step(command: &str, input: &Path, d: &Path) -> PathBuf {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let words = shell_words(command);
    assert_eq!(words[0], "fymesher");
    let args: Vec<String> = words[1..]
        .iter()
        .map(|w| match w.as_str() {
            "<in>" => input.display().to_string(),
            w if w.starts_with("recipes/") => root.join(w).display().to_string(),
            w => w.to_string(),
        })
        .collect();
    let o = Command::new(env!("CARGO_BIN_EXE_fymesher")).args(&args).current_dir(d).output().unwrap();
    assert!(matches!(o.status.code(), Some(0) | Some(3)), "`{command}` exited {:?}: {}", o.status.code(), String::from_utf8_lossy(&o.stderr));
    let out = d.join(&words[words.iter().position(|w| w == "-o").unwrap() + 1]);
    if out.extension().is_some_and(|e| e == "glb") {
        return out;
    }
    let glbs: Vec<PathBuf> = std::fs::read_dir(&out).unwrap().map(|e| e.unwrap().path()).filter(|p| p.extension().is_some_and(|e| e == "glb")).collect();
    assert_eq!(glbs.len(), 1, "{command}: {glbs:?}");
    glbs[0].clone()
}

/// Every step of the plan, chained; each must lower the summed count of the findings it addresses, and must keep the
/// input's deliberate inner parts. Returns the input report.
fn check_plan(name: &str, m: &M) -> Value {
    let d = dir(name);
    let input = write_obj(&d, "in.obj", m);
    let r0 = diagnose(&input);
    let inner0 = r0["route_signals"]["inner_parts"].as_u64().unwrap();
    let mut cur = input;
    let mut r = r0.clone();
    for (k, st) in r0["verdict"]["plan"].as_array().unwrap().iter().enumerate() {
        let cmd = st["command"].as_str().unwrap();
        let addr: Vec<&str> = st["addresses"].as_array().unwrap().iter().map(|x| x.as_str().unwrap()).collect();
        let before: u64 = addr.iter().map(|a| count(&r, a)).sum();
        let sd = d.join(format!("step{}", k + 1));
        std::fs::create_dir_all(&sd).unwrap();
        let out = run_step(cmd, &cur, &sd);
        let r2 = diagnose(&out);
        let after: u64 = addr.iter().map(|a| count(&r2, a)).sum();
        assert!(after < before, "{name}: step {} `{cmd}` changes nothing it addresses ({addr:?}: {before} -> {after})", k + 1);
        let inner = r2["route_signals"]["inner_parts"].as_u64().unwrap();
        assert!(inner >= inner0, "{name}: step {} `{cmd}` destroys deliberate inner parts ({inner0} -> {inner})", k + 1);
        cur = out;
        r = r2;
    }
    r0
}

fn rules(r: &Value) -> Vec<String> {
    r["verdict"]["plan"].as_array().unwrap().iter().map(|s| s["rule"].as_str().unwrap().to_string()).collect()
}

fn lamp(hole: bool, dup: bool) -> M {
    let mut shade = sphere([0.0; 3], 1.0, 24, 48);
    if hole {
        shade.1.remove(3);
    }
    if dup {
        let t = shade.1[300];
        shade.1.push(t);
    }
    join(&shade, &sphere([0.0, 0.0, -0.3], 0.3, 12, 24))
}

#[test]
fn dg3_plan_steps_change_their_findings_open_lamp_keeps_its_bulb() {
    let r = check_plan("lamp_open", &lamp(true, false));
    assert_eq!(r["route_signals"]["inner_parts"], 1);
    let st = &r["verdict"]["plan"][0];
    assert_eq!(st["rule"], "few_open_loops", "{}", r["verdict"]["plan"]);
    // FYM-K1 (changed on purpose): clean keeps inner parts by default, so the plain command is the keeping form
    assert_eq!(st["command"], "fymesher clean <in> -o clean.glb", "{st}");
    assert!(st["caution"].as_str().unwrap().contains("1 deliberate inner part(s)"), "{st}");
}

#[test]
fn dg3_plan_steps_change_their_findings_closed_noisy_lamp_keeps_its_bulb() {
    let r = check_plan("lamp_closed_noisy", &lamp(false, true));
    let st = &r["verdict"]["plan"][0];
    assert_eq!(st["rule"], "closed_but_noisy", "{}", r["verdict"]["plan"]);
    // FYM-K1 (changed on purpose): the plain command keeps the bulb by default
    assert_eq!(st["command"], "fymesher clean <in> -o clean.glb", "{st}");
}

#[test]
fn dg3_plan_steps_change_their_findings_two_component_double_shell() {
    let m = join(&sphere([0.0; 3], 1.0, 24, 48), &flip(sphere([0.0; 3], 0.997, 24, 48)));
    let r = check_plan("pair_double_shell", &m);
    assert_eq!(rules(&r)[0], "generated_double_shell", "{}", r["verdict"]["plan"]);
    assert!(r["verdict"]["plan"][0]["caution"].is_null());
}

#[test]
fn dg3_one_component_double_shell_names_no_step_that_does_nothing() {
    let r = check_plan("thin_bowl", &bowl(1.0, 0.98, 12, 48));
    assert_eq!(r["components"]["count"], 1);
    assert!(count(&r, "double_shell_layers") >= 1, "{}", r["layers"]);
    assert!(!rules(&r).iter().any(|x| x == "generated_double_shell"), "{}", r["verdict"]["plan"]);
    let un = r["verdict"]["unaddressed"].as_array().unwrap();
    let ds = un.iter().find(|u| u["finding"] == "double_shell_layers").expect("double_shell_layers is unaddressed");
    assert!(ds["reason"].as_str().unwrap().contains("ONE component"), "{ds}");
}

#[test]
fn dg3_plan_closed_one_body_scan_closes_in_the_same_step() {
    let mut m = box_at([0.; 3], [1.; 3]);
    m.1.push([0, 2, 1]); // duplicate face: non-manifold edges, no boundary
    let r = check_plan("closed_one_body", &m);
    let st = &r["verdict"]["plan"][0];
    assert_eq!(st["rule"], "closed_one_body_noisy", "{}", r["verdict"]["plan"]);
    assert!(st["command"].as_str().unwrap().contains("\"close\": \"outer\""), "{st}");
}

#[test]
fn dg3_plan_closed_multi_part_noisy_is_plain_clean() {
    let mut a = box_at([0.; 3], [1.; 3]);
    a.1.push([0, 2, 1]);
    let r = check_plan("closed_two_parts", &join(&a, &box_at([2.0, 0.0, 0.0], [3.0, 1.0, 1.0])));
    let st = &r["verdict"]["plan"][0];
    assert_eq!(st["rule"], "closed_but_noisy", "{}", r["verdict"]["plan"]);
    assert_eq!(st["command"], "fymesher clean <in> -o clean.glb");
}

#[test]
fn dg3_voxel_error_prints_the_cell_as_one_number() {
    let d = dir("voxel_sheet");
    let sheet: M = (vec![[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.]], vec![[0, 1, 2], [0, 2, 3]]);
    let input = write_obj(&d, "sheet.obj", &sheet);
    let o = Command::new(env!("CARGO_BIN_EXE_fymesher")).args(["voxel".as_ref(), input.as_os_str(), "-o".as_ref(), d.join("x.glb").as_os_str(), "--faces".as_ref(), "1000".as_ref()]).output().unwrap();
    assert_eq!(o.status.code(), Some(2));
    let err = String::from_utf8_lossy(&o.stderr).to_string();
    let i = err.find("at cell ").expect("cell in the message") + "at cell ".len();
    let tok: String = err[i..].chars().take_while(|c| !c.is_whitespace()).collect();
    assert!(tok.parse::<f64>().is_ok_and(|x| x > 0.0), "cell token '{tok}' is not one number: {err}");
}

#[test]
fn k1v_clean_cli_refuses_contradicting_and_unknown_inner_parts_with_exit_2() {
    let d = dir("k1v_clean_bad_params");
    let input = write_obj(&d, "box.obj", &box_at([0.; 3], [1.; 3]));
    let out = d.join("out.glb");
    for bad in [
        "{\"inner_parts\":\"drop\",\"keep_inner_parts\":true}",
        "{\"inner_parts\":\"keep\",\"keep_inner_parts\":false}",
        "{\"inner_parts\":\"remove\"}",
    ] {
        let o = Command::new(env!("CARGO_BIN_EXE_fymesher"))
            .args(["clean".as_ref(), input.as_os_str(), "-o".as_ref(), out.as_os_str(), "--params".as_ref(), bad.as_ref()])
            .output()
            .unwrap();
        assert_eq!(o.status.code(), Some(2), "clean --params '{bad}' must exit 2: {}", String::from_utf8_lossy(&o.stderr));
        assert!(!out.exists(), "refused clean must write no output file");
    }
    let o_run = Command::new(env!("CARGO_BIN_EXE_fymesher"))
        .args([
            "run".as_ref(),
            "builtin:clean".as_ref(),
            input.as_os_str(),
            "-o".as_ref(),
            d.join("run_out").as_os_str(),
            "--set".as_ref(),
            "clean.inner_parts=keep".as_ref(),
            "--set".as_ref(),
            "clean.keep_inner_parts=false".as_ref(),
        ])
        .output()
        .unwrap();
    assert_eq!(
        o_run.status.code(),
        Some(2),
        "run builtin:clean with contradicting --set must exit 2: {}",
        String::from_utf8_lossy(&o_run.stderr)
    );
}
