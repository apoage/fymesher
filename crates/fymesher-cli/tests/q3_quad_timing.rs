//! FYM-Q3 step 1: per-step wall seconds in `run.json` for every recipe step, and the opt-in `quad.timing` block
//! (per ladder rung position / integer / extraction, cleanup, per LOD reduce / refit / untangle / walk). Timing never
//! changes the output meshes, and without `timing` the quad report has no `timing` key.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use serde_json::Value;

fn test_dir(tag: &str) -> PathBuf {
    let t = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
    let d = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("q3_{tag}_{}_{t}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn run_cli(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_fymesher")).args(args).output().unwrap()
}

/// Closed UV sphere: `2 * nu * (nv - 1)` faces.
fn uv_sphere_obj(nu: usize, nv: usize) -> String {
    use std::f64::consts::PI;
    let mut s = String::from("v 0 0 1\n");
    for j in 1..nv {
        let th = PI * j as f64 / nv as f64;
        for i in 0..nu {
            let ph = 2.0 * PI * i as f64 / nu as f64;
            s.push_str(&format!("v {} {} {}\n", th.sin() * ph.cos(), th.sin() * ph.sin(), th.cos()));
        }
    }
    s.push_str("v 0 0 -1\n");
    let r = |j: usize, i: usize| 2 + (j - 1) * nu + (i % nu);
    let bot = 2 + (nv - 1) * nu;
    for i in 0..nu {
        s.push_str(&format!("f 1 {} {}\n", r(1, i), r(1, i + 1)));
    }
    for j in 1..nv - 1 {
        for i in 0..nu {
            let (a, b, c, d) = (r(j, i), r(j + 1, i), r(j + 1, i + 1), r(j, i + 1));
            s.push_str(&format!("f {a} {b} {c}\nf {a} {c} {d}\n"));
        }
    }
    for i in 0..nu {
        s.push_str(&format!("f {bot} {} {}\n", r(nv - 1, i + 1), r(nv - 1, i)));
    }
    s
}

fn recipe(timing: bool, flow: bool) -> String {
    let mut params = serde_json::json!({"budgets": [300, 120], "scale_ladder": [1.0, 0.9]});
    if timing {
        params["timing"] = Value::Bool(true);
    }
    if flow {
        params["integer_solver"] = Value::String("flow".into());
    }
    serde_json::json!({"recipe": 1, "id": "q3t", "steps": [
        {"do": "run", "id": "q", "module": "quad.route_a", "params": params},
        {"do": "save", "path": "q", "what": "artefact:quad_lod_dir", "writer": "quad.lod_dir"}
    ]})
    .to_string()
}

fn run_recipe(d: &Path, tag: &str, timing: bool, flow: bool) -> (PathBuf, Value) {
    let rp = d.join(format!("{tag}.json"));
    std::fs::write(&rp, recipe(timing, flow)).unwrap();
    let out = d.join(tag);
    let o = run_cli(&["run", rp.to_str().unwrap(), d.join("s.obj").to_str().unwrap(), "-o", out.to_str().unwrap()]);
    assert!(o.status.success(), "{tag}: {}", String::from_utf8_lossy(&o.stderr));
    let rj: Value = serde_json::from_slice(&std::fs::read(out.join("run.json")).unwrap()).unwrap();
    (out, rj)
}

fn quad_report(rj: &Value) -> &Value {
    let st = rj["steps"].as_array().unwrap().iter().find(|s| s["step"] == "q").unwrap();
    &st["report"]["detail"]["report"]
}

#[test]
fn q3_run_json_every_step_has_seconds_and_quad_timing_is_opt_in_and_byte_neutral() {
    let d = test_dir("timing");
    std::fs::write(d.join("s.obj"), uv_sphere_obj(24, 14)).unwrap();
    for flow in [false, true] {
        let (o_off, rj_off) = run_recipe(&d, &format!("off_{flow}"), false, flow);
        let (o_on, rj_on) = run_recipe(&d, &format!("on_{flow}"), true, flow);
        // every step of run.json (run AND save) carries its wall seconds
        for rj in [&rj_off, &rj_on] {
            let steps = rj["steps"].as_array().unwrap();
            assert_eq!(steps.len(), 2);
            for s in steps {
                let sec = s["seconds"].as_f64().unwrap_or_else(|| panic!("step {} has no seconds: {s}", s["step"]));
                assert!(sec.is_finite() && sec > 0.0 && sec < 60.0, "step {} seconds={sec}", s["step"]);
            }
        }
        // default: no timing key in the quad report
        assert!(quad_report(&rj_off).get("timing").is_none(), "timing must be opt-in");
        let t = &quad_report(&rj_on)["timing"];
        assert!(t.is_object(), "quad.timing=true must add report.timing: {}", quad_report(&rj_on));
        let rungs = t["rungs"].as_array().unwrap();
        assert_eq!(rungs.len(), 2, "one entry per ladder rung");
        for r in rungs {
            let tot = r["total"].as_f64().unwrap();
            let parts = ["position", "integer", "extraction", "other"].iter().map(|k| r[*k].as_f64().unwrap()).sum::<f64>();
            assert!(tot > 0.0 && parts <= tot * 1.0001 + 1e-6 && parts >= tot * 0.999 - 1e-6, "rung parts {parts} vs total {tot}");
        }
        let lods = t["lods"].as_array().unwrap();
        assert_eq!(lods.len(), 2, "one entry per LOD");
        for l in lods {
            let tot = l["total"].as_f64().unwrap();
            let parts = ["reduce", "refit", "untangle_repair", "walk", "report"].iter().map(|k| l[*k].as_f64().unwrap()).sum::<f64>();
            assert!(parts <= tot * 1.0001 + 1e-6, "lod parts {parts} > total {tot}");
        }
        let total = t["total"].as_f64().unwrap();
        let ladder = t["ladder"].as_f64().unwrap();
        assert!(ladder <= total && total > 0.0);
        // the output meshes are byte-identical with and without timing
        for f in ["lod0_quads_v01.obj", "lod1_quads_v01.obj", "lod0_v01.glb", "lod1_v01.glb", "work_v01.glb"] {
            let a = std::fs::read(o_off.join("q").join(f)).unwrap();
            let b = std::fs::read(o_on.join("q").join(f)).unwrap();
            assert!(a == b, "flow={flow}: {f} differs with timing on");
        }
    }
}

#[test]
fn q3_timing_key_is_validated_as_bool() {
    let d = test_dir("timing_bad");
    std::fs::write(d.join("s.obj"), uv_sphere_obj(12, 8)).unwrap();
    let rp = d.join("bad.json");
    std::fs::write(
        &rp,
        r#"{"recipe":1,"id":"b","steps":[{"do":"run","id":"q","module":"quad.route_a","params":{"budgets":[100],"timing":"yes"}}]}"#,
    )
    .unwrap();
    let o = run_cli(&["run", rp.to_str().unwrap(), d.join("s.obj").to_str().unwrap(), "-o", d.join("o").to_str().unwrap()]);
    assert_eq!(o.status.code(), Some(2), "{}", String::from_utf8_lossy(&o.stderr));
}

#[test]
fn q3_pole_ops_never_raise_irregularity_and_report_stages() {
    let d = test_dir("pole_ops");
    std::fs::write(d.join("s.obj"), uv_sphere_obj(40, 22)).unwrap();
    for flow in [false, true] {
        let mk = |ops: bool| {
            let mut params = serde_json::json!({"budgets": [600], "timing": true});
            if ops {
                params["pole_ops"] = Value::Bool(true);
            }
            if flow {
                params["integer_solver"] = Value::String("flow".into());
            }
            serde_json::json!({"recipe": 1, "id": "q3p", "steps": [
                {"do": "run", "id": "q", "module": "quad.route_a", "params": params},
                {"do": "save", "path": "q", "what": "artefact:quad_lod_dir", "writer": "quad.lod_dir"}
            ]})
            .to_string()
        };
        let mut irr = Vec::new();
        for ops in [false, true] {
            let tag = format!("p_{flow}_{ops}");
            let rp = d.join(format!("{tag}.json"));
            std::fs::write(&rp, mk(ops)).unwrap();
            let out = d.join(&tag);
            let o = run_cli(&["run", rp.to_str().unwrap(), d.join("s.obj").to_str().unwrap(), "-o", out.to_str().unwrap()]);
            assert!(o.status.success(), "{tag}: {}", String::from_utf8_lossy(&o.stderr));
            let rj: Value = serde_json::from_slice(&std::fs::read(out.join("run.json")).unwrap()).unwrap();
            let rep = quad_report(&rj);
            let l0 = &rep["lods"][0];
            assert_eq!(l0["check"]["boundary_edges"], 0, "{tag}");
            assert_eq!(l0["check"]["nonmanifold_edges"], 0, "{tag}");
            let stages: Vec<String> = rep["timing"]["stages"].as_array().unwrap().iter().map(|s| s["stage"].as_str().unwrap().to_string()).collect();
            for want in ["extract", "cleanup", "lod0_reduce", "lod0_final"] {
                assert!(stages.iter().any(|s| s == want), "{tag}: stage {want} missing in {stages:?}");
            }
            if flow {
                assert!(stages.iter().any(|s| s == "D_valence"), "{tag}: flow stages {stages:?}");
            }
            assert_eq!(rep["extraction"].get("pole_ops").is_some(), ops, "{tag}: pole_ops stats only when on");
            if ops {
                let po = &rep["extraction"]["pole_ops"];
                assert!(po["energy_after"].as_u64().unwrap() <= po["energy_before"].as_u64().unwrap(), "{tag}: {po}");
            }
            irr.push(l0["irregular_share"].as_f64().unwrap());
        }
        assert!(irr[1] <= irr[0] + 0.02, "flow={flow}: pole_ops raised the irregular share {} -> {}", irr[0], irr[1]);
    }
}

#[test]
fn q3_ladder_closest_picks_the_rung_nearest_the_budget() {
    let d = test_dir("ladder_closest");
    std::fs::write(d.join("s.obj"), uv_sphere_obj(40, 22)).unwrap();
    let rec = serde_json::json!({"recipe": 1, "id": "q3l", "steps": [
        {"do": "run", "id": "q", "module": "quad.route_a",
         "params": {"budgets": [600], "ladder_closest": true, "scale_ladder": [1.3, 1.0, 0.8, 0.6]}}
    ]})
    .to_string();
    let rp = d.join("l.json");
    std::fs::write(&rp, rec).unwrap();
    let out = d.join("o");
    let o = run_cli(&["run", rp.to_str().unwrap(), d.join("s.obj").to_str().unwrap(), "-o", out.to_str().unwrap()]);
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    let rj: Value = serde_json::from_slice(&std::fs::read(out.join("run.json")).unwrap()).unwrap();
    let rep = quad_report(&rj);
    let b = 600.0;
    let cost = |t: f64| if t >= b { 3.0 * (t - b) / b } else { (b - t) / b };
    let rungs: Vec<f64> = rep["scale_search"].as_array().unwrap().iter().map(|r| r[1].as_f64().unwrap()).collect();
    assert_eq!(rungs.len(), 4);
    let mut best = rungs[0];
    for &t in &rungs[1..] {
        if cost(t) < cost(best) {
            best = t;
        }
    }
    assert_eq!(rep["extract_check"]["tri_count"].as_f64().unwrap(), best, "rungs {rungs:?}");
}
