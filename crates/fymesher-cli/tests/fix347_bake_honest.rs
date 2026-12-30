//! FYM-FIX347: `fymesher bake` reports the share no cage ray reached (`ray_miss_pct`, as scripts/bake/bake.py) next to
//! `fallback_pct`, and `low_baked.glb` takes `doubleSided` from the high materials (`--double-sided auto|on|off`).

use std::path::{Path, PathBuf};
use std::process::Command;

use serde_json::{json, Value};

fn test_dir(tag: &str) -> PathBuf {
    let d = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("fix347_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// The report of a successful `fymesher bake` into `out`.
fn bake(high: &Path, low: &Path, out: &Path, extra: &[&str]) -> Value {
    let o = Command::new(env!("CARGO_BIN_EXE_fymesher"))
        .args(["bake", "--size", "64", "--backend", "cpu", "--high"])
        .arg(high)
        .arg("--low")
        .arg(low)
        .arg("-o")
        .arg(out)
        .args(extra)
        .output()
        .unwrap();
    assert!(o.status.success(), "bake failed: {}", String::from_utf8_lossy(&o.stderr));
    serde_json::from_slice(&o.stdout).expect("JSON on stdout")
}

/// One OBJ quad `[x0, x1] x [0, 1]` at z = 0 whose UVs cover `[u0, u0 + 1] x [0, 1]`.
fn quad_obj(path: &Path, x0: f64, x1: f64) {
    let s = format!(
        "v {x0} 0 0\nv {x1} 0 0\nv {x1} 1 0\nv {x0} 1 0\nvt 0 0\nvt 1 0\nvt 1 1\nvt 0 1\nf 1/1 2/2 3/3\nf 1/1 3/3 4/4\n"
    );
    std::fs::write(path, s).unwrap();
}

const MAPS: &str = "normal,height,color,position,id,ao,bent_normal,thickness,curvature,metalrough,emission";

fn assert_close(v: &Value, want: f64, what: &str) {
    let got = v.as_f64().unwrap_or_else(|| panic!("{what}: not a number: {v}"));
    assert!((got - want).abs() < 2.0, "{what}: {got}, expected about {want}");
}

#[test]
fn low_surface_beyond_the_cage_is_missed_and_filled_by_fallback() {
    let tmp = test_dir("half");
    let (high, low) = (tmp.join("high.obj"), tmp.join("low.obj"));
    quad_obj(&high, 0.0, 1.0);
    quad_obj(&low, 0.0, 2.0); // the half x in (1, 2] has no high surface under it
    let rep = bake(&high, &low, &tmp.join("fb"), &["--maps", MAPS, "--max-distance", "3"]);
    let maps = rep["maps"].as_object().unwrap();
    assert_eq!(maps.len(), 11);
    for (name, m) in maps {
        assert_close(&m["ray_miss_pct"], 50.0, &format!("{name} ray_miss_pct"));
        assert_close(&m["fallback_pct"], 50.0, &format!("{name} fallback_pct"));
        assert_close(&m["coverage_pct"], 50.0, &format!("{name} coverage_pct"));
        assert_close(&json!(100.0 * m["hit_share"].as_f64().unwrap()), 50.0, &format!("{name} hit_share"));
        let n = |k: &str| m[k].as_u64().unwrap();
        assert_eq!(n("hit_texels") + n("missed_texels"), n("uv_texels"), "{name}");
        assert_eq!(n("fallback_texels"), n("missed_texels"), "{name}: the fallback filled every missed texel");
    }

    // without the fallback nothing is filled and the same share is missed
    let rep = bake(&high, &low, &tmp.join("none"), &["--max-distance", "3", "--no-closest-fallback"]);
    for (name, m) in rep["maps"].as_object().unwrap() {
        assert_close(&m["ray_miss_pct"], 50.0, &format!("{name} ray_miss_pct"));
        assert_eq!(m["fallback_pct"], 0.0, "{name}");
    }

    // a low mesh wholly on the high surface misses nothing
    let rep = bake(&high, &high_copy(&tmp), &tmp.join("full"), &[]);
    for (name, m) in rep["maps"].as_object().unwrap() {
        assert_eq!(m["ray_miss_pct"], 0.0, "{name}");
        assert_eq!(m["fallback_pct"], 0.0, "{name}");
    }
}

fn high_copy(tmp: &Path) -> PathBuf {
    let p = tmp.join("low_full.obj");
    quad_obj(&p, 0.0, 1.0);
    p
}

#[test]
fn udim_sums_the_fallback_over_the_tiles() {
    let tmp = test_dir("udim");
    let (high, low) = (tmp.join("high.obj"), tmp.join("low.obj"));
    quad_obj(&high, 0.0, 1.0);
    // tile 1001 lies on the high, tile 1002 lies wholly beside it
    std::fs::write(
        &low,
        "v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nv 1.5 0 0\nv 2.5 0 0\nv 2.5 1 0\nv 1.5 1 0\n\
         vt 0 0\nvt 1 0\nvt 1 1\nvt 0 1\nvt 1 0\nvt 2 0\nvt 2 1\nvt 1 1\n\
         f 1/1 2/2 3/3\nf 1/1 3/3 4/4\nf 5/5 6/6 7/7\nf 5/5 7/7 8/8\n",
    )
    .unwrap();
    let rep = bake(&high, &low, &tmp.join("out"), &["--udim", "--max-distance", "3", "--maps", "normal,height"]);
    assert_eq!(rep["udim_tiles"], json!([1001, 1002]));
    for (name, m) in rep["maps"].as_object().unwrap() {
        assert_close(&m["ray_miss_pct"], 50.0, &format!("{name} ray_miss_pct"));
        assert_close(&m["fallback_pct"], 50.0, &format!("{name} fallback_pct"));
        let n = |k: &str| m[k].as_u64().unwrap();
        assert!(n("uv_texels") > 0, "{name}");
        assert_eq!(n("hit_texels") + n("missed_texels"), n("uv_texels"), "{name}");
    }
}

#[test]
fn bake_maps_step_report_carries_the_miss_shares_and_double_sided() {
    let tmp = test_dir("step");
    let (high, low) = (tmp.join("high.obj"), tmp.join("low.obj"));
    quad_obj(&high, 0.0, 1.0);
    quad_obj(&low, 0.0, 2.0); // half of it has no high surface under it
    let recipe = json!({"recipe": 1, "id": "fix347", "steps": [
        {"id": "maps", "do": "run", "module": "bake.maps", "params": {"high": high,
            "bake": {"size": 64, "maps": ["normal", "height"], "backend": "cpu", "double_sided": "off", "max_distance": 3.0}}}]});
    std::fs::write(tmp.join("recipe.json"), serde_json::to_vec(&recipe).unwrap()).unwrap();
    let out = tmp.join("out");
    let o = Command::new(env!("CARGO_BIN_EXE_fymesher"))
        .arg("run")
        .arg(tmp.join("recipe.json"))
        .arg(&low)
        .arg("-o")
        .arg(&out)
        .output()
        .unwrap();
    assert!(o.status.success(), "run failed: {}", String::from_utf8_lossy(&o.stderr));
    let run: Value = serde_json::from_slice(&std::fs::read(out.join("run.json")).unwrap()).unwrap();
    let detail = &run["steps"][0]["report"]["detail"];
    for name in ["normal", "height"] {
        let m = &detail["maps"][name];
        assert_close(&m["ray_miss_pct"], 50.0, &format!("{name} ray_miss_pct"));
        assert_close(&m["fallback_pct"], 50.0, &format!("{name} fallback_pct"));
    }
    assert_eq!(detail["material"]["double_sided"], false, "{detail}");
}

/// A unit quad GLB with one primitive per entry of `prims`: `Some(double_sided)` = its own material, `None` = no
/// material. The primitives are stacked side by side along x.
fn high_glb(path: &Path, prims: &[Option<bool>]) {
    let mut bin = Vec::new();
    let (mut views, mut accessors, mut primitives, mut materials) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let w = 1.0 / prims.len() as f32;
    for (i, mat) in prims.iter().enumerate() {
        let (x0, x1) = (w * i as f32, w * (i + 1) as f32);
        let pos: [f32; 12] = [x0, 0.0, 0.0, x1, 0.0, 0.0, x1, 1.0, 0.0, x0, 1.0, 0.0];
        let idx: [u32; 6] = [0, 1, 2, 0, 2, 3];
        let from = bin.len();
        bin.extend(pos.iter().flat_map(|x| x.to_le_bytes()));
        views.push(json!({"buffer": 0, "byteOffset": from, "byteLength": 48}));
        accessors.push(json!({"bufferView": views.len() - 1, "componentType": 5126, "count": 4, "type": "VEC3",
            "min": [x0, 0.0, 0.0], "max": [x1, 1.0, 0.0]}));
        let from = bin.len();
        bin.extend(idx.iter().flat_map(|x| x.to_le_bytes()));
        views.push(json!({"buffer": 0, "byteOffset": from, "byteLength": 24}));
        accessors.push(json!({"bufferView": views.len() - 1, "componentType": 5125, "count": 6, "type": "SCALAR"}));
        let mut p = json!({"attributes": {"POSITION": accessors.len() - 2}, "indices": accessors.len() - 1});
        if let Some(ds) = mat {
            p["material"] = materials.len().into();
            let mut m = json!({"name": format!("m{i}")});
            if *ds {
                m["doubleSided"] = true.into(); // glTF default: single-sided
            }
            materials.push(m);
        }
        primitives.push(p);
    }
    let mut js = json!({"asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": primitives}], "accessors": accessors, "bufferViews": views,
        "buffers": [{"byteLength": bin.len()}]});
    if !materials.is_empty() {
        js["materials"] = materials.into();
    }
    let mut j = serde_json::to_vec(&js).unwrap();
    while !j.len().is_multiple_of(4) {
        j.push(b' ');
    }
    let mut o = b"glTF".to_vec();
    for x in [2, (28 + j.len() + bin.len()) as u32, j.len() as u32] {
        o.extend_from_slice(&x.to_le_bytes());
    }
    o.extend_from_slice(b"JSON");
    o.extend_from_slice(&j);
    o.extend_from_slice(&(bin.len() as u32).to_le_bytes());
    o.extend_from_slice(b"BIN\0");
    o.extend_from_slice(&bin);
    std::fs::write(path, o).unwrap();
}

/// `materials[0].doubleSided` of a written `low_baked.glb` (absent = false).
fn glb_double_sided(p: &Path) -> bool {
    let b = std::fs::read(p).unwrap();
    let jl = u32::from_le_bytes(b[12..16].try_into().unwrap()) as usize;
    let js: Value = serde_json::from_slice(&b[20..20 + jl]).unwrap();
    js["materials"][0]["doubleSided"].as_bool().unwrap_or(false)
}

#[test]
fn double_sided_follows_the_high_materials() {
    let tmp = test_dir("ds");
    let low = high_copy(&tmp);
    let obj_high = tmp.join("high.obj");
    quad_obj(&obj_high, 0.0, 1.0);
    let glb = |name: &str, prims: &[Option<bool>]| {
        let p = tmp.join(format!("{name}.glb"));
        high_glb(&p, prims);
        p
    };
    let single = glb("single", &[Some(false), Some(false)]);
    let double = glb("double", &[Some(true), Some(true)]);
    let mixed = glb("mixed", &[Some(false), Some(true)]);
    let partly_bare = glb("partly_bare", &[Some(false), None]);
    let bare = glb("bare", &[None]);
    let cases: [(&str, &Path, &[&str], bool, &str); 10] = [
        ("single", &single, &[], false, "auto"),
        ("single_auto", &single, &["--double-sided", "auto"], false, "auto"),
        ("single_on", &single, &["--double-sided", "on"], true, "on"),
        ("double", &double, &[], true, "auto"),
        ("double_off", &double, &["--double-sided", "off"], false, "off"),
        ("mixed", &mixed, &[], true, "auto"),
        ("partly_bare", &partly_bare, &[], true, "auto"),
        ("bare", &bare, &[], true, "auto"),
        ("obj", &obj_high, &[], true, "auto"),
        ("params", &single, &["--params", r#"{"maps":["normal","height","color"],"size":64,"tile_size":64,"supersample":2,"rays":64,"seed":42,"normal_y":"opengl","bit_depth":"auto","cage":"auto","auto_unwrap":false,"orm":false,"force_textures":false,"backend":"cpu","double_sided":"on"}"#], true, "on"),
    ];
    for (tag, high, extra, want, mode) in cases {
        let out = tmp.join(tag);
        let rep = bake(high, &low, &out, extra);
        assert_eq!(glb_double_sided(&out.join("low_baked.glb")), want, "{tag}: low_baked.glb");
        assert_eq!(rep["material"]["double_sided"], want, "{tag}");
        assert_eq!(rep["material"]["double_sided_mode"], mode, "{tag}");
    }
    // the flag changes the material only: PNG bytes are the same
    for f in ["normal.png", "height.png", "color.png"] {
        let a = std::fs::read(tmp.join("single").join(f)).unwrap();
        assert_eq!(a, std::fs::read(tmp.join("single_on").join(f)).unwrap(), "{f}");
    }

    // --auto-unwrap follows the same rule
    let bare_low = tmp.join("low_no_uv.obj");
    std::fs::write(&bare_low, "v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nf 1 2 3\nf 1 3 4\n").unwrap();
    let out = tmp.join("unwrapped");
    bake(&single, &bare_low, &out, &["--auto-unwrap"]);
    assert!(!glb_double_sided(&out.join("low_baked.glb")));
}
