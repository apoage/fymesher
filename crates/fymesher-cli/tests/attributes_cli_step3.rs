//! FYM-A3 step 3: `fymesher run <clean + decimate.qem recipe> IN -o DIR --attributes` decimates with seams protected,
//! corner values updated and no UV flips; other geometry steps are still refused.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

fn test_dir(tag: &str) -> PathBuf {
    let d = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("attributes_cli3_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn run_cli(args: &[&str]) -> Output {
    let mut c = Command::new("timeout");
    c.args(["300", env!("CARGO_BIN_EXE_fymesher")]).args(args);
    c.output().unwrap()
}

/// 20x20 grid OBJ, vt = (x, y) on the left half, (x + 0.3, y) on the right half (a UV seam at x = 0.5), two materials.
fn seam_plane_obj() -> String {
    let n = 20usize;
    let mut o = String::from("mtllib m.mtl\n");
    for j in 0..=n {
        for i in 0..=n {
            o.push_str(&format!("v {} {} {}\n", i as f64 / n as f64, j as f64 / n as f64, 0.1 * ((i * i + j * j) as f64 / (n * n) as f64)));
        }
    }
    let id = |i: usize, j: usize| j * (n + 1) + i + 1;
    let mut vt_i = std::collections::HashMap::new();
    let mut vts = String::new();
    let mut faces = [String::new(), String::new()];
    for j in 0..n {
        for i in 0..n {
            let right = 2 * i >= n;
            for t in [[(i, j), (i + 1, j), (i + 1, j + 1)], [(i, j), (i + 1, j + 1), (i, j + 1)]] {
                let mut s = String::from("f");
                for (a, b) in t {
                    let u = a as f64 / n as f64 + if right { 0.3 } else { 0.0 };
                    let key = (a, b, right);
                    let next = vt_i.len() + 1;
                    let k = *vt_i.entry(key).or_insert_with(|| {
                        vts.push_str(&format!("vt {} {}\n", u, b as f64 / n as f64));
                        next
                    });
                    s.push_str(&format!(" {}/{}", id(a, b), k));
                }
                faces[usize::from(right)].push_str(&format!("{s}\n"));
            }
        }
    }
    o.push_str(&vts);
    o.push_str("usemtl left\n");
    o.push_str(&faces[0]);
    o.push_str("usemtl right\n");
    o.push_str(&faces[1]);
    o
}

#[test]
fn clean_plus_decimate_carries_attributes_without_flips() {
    let d = test_dir("ok");
    std::fs::write(d.join("in.obj"), seam_plane_obj()).unwrap();
    std::fs::write(
        d.join("r.json"),
        r#"{"recipe":1,"id":"r","load":{"weld":{"mode":"raw"}},"steps":[{"do":"run","id":"c","module":"clean.t210","params":{}},{"do":"run","id":"d","module":"decimate.qem","params":{"target_faces":60}},{"do":"save","id":"o","path":"out.glb"}]}"#,
    )
    .unwrap();
    let out = d.join("o");
    let r = run_cli(&["run", d.join("r.json").to_str().unwrap(), d.join("in.obj").to_str().unwrap(), "-o", out.to_str().unwrap(), "--attributes"]);
    assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));
    let j: serde_json::Value = serde_json::from_slice(&r.stdout).unwrap();
    let dec = &j["decimate"][0];
    assert_eq!(dec["attributes"]["uv_flips_out"], 0, "{j}");
    assert!(dec["faces_out"].as_u64().unwrap() < dec["faces_in"].as_u64().unwrap() / 2, "{j}");
    assert!(dec["attributes"]["seam_length_out"].as_f64().unwrap() > 0.99, "{j}");
    let (m, w) = fymesher_core::attrs::load_gltf_attrs(&out.join("out.glb")).unwrap();
    assert_eq!(w.uv0.len(), 3 * m.n_faces());
    assert_eq!(w.materials.len(), 2);
}

#[test]
fn unknown_attribute_knob_is_refused() {
    let d = test_dir("knob");
    std::fs::write(d.join("in.obj"), seam_plane_obj()).unwrap();
    std::fs::write(
        d.join("r.json"),
        r#"{"recipe":1,"id":"r","load":{"weld":{"mode":"raw"}},"steps":[{"do":"run","id":"d","module":"decimate.qem","params":{"target_faces":60,"attributes":{"bogus":1}}},{"do":"save","id":"o","path":"out.glb"}]}"#,
    )
    .unwrap();
    let out = d.join("o");
    let r = run_cli(&["run", d.join("r.json").to_str().unwrap(), d.join("in.obj").to_str().unwrap(), "-o", out.to_str().unwrap(), "--attributes"]);
    assert_eq!(r.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&r.stderr).contains("unknown attributes key"), "{}", String::from_utf8_lossy(&r.stderr));
}

fn fnv1a_64(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf29ce484222325u64, |h, &b| (h ^ b as u64).wrapping_mul(0x100000001b3))
}

/// Closed double-shell icosphere (`sub`) with outward normals, 2 materials (split by x >= 0), and 2 UV sets
/// (`TEXCOORD_0` cube-map projection per dominant face-normal axis with a tile offset; `TEXCOORD_1 = 0.5 * uv0 + (0.25, 0.1)`).
fn double_shell_attrs(sub: u32) -> (fymesher_core::TriMesh, fymesher_core::attrs::WedgeAttrs) {
    let o = fymesher_core::primitives::icosphere(1.0, sub);
    let n = o.positions.len() as u32;
    let mut pos = o.positions.clone();
    pos.extend(o.positions.iter().map(|p| [p[0] * 0.97, p[1] * 0.97, p[2] * 0.97]));
    let mut tri = o.triangles.clone();
    tri.extend(o.triangles.iter().map(|t| [t[0] + n, t[1] + n, t[2] + n]));
    let m = fymesher_core::TriMesh::new(pos, tri);
    let nf = m.n_faces();
    let mut uv0 = Vec::with_capacity(3 * nf);
    let mut uv1 = Vec::with_capacity(3 * nf);
    let mut normal = Vec::with_capacity(3 * nf);
    let mut material = Vec::with_capacity(nf);
    for t in &m.triangles {
        let p0 = m.positions[t[0] as usize];
        let p1 = m.positions[t[1] as usize];
        let p2 = m.positions[t[2] as usize];
        let cx = (p0[0] + p1[0] + p2[0]) / 3.0;
        let cy = (p0[1] + p1[1] + p2[1]) / 3.0;
        let cz = (p0[2] + p1[2] + p2[2]) / 3.0;
        let (ax, ay, az) = (cx.abs(), cy.abs(), cz.abs());
        let (axis, sign) = if ax >= ay && ax >= az {
            (0usize, if cx >= 0.0 { 1.0 } else { -1.0 })
        } else if ay >= az {
            (1usize, if cy >= 0.0 { 1.0 } else { -1.0 })
        } else {
            (2usize, if cz >= 0.0 { 1.0 } else { -1.0 })
        };
        let tile = (axis * 2 + usize::from(sign < 0.0)) as f64;
        material.push(u32::from(cx >= 0.0));
        for &vi in t {
            let p = m.positions[vi as usize];
            let len = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt().max(1e-12);
            normal.push([(p[0] / len) as f32, (p[1] / len) as f32, (p[2] / len) as f32]);
            let (u, v) = match axis {
                0 => (p[1] * sign, p[2]),
                1 => (p[0] * sign, p[2]),
                _ => (p[0] * sign, p[1]),
            };
            let uv = [(u * 0.4 + 0.5 + tile * 1.5) as f32, (v * 0.4 + 0.5) as f32];
            uv0.push(uv);
            uv1.push([0.5 * uv[0] + 0.25, 0.5 * uv[1] + 0.1]);
        }
    }
    let w = fymesher_core::attrs::WedgeAttrs {
        uv0,
        uv_extra: vec![uv1],
        normal,
        material,
        materials: vec![
            fymesher_core::attrs::MatRef { name: Some("left".into()), base_color: Some([0.8, 0.2, 0.2, 1.0]) },
            fymesher_core::attrs::MatRef { name: Some("right".into()), base_color: Some([0.2, 0.4, 0.9, 1.0]) },
        ],
        ..Default::default()
    };
    (m, w)
}

#[test]
fn decimate_qem_vis_carries_attributes_and_locks_seams() {
    let d = test_dir("vis_attrs");
    let (m_in, w_in) = double_shell_attrs(3); // 2,560 tris: 1,280 outer + 1,280 inner
    let n_outer_in = m_in.n_faces() / 2;
    let inp = d.join("in.glb");
    fymesher_core::attrs::save_glb_attrs(&inp, &m_in, Some(&w_in)).unwrap();

    let rec = d.join("r_vis.json");
    std::fs::write(
        &rec,
        r#"{"recipe":1,"id":"r-vis","load":{"weld":{"mode":"raw"}},"steps":[{"do":"run","id":"v","module":"analysis.visibility","params":{}},{"do":"run","id":"d","module":"decimate.qem_vis","params":{"target_faces":1200},"inputs":{"vis":"v"}},{"do":"save","id":"o","path":"out.glb"}]}"#,
    )
    .unwrap();
    let out = d.join("o_vis");
    let r = run_cli(&["run", rec.to_str().unwrap(), inp.to_str().unwrap(), "-o", out.to_str().unwrap(), "--attributes"]);
    assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));
    let j: serde_json::Value = serde_json::from_slice(&r.stdout).unwrap();
    assert_eq!((j["uv0"].clone(), j["normal"].clone(), j["materials"].clone(), j["materials_loaded"].clone()), (true.into(), true.into(), 2.into(), 2.into()), "{j}");
    let dec = &j["decimate"][0];
    assert_eq!(dec["attributes"]["uv_flips_out"], 0, "{j}");
    assert_eq!(dec["attributes"]["uv_flips_out_sets"], serde_json::json!([0]), "{j}");
    assert_eq!(dec["attributes"]["opened_seams"], 0, "{j}");
    assert_eq!(dec["attributes"]["seam_mode"], "locked", "{j}");
    assert_eq!(dec["attributes"]["normals"], "carry", "{j}");
    assert_eq!(dec["attributes"]["stall_guard"], true, "{j}");
    assert!(dec["faces_out"].as_u64().unwrap() < dec["faces_in"].as_u64().unwrap(), "{j}");

    let (m_out, w_out) = fymesher_core::attrs::load_gltf_attrs(&out.join("out.glb")).unwrap();
    assert_eq!(w_out.uv0.len(), 3 * m_out.n_faces());
    assert_eq!(w_out.uv_extra.len(), 1);
    assert_eq!(w_out.uv_extra[0].len(), 3 * m_out.n_faces());
    assert_eq!(w_out.normal.len(), 3 * m_out.n_faces());
    assert_eq!(w_out.material.len(), m_out.n_faces());
    assert_eq!(w_out.materials.len(), 2);
    assert!(w_out.material.contains(&0) && w_out.material.contains(&1), "both materials must survive");
    for (a, b) in w_out.uv0.iter().zip(&w_out.uv_extra[0]) {
        assert!((0.5 * a[0] + 0.25 - b[0]).abs() < 1e-4 && (0.5 * a[1] + 0.1 - b[1]).abs() < 1e-4, "uv1 drift: {a:?} vs {b:?}");
    }

    // Verify visibility weighting actually flows into decimate_attrs: qem_vis retains more outer faces than plain qem.
    let rec_qem = d.join("r_qem.json");
    std::fs::write(
        &rec_qem,
        r#"{"recipe":1,"id":"r-qem","load":{"weld":{"mode":"raw"}},"steps":[{"do":"run","id":"d","module":"decimate.qem","params":{"target_faces":1200}},{"do":"save","id":"o","path":"out.glb"}]}"#,
    )
    .unwrap();
    let out_qem = d.join("o_qem");
    let r_qem = run_cli(&["run", rec_qem.to_str().unwrap(), inp.to_str().unwrap(), "-o", out_qem.to_str().unwrap(), "--attributes"]);
    assert!(r_qem.status.success(), "{}", String::from_utf8_lossy(&r_qem.stderr));
    let (m_qem, _) = fymesher_core::attrs::load_gltf_attrs(&out_qem.join("out.glb")).unwrap();
    let outer_count = |m: &fymesher_core::TriMesh| -> usize {
        m.triangles
            .iter()
            .filter(|t| {
                let c = (0..3).fold([0.0f64; 3], |acc, k| {
                    let p = m.positions[t[k] as usize];
                    [acc[0] + p[0] / 3.0, acc[1] + p[1] / 3.0, acc[2] + p[2] / 3.0]
                });
                (c[0] * c[0] + c[1] * c[1] + c[2] * c[2]).sqrt() > 0.985
            })
            .count()
    };
    let (ov, oq) = (outer_count(&m_out), outer_count(&m_qem));
    assert!(ov > oq, "expected qem_vis ({ov}/{n_outer_in}) to keep more outer faces than qem ({oq}/{n_outer_in})");

    // `builtin:decimate-vis` (load.weld exact + $budget.tris) also works under --attributes.
    let out_b = d.join("o_builtin");
    let r_b = run_cli(&["run", "builtin:decimate-vis", inp.to_str().unwrap(), "-o", out_b.to_str().unwrap(), "--attributes", "--set", "budget.tris=1200"]);
    assert!(r_b.status.success(), "{}", String::from_utf8_lossy(&r_b.stderr));
    let jb: serde_json::Value = serde_json::from_slice(&r_b.stdout).unwrap();
    assert_eq!(jb["decimate"][0]["attributes"]["opened_seams"], 0, "{jb}");
    assert_eq!(jb["decimate"][0]["attributes"]["uv_flips_out"], 0, "{jb}");
    let (_, wb) = fymesher_core::attrs::load_gltf_attrs(&out_b.join("out.glb")).unwrap();
    assert_eq!(wb.uv_extra.len(), 1);
    assert_eq!(wb.materials.len(), 2);
}

#[test]
fn decimate_qem_vis_refuses_creases_and_bad_vis_under_attributes() {
    let d = test_dir("vis_refuse");
    std::fs::write(d.join("in.obj"), seam_plane_obj()).unwrap();
    let cases = [
        (
            "creases_raw",
            r#"{"recipe":1,"id":"r","load":{"weld":{"mode":"raw"}},"steps":[{"do":"run","id":"v","module":"analysis.visibility","params":{}},{"do":"run","id":"d","module":"decimate.qem_vis","params":{"target_faces":60},"inputs":{"vis":"v","creases":"f"}},{"do":"save","id":"o","path":"out.glb"}]}"#,
            "creases",
        ),
        (
            "creases_exact",
            r#"{"recipe":1,"id":"r","load":{"weld":{"mode":"exact"}},"steps":[{"do":"run","id":"v","module":"analysis.visibility","params":{}},{"do":"run","id":"d","module":"decimate.qem_vis","params":{"target_faces":60},"inputs":{"vis":"v","creases":"f"}},{"do":"save","id":"o","path":"out.glb"}]}"#,
            "not yet supported",
        ),
        (
            "missing_vis",
            r#"{"recipe":1,"id":"r","load":{"weld":{"mode":"raw"}},"steps":[{"do":"run","id":"d","module":"decimate.qem_vis","params":{"target_faces":60}},{"do":"save","id":"o","path":"out.glb"}]}"#,
            "vis",
        ),
        (
            "stale_vis",
            r#"{"recipe":1,"id":"r","load":{"weld":{"mode":"raw"}},"steps":[{"do":"run","id":"v","module":"analysis.visibility","params":{}},{"do":"run","id":"c","module":"clean.t210","params":{}},{"do":"run","id":"d","module":"decimate.qem_vis","params":{"target_faces":60},"inputs":{"vis":"v"}},{"do":"save","id":"o","path":"out.glb"}]}"#,
            "stale",
        ),
        (
            "exact_controls",
            r#"{"recipe":1,"id":"r","load":{"weld":{"mode":"exact"}},"steps":[{"do":"run","id":"v","module":"analysis.visibility","params":{}},{"do":"run","id":"d","module":"decimate.qem_vis","params":{"target_faces":60,"controls":{"locked_vertices":[0]}},"inputs":{"vis":"v"}},{"do":"save","id":"o","path":"out.glb"}]}"#,
            "controls",
        ),
    ];
    for (name, body, needle) in cases {
        let rec = d.join(format!("{name}.json"));
        std::fs::write(&rec, body).unwrap();
        let out = d.join(format!("o_{name}"));
        let r = run_cli(&["run", rec.to_str().unwrap(), d.join("in.obj").to_str().unwrap(), "-o", out.to_str().unwrap(), "--attributes"]);
        assert_eq!(r.status.code(), Some(2), "{name}: {:?}", r.status.code());
        let err = String::from_utf8_lossy(&r.stderr);
        assert!(err.contains(needle), "{name}: expected '{needle}' in {err:?}");
        assert!(!out.exists() || std::fs::read_dir(&out).unwrap().next().is_none(), "{name}: nothing written");
    }
}

#[test]
fn decimate_qem_vis_non_attributes_path_matches_base_hash() {
    let d = test_dir("vis_base_hash");
    let (m_in, _) = double_shell_attrs(2);
    let inp = d.join("ds.glb");
    fymesher_core::io::save_glb(&inp, &m_in).unwrap();
    let out = d.join("o");
    let r = run_cli(&["run", "builtin:decimate-vis", inp.to_str().unwrap(), "-o", out.to_str().unwrap(), "--set", "budget.tris=300"]);
    assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));
    let got = format!("{:016x}", fnv1a_64(&std::fs::read(out.join("out.glb")).unwrap()));
    const BASE_FNV1A64: &str = "29eb678b619c3e2a";
    assert_eq!(got, BASE_FNV1A64, "non-attributes builtin:decimate-vis out.glb changed");
}

#[test]
fn unsupported_modules_still_refuse_with_exact_step3_message() {
    let d = test_dir("still_refused");
    std::fs::write(d.join("in.obj"), seam_plane_obj()).unwrap();
    for module in ["quad.route_a", "close"] {
        let rec = d.join(format!("{}.json", module.replace('.', "_")));
        std::fs::write(
            &rec,
            format!(r#"{{"recipe":1,"id":"r","load":{{"weld":{{"mode":"raw"}}}},"steps":[{{"do":"run","id":"x","module":"{module}","params":{{}}}},{{"do":"save","id":"o","path":"out.glb"}}]}}"#),
        )
        .unwrap();
        let out = d.join(format!("o_{}", module.replace('.', "_")));
        let r = run_cli(&["run", rec.to_str().unwrap(), d.join("in.obj").to_str().unwrap(), "-o", out.to_str().unwrap(), "--attributes"]);
        assert_eq!(r.status.code(), Some(2), "{module}: {:?}", r.status.code());
        let want = format!(
            "fymesher: --attributes: not yet supported: step 3 (attributes through '{module}': quad, close and the other modules drop or rebuild corners); only `clean.t210`, `weld.components`, `skin.outer`, `skin.self_shell`, `decimate.qem`, `decimate.qem_vis`, `remesh.tri`, `voxel.remesh`, the multi-part chain (`topo.split_pinch`, `analysis.visibility`, `cull.hidden_components`, `cull.crumbs`, `decimate.qem_multipart`) and `save` steps of the surface carry attributes"
        );
        let got = String::from_utf8_lossy(&r.stderr);
        assert_eq!(got.trim_end(), want, "{module}");
    }
}

#[test]
fn relaxation_knobs_and_budget_report_surface_in_cli_json() {
    let d = test_dir("relax");
    std::fs::write(d.join("in.obj"), seam_plane_obj()).unwrap();
    // Out-of-range relax_max_stretch is refused with exit 2.
    std::fs::write(
        d.join("bad.json"),
        r#"{"recipe":1,"id":"bad","load":{"weld":{"mode":"raw"}},"steps":[{"do":"run","id":"d","module":"decimate.qem","params":{"target_faces":60,"attributes":{"relax_max_stretch":500.0}}},{"do":"save","id":"o","path":"out.glb"}]}"#,
    )
    .unwrap();
    let r_bad = run_cli(&["run", d.join("bad.json").to_str().unwrap(), d.join("in.obj").to_str().unwrap(), "-o", d.join("ob").to_str().unwrap(), "--attributes"]);
    assert_eq!(r_bad.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&r_bad.stderr).contains("relax_max_stretch"));

    // Valid relaxation knobs run and emit per-pass report + budget_reached.
    std::fs::write(
        d.join("ok.json"),
        r#"{"recipe":1,"id":"ok","load":{"weld":{"mode":"raw"}},"steps":[{"do":"run","id":"c","module":"clean.t210","params":{}},{"do":"run","id":"d","module":"decimate.qem","params":{"target_faces":60,"attributes":{"relax_to_budget":true,"relax_max_stretch":4.0,"relax_curve_tol":0.02}}},{"do":"save","id":"o","path":"out.glb"}]}"#,
    )
    .unwrap();
    let r_ok = run_cli(&["run", d.join("ok.json").to_str().unwrap(), d.join("in.obj").to_str().unwrap(), "-o", d.join("oo").to_str().unwrap(), "--attributes"]);
    assert!(r_ok.status.success(), "{}", String::from_utf8_lossy(&r_ok.stderr));
    let j: serde_json::Value = serde_json::from_slice(&r_ok.stdout).unwrap();
    let dec = &j["decimate"][0];
    assert_eq!(dec["budget_reached"], true, "{j}");
    assert_eq!(dec["attributes"]["budget_reached"], true, "{j}");
    assert!(!dec["attributes"]["passes"].as_array().unwrap().is_empty(), "{j}");
}

#[test]
fn normal_weight_bounds_cli_errors_and_no_normal_input_noop() {
    let d = test_dir("normal_weight");
    // 1) Input WITHOUT normals (`seam_plane_obj` has `v` and `vt` only, no `vn`): `normal_weight` 0, 0.03, and 1e3 are byte-identical.
    let in_no_n = d.join("no_n.obj");
    std::fs::write(&in_no_n, seam_plane_obj()).unwrap();
    let mut ref_bytes: Option<Vec<u8>> = None;
    for (i, w) in ["0", "0.03", "1000"].iter().enumerate() {
        let rec = d.join(format!("r_non_{i}.json"));
        std::fs::write(
            &rec,
            format!(
                r#"{{"recipe":1,"id":"r","load":{{"weld":{{"mode":"raw"}}}},"steps":[{{"do":"run","id":"c","module":"clean.t210","params":{{}}}},{{"do":"run","id":"d","module":"decimate.qem","params":{{"target_faces":60,"attributes":{{"seam_mode":"slide","normal_weight":{w}}}}}}},{{"do":"save","id":"o","path":"out.glb"}}]}}"#
            ),
        )
        .unwrap();
        let out_dir = d.join(format!("o_non_{i}"));
        let r = run_cli(&["run", rec.to_str().unwrap(), in_no_n.to_str().unwrap(), "-o", out_dir.to_str().unwrap(), "--attributes"]);
        assert!(r.status.success(), "w={w}: {}", String::from_utf8_lossy(&r.stderr));
        let j: serde_json::Value = serde_json::from_slice(&r.stdout).unwrap();
        assert!(j["decimate"][0]["attributes"].get("normal_weight").is_none(), "no-normal input omits normal_weight: {j}");
        let bytes = std::fs::read(out_dir.join("out.glb")).unwrap();
        if let Some(ref b0) = ref_bytes {
            assert_eq!(b0, &bytes, "no-normal input must produce identical GLB bytes at normal_weight={w}");
        } else {
            ref_bytes = Some(bytes);
        }
    }

    // 2) Bounds 0 and 1e3 on an input WITH normals (`vn`) succeed; bad values (-0.01, 1000.1, NaN, string) exit 2 with ONE line.
    let mut with_n = String::from("vn 0 0 1\n");
    for line in seam_plane_obj().lines() {
        if let Some(rest) = line.strip_prefix("f ") {
            let parts: Vec<String> = rest.split_whitespace().map(|tok| format!("{tok}/1")).collect();
            with_n.push_str(&format!("f {}\n", parts.join(" ")));
        } else {
            with_n.push_str(line);
            with_n.push('\n');
        }
    }
    let in_n = d.join("with_n.obj");
    std::fs::write(&in_n, with_n).unwrap();
    for (i, (w, expect_some)) in [("0", None), ("1000", Some(1000.0))].iter().enumerate() {
        let rec = d.join(format!("r_ok_{i}.json"));
        std::fs::write(
            &rec,
            format!(
                r#"{{"recipe":1,"id":"r","load":{{"weld":{{"mode":"raw"}}}},"steps":[{{"do":"run","id":"d","module":"decimate.qem","params":{{"target_faces":60,"attributes":{{"normal_weight":{w}}}}}}},{{"do":"save","id":"o","path":"out.glb"}}]}}"#
            ),
        )
        .unwrap();
        let out_dir = d.join(format!("o_ok_{i}"));
        let r = run_cli(&["run", rec.to_str().unwrap(), in_n.to_str().unwrap(), "-o", out_dir.to_str().unwrap(), "--attributes"]);
        assert!(r.status.success(), "bound {w}: {}", String::from_utf8_lossy(&r.stderr));
        let j: serde_json::Value = serde_json::from_slice(&r.stdout).unwrap();
        assert_eq!(j["decimate"][0]["attributes"].get("normal_weight").and_then(|v| v.as_f64()), *expect_some);
    }

    for (i, raw_val) in ["-0.01", "1000.1", "NaN", "\"fast\""].iter().enumerate() {
        let rec = d.join(format!("r_bad_{i}.json"));
        std::fs::write(
            &rec,
            format!(
                r#"{{"recipe":1,"id":"r","load":{{"weld":{{"mode":"raw"}}}},"steps":[{{"do":"run","id":"d","module":"decimate.qem","params":{{"target_faces":60,"attributes":{{"normal_weight":{raw_val}}}}}}},{{"do":"save","id":"o","path":"out.glb"}}]}}"#
            ),
        )
        .unwrap();
        let out_dir = d.join(format!("o_bad_{i}"));
        let r = run_cli(&["run", rec.to_str().unwrap(), in_n.to_str().unwrap(), "-o", out_dir.to_str().unwrap(), "--attributes"]);
        assert_eq!(r.status.code(), Some(2), "bad {raw_val} must exit 2");
        let err = String::from_utf8_lossy(&r.stderr);
        let trimmed = err.trim_end_matches(['\r', '\n']);
        assert!(!trimmed.is_empty() && !trimmed.contains('\n'), "bad {raw_val} must emit one single line on stderr, got: {err:?}");
    }

    // Also test `--set d.attributes.normal_weight=NaN` on a valid base recipe -> exit 2, one line mentioning normal_weight.
    let base_rec = d.join("r_ok_0.json");
    let r_nan_set = run_cli(&[
        "run",
        base_rec.to_str().unwrap(),
        in_n.to_str().unwrap(),
        "-o",
        d.join("o_nan_set").to_str().unwrap(),
        "--attributes",
        "--set",
        "d.attributes.normal_weight=NaN",
    ]);
    assert_eq!(r_nan_set.status.code(), Some(2));
    let err_set = String::from_utf8_lossy(&r_nan_set.stderr);
    let trimmed_set = err_set.trim_end_matches(['\r', '\n']);
    assert!(!trimmed_set.is_empty() && !trimmed_set.contains('\n'), "NaN --set must emit one line, got: {err_set:?}");
    assert!(trimmed_set.contains("normal_weight"), "{trimmed_set}");
}
