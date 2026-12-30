//! FYM-GM3: `skin.self_shell`: the hidden inner layer of a SELF offset shell (one closed component, wall = two thin
//! slabs with a hidden gap open only at the rim, as measured on generated bowls) is removed and the rim is bridged;
//! a deliberate thin vessel (both sides visible), a sealed double wall (the gap is its own component) and a nested
//! offset shell as two components are left unchanged.

use fymesher_core::self_shell::{self_shell, SelfShellParams};
use fymesher_core::watertight::topo_summary;
use fymesher_core::TriMesh;
use std::collections::HashMap;

/// Solid of revolution about +z of a profile polygon in (r, z) whose first and last points lie on the axis (r = 0):
/// one closed genus-0 surface, made outward.
fn revolve(profile: &[(f64, f64)], n: usize) -> TriMesh {
    assert!(profile.first().unwrap().0 == 0.0 && profile.last().unwrap().0 == 0.0);
    let mut pos: Vec<[f64; 3]> = Vec::new();
    // ring start index per profile point (axis points: one vertex)
    let mut ring: Vec<(u32, bool)> = Vec::new();
    for &(r, z) in profile {
        let s = pos.len() as u32;
        if r == 0.0 {
            pos.push([0.0, 0.0, z]);
            ring.push((s, true));
        } else {
            for k in 0..n {
                let a = 2.0 * std::f64::consts::PI * k as f64 / n as f64;
                pos.push([r * a.cos(), r * a.sin(), z]);
            }
            ring.push((s, false));
        }
    }
    let mut tris: Vec<[u32; 3]> = Vec::new();
    for w in ring.windows(2) {
        let ((a, ax), (b, bx)) = (w[0], w[1]);
        for k in 0..n as u32 {
            let k1 = (k + 1) % n as u32;
            match (ax, bx) {
                (true, false) => tris.push([a, b + k1, b + k]),
                (false, true) => tris.push([a + k, a + k1, b]),
                (false, false) => {
                    tris.push([a + k, a + k1, b + k1]);
                    tris.push([a + k, b + k1, b + k]);
                }
                (true, true) => {}
            }
        }
    }
    let mut m = TriMesh::new(pos, tris);
    if signed_volume(&m) < 0.0 {
        for t in &mut m.triangles {
            t.swap(1, 2);
        }
    }
    m
}

fn signed_volume(m: &TriMesh) -> f64 {
    m.triangles
        .iter()
        .map(|t| {
            let (a, b, c) = (m.positions[t[0] as usize], m.positions[t[1] as usize], m.positions[t[2] as usize]);
            (a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0]) + a[2] * (b[0] * c[1] - b[1] * c[0])) / 6.0
        })
        .sum()
}

/// Arc of the sphere of radius `rad` from latitude `from` to `to` (degrees, -90 = bottom pole, 0 = rim), step 2 degrees.
fn arc(rad: f64, from: f64, to: f64) -> Vec<(f64, f64)> {
    let steps = ((to - from).abs() / 2.0).round().max(1.0) as usize;
    (0..=steps)
        .map(|i| {
            let phi = (from + (to - from) * i as f64 / steps as f64).to_radians();
            let deg = from + (to - from) * i as f64 / steps as f64;
            let r = if deg.abs() >= 90.0 { 0.0 } else { rad * phi.cos() };
            (r, rad * phi.sin())
        })
        .collect()
}

/// A generated-like DOUBLE-WALLED bowl as ONE component: slab 1 (radii 1.0 / 0.98) and slab 2 (0.96 / 0.94) joined
/// near the bottom pole; the gap (0.98 .. 0.96) is open only at the rim (hidden deeper down).
fn double_wall_bowl() -> TriMesh {
    let mut p = arc(1.0, -90.0, 0.0);
    p.extend(arc(0.98, 0.0, -80.0));
    p.extend(arc(0.96, -80.0, 0.0));
    p.extend(arc(0.94, 0.0, -90.0));
    revolve(&p, 48)
}

/// A deliberate thin bowl: one slab (1.0 / 0.98), both sides visible.
fn thin_bowl() -> TriMesh {
    let mut p = arc(1.0, -90.0, 0.0);
    p.extend(arc(0.98, 0.0, -90.0));
    revolve(&p, 48)
}

/// A sealed double wall (vacuum flask): the gap is closed at the rim, so it is a separate inward component.
fn sealed_double_wall() -> TriMesh {
    let mut outer = arc(1.0, -90.0, 0.0);
    outer.extend(arc(0.94, 0.0, -90.0));
    let mut m = revolve(&outer, 48);
    // the gap: a closed shell between 0.98 and 0.96, inward-facing (a cavity)
    let mut gp = arc(0.98, -90.0, -2.0);
    gp.extend(arc(0.96, -2.0, -90.0));
    let mut g = revolve(&gp, 48);
    for t in &mut g.triangles {
        t.swap(1, 2);
    }
    let off = m.positions.len() as u32;
    m.positions.extend(g.positions);
    m.triangles.extend(g.triangles.iter().map(|t| [t[0] + off, t[1] + off, t[2] + off]));
    m
}

/// Nested offset shell as TWO components (sphere + inward offset sphere, both outward).
fn two_spheres() -> TriMesh {
    let mut a = revolve(&arc(1.0, -90.0, 90.0), 48);
    let b = revolve(&arc(0.97, -90.0, 90.0), 48);
    let off = a.positions.len() as u32;
    a.positions.extend(b.positions);
    a.triangles.extend(b.triangles.iter().map(|t| [t[0] + off, t[1] + off, t[2] + off]));
    a
}

fn closed_oriented(m: &TriMesh) -> bool {
    let mut d: HashMap<(u32, u32), u32> = HashMap::new();
    for t in &m.triangles {
        for i in 0..3 {
            *d.entry((t[i], t[(i + 1) % 3])).or_insert(0) += 1;
        }
    }
    d.iter().all(|(&(a, b), &c)| c == 1 && d.get(&(b, a)) == Some(&1))
}

#[test]
fn gm3_fixtures_are_what_they_claim() {
    for (name, m, comps) in [("double_wall_bowl", double_wall_bowl(), 1), ("thin_bowl", thin_bowl(), 1), ("sealed", sealed_double_wall(), 2), ("two_spheres", two_spheres(), 2)] {
        let t = topo_summary(&m);
        assert!(t.watertight, "{name}: {t:?}");
        assert!(closed_oriented(&m), "{name}");
        assert_eq!(fymesher_core::zip::topo(&m.triangles, m.n_verts()).components, comps, "{name}");
    }
}

#[test]
fn gm3_double_wall_bowl_one_component_loses_its_hidden_gap_and_stays_closed() {
    let m = double_wall_bowl();
    let v0 = signed_volume(&m);
    let (out, faces, rep) = self_shell(&m, &SelfShellParams::default()).unwrap();
    assert_eq!(faces.len(), out.n_faces());
    assert_eq!(rep.components_changed, 1, "{rep:?}");
    assert!(rep.faces_removed > m.n_faces() / 5, "{rep:?}");
    assert!(rep.bridge_faces > 0 && rep.loops_bridged == 2, "{rep:?}");
    assert!(rep.watertight_out, "{rep:?}");
    assert!(closed_oriented(&out));
    assert_eq!(fymesher_core::zip::topo(&out.triangles, out.n_verts()).components, 1);
    // the gap is filled: the solid grows towards the full thick bowl (radii 1.0 .. 0.94: 2/3 pi (1 - 0.94^3))
    let thick = 2.0 / 3.0 * std::f64::consts::PI * (1.0 - 0.94f64.powi(3));
    let v1 = signed_volume(&out);
    assert!(v1 > v0 * 1.2 && v1 < thick * 1.05, "volume {v0} -> {v1}, thick bowl {thick}");
    // a second run finds (almost) no hidden thin layer left
    let (_, _, rep2) = self_shell(&out, &SelfShellParams::default()).unwrap();
    assert!(rep2.hidden_thin_faces * 10 < rep.hidden_thin_faces, "{rep2:?} vs {rep:?}");
}

#[test]
fn gm3_deliberate_thin_bowl_is_unchanged() {
    let m = thin_bowl();
    let (out, _, rep) = self_shell(&m, &SelfShellParams::default()).unwrap();
    assert!(rep.thin_self_faces > m.n_faces() / 2, "the thin wall IS a thin self layer: {rep:?}");
    assert_eq!(rep.components_changed, 0, "{rep:?}");
    assert_eq!(out.positions, m.positions);
    assert_eq!(out.triangles, m.triangles);
}

#[test]
fn gm3_sealed_double_wall_and_two_component_offset_are_unchanged() {
    for m in [sealed_double_wall(), two_spheres()] {
        let (out, _, rep) = self_shell(&m, &SelfShellParams::default()).unwrap();
        assert_eq!(rep.components_changed, 0, "{rep:?}");
        assert_eq!(out.triangles, m.triangles);
        assert_eq!(out.positions, m.positions);
    }
}

#[test]
fn gm3_unpairable_rim_is_refused_not_opened() {
    // bridge bound too small for the 0.02 gap: the component must stay as it was (closed), never opened
    let m = double_wall_bowl();
    let p = SelfShellParams { max_bridge_rel: 1e-4, ..Default::default() };
    let (out, _, rep) = self_shell(&m, &p).unwrap();
    assert_eq!(rep.components_changed, 0, "{rep:?}");
    assert_eq!(rep.refused.get("rim_loops_unpaired"), Some(&1), "{rep:?}");
    assert_eq!(out.triangles, m.triangles);
}

#[test]
fn gm3_self_shell_is_deterministic() {
    let m = double_wall_bowl();
    let (a, _, _) = self_shell(&m, &SelfShellParams::default()).unwrap();
    let (b, _, _) = self_shell(&m, &SelfShellParams::default()).unwrap();
    assert_eq!(a.triangles, b.triangles);
    assert_eq!(a.positions, b.positions);
}

#[test]
fn gm3_params_are_checked() {
    for p in [
        SelfShellParams { min_region_share: 1.5, ..Default::default() },
        SelfShellParams { max_bridge_rel: 0.0, ..Default::default() },
        SelfShellParams { max_loops: 1, ..Default::default() },
    ] {
        assert!(self_shell(&double_wall_bowl(), &p).is_err());
    }
}

/// Arc like [`arc`] but with a radius that depends on the latitude (degrees).
fn arc_r(rad: impl Fn(f64) -> f64, from: f64, to: f64) -> Vec<(f64, f64)> {
    let steps = ((to - from).abs() / 2.0).round().max(1.0) as usize;
    (0..=steps)
        .map(|i| {
            let deg = from + (to - from) * i as f64 / steps as f64;
            let (phi, r) = (deg.to_radians(), rad(deg));
            (if deg.abs() >= 90.0 { 0.0 } else { r * phi.cos() }, r * phi.sin())
        })
        .collect()
}

/// FYM-GM3n (GLM-LE4 finding LE4-4 a): a vacuum-flask-like vessel as ONE closed component: two THICK slabs (0.1 each,
/// the thin bound is 0.02 x diag 3 = 0.06) with a WIDE hidden gap (0.1) open only at the rim; only a narrow band near
/// the bottom joint is thin (gap 0.02 below latitude -72). The hidden gap is a hidden region that reaches the accept
/// rule (it holds hidden thin faces) but most of its area is NOT a thin self layer: a deliberate hollow wall.
fn wide_gap_flask() -> TriMesh {
    let g = |deg: f64| if deg <= -72.0 { 0.88 } else if deg >= -60.0 { 0.8 } else { 0.8 + 0.08 * (-60.0 - deg) / 12.0 };
    let mut p = arc(1.0, -90.0, 0.0);
    p.extend(arc(0.9, 0.0, -80.0));
    p.extend(arc_r(g, -80.0, 0.0));
    p.extend(arc(0.7, 0.0, -90.0));
    revolve(&p, 48)
}

#[test]
fn gm3n_wide_gap_flask_keeps_its_hollow_the_thin_layer_share_decides() {
    let m = wide_gap_flask();
    assert!(topo_summary(&m).watertight && closed_oriented(&m));
    assert_eq!(fymesher_core::zip::topo(&m.triangles, m.n_verts()).components, 1);
    let (out, _, rep) = self_shell(&m, &SelfShellParams::default()).unwrap();
    // the fixture reaches the region rule: hidden thin faces exist (the narrow band) inside a hidden region
    assert!(rep.hidden_thin_faces > 0 && rep.regions > 0, "{rep:?}");
    // ... but no hidden region is mostly thin, so none is taken for a self offset layer: the hollow stays
    assert_eq!(rep.regions_removed, 0, "a wide (non-thin) hidden gap is not a self offset layer: {rep:?}");
    assert_eq!(rep.components_changed, 0, "{rep:?}");
    assert_eq!(out.positions, m.positions);
    assert_eq!(out.triangles, m.triangles);
}

// ------------------------------------------------------------------ clean.t210 `vis_proxy_above` (FYM-GM3, opt-in)

fn nested_spheres() -> TriMesh {
    let mut a = fymesher_core::primitives::icosphere(1.0, 4);
    let b = fymesher_core::primitives::icosphere(0.5, 4);
    let off = a.positions.len() as u32;
    a.positions.extend(b.positions);
    a.triangles.extend(b.triangles.iter().map(|t| [t[0] + off, t[1] + off, t[2] + off]));
    a
}

#[test]
fn gm3_vis_proxy_drops_the_deep_hidden_part_like_the_exact_test() {
    use fymesher_core::clean::{clean, CleanParams};
    let m = nested_spheres();
    // FYM-GM3n: since FYM-K1 the default clean KEEPS the nested sphere (a deliberate inner part, set aside before the
    // passes, so the proxy never sees it); the proxy's transfer is measured on the aggressive `inner_parts: drop` path
    // (the clean this test was written against). The keep path with the proxy on: tests/k1_inner_parts.rs.
    let drop = || CleanParams { inner_parts: "drop".into(), ..Default::default() };
    let exact = clean(&m, &drop(), &|_| {});
    let p = CleanParams { vis_proxy_above: 1_000, vis_proxy_faces: 1_000, ..drop() };
    let prox = clean(&m, &p, &|_| {});
    let vp = prox.1.passes[0].vis_proxy.as_ref().expect("the proxy ran in pass 0");
    assert!(vp.transferred > 0, "{vp:?}");
    // never more than the inner sphere (every outer face is seen)
    assert!(vp.transferred <= m.n_faces() / 2, "{vp:?}");
    assert_eq!(exact.0.triangles, prox.0.triangles, "same kept set");
    assert_eq!(exact.0.positions, prox.0.positions);
    // below the threshold nothing changes and the report keeps its bytes
    let q = CleanParams { vis_proxy_above: 10_000_000, ..drop() };
    let r = clean(&m, &q, &|_| {});
    assert!(r.1.passes[0].vis_proxy.is_none());
    assert_eq!(r.0.triangles, exact.0.triangles);
    let js = serde_json::to_string(&exact.1.params).unwrap();
    assert!(!js.contains("vis_proxy"), "default params dump keeps its bytes: {js}");
}

/// The router step: an empty mesh (a clean that dropped every face: the H1 weld-collapse fixtures in the
/// consolidation recipe) is a typed error naming the step, like every module (framework rule), not a panic; the bowl
/// changes through the module.
#[test]
fn gm3_router_step_refuses_an_empty_mesh_and_runs_on_the_bowl() {
    use fymesher_core::asset::{Asset, Provenance};
    use fymesher_core::registry::Registry;
    use fymesher_core::router::{execute, parse_recipe_str, plan_recipe, ExecOpts};
    let reg = Registry::builtin();
    let r = parse_recipe_str(r#"{"recipe": 1, "id": "ss", "steps": [{"do": "run", "id": "s", "module": "skin.self_shell"}]}"#)
        .unwrap();
    let plan = plan_recipe(&r, &reg).unwrap();
    let mut a = Asset::from_mesh(TriMesh::new(Vec::new(), Vec::new()), Provenance::Synthetic);
    let e = match execute(&plan, &mut a, &reg, ExecOpts::default()) {
        Ok(_) => panic!("an empty mesh must be a typed error"),
        Err(e) => e.to_string(),
    };
    assert!(e.contains("skin.self_shell") && e.contains("no faces"), "{e}");
    let bowl = double_wall_bowl();
    let n = bowl.n_faces();
    let mut b = Asset::from_mesh(bowl, Provenance::Synthetic);
    execute(&plan, &mut b, &reg, ExecOpts::default()).unwrap();
    assert!(b.tri().unwrap().n_faces() < n, "the module did not change the double-wall bowl");
}

/// UV sphere, outward winding (the same construction as tests/k1_inner_parts.rs `sphere`).
fn uv_sphere(r: f64, stacks: usize, slices: usize) -> TriMesh {
    let mut p = vec![[0.0, 0.0, r]];
    for i in 1..stacks {
        let th = std::f64::consts::PI * i as f64 / stacks as f64;
        for j in 0..slices {
            let ph = 2.0 * std::f64::consts::PI * j as f64 / slices as f64;
            p.push([r * th.sin() * ph.cos(), r * th.sin() * ph.sin(), r * th.cos()]);
        }
    }
    p.push([0.0, 0.0, -r]);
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
    TriMesh::new(p, t)
}

/// FYM-GM3n (GLM-LE4 finding LE4-4 b): a UV sphere (radius 1, `stacks` x 2`stacks`) whose faces with centroid z >= `zc`
/// are cut away (an open window), over a nested UV sphere of radius 0.85 (`stacks`/2 x `stacks`): the inner sphere's
/// top and the outer sphere's inside are SEEN through the window, the rest of the inner sphere is hidden. The
/// visibility boundary runs across the coarse proxy's faces.
fn windowed_sphere(zc: f64, stacks: usize) -> TriMesh {
    let a = uv_sphere(1.0, stacks, 2 * stacks);
    let z = |v: u32| a.positions[v as usize][2];
    let mut remap = vec![u32::MAX; a.positions.len()];
    let mut pos = Vec::new();
    let mut tris: Vec<[u32; 3]> = Vec::new();
    for t in a.triangles.iter().filter(|t| (z(t[0]) + z(t[1]) + z(t[2])) / 3.0 < zc) {
        tris.push(t.map(|v| {
            if remap[v as usize] == u32::MAX {
                remap[v as usize] = pos.len() as u32;
                pos.push(a.positions[v as usize]);
            }
            remap[v as usize]
        }));
    }
    let b = uv_sphere(0.85, stacks / 2, stacks);
    let off = pos.len() as u32;
    pos.extend(b.positions);
    tris.extend(b.triangles.iter().map(|t| [t[0] + off, t[1] + off, t[2] + off]));
    TriMesh::new(pos, tris)
}

/// The proxy's 2-ring "seen" margin: a pass face whose nearest proxy face is hidden but lies within two vertex rings
/// of a SEEN proxy face is tested with its own rays. Without the margin the transfer drops faces the exact test keeps
/// (measured with a margin-less build: 1 to 5 faces fewer on these four cases); with it the pass-0 visibility keeps
/// exactly the faces the exact test keeps.
#[test]
fn gm3n_vis_proxy_margin_keeps_faces_seen_next_to_the_deep_region() {
    use fymesher_core::clean::{clean, CleanParams};
    let base = CleanParams { inner_parts: "drop".into(), ..Default::default() };
    let mut transferred = 0;
    for (zc, stacks, pf) in [(0.0, 64, 1_000usize), (0.0, 64, 3_000), (0.0, 64, 6_000), (0.6, 48, 1_000)] {
        let m = windowed_sphere(zc, stacks);
        let exact = clean(&m, &base, &|_| {});
        let p = CleanParams { vis_proxy_above: 1_000, vis_proxy_faces: pf, ..base.clone() };
        let prox = clean(&m, &p, &|_| {});
        let vp = prox.1.passes[0].vis_proxy.as_ref().expect("the proxy ran in pass 0");
        transferred += vp.transferred;
        assert_eq!(
            exact.1.passes[0].kept_after_visibility,
            prox.1.passes[0].kept_after_visibility,
            "window z >= {zc}, {stacks} stacks, proxy {pf} faces: a face the exact test keeps was dropped on the proxy's word: {vp:?}"
        );
    }
    assert!(transferred > 0, "the proxy transferred no verdict (the test would show nothing)");
}
