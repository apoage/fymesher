//! FYM-L1b-2: the core functions that took over the CLI-side logic (`io::load_checked`, `io::validate`,
//! `drivers::load::weld`, `Asset::load`, the base loaders / writers, `drivers::{decimate, remesh_budgeted,
//! field_chain, visibility_checked, quad::run_route_a}`), called directly, without the CLI. Byte identity with the
//! legacy CLI is the job of `crates/fymesher-cli/tests/legacy_golden.rs`; these tests pin each function's own contract
//! (wording, order of the checks, which inputs it asks for and when).

use std::cell::{Cell, RefCell};
use std::path::{Path, PathBuf};

use fymesher_core::asset::{Asset, LoadOpts, Provenance, Weld};
use fymesher_core::drivers::{self, decimate::DecimateMode, decimate::DecimateRun, field::FieldChain, field::FieldSources};
use fymesher_core::primitives::{cube, icosphere};
use fymesher_core::quad::{self, QuadParams};
use fymesher_core::registry::{Registry, Writable};
use fymesher_core::{io, remesh_isotropic, Error, IsotropicParams, TriMesh, VisParams};

fn tmpdir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("fym_drivers_{}_{}", std::process::id(), tag));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn tet() -> TriMesh {
    TriMesh::new(
        vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        vec![[0, 2, 1], [0, 1, 3], [1, 2, 3], [0, 3, 2]],
    )
}

fn msg(e: Error) -> String {
    match e {
        Error::Invalid(s) => s,
        other => format!("not Invalid: {other}"),
    }
}

// ------------------------------------------------------------------------------------------------ io::validate

/// The checks of the CLI's `load_raw`, in its order, on meshes built in memory (no file IO).
#[test]
fn validate_checks_in_cli_order() {
    io::validate(&tet()).unwrap();
    let e = |m: &TriMesh| msg(io::validate(m).expect_err("must fail"));
    assert_eq!(e(&TriMesh::default()), "the mesh has no faces (empty file or no triangle geometry)");
    let mut nan = tet();
    nan.positions[1][2] = f64::NAN;
    nan.positions[2][0] = f64::INFINITY;
    assert_eq!(e(&nan), "the mesh has 2 vertices with NaN/inf coordinates; fix or remove them first");
    let mut huge = tet();
    huge.positions[3][1] = -1e39;
    assert_eq!(e(&huge), "the mesh has 1 vertices with coordinates beyond the f32 range (|x| > 3.4e38); rescale the mesh");
    let mut oob = tet();
    oob.triangles[2][1] = 4;
    assert_eq!(e(&oob), "the mesh has faces referencing missing vertices");
    let flat = TriMesh::new(vec![[0.0; 3], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]], vec![[0, 1, 2], [2, 1, 0]]);
    assert_eq!(e(&flat), "the mesh is degenerate: all 2 faces have zero area");
    // order: non-finite before out-of-range indices (and the area, which would index out of range, comes last)
    let mut both = oob.clone();
    both.positions[0][0] = f64::NAN;
    assert_eq!(e(&both), "the mesh has 1 vertices with NaN/inf coordinates; fix or remove them first");
    let mut oob_flat = flat.clone();
    oob_flat.triangles[0][0] = 9;
    assert_eq!(e(&oob_flat), "the mesh has faces referencing missing vertices");
}

// ------------------------------------------------------------------------------------------------ io::load_checked

#[test]
fn load_checked_wording_names_the_path() {
    let d = tmpdir("checked");
    let reg = Registry::builtin();
    let e = |p: &Path| msg(io::load_checked(p, &reg).expect_err("must fail"));
    let missing = d.join("none.obj");
    assert_eq!(e(&missing), format!("input file '{}' not found", missing.display()));
    // the existence check comes before the extension check
    assert_eq!(e(&d.join("none.stl")), format!("input file '{}' not found", d.join("none.stl").display()));
    assert_eq!(e(&d), format!("input file '{}' is a directory, expected a file", d.display()));
    let stl = d.join("m.stl");
    std::fs::write(&stl, "solid x").unwrap();
    assert_eq!(e(&stl), format!("unsupported input extension .stl for '{}' (use .obj, .glb, .gltf or .ply)", stl.display()));
    let noext = d.join("mesh");
    std::fs::write(&noext, "v 0 0 0").unwrap();
    assert_eq!(e(&noext), format!("unsupported input extension (none) for '{}' (use .obj, .glb, .gltf or .ply)", noext.display()));
    let bad_glb = d.join("bad.glb");
    std::fs::write(&bad_glb, b"not a glb").unwrap();
    assert!(e(&bad_glb).starts_with(&format!("cannot read '{}': ", bad_glb.display())), "{}", e(&bad_glb));
    let empty = d.join("empty.obj");
    std::fs::write(&empty, "v 0 0 0\n").unwrap();
    assert_eq!(e(&empty), format!("'{}' has no faces (empty file or no triangle geometry)", empty.display()));
    let ok = d.join("ok.OBJ");
    io::save_obj(&ok, &tet()).unwrap();
    assert_eq!(io::load_checked(&ok, &reg).unwrap().n_faces(), 4);
}

// ------------------------------------------------------------------------------------------------ weld

/// Two triangles with a duplicated (coincident) vertex pair, 1e-3 apart from a third almost-duplicate.
fn dup_mesh() -> TriMesh {
    TriMesh::new(
        vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0005, 0.0]],
        vec![[0, 1, 2], [3, 4, 5]],
    )
}

#[test]
fn weld_variants_are_the_cli_semantics() {
    let w = |m: TriMesh, v: Weld| drivers::load::weld(m, v);
    assert_eq!(w(dup_mesh(), Weld::Raw).unwrap().n_verts(), 6);
    assert_eq!(w(dup_mesh(), Weld::Exact).unwrap().n_verts(), 5);
    // Tol <= 0 (or NaN) welds exact duplicates, like the CLI's --weld <= 0
    for t in [0.0, -1.0, f64::NAN] {
        assert_eq!(w(dup_mesh(), Weld::Tol(t)).unwrap(), w(dup_mesh(), Weld::Exact).unwrap(), "{t}");
    }
    assert_eq!(w(dup_mesh(), Weld::Tol(1e-2)).unwrap().n_verts(), 4);
    let e = msg(w(dup_mesh(), Weld::Tol(10.0)).err().unwrap());
    assert_eq!(e, "--weld 10 collapsed the mesh to 0 faces (use a tolerance well below the mesh size)");
    let e = msg(w(dup_mesh(), Weld::Tol(1e7)).err().unwrap());
    assert_eq!(e, "--weld 1e7 collapsed the mesh to 0 faces (use a tolerance well below the mesh size)");
    // KeepFaces keeps the face count and order even where a tolerance weld collapses everything
    let k = w(dup_mesh(), Weld::KeepFaces(10.0)).unwrap();
    assert_eq!(k.n_faces(), 2);
    assert_eq!(k, fymesher_core::visibility::weld_keep_faces(&dup_mesh(), 10.0));
}

// ------------------------------------------------------------------------------------------------ Asset::load

/// A .gltf + .bin pair with the same geometry as `io::save_glb` writes (the GLB's JSON with an external buffer).
fn write_gltf(dir: &Path, m: &TriMesh) -> PathBuf {
    let glb = dir.join("for_gltf.glb");
    io::save_glb(&glb, m).unwrap();
    let b = std::fs::read(&glb).unwrap();
    let u = |i: usize| u32::from_le_bytes(b[i..i + 4].try_into().unwrap()) as usize;
    let jl = u(12);
    let mut v: serde_json::Value = serde_json::from_slice(&b[20..20 + jl]).unwrap();
    let bo = 20 + jl;
    let bin = &b[bo + 8..bo + 8 + u(bo)];
    v["buffers"][0]["uri"] = "m.bin".into();
    std::fs::write(dir.join("m.bin"), bin).unwrap();
    let p = dir.join("m.gltf");
    std::fs::write(&p, serde_json::to_vec(&v).unwrap()).unwrap();
    p
}

#[test]
fn asset_load_obj_gltf_glb_and_unknown_extension() {
    let d = tmpdir("asset");
    let reg = Registry::builtin();
    let opts = LoadOpts { weld: Weld::Exact, provenance: Provenance::Synthetic };
    let obj = d.join("m.obj");
    io::save_obj(&obj, &tet()).unwrap();
    let glb = d.join("m.glb");
    io::save_glb(&glb, &tet()).unwrap();
    let gltf = write_gltf(&d, &tet());
    for p in [&obj, &glb, &gltf] {
        let a = Asset::load(p, &opts, &reg).unwrap_or_else(|e| panic!("{}: {e}", p.display()));
        // the exact weld renumbers vertices: compare with load_checked + TriMesh::weld(0.0) of the same file
        let mut want = io::load_checked(p, &reg).unwrap();
        want.weld(0.0);
        assert_eq!(a.tri().unwrap(), &want, "{}", p.display());
        assert_eq!((a.tri().unwrap().n_faces(), a.tri().unwrap().n_verts()), (4, 4));
        assert_eq!((a.surface_gen(), a.provenance), (0, Provenance::Synthetic));
        let inp = a.input.as_ref().expect("input info");
        let bytes = std::fs::read(p).unwrap();
        assert_eq!(inp.path, *p);
        assert_eq!(inp.bytes, bytes.len() as u64);
        assert_eq!(inp.file_hash.0, fymesher_core::visibility::fnv1a64(&mut bytes.as_slice()).unwrap());
    }
    // the weld variant is applied (Raw keeps the GLB's per-face vertices as loaded)
    let raw = Asset::load(&glb, &LoadOpts { weld: Weld::Raw, provenance: Provenance::Unknown }, &reg).unwrap();
    assert_eq!(raw.tri().unwrap(), &io::load_gltf(&glb).unwrap());
    // an unknown extension: the CLI's message, extensions in REGISTRATION order (obj, then gltf's glb + gltf)
    let stl = d.join("m.stl");
    std::fs::write(&stl, "solid x").unwrap();
    let e = msg(Asset::load(&stl, &opts, &reg).err().unwrap());
    assert_eq!(e, format!("unsupported input extension .stl for '{}' (use .obj, .glb, .gltf or .ply)", stl.display()));
    // a weld that collapses the mesh is an error of the load
    let e = msg(Asset::load(&obj, &LoadOpts { weld: Weld::Tol(5.0), provenance: Provenance::Unknown }, &reg).err().unwrap());
    assert!(e.starts_with("--weld 5 collapsed"), "{e}");
}

// ------------------------------------------------------------------------------------------------ base writers

#[test]
fn base_writers_write_the_io_bytes() {
    let d = tmpdir("writers");
    let reg = Registry::builtin();
    let m = icosphere(1.0, 1);
    for ext in ["obj", "glb"] {
        let (a, b) = (d.join(format!("a.{ext}")), d.join(format!("b.{ext}")));
        let w = Writable::Tri(&m);
        let wr = reg.writer_for(&a, &w, None).unwrap();
        assert_eq!(wr.id(), ext);
        wr.write(&a, &w).unwrap();
        io::save(&b, &m).unwrap();
        assert_eq!(std::fs::read(&a).unwrap(), std::fs::read(&b).unwrap(), "{ext}");
        // asked by id for a polygon mesh: refused, nothing written
        let p = fymesher_core::quad::poly::PolyMesh::from_tri(&m);
        assert!(reg.writer_for(&a, &Writable::Poly(&p), Some(ext)).is_err());
        let e = msg(wr.write(&d.join("c.x"), &Writable::Poly(&p)).err().unwrap());
        assert!(e.starts_with(&format!("writer {ext} cannot write")), "{e}");
    }
}

// ------------------------------------------------------------------------------------------------ decimate

/// Two icospheres touching at ONE shared vertex (a pinch vertex).
fn pinched_spheres() -> TriMesh {
    let a = icosphere(1.0, 2);
    let b = icosphere(1.0, 2);
    let imax = (0..a.n_verts()).max_by(|&i, &j| a.positions[i][0].total_cmp(&a.positions[j][0])).unwrap();
    let jmin = (0..b.n_verts()).min_by(|&i, &j| b.positions[i][0].total_cmp(&b.positions[j][0])).unwrap();
    let off: [f64; 3] = std::array::from_fn(|k| a.positions[imax][k] - b.positions[jmin][k]);
    let mut pos = a.positions.clone();
    let mut map = Vec::new();
    for (j, p) in b.positions.iter().enumerate() {
        if j == jmin {
            map.push(imax as u32);
        } else {
            map.push(pos.len() as u32);
            pos.push([p[0] + off[0], p[1] + off[1], p[2] + off[2]]);
        }
    }
    let mut tri = a.triangles.clone();
    tri.extend(b.triangles.iter().map(|t| [map[t[0] as usize], map[t[1] as usize], map[t[2] as usize]]));
    TriMesh::new(pos, tri)
}

#[test]
fn decimate_driver_splits_pinch_vertices_then_decimates() {
    let m = pinched_spheres();
    let r = drivers::decimate(m.clone(), 200, DecimateMode::plain_legacy(30.0, 50.0));
    assert_eq!(r.pinch_vertices_split, 1);
    let mut s = m.clone();
    s.split_pinch_vertices();
    let p = fymesher_core::decimate::DecimateParams { target_faces: 200, crease_deg: 30.0, crease_weight: 50.0, ..Default::default() };
    let (d, st) = fymesher_core::decimate::decimate(&s, &p);
    assert_eq!(r.mesh, d, "pinch split, then QEM with only crease deg / weight set");
    let DecimateRun::Plain(rst) = &r.run else { panic!("plain") };
    let no_secs = |v: serde_json::Value| {
        let mut v = v;
        v.as_object_mut().unwrap().remove("seconds");
        v
    };
    assert_eq!(no_secs(serde_json::to_value(rst).unwrap()), no_secs(serde_json::to_value(&st).unwrap()));
    assert!(r.mesh.n_faces() <= 200);
    // the working copy gets the driver's target_faces, whatever its params said
    let wp = fymesher_core::decimate::WorkParams { target_faces: 7, ..Default::default() };
    let r = drivers::decimate(m.clone(), 300, DecimateMode::Work(wp.clone()));
    let DecimateRun::Work { params, .. } = &r.run else { panic!("work") };
    assert_eq!(params.target_faces, 300);
    let (d, _) = fymesher_core::decimate::working_copy(&s, &fymesher_core::decimate::WorkParams { target_faces: 300, ..wp });
    assert_eq!(r.mesh, d);
    assert_eq!(r.pinch_vertices_split, 1);
}

// ------------------------------------------------------------------------------------------------ remesh_budgeted

fn budget(features: &str, target_faces: Option<usize>) -> drivers::remesh::RemeshBudget {
    drivers::remesh::RemeshBudget {
        target_edge: None,
        target_faces,
        target_rel: None,
        iterations: 3,
        feature_angle: 35.0,
        features: features.into(),
        predecimate: None,
        budget_iterations: 3,
        ..Default::default()
    }
}

/// Three triangles on one edge (non-manifold) + a closed tet elsewhere.
fn nonmanifold() -> TriMesh {
    let mut m = tet();
    let o = m.n_verts() as u32;
    m.positions.extend([[5.0, 0.0, 0.0], [6.0, 0.0, 0.0], [5.0, 1.0, 0.0], [5.0, -1.0, 0.0], [5.0, 0.0, 1.0]]);
    m.triangles.extend([[o, o + 1, o + 2], [o + 1, o, o + 3], [o, o + 1, o + 4]]);
    m
}

#[test]
fn remesh_budgeted_refusals_in_cli_order() {
    let called = Cell::new(0);
    let log = |_: &str| {};
    // non-manifold input: refused before the guides are asked for
    let e = drivers::remesh_budgeted(nonmanifold(), &budget("bogus", Some(10)), || {
        called.set(called.get() + 1);
        Ok(None)
    }, &log)
    .err()
    .unwrap();
    assert_eq!(e.to_string(), "topology: input has 1 non-manifold edge (3+ faces per edge); run fymesher clean first");
    assert_eq!(called.get(), 0);
    // the guides error comes before the features error ...
    let e = drivers::remesh_budgeted(icosphere(1.0, 2), &budget("bogus", Some(100)), || Err(Error::Invalid("guides!".into())), &log);
    assert_eq!(msg(e.err().unwrap()), "guides!");
    // ... which comes before the cleanup refusal
    // one face with the opposite winding: inconsistent edges, no non-manifold edge
    let mut degen = icosphere(1.0, 2);
    degen.triangles[0].swap(1, 2);
    let e = drivers::remesh_budgeted(degen.clone(), &budget("bogus", Some(100)), || Ok(None), &log);
    assert_eq!(msg(e.err().unwrap()), "features bogus: voting | dihedral");
    let e = drivers::remesh_budgeted(degen, &budget("dihedral", Some(100)), || Ok(None), &log).err().unwrap();
    assert!(
        e.to_string().starts_with("topology: input needs cleanup first: 0 non-manifold, ") && e.to_string().ends_with("(run fymesher clean)"),
        "{e}"
    );
}

#[test]
fn remesh_budgeted_runs_the_budget_loop_and_logs_the_refine_note() {
    let m = icosphere(1.0, 3); // 1,280 faces
    let notes = RefCell::new(Vec::<String>::new());
    let log = |s: &str| notes.borrow_mut().push(s.to_string());
    let r = drivers::remesh_budgeted(m.clone(), &budget("dihedral", Some(600)), || Ok(None), &log).unwrap();
    assert!(notes.borrow().is_empty());
    assert!(r.predecimate.is_none(), "below the 60,000-face pre-decimation floor");
    assert_eq!(r.pinch_vertices_split, 0);
    // the first edge comes from the area and the budget; each further run rescales by sqrt(faces / target)
    let l0 = fymesher_core::remesh::edge_for_faces(m.area(), 600);
    assert_eq!(r.target_edge, l0);
    assert_eq!(r.budget_runs[0].0, l0);
    for w in r.budget_runs.windows(2) {
        let ratio = w[0].1 as f64 / 600.0;
        assert!(!(0.9..=1.1).contains(&ratio), "a run after one inside the band: {:?}", r.budget_runs);
        assert_eq!(w[1].0, w[0].0 * ratio.sqrt());
    }
    assert!(r.budget_runs.len() <= 4);
    assert_eq!(r.budget_runs.last().unwrap().1, r.mesh.n_faces());
    // the same chain by hand: the last run's mesh
    let fm = fymesher_core::remesh::isotropic::FeatureMode::Dihedral;
    let p = IsotropicParams { target_edge: r.budget_runs.last().unwrap().0, iterations: 3, feature_angle_deg: 35.0, features: fm, ..Default::default() };
    assert_eq!(remesh_isotropic(&m, &p, None).unwrap().0, r.mesh);
    let d = fymesher_core::metrics::distance(&m, &r.mesh);
    assert_eq!(serde_json::to_value(d).unwrap(), serde_json::to_value(r.distance_to_input).unwrap());
    // a budget above the input: the refine note
    let _ = drivers::remesh_budgeted(icosphere(1.0, 1), &budget("dihedral", Some(300)), || Ok(None), &log).unwrap();
    assert_eq!(*notes.borrow(), ["note: --target-faces 300 exceeds the input face count 80; the mesh will be refined"]);
}

#[test]
fn remesh_budgeted_predecimates_to_the_given_face_count() {
    let m = icosphere(1.0, 3);
    let mut b = budget("dihedral", None);
    b.predecimate = Some(500);
    b.target_rel = Some(0.2);
    let r = drivers::remesh_budgeted(m.clone(), &b, || Ok(None), &|_| {}).unwrap();
    let st = r.predecimate.as_ref().expect("pre-decimated");
    let (d, _) = fymesher_core::decimate::decimate(&m, &fymesher_core::decimate::DecimateParams { target_faces: 500, crease_deg: 35.0, ..Default::default() });
    assert_eq!(serde_json::to_value(st).unwrap()["faces_out"], serde_json::json!(d.n_faces()));
    // --target-rel: the edge from the bounding box of the PRE-DECIMATED mesh; one run (no face budget)
    assert_eq!(r.target_edge, 0.2 * d.bbox_diag());
    assert_eq!(r.budget_runs.len(), 1);
}

// ------------------------------------------------------------------------------------------------ field_chain

struct Calls {
    save: Cell<usize>,
    guides: Cell<usize>,
    voting: Cell<usize>,
    params: Cell<usize>,
}

fn sources<'a>(c: &'a Calls, guides_err: bool) -> FieldSources<'a> {
    FieldSources {
        save_work: Box::new(move |_m: &TriMesh| {
            c.save.set(c.save.get() + 1);
            Ok(())
        }),
        guides: Box::new(move || {
            c.guides.set(c.guides.get() + 1);
            if guides_err {
                Err(Error::Invalid("guides!".into()))
            } else {
                Ok(None)
            }
        }),
        voting: Box::new(move || {
            c.voting.set(c.voting.get() + 1);
            Ok(Default::default())
        }),
        params: Box::new(move || {
            c.params.set(c.params.get() + 1);
            Ok(Default::default())
        }),
    }
}

fn calls() -> Calls {
    Calls { save: Cell::new(0), guides: Cell::new(0), voting: Cell::new(0), params: Cell::new(0) }
}

#[test]
fn field_chain_asks_for_its_inputs_where_the_cli_did() {
    let t0 = std::time::Instant::now();
    let chain = |features, predecimate| FieldChain { predecimate, features, feature_angle: 35.0, thin_bands: 8, thin_min_edges: 3, parallel_nms: 0.0 };
    // a bogus feature mode: guides asked, params not
    let c = calls();
    let e = drivers::field_chain(icosphere(1.0, 2), &chain("bogus", None), t0, sources(&c, false)).err().unwrap();
    assert_eq!(msg(e), "features bogus: voting | dihedral | none");
    assert_eq!((c.save.get(), c.guides.get(), c.voting.get(), c.params.get()), (0, 1, 0, 0));
    // the guides error comes first (after the pre-decimation, whose work mesh is already saved)
    let c = calls();
    let e = drivers::field_chain(icosphere(1.0, 3), &chain("bogus", Some(400)), t0, sources(&c, true)).err().unwrap();
    assert_eq!(msg(e), "guides!");
    assert_eq!((c.save.get(), c.guides.get()), (1, 1));
    // dihedral: no voting params; the work mesh is saved even when the pre-decimation had nothing to do
    let c = calls();
    let r = drivers::field_chain(icosphere(1.0, 2), &chain("dihedral", Some(10_000)), t0, sources(&c, false)).unwrap();
    assert_eq!((c.save.get(), c.guides.get(), c.voting.get(), c.params.get()), (1, 1, 0, 1));
    assert!(r.predecimate.is_none());
    assert_eq!(r.mesh.n_faces(), 320);
    // voting: the voting params are asked for; no pre-decimation, no save
    let c = calls();
    let r = drivers::field_chain(icosphere(1.0, 2), &chain("voting", None), t0, sources(&c, false)).unwrap();
    assert_eq!((c.save.get(), c.guides.get(), c.voting.get(), c.params.get()), (0, 1, 1, 1));
    assert_eq!(r.field.directions().len(), 320);
}

#[test]
fn field_chain_predecimates_and_thins_like_the_cli() {
    let t0 = std::time::Instant::now();
    let m = pinched_spheres();
    let c = calls();
    // 5 degrees: nearly every edge is a feature, so the bands are dense and thinning must remove edges
    let p = FieldChain { predecimate: Some(400), features: "dihedral", feature_angle: 5.0, thin_bands: 8, thin_min_edges: 3, parallel_nms: 0.0 };
    let r = drivers::field_chain(m.clone(), &p, t0, sources(&c, false)).unwrap();
    let (pinch, _) = r.predecimate.as_ref().expect("pre-decimated");
    assert_eq!(*pinch, 1);
    let mut s = m.clone();
    s.split_pinch_vertices();
    let (d, _) = fymesher_core::decimate::decimate(&s, &fymesher_core::decimate::DecimateParams { target_faces: 400, crease_deg: 5.0, ..Default::default() });
    assert_eq!(r.mesh, d);
    // features as detected, then thinned (cluster_hops of the default params) and dropped below thin_min_edges
    let fs = fymesher_core::detect_features(&d, 5.0);
    assert_eq!(r.feature_edges_before_thinning, fs.edges.len());
    let (t, removed) = fymesher_core::features::thin_bands(&d, &fs, fymesher_core::field::FieldParams::default().cluster_hops, 3, 8);
    assert_eq!(r.thin_bands_removed, removed);
    assert!(removed > 0, "the fixture must exercise the thinning");
    assert_eq!(r.features.edges, t.edges);
    assert_eq!(r.parallel_dropped, 0);
    assert_eq!(r.params, fymesher_core::field::FieldParams::default());
}

// ------------------------------------------------------------------------------------------------ visibility_checked

#[test]
fn visibility_checked_checks_the_views_before_loading() {
    let reg = Registry::builtin();
    let t0 = std::time::Instant::now();
    let p = VisParams { dirs: 3, ..Default::default() };
    let e = drivers::visibility_checked(Path::new("no/such/file.obj"), &p, 0.0, &reg, t0).err().unwrap();
    assert!(msg(e).starts_with("dirs 3: the full sphere needs an even number of directions"));
    let e = drivers::visibility_checked(Path::new("no/such/file.obj"), &VisParams::default(), 0.0, &reg, t0).err().unwrap();
    assert_eq!(msg(e), "input file 'no/such/file.obj' not found");
}

#[test]
fn visibility_checked_keeps_faces_and_hides_the_inner_shell() {
    let d = tmpdir("vis");
    let outer = icosphere(1.0, 2);
    let mut m = outer.clone();
    let n = m.n_verts() as u32;
    m.positions.extend(outer.positions.iter().map(|p| [p[0] * 0.5, p[1] * 0.5, p[2] * 0.5]));
    m.triangles.extend(outer.triangles.iter().map(|t| [t[0] + n, t[1] + n, t[2] + n]));
    let p = d.join("ds.glb");
    io::save_glb(&p, &m).unwrap();
    let reg = Registry::builtin();
    let t0 = std::time::Instant::now();
    let r = drivers::visibility_checked(&p, &VisParams::default(), 1e-9, &reg, t0).unwrap();
    assert_eq!(r.mesh.n_faces(), 640);
    assert_eq!(r.mesh, fymesher_core::visibility::weld_keep_faces(&io::load_checked(&p, &reg).unwrap(), 1e-9));
    assert_eq!(r.vis.score.len(), 640);
    assert!(r.vis.score[320..].iter().all(|&s| s == 0.0) && r.vis.score[..320].iter().all(|&s| s > 0.0));
    assert_eq!(r.hidden.faces, 640);
    assert!(r.t_load <= r.t_weld && r.t_weld <= r.t_vis && r.t_vis <= r.t_rep);
}

// ------------------------------------------------------------------------------------------------ quad::run_route_a

#[test]
fn route_a_driver_checks_every_lod_and_only_an_applied_symmetry() {
    let (m, _) = remesh_isotropic(&cube(), &IsotropicParams { target_edge: 0.03, iterations: 8, ..Default::default() }, None).unwrap();
    let params = |g: Option<&str>| QuadParams {
        refit: quad::refit::RefitParams { samples: 40_000, ..Default::default() },
        guides: g.map(|s| fymesher_core::Guides::from_json(s).unwrap()),
        ..Default::default()
    };
    // no guides: no checks; the LODs are quad_remesh_guided's
    let qp = params(None);
    let a = drivers::quad::run_route_a(&m, Some(m.clone()), &[192, 96], &qp, &quad::RouteA).unwrap();
    assert!(a.checks.is_empty());
    let (lods, _, wm) = quad::guided::quad_remesh_guided(&m, Some(m.clone()), &[192, 96], &qp, &quad::RouteA).unwrap();
    assert_eq!(a.lods.iter().map(|l| (&l.positions, &l.faces)).collect::<Vec<_>>(), lods.iter().map(|l| (&l.positions, &l.faces)).collect::<Vec<_>>());
    assert_eq!(a.work, wm);
    // a symmetry plane the gate skips (the cube is not symmetric at x = -0.2): every LOD is checked, without a mirror
    let qp = params(Some(r#"{"version":1,"symmetry":{"axis":"x","offset":-0.2,"tolerance":0.001}}"#));
    let a = drivers::quad::run_route_a(&m, Some(m.clone()), &[192, 96], &qp, &quad::RouteA).unwrap();
    assert!(!a.report.guides.as_ref().unwrap().symmetry_gate.as_ref().unwrap().applied);
    assert_eq!(a.checks.iter().map(|c| c.0).collect::<Vec<_>>(), [0, 1]);
    assert!(a.checks.iter().all(|(_, c)| c.mirror.is_none()));
    // an applied symmetry is checked (mirror check present)
    let qp = params(Some(r#"{"version":1,"symmetry":{"axis":"x","offset":0.0,"tolerance":0.001}}"#));
    let a = drivers::quad::run_route_a(&m, Some(m.clone()), &[192, 96], &qp, &quad::RouteA).unwrap();
    assert!(a.report.guides.as_ref().unwrap().symmetry_gate.as_ref().unwrap().applied);
    assert_eq!(a.checks.len(), 2);
    assert!(a.checks.iter().all(|(_, c)| c.mirror.is_some()));
    // guide_checks is the same computation on the run's outputs
    let again = drivers::quad::guide_checks(&a.lods, &a.report, &a.work, &qp);
    assert_eq!(serde_json::to_value(again.iter().map(|c| &c.1).collect::<Vec<_>>()).unwrap(),
               serde_json::to_value(a.checks.iter().map(|c| &c.1).collect::<Vec<_>>()).unwrap());
}

// ------------------------------------------------------------------------------------------------ FYM-L1b-3 N7 (S2) + S1 + N1 + N3

/// REV-FYM-L1b-2 S2 (1/2): `remesh_budgeted` splits pinch vertices before remeshing (kills mutant o1 without the CLI).
#[test]
fn remesh_budgeted_splits_pinch_vertices() {
    let m = pinched_spheres();
    let r = drivers::remesh_budgeted(m, &budget("dihedral", Some(200)), || Ok(None), &|_| {}).unwrap();
    assert_eq!(r.pinch_vertices_split, 1);
    assert_eq!(fymesher_core::topology_report(&r.mesh).nonmanifold_edges, 0);
}

/// REV-FYM-L1b-2 S2 (2/2): default pre-decimate rule `(40 * target_faces).max(60_000)` on an 81,920-face input (kills
/// mutant o2 `max(50_000)` and factor mutants without the CLI).
#[test]
fn remesh_budgeted_default_predecimate_floor_and_factor() {
    let m = icosphere(1.0, 6); // 81,920 faces
    assert_eq!(m.n_faces(), 81_920);
    let mut b_floor = budget("dihedral", Some(500));
    b_floor.iterations = 0;
    b_floor.budget_iterations = 0;
    let r_floor = drivers::remesh_budgeted(m.clone(), &b_floor, || Ok(None), &|_| {}).unwrap();
    assert_eq!(r_floor.predecimate.expect("predecimated to 60k floor").faces_out, 60_000);
    assert_eq!(r_floor.mesh.n_faces(), 60_000, "0-iter floor mesh face count must match predecimate");
    assert!(fymesher_core::topology_report(&r_floor.mesh).closed_manifold, "floor mesh must stay closed");

    let mut b_factor = budget("dihedral", Some(2_000));
    b_factor.iterations = 0;
    b_factor.budget_iterations = 0;
    let r_factor = drivers::remesh_budgeted(m, &b_factor, || Ok(None), &|_| {}).unwrap();
    assert_eq!(r_factor.predecimate.expect("predecimated to 40 * 2000 = 80k").faces_out, 80_000);
    assert_eq!(r_factor.mesh.n_faces(), 80_000, "0-iter factor mesh face count must match predecimate");
    assert!(fymesher_core::topology_report(&r_factor.mesh).closed_manifold, "factor mesh must stay closed");
}

/// REV-FYM-L1b-2 S1 + N1: tiny weld tolerances do not overflow in debug builds, and out-of-bounds driver inputs return
/// typed `Error::Invalid` before doing work (never panicking).
#[test]
fn s1_and_n1_driver_panics_and_bounds_are_typed_errors() {
    // S1 p01: Tol(f64::MIN_POSITIVE) used to overflow i64 grid neighbour keys in debug
    let w = drivers::load::weld(dup_mesh(), Weld::Tol(f64::MIN_POSITIVE)).unwrap();
    assert_eq!(w.n_faces(), 2);

    // S1 p12: run_route_a(&[0]) used to panic with index out of bounds
    let qp = QuadParams::default();
    assert!(matches!(drivers::quad::run_route_a(&tet(), None, &[0], &qp, &quad::RouteA), Err(Error::Invalid(_))));
    assert!(matches!(drivers::quad::run_route_a(&tet(), None, &[], &qp, &quad::RouteA), Err(Error::Invalid(_))));
    assert!(matches!(drivers::quad::run_route_a(&tet(), None, &[10; 17], &qp, &quad::RouteA), Err(Error::Invalid(_))));
    assert!(matches!(drivers::quad::run_route_a(&tet(), None, &[20_000_000], &qp, &quad::RouteA), Err(Error::Invalid(_))));
    let mut bad_qp = QuadParams::default();
    bad_qp.refit.rounds = 301;
    assert!(matches!(drivers::quad::run_route_a(&tet(), None, &[10], &bad_qp, &quad::RouteA), Err(Error::Invalid(_))));

    // remesh_budgeted bounds
    assert!(matches!(drivers::remesh_budgeted(tet(), &budget("dihedral", Some(0)), || Ok(None), &|_| {}), Err(Error::Invalid(_))));
    assert!(matches!(drivers::remesh_budgeted(tet(), &budget("dihedral", Some(20_000_000)), || Ok(None), &|_| {}), Err(Error::Invalid(_))));
    let mut b_iter = budget("dihedral", Some(10));
    b_iter.iterations = 1001;
    assert!(matches!(drivers::remesh_budgeted(tet(), &b_iter, || Ok(None), &|_| {}), Err(Error::Invalid(_))));

    // field_chain bounds
    let t0 = std::time::Instant::now();
    let c = calls();
    let bad_thin = FieldChain { predecimate: None, features: "dihedral", feature_angle: 35.0, thin_bands: 1001, thin_min_edges: 3, parallel_nms: 0.0 };
    assert!(matches!(drivers::field_chain(tet(), &bad_thin, t0, sources(&c, false)), Err(Error::Invalid(_))));
}

/// FYM-L1b-3 N3: `drivers::visibility` is split into `check_views` (runs before load) and `visibility_on_mesh`
/// (post-load half on an already-loaded `Weld::KeepFaces` mesh).
#[test]
fn visibility_driver_split_matches_visibility_checked() {
    assert!(drivers::visibility::check_views(&VisParams { dirs: 3, ..Default::default() }).is_err());
    assert!(drivers::visibility::check_views(&VisParams { ground_z: Some(f64::NAN), ..Default::default() }).is_err());
    let d = tmpdir("vis_split");
    let p = d.join("ico.obj");
    io::save_obj(&p, &icosphere(1.0, 2)).unwrap();
    let reg = Registry::builtin();
    let vp = VisParams { dirs: 16, ..Default::default() };
    drivers::visibility::check_views(&vp).unwrap();
    let asset = Asset::load(&p, &LoadOpts { weld: Weld::KeepFaces(0.0), provenance: Provenance::Unknown }, &reg).unwrap();
    let t0 = std::time::Instant::now();
    let a = drivers::visibility::visibility_on_mesh(asset.tri().unwrap(), &vp, t0).unwrap();
    let b = drivers::visibility_checked(&p, &vp, 0.0, &reg, t0).unwrap();
    assert_eq!(a.vis, b.vis);
    assert_eq!(a.hidden, b.hidden);
}
