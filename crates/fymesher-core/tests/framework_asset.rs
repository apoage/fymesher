//! FYM-L1b-1: Asset (Arc surface sharing, refs, base analyses, cache validity), Analysis (14 kinds,
//! canonical_hash), regions types, registry IO lookup, Error variants and serde shapes (ROUTER_v02 1.2 + SF1-SF8).

use std::collections::{BTreeMap, HashSet};
use std::path::Path;
use std::sync::Arc;

use fymesher_core::asset::{
    Analysis, AnalysisKey, AnalysisKind, Artefact, Asset, Hash64, LoadOpts, Provenance, RefName, Scope, Surface, Weld,
    BUILD_ID,
};
use fymesher_core::module::{Determinism, ProblemClass, Report};
use fymesher_core::quad::poly::PolyMesh;
use fymesher_core::regions::{ClaimPayload, CurveTerm, ErrCurve, FaceLabels, SeamMode};
use fymesher_core::registry::{Loader, Registry, Writable, Writer};
use fymesher_core::{Error, FeatureSet, Result, TriMesh, VertexKind};
use serde_json::json;

fn tet() -> TriMesh {
    TriMesh::new(
        vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        vec![[0, 2, 1], [0, 1, 3], [1, 2, 3], [0, 3, 2]],
    )
}

fn grid(n: usize) -> TriMesh {
    let mut pos = Vec::new();
    let mut tri = Vec::new();
    for j in 0..=n {
        for i in 0..=n {
            pos.push([i as f64, j as f64, ((i * 7 + j * 3) % 5) as f64 * 0.1]);
        }
    }
    let id = |i: usize, j: usize| (j * (n + 1) + i) as u32;
    for j in 0..n {
        for i in 0..n {
            tri.push([id(i, j), id(i + 1, j), id(i + 1, j + 1)]);
            tri.push([id(i, j), id(i + 1, j + 1), id(i, j + 1)]);
        }
    }
    TriMesh::new(pos, tri)
}

fn arc_of(s: &Surface) -> &Arc<TriMesh> {
    match s {
        Surface::Tri(a) => a,
        Surface::Poly(_) => panic!("tri expected"),
    }
}

fn source() -> RefName {
    RefName("source".into())
}

// ------------------------------------------------------------------------------------------------ Arc sharing (M4)

#[test]
fn source_ref_and_working_surface_share_one_allocation_until_the_first_replace() {
    let mut a = Asset::from_mesh(grid(4), Provenance::Generated);
    a.pin_ref(source());
    let src = a.reference(&source()).unwrap().clone();
    assert!(Arc::ptr_eq(arc_of(a.surface()), arc_of(&src)), "pinning must not copy");
    // 3 handles: the asset's main surface, the pinned ref, the clone above
    assert_eq!(Arc::strong_count(arc_of(&src)), 3);
    assert_eq!(a.surface_hash(), src.content_hash());

    // an in-place edit while the ref pins the Arc copies (make_mut) and leaves the ref untouched
    let before = src.content_hash();
    let g0 = a.surface_gen();
    a.tri_mut().unwrap().positions[0][0] += 1.0;
    assert!(!Arc::ptr_eq(arc_of(a.surface()), arc_of(a.reference(&source()).unwrap())));
    assert_eq!(a.reference(&source()).unwrap().content_hash(), before);
    assert_ne!(a.surface_hash(), before, "surface_hash must be recomputed after tri_mut");
    assert_eq!(a.surface_gen(), g0 + 1);

    // replace_surface leaves refs alone
    a.replace_surface(Surface::Tri(Arc::new(tet())));
    assert_eq!(a.reference(&source()).unwrap().content_hash(), before);
    assert_eq!(a.surface().n_faces(), 4);
    a.drop_ref(&source());
    assert!(matches!(a.reference(&source()), Err(Error::Recipe(_))));
    drop(src);
}

#[test]
fn without_a_pinned_ref_tri_mut_edits_in_place() {
    let mut a = Asset::from_mesh(grid(4), Provenance::Unknown);
    let p0 = Arc::as_ptr(arc_of(a.surface()));
    let buf0 = a.tri().unwrap().positions.as_ptr();
    a.tri_mut().unwrap().positions[0][2] = 5.0;
    assert_eq!(Arc::as_ptr(arc_of(a.surface())), p0, "no copy without a second owner");
    assert_eq!(a.tri().unwrap().positions.as_ptr(), buf0);
    // a Poly surface has no in-place triangle edit
    a.replace_surface(Surface::Poly(Arc::new(PolyMesh { positions: vec![[0.0; 3]; 4], faces: vec![vec![0, 1, 2, 3]] })));
    assert!(matches!(a.tri_mut(), Err(Error::Invalid(_))));
    assert!(matches!(a.tri(), Err(Error::Invalid(_))));
    assert_eq!(a.surface().n_faces(), 1);
}

// ------------------------------------------------------------------------------------------------ base analyses + cache

fn arc_ptr(v: &Analysis) -> *const () {
    match v {
        Analysis::EdgeTable(a) => Arc::as_ptr(a) as *const (),
        Analysis::Topology(a) => Arc::as_ptr(a) as *const (),
        Analysis::Components(a) => Arc::as_ptr(a) as *const (),
        Analysis::Bvh(a) => Arc::as_ptr(a) as *const (),
        Analysis::BaseMeasures(a) => Arc::as_ptr(a) as *const (),
        _ => panic!("base kinds only"),
    }
}

#[test]
fn base_analyses_are_lazy_cached_and_dropped_on_replace() {
    let mut a = Asset::from_mesh(grid(3), Provenance::Unknown);
    let base_kinds: Vec<AnalysisKind> = AnalysisKind::ALL.into_iter().filter(|k| k.is_base()).collect();
    assert_eq!(base_kinds.len(), 5);
    for &k in &base_kinds {
        let v1 = a.base(&Scope::Main, k).unwrap();
        let v2 = a.base(&Scope::Main, k).unwrap();
        assert_eq!(v1.kind(), k);
        assert_eq!(arc_ptr(&v1), arc_ptr(&v2), "{k:?}: second call must hit the cache");
        assert_eq!(v1.is_persistable(), !matches!(k, AnalysisKind::EdgeTable | AnalysisKind::Bvh));
        assert!(a.analysis(&Scope::Main, &AnalysisKey::base(k)).is_ok());
    }
    let Analysis::Topology(t) = a.base(&Scope::Main, AnalysisKind::Topology).unwrap() else { panic!() };
    assert_eq!((t.faces, t.boundary_edges, t.components), (18, 12, 1));
    let Analysis::BaseMeasures(m) = a.base(&Scope::Main, AnalysisKind::BaseMeasures).unwrap() else { panic!() };
    assert_eq!(m.keys().cloned().collect::<Vec<_>>(), vec!["area", "bbox_diag", "tris", "verts"]);
    assert_eq!((m["tris"], m["verts"]), (18.0, 16.0));

    // a ref keeps its own base analyses across a main replace
    a.pin_ref(RefName("cleaned".into()));
    let rscope = Scope::Ref(RefName("cleaned".into()));
    let rb = a.base(&rscope, AnalysisKind::Bvh).unwrap();
    let old_main = a.base(&Scope::Main, AnalysisKind::Topology).unwrap();
    a.replace_surface(Surface::Tri(Arc::new(tet())));
    assert!(a.analysis(&Scope::Main, &AnalysisKey::base(AnalysisKind::Topology)).is_err(), "Main entries dropped");
    let new_main = a.base(&Scope::Main, AnalysisKind::Topology).unwrap();
    assert_ne!(arc_ptr(&old_main), arc_ptr(&new_main));
    let Analysis::Topology(t) = new_main else { panic!() };
    assert!(t.closed_manifold);
    assert_eq!(arc_ptr(&a.base(&rscope, AnalysisKind::Bvh).unwrap()), arc_ptr(&rb), "ref entries kept");
    // tri_mut invalidates the Main entries too
    a.tri_mut().unwrap();
    assert!(a.analysis(&Scope::Main, &AnalysisKey::base(AnalysisKind::Topology)).is_err());
    // dropping the ref drops its entries and the scope
    a.drop_ref(&RefName("cleaned".into()));
    assert!(matches!(a.base(&rscope, AnalysisKind::Bvh), Err(Error::Recipe(_))));
}

#[test]
fn base_and_analysis_errors_are_typed() {
    let a = Asset::from_mesh(tet(), Provenance::Unknown);
    let e = a.base(&Scope::Main, AnalysisKind::Features).err().unwrap();
    assert!(matches!(e, Error::Recipe(_)), "{e}");
    let key = AnalysisKey {
        kind: AnalysisKind::Visibility,
        producer: "analysis.visibility",
        version: 1,
        params: Hash64(1),
        inputs: Hash64(2),
        step: Some("vis".into()),
    };
    let e = a.analysis(&Scope::Main, &key).err().unwrap();
    assert_eq!(e.to_string(), "recipe: analysis Visibility from 'analysis.visibility' (step vis) is not available on the main surface");
    assert!(matches!(a.analysis(&Scope::Ref(RefName("x".into())), &key), Err(Error::Recipe(_))));

    let oob = Asset::from_mesh(TriMesh::new(vec![[0.0; 3]], vec![[0, 1, 2]]), Provenance::Unknown);
    for k in AnalysisKind::ALL.into_iter().filter(|k| k.is_base()) {
        assert!(matches!(oob.base(&Scope::Main, k), Err(Error::Invalid(_))), "{k:?}");
    }
    let mut nan = tet();
    nan.positions[1][0] = f64::NAN;
    let nan = Asset::from_mesh(nan, Provenance::Unknown);
    assert!(matches!(nan.base(&Scope::Main, AnalysisKind::Bvh), Err(Error::Invalid(_))));
    assert!(nan.base(&Scope::Main, AnalysisKind::Topology).is_ok());
    let empty = Asset::from_mesh(TriMesh::new(vec![], vec![]), Provenance::Unknown);
    for k in AnalysisKind::ALL.into_iter().filter(|k| k.is_base()) {
        assert!(empty.base(&Scope::Main, k).is_ok(), "{k:?} on an empty mesh");
    }
}

fn in_pool<R: Send>(threads: usize, f: impl FnOnce() -> R + Send) -> R {
    rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap().install(f)
}

#[test]
fn base_analysis_canonical_hashes_are_thread_count_independent() {
    let m = grid(40);
    let hashes = |t: usize| {
        in_pool(t, || {
            let a = Asset::from_mesh(m.clone(), Provenance::Unknown);
            let mut h: Vec<Hash64> =
                AnalysisKind::ALL.into_iter().filter(|k| k.is_base()).map(|k| a.base(&Scope::Main, k).unwrap().canonical_hash()).collect();
            h.push(a.surface_hash());
            h
        })
    };
    let (a1, a2, b1) = (hashes(1), hashes(1), hashes(4));
    assert_eq!(a1, a2);
    assert_eq!(a1, b1);
    let mut uniq = a1.clone();
    uniq.sort();
    uniq.dedup();
    assert_eq!(uniq.len(), a1.len(), "distinct kinds must not collide");
}

#[test]
fn asset_is_shared_by_reference_across_threads_and_fills_base_once() {
    use rayon::prelude::*;
    let a = Asset::from_mesh(grid(30), Provenance::Unknown);
    let ptrs: Vec<usize> = (0..16).into_par_iter().map(|_| arc_ptr(&a.base(&Scope::Main, AnalysisKind::EdgeTable).unwrap()) as usize).collect();
    // racing threads may compute twice, but the first insert wins: everyone ends with ONE value afterwards
    let after = arc_ptr(&a.base(&Scope::Main, AnalysisKind::EdgeTable).unwrap()) as usize;
    assert!(ptrs.iter().all(|&p| p == after));
}

// ------------------------------------------------------------------------------------------------ Analysis: 14 kinds

fn one_of_each() -> Vec<Analysis> {
    let a = Asset::from_mesh(grid(2), Provenance::Unknown);
    let base = |k| a.base(&Scope::Main, k).unwrap();
    let mut fs = FeatureSet::default();
    fs.edges.insert((0, 1));
    fs.kinds = vec![VertexKind::Corner, VertexKind::Feature];
    let tri = grid(3);
    let vis = fymesher_core::face_visibility(&tri, &fymesher_core::VisParams { dirs: 8, ..Default::default() }).unwrap();
    let cf = fymesher_core::field::cross_field(&tri, &fymesher_core::detect_features(&tri, 30.0), None, &Default::default()).unwrap().0;
    vec![
        base(AnalysisKind::EdgeTable),
        base(AnalysisKind::Topology),
        base(AnalysisKind::Components),
        base(AnalysisKind::Bvh),
        base(AnalysisKind::BaseMeasures),
        Analysis::Features(Arc::new(fs)),
        Analysis::Visibility(Arc::new(vis)),
        Analysis::CrossField(Arc::new(cf)),
        Analysis::Labels(Arc::new(FaceLabels { labels: vec![0, 0, 1], hint: vec![None, Some(ClaimPayload(json!({"b": 1, "a": 2})))] })),
        Analysis::Curves(Arc::new(vec![
            CurveTerm::Line { a: [0.0; 3], b: [1.0, 0.0, 0.0] },
            CurveTerm::Polyline(vec![[0.0; 3], [0.0, 1.0, 0.0]]),
        ])),
        Analysis::Structure(Arc::new(json!({"terms": [1, 2]}))),
        Analysis::Relations(Arc::new(json!({"terms": [1, 2]}))),
        Analysis::Guides(Arc::new(fymesher_core::Guides { version: 1, ..Default::default() })),
        Analysis::Measures(Arc::new(BTreeMap::from([("area".to_string(), 1.0)]))),
    ]
}

#[test]
fn every_kind_has_one_variant_and_a_canonical_hash() {
    let all = one_of_each();
    assert_eq!(all.len(), 14);
    let kinds: Vec<AnalysisKind> = all.iter().map(|v| v.kind()).collect();
    assert_eq!(kinds, AnalysisKind::ALL.to_vec(), "one variant per kind, in order");
    let mut hashes: Vec<Hash64> = all.iter().map(|v| v.canonical_hash()).collect();
    for (v, h) in all.iter().zip(&hashes) {
        assert_eq!(v.canonical_hash(), *h, "{:?}: hash not stable", v.kind());
        assert_eq!(v.clone().canonical_hash(), *h);
        let _ = v.heap_bytes();
    }
    // Structure and Relations carry the same JSON but are different kinds
    hashes.sort();
    hashes.dedup();
    assert_eq!(hashes.len(), 14);
    let persist: Vec<bool> = all.iter().map(|v| v.is_persistable()).collect();
    assert_eq!(persist.iter().filter(|p| !**p).count(), 2);
    assert_eq!(AnalysisKind::ALL.iter().filter(|k| k.is_base()).count(), 5);
}

#[test]
fn canonical_hash_ignores_set_order_and_json_key_order_but_sees_values() {
    let fs = |order: &[(u32, u32)]| {
        let mut f = FeatureSet { edges: HashSet::new(), kinds: vec![VertexKind::Smooth; 4] };
        for &e in order {
            f.edges.insert(e);
        }
        Analysis::Features(Arc::new(f)).canonical_hash()
    };
    assert_eq!(fs(&[(0, 1), (1, 2), (2, 3)]), fs(&[(2, 3), (0, 1), (1, 2)]));
    assert_ne!(fs(&[(0, 1), (1, 2)]), fs(&[(0, 1), (1, 3)]));
    let s = |v: serde_json::Value| Analysis::Structure(Arc::new(v)).canonical_hash();
    let v1: serde_json::Value = serde_json::from_str(r#"{"a": 1, "b": {"y": 2, "x": 3}}"#).unwrap();
    let v2: serde_json::Value = serde_json::from_str(r#"{"b": {"x": 3, "y": 2}, "a": 1}"#).unwrap();
    assert_eq!(s(v1), s(v2));
    let m = |x: f64| Analysis::Measures(Arc::new(BTreeMap::from([("a".to_string(), x)]))).canonical_hash();
    assert_ne!(m(0.0), m(-0.0), "f64 hashed by its bits");
    assert_ne!(m(1.0), m(1.0 + f64::EPSILON));
}

// ------------------------------------------------------------------------------------------------ regions types

#[test]
fn err_curve_tris_at_is_stepwise_monotone_and_floored() {
    let c = ErrCurve { points: vec![(0.01, 1000), (0.1, 400), (1.0, 50)], min_tris: 80 };
    assert_eq!(c.tris_at(0.001), 1000, "below the best error: the most the module offers");
    assert_eq!(c.tris_at(0.01), 1000);
    assert_eq!(c.tris_at(0.05), 1000);
    assert_eq!(c.tris_at(0.1), 400);
    assert_eq!(c.tris_at(5.0), 80, "floored at min_tris");
    assert_eq!(c.tris_at(f64::NAN), 1000);
    let mut last = usize::MAX;
    for i in 0..200 {
        let t = c.tris_at(1e-3 * 1.05f64.powi(i));
        assert!(t <= last && t >= 80);
        last = t;
    }
    assert_eq!(ErrCurve { points: vec![], min_tris: 7 }.tris_at(1.0), 7);
}

#[test]
fn seam_mode_defaults_to_shared() {
    assert_eq!(SeamMode::default(), SeamMode::Shared);
    assert_eq!(serde_json::to_value(SeamMode::SolidUnion).unwrap(), json!("solid_union"));
}

// ------------------------------------------------------------------------------------------------ errors + serde

#[test]
fn existing_error_display_strings_are_unchanged_and_new_variants_read_well() {
    assert_eq!(Error::Invalid("x".into()).to_string(), "invalid input: x");
    assert_eq!(Error::Topology("x".into()).to_string(), "topology: x");
    assert_eq!(Error::Format("x".into()).to_string(), "unsupported file format: x");
    let io = Error::from(std::io::Error::new(std::io::ErrorKind::NotFound, "gone"));
    assert_eq!(io.to_string(), "io: gone");

    let m = |step: Option<&str>, region: Option<u32>| Error::Module {
        module: "m.x".into(),
        step: step.map(str::to_string),
        region,
        source: Box::new(Error::Invalid("bad".into())),
    };
    assert_eq!(m(Some("s1"), Some(3)).to_string(), "m.x (step s1) (region 3): invalid input: bad");
    assert_eq!(m(None, None).to_string(), "m.x: invalid input: bad");
    assert_eq!(m(None, Some(0)).to_string(), "m.x (region 0): invalid input: bad");
    assert_eq!(Error::Recipe("r".into()).to_string(), "recipe: r");
    assert_eq!(Error::Unsupported("u".into()).to_string(), "unsupported: u");
    assert_eq!(Error::External { tool: "t".into(), code: Some(2), msg: "boom".into() }.to_string(), "external t: boom");
    assert_eq!(Error::Timeout { seconds: 5 }.to_string(), "timeout after 5 s");
}

/// FYM-L1b-2: `Asset::load` has its body (it was `Err(Unsupported)` in L1b-1); the loads themselves are tested in
/// `tests/drivers.rs`. A missing file is the CLI's message.
#[test]
fn asset_load_missing_file_is_the_cli_message() {
    let opts = LoadOpts { weld: Weld::Exact, provenance: Provenance::Unknown };
    let e = Asset::load(Path::new("no/such/x.obj"), &opts, &Registry::builtin()).err().unwrap();
    assert!(matches!(&e, Error::Invalid(s) if s == "input file 'no/such/x.obj' not found"), "{e}");
}

#[test]
fn load_opts_weld_and_provenance_serde_shapes() {
    let o: LoadOpts = serde_json::from_value(json!({"weld": {"mode": "raw"}})).unwrap();
    assert_eq!(o, LoadOpts { weld: Weld::Raw, provenance: Provenance::Unknown });
    let o: LoadOpts = serde_json::from_value(json!({"weld": {"mode": "tol", "tol": 0.001}, "provenance": "generated"})).unwrap();
    assert_eq!(o, LoadOpts { weld: Weld::Tol(0.001), provenance: Provenance::Generated });
    let o: LoadOpts = serde_json::from_value(json!({"weld": {"mode": "keep_faces", "tol": 0.0}})).unwrap();
    assert_eq!(o.weld, Weld::KeepFaces(0.0));
    assert!(serde_json::from_value::<LoadOpts>(json!({"weld": {"mode": "exact"}, "extra": 1})).is_err());
    assert_eq!(serde_json::to_value(&o).unwrap(), json!({"weld": {"mode": "keep_faces", "tol": 0.0}, "provenance": "unknown"}));
    assert_eq!(Provenance::default(), Provenance::Unknown);
}

#[test]
fn problem_classes_use_the_bench_label_strings() {
    let names: Vec<String> = [
        ProblemClass::PlanarHardSurface,
        ProblemClass::RevolutionRound,
        ProblemClass::Extrusion,
        ProblemClass::CadSharpFeatures,
        ProblemClass::Organic,
        ProblemClass::ThinShell,
        ProblemClass::MixedAssembly,
        ProblemClass::DoubleShellGenerated,
        ProblemClass::RawSoup,
        ProblemClass::Scan,
        ProblemClass::Any,
    ]
    .iter()
    .map(|c| serde_json::to_value(c).unwrap().as_str().unwrap().to_string())
    .collect();
    assert_eq!(
        names,
        [
            "planar-hard-surface",
            "revolution-round",
            "extrusion",
            "cad-sharp-features",
            "organic",
            "thin-shell",
            "mixed-assembly",
            "double-shell-generated",
            "raw-soup",
            "scan",
            "any"
        ]
    );
    assert_eq!(serde_json::to_value(Determinism::Nondeterministic).unwrap(), json!("Nondeterministic"));
}

#[test]
fn build_id_and_report_identity() {
    assert!(BUILD_ID.starts_with(env!("CARGO_PKG_VERSION")), "{BUILD_ID}");
    assert!(BUILD_ID.contains('+'), "{BUILD_ID}");
    let r = Report { module: "m".into(), seconds: 1.5, peak_rss_mb: Some(9.0), ..Report::default() };
    let s = Report { seconds: 99.0, peak_rss_mb: None, ..r.clone() };
    assert_eq!(r.identity_json(), s.identity_json(), "seconds / peak RSS are not identity");
    assert_ne!(r.identity_json(), Report { faces_out: 1, ..r.clone() }.identity_json());
}

#[test]
fn artefacts_are_stored_by_name() {
    let mut a = Asset::from_mesh(tet(), Provenance::Unknown);
    assert!(a.artefact("lod1").is_none());
    a.put_artefact("lod1", Artefact { surface: Some(a.surface().clone()), files: vec![], json: Some(json!({"k": 1})) });
    assert_eq!(a.artefact("lod1").unwrap().json, Some(json!({"k": 1})));
    assert!(a.regions().is_none());
    assert!(a.trace.is_empty() && a.input.is_none());
    assert_eq!(a.provenance, Provenance::Unknown);
}

// ------------------------------------------------------------------------------------------------ registry IO

struct DummyLoader;
impl Loader for DummyLoader {
    fn id(&self) -> &'static str {
        "obj"
    }
    fn extensions(&self) -> &'static [&'static str] {
        &["obj"]
    }
    fn load(&self, _path: &Path) -> Result<TriMesh> {
        Ok(tet())
    }
}
/// Appended after the builtin loaders (FYM-L1b-2): two extensions in non-alphabetical order.
// FYM-IO1: `.ply` is a builtin loader now; the appended dummy claims `.stl` + `.off`.
struct DummyStlOff;
impl Loader for DummyStlOff {
    fn id(&self) -> &'static str {
        "stl_off"
    }
    fn extensions(&self) -> &'static [&'static str] {
        &["stl", "off"]
    }
    fn load(&self, _path: &Path) -> Result<TriMesh> {
        Ok(tet())
    }
}
/// Appended after the builtin writers (FYM-L1b-2).
struct StlWriter;
impl Writer for StlWriter {
    fn id(&self) -> &'static str {
        "stl"
    }
    fn extensions(&self) -> &'static [&'static str] {
        &["stl"]
    }
    fn accepts(&self, w: &Writable<'_>) -> bool {
        matches!(w, Writable::Tri(_))
    }
    fn write(&self, _path: &Path, _w: &Writable<'_>) -> Result<()> {
        Ok(())
    }
}
struct DirWriter;
impl Writer for DirWriter {
    fn id(&self) -> &'static str {
        "quad.lod_dir"
    }
    fn extensions(&self) -> &'static [&'static str] {
        &[]
    }
    fn accepts(&self, w: &Writable<'_>) -> bool {
        matches!(w, Writable::Artefact(_))
    }
    fn write(&self, _path: &Path, _w: &Writable<'_>) -> Result<()> {
        Ok(())
    }
}
struct GlbWriter;
impl Writer for GlbWriter {
    fn id(&self) -> &'static str {
        "glb"
    }
    fn extensions(&self) -> &'static [&'static str] {
        &["glb"]
    }
    fn accepts(&self, w: &Writable<'_>) -> bool {
        matches!(w, Writable::Tri(_))
    }
    fn write(&self, _path: &Path, _w: &Writable<'_>) -> Result<()> {
        Ok(())
    }
}
/// Writes the visibility glb: same extension as `GlbWriter`, but a different `Writable` (allowed).
struct VisGlbWriter;
impl Writer for VisGlbWriter {
    fn id(&self) -> &'static str {
        "glb.visibility"
    }
    fn extensions(&self) -> &'static [&'static str] {
        &["glb"]
    }
    fn accepts(&self, w: &Writable<'_>) -> bool {
        matches!(w, Writable::Visibility(..))
    }
    fn write(&self, _path: &Path, _w: &Writable<'_>) -> Result<()> {
        Ok(())
    }
}
/// Loader declaring upper-case and leading-dot extensions, plus a duplicate case entry on itself (tests D4 P3 #4
/// case-insensitive dotless matching + M3 `ext_list` deduplication).
struct DummyCaseDotLoader;
impl Loader for DummyCaseDotLoader {
    fn id(&self) -> &'static str {
        "case_dot"
    }
    fn extensions(&self) -> &'static [&'static str] {
        &["STL", "stl", ".OFF"] // FYM-IO1: was ".PLY" (a builtin loader now)
    }
    fn load(&self, _path: &Path) -> Result<TriMesh> {
        Ok(tet())
    }
}
struct DummyEmptyExtLoader;
impl Loader for DummyEmptyExtLoader {
    fn id(&self) -> &'static str {
        "empty_ext"
    }
    fn extensions(&self) -> &'static [&'static str] {
        &["."]
    }
    fn load(&self, _path: &Path) -> Result<TriMesh> {
        Ok(tet())
    }
}
static L_OBJ: DummyLoader = DummyLoader;
static L_STL_OFF: DummyStlOff = DummyStlOff;
static L_CASE_DOT: DummyCaseDotLoader = DummyCaseDotLoader;
static L_EMPTY_EXT: DummyEmptyExtLoader = DummyEmptyExtLoader;
static W_STL: StlWriter = StlWriter;
static W_GLB: GlbWriter = GlbWriter;
static W_VIS_GLB: VisGlbWriter = VisGlbWriter;
static W_DIR: DirWriter = DirWriter;

#[test]
fn no_extension_is_claimed_twice_and_extensions_normalise_at_registration() {
    // the real registry validates cleanly (and already includes glb.visibility + quad.lod_dir since FYM-L1b4)
    Registry::builtin().validate().unwrap();
    let ok = Registry::builtin().try_with_io(&[&L_STL_OFF], &[]).unwrap();
    ok.validate().unwrap();
    assert!(matches!(Registry::builtin().try_with_io(&[], &[&W_VIS_GLB]), Err(Error::Recipe(_))));
    assert!(matches!(Registry::builtin().try_with_io(&[], &[&W_DIR]), Err(Error::Recipe(_))));
    // a second obj loader (or `.OBJ` / `OBJ` clash) is rejected AT BUILD TIME of the registry (`try_with_io`),
    // and poisons `with_io` so `loader_for` never silently lets the first win (D4 P3 #3, #4)
    let e = Registry::builtin().try_with_io(&[&L_OBJ], &[]).err().unwrap();
    assert_eq!(e.to_string(), "recipe: extension .obj claimed by loaders obj and obj");
    let poisoned = Registry::builtin().with_io(&[&L_OBJ], &[]);
    assert_eq!(poisoned.validate().err().unwrap().to_string(), "recipe: extension .obj claimed by loaders obj and obj");
    assert!(matches!(poisoned.loader_for(Path::new("m.obj")), Err(Error::Recipe(_))));
    // a second Tri glb writer is rejected at build time too
    let e = Registry::builtin().try_with_io(&[], &[&W_GLB]).err().unwrap();
    assert_eq!(e.to_string(), "recipe: extension .glb for Tri claimed by writers glb and glb");
    assert!(matches!(Registry::builtin().with_io(&[], &[&W_GLB]).writer_for(Path::new("o.glb"), &Writable::Tri(&tet()), None), Err(Error::Recipe(_))));
    // empty / dot-only extension is a registration error
    assert!(matches!(Registry::builtin().try_with_io(&[&L_EMPTY_EXT], &[]), Err(Error::Recipe(_))));
    // D4 P3 #4 + M3 dedup: upper-case `"STL"`, duplicate `"stl"` on one loader and leading-dot `".OFF"` match
    // case-insensitively and format cleanly without `..off`, `.STL` or duplicate `.stl`
    let norm = Registry::builtin().try_with_io(&[&L_CASE_DOT], &[]).unwrap();
    assert_eq!(norm.loader_for(Path::new("a.stl")).unwrap().id(), "case_dot");
    assert_eq!(norm.loader_for(Path::new("a.STL")).unwrap().id(), "case_dot");
    assert_eq!(norm.loader_for(Path::new("a.off")).unwrap().id(), "case_dot");
    assert_eq!(norm.loader_for(Path::new("a.OFF")).unwrap().id(), "case_dot");
    let hint = norm.loader_for(Path::new("a.xyz")).err().unwrap().to_string();
    assert!(hint.ends_with("(use .obj, .glb, .gltf, .ply, .stl or .off)"), "{hint}");
}

/// FYM-L1b-2 / FYM-L1b-3: the builtin registry holds the base loaders obj, gltf and writers obj, glb IN THAT ORDER
/// (the CLI's wording lists extensions in registration order) and the L1b-3 stage wrappers sorted by id.
#[test]
fn builtin_registry_has_the_base_io_in_cli_order() {
    let r = Registry::builtin();
    assert_eq!(
        r.iter().map(|m| m.info().id).collect::<Vec<_>>(),
        [
            "analysis.visibility",
            "bake.maps",
            "clean.t210",
            "cull.crumbs",
            "cull.hidden_components",
            "decimate.qem",
            "decimate.qem_multipart",
            "decimate.qem_vis",
            "decimate.work",
            "features.dihedral",
            "features.voting",
            "field.cross",
            "metric.dist",
            "metric.guide_check",
            "metric.info",
            "metric.mirror_asym",
            "metric.quality",
            "quad.route_a",
            "remesh.tri",
            "skin.outer",
            "skin.self_shell",
            "topo.drop_hidden",
            "topo.split_pinch",
            "uv.unwrap",
            "voxel.remesh",
            "weld.components",
        ]
    );
    assert_eq!(r.loaders().map(|l| l.id()).collect::<Vec<_>>(), ["obj", "gltf", "ply"]);
    assert_eq!(r.loaders().map(|l| l.extensions()).collect::<Vec<_>>(), [&["obj"][..], &["glb", "gltf"][..], &["ply"][..]]);
    assert_eq!(r.writers().map(|w| w.id()).collect::<Vec<_>>(), ["obj", "glb", "glb.visibility", "quad.lod_dir", "bake.dir"]);
    assert_eq!(Registry::default().loaders().count(), 3);
    let e = r.loader_for(Path::new("a/b.stl")).err().unwrap();
    assert_eq!(e.to_string(), "invalid input: unsupported input extension .stl for 'a/b.stl' (use .obj, .glb, .gltf or .ply)");
    let e = r.writer_for(Path::new("a/b.ply"), &Writable::Tri(&tet()), None).err().unwrap();
    assert_eq!(e.to_string(), "invalid input: unsupported output extension for 'a/b.ply' (use .obj or .glb)");
    // the base writers take triangle meshes only
    let p = PolyMesh::default();
    let e = r.writer_for(Path::new("o.obj"), &Writable::Poly(&p), None).err().unwrap();
    assert_eq!(e.to_string(), "invalid input: unsupported output extension for 'o.obj' (none registered)");
}

/// A non-UTF-8 extension reads as the CLI's text (`to_string_lossy`), not as "(none)".
#[cfg(unix)]
#[test]
fn non_utf8_extension_is_shown_lossily_like_the_cli() {
    use std::os::unix::ffi::OsStrExt;
    let r = Registry::builtin();
    let p = Path::new(std::ffi::OsStr::from_bytes(b"m.\xff"));
    let e = r.loader_for(p).err().unwrap();
    assert_eq!(e.to_string(), "invalid input: unsupported input extension .\u{fffd} for 'm.\u{fffd}' (use .obj, .glb, .gltf or .ply)");
}

#[test]
fn loader_and_writer_lookup_by_extension_and_id() {
    let r = Registry::builtin();
    assert_eq!(r.loader_for(Path::new("x/A.OBJ")).unwrap().id(), "obj");
    assert_eq!(r.loader_for(Path::new("m.glb")).unwrap().id(), "gltf");
    assert_eq!(r.loader_for(Path::new("m.GLTF")).unwrap().id(), "gltf");
    let e = r.loader_for(Path::new("m.stl")).err().unwrap();
    // the CLI's wording (crates/fymesher-cli/src/main.rs `load_raw` before FYM-L1b-2): extensions in REGISTRATION order
    assert_eq!(e.to_string(), "invalid input: unsupported input extension .stl for 'm.stl' (use .obj, .glb, .gltf or .ply)");
    // appended loaders / writers come after the builtin ones, in their given order (not sorted)
    let more = Registry::builtin().with_io(&[&L_STL_OFF], &[&W_STL]);
    assert_eq!(more.loader_for(Path::new("m.OFF")).unwrap().load(Path::new("m.OFF")).unwrap().n_faces(), 4);
    assert_eq!(more.loader_for(Path::new("m.PLY")).unwrap().id(), "ply");
    let e = more.loader_for(Path::new("m.xyz")).err().unwrap();
    assert!(e.to_string().ends_with("(use .obj, .glb, .gltf, .ply, .stl or .off)"), "registration order, not sorted: {e}");
    let e = more.writer_for(Path::new("o.ply"), &Writable::Tri(&tet()), None).err().unwrap();
    assert!(e.to_string().ends_with("(use .obj, .glb or .stl)"), "registration order, not sorted: {e}");
    let e = r.loader_for(Path::new("noext")).err().unwrap();
    assert!(e.to_string().contains("extension (none) for 'noext'"), "{e}");

    let m = tet();
    let p = PolyMesh::default();
    assert_eq!(r.writer_for(Path::new("o.obj"), &Writable::Tri(&m), None).unwrap().id(), "obj");
    let e = r.writer_for(Path::new("o.obj"), &Writable::Poly(&p), None).err().unwrap();
    assert_eq!(e.to_string(), "invalid input: unsupported output extension for 'o.obj' (none registered)");
    let e = r.writer_for(Path::new("o.ply"), &Writable::Tri(&m), None).err().unwrap();
    // the CLI's wording (main.rs `check_output`)
    assert_eq!(e.to_string(), "invalid input: unsupported output extension for 'o.ply' (use .obj or .glb)");
    assert_eq!(r.writer_for(Path::new("o.GLB"), &Writable::Tri(&m), None).unwrap().id(), "glb");
    let art = Artefact::default();
    assert_eq!(r.writer_for(Path::new("out"), &Writable::Artefact(&art), Some("quad.lod_dir")).unwrap().id(), "quad.lod_dir");
    assert!(r.writer_for(Path::new("out"), &Writable::Tri(&m), Some("quad.lod_dir")).is_err());
    assert!(r.writer_for(Path::new("out"), &Writable::Tri(&m), Some("nope")).is_err());
}
