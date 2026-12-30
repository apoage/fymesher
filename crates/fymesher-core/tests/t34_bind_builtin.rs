//! FYM-T34 L-1: after a builtin module, `save artefact:<unknown>` is still refused at PLAN time. The old hand-kept
//! `BUILTIN_MODULE_IDS` lacked `topo.drop_hidden` and `voxel.remesh`, so plans after them skipped the check.

use fymesher_core::registry::Registry;
use fymesher_core::router::{parse_recipe_str, plan_recipe};

fn plan_err(json: &str) -> String {
    let r = parse_recipe_str(json).unwrap();
    match plan_recipe(&r, &Registry::builtin()) {
        Ok(_) => String::new(),
        Err(e) => e.to_string(),
    }
}

#[test]
fn t34_l1_unproduced_artefact_refused_after_drop_hidden() {
    let e = plan_err(
        r#"{"recipe":1,"id":"r1","steps":[
        {"do":"run","id":"v","module":"analysis.visibility"},
        {"do":"run","id":"d","module":"topo.drop_hidden","inputs":{"vis":"v"}},
        {"do":"save","path":"w.glb","what":"artefact:work"}]}"#,
    );
    assert!(e.contains("not produced by any earlier step"), "plan must refuse, got: {e:?}");
}

#[test]
fn t34_l1_unknown_artefact_refused_after_voxel_remesh() {
    let e = plan_err(
        r#"{"recipe":1,"id":"r4","steps":[
        {"do":"run","id":"x","module":"voxel.remesh","params":{"target_faces":200}},
        {"do":"save","path":"n.json","what":"artefact:nonsense"}]}"#,
    );
    assert!(e.contains("nonsense"), "plan must refuse, got: {e:?}");
}

struct PolyOnlyWriter;
impl fymesher_core::registry::Writer for PolyOnlyWriter {
    fn id(&self) -> &'static str {
        "test.poly_only"
    }
    fn extensions(&self) -> &'static [&'static str] {
        &["polytest"]
    }
    fn accepts(&self, w: &fymesher_core::registry::Writable<'_>) -> bool {
        matches!(w, fymesher_core::registry::Writable::Poly(_))
    }
    fn write(&self, _path: &std::path::Path, _w: &fymesher_core::registry::Writable<'_>) -> fymesher_core::Result<()> {
        Ok(())
    }
}
static POLY_ONLY_WRITER: PolyOnlyWriter = PolyOnlyWriter;

#[test]
fn t34v_drop_hidden_and_voxel_remesh_keep_known_tri_surface() {
    // 1. Both modules produce Tri, so an incompatible writer gives the triangle-mesh Recipe error (same as decimate.qem).
    for (tag, json) in [
        (
            "topo.drop_hidden",
            r#"{"recipe":1,"id":"r_dh","steps":[
            {"do":"run","id":"v","module":"analysis.visibility"},
            {"do":"run","id":"d","module":"topo.drop_hidden","inputs":{"vis":"v"}},
            {"do":"save","path":"out.obj","writer":"quad.lod_dir"}]}"#,
        ),
        (
            "voxel.remesh",
            r#"{"recipe":1,"id":"r_vx","steps":[
            {"do":"run","id":"x","module":"voxel.remesh","params":{"target_faces":200}},
            {"do":"save","path":"out.obj","writer":"quad.lod_dir"}]}"#,
        ),
    ] {
        let e = plan_err(json);
        assert!(e.contains("cannot write a triangle mesh"), "[{tag}] expected Tri surface error, got: {e:?}");
    }

    // 2. With a Poly-only writer registered, saving Tri surface to .polytest must be refused at PLAN time (not accepted as Unknown).
    let reg = Registry::builtin().try_with_io(&[], &[&POLY_ONLY_WRITER]).unwrap();
    for (tag, json) in [
        (
            "topo.drop_hidden",
            r#"{"recipe":1,"id":"r_dh_p","steps":[
            {"do":"run","id":"v","module":"analysis.visibility"},
            {"do":"run","id":"d","module":"topo.drop_hidden","inputs":{"vis":"v"}},
            {"do":"save","path":"out.polytest"}]}"#,
        ),
        (
            "voxel.remesh",
            r#"{"recipe":1,"id":"r_vx_p","steps":[
            {"do":"run","id":"x","module":"voxel.remesh","params":{"target_faces":200}},
            {"do":"save","path":"out.polytest"}]}"#,
        ),
    ] {
        let r = parse_recipe_str(json).unwrap();
        assert!(
            plan_recipe(&r, &reg).is_err(),
            "[{tag}] Poly-only writer must be refused at plan time for a Tri-producing builtin module"
        );
    }
}
