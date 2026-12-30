//! `bake.maps` and `bake.dir`: router module + directory writer for the native internal baker ([`crate::bake`]).
//!
//! Pipeline-builder integration:
//! - In a recipe such as `decimate.qem -> uv.unwrap -> bake.maps (high_ref: "source")` (no recipe key pins `"source"`;
//!   the name is reserved by `bind.rs` and cannot be used as a step `ref`),
//!   `bake.maps` declares a `SlotScope::Ref("source")` `Bvh` input slot so `LivenessPlan` pins `"source"` at load,
//!   auto-unwraps `Main` if `uv0` is absent, bakes the requested maps from the high surface onto `Main`'s UVs without
//!   modifying `Main`'s geometry, and stores the in-memory [`BakeOutput`] bundle in artefact `"bake_dir"`.
//! - A downstream `{"do": "save", "path": "maps", "what": "artefact:bake_dir", "writer": "bake.dir"}` step writes
//!   all baked PNGs, `low_baked.glb`, and `bake_report.json` into `<out>/maps/`.

#![warn(missing_docs)]

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::asset::{canonical_json, AnalysisKind, Artefact, RefName};
use crate::attrs::{load_attrs, WedgeAttrs};
use crate::bake::{bake_in_memory, write_bake_output_dir, BakeOutput, BakeParams};
use crate::module::{
    parse_typed, Connectivity, Cost, Determinism, InputSlot, Licence, Module, ModuleInfo, ModuleKind, ParamDoc, Params,
    ProblemClass, Report, RunCtx, SlotScope,
};
use crate::registry::{Registry, Writable, Writer};
use crate::uv::{write_set, VConvention};
use crate::{Error, Result};

fn default_module_bake_params() -> BakeParams {
    BakeParams {
        size: 256,
        tile_size: 256,
        margin_px: Some(4),
        ..BakeParams::default()
    }
}

/// Parameters for [`BakeMaps`] (`bake.maps`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct BakeModuleParams {
    /// Optional external high-poly mesh file path (`.obj`, `.glb`, `.gltf`, `.ply`).
    pub high: Option<String>,
    /// Optional pinned reference surface (`"source"` or `"high"`) used as the high mesh (`null` = external `high` if
    /// given, else self-bake `Main`).
    pub high_ref: Option<String>,
    /// Baker settings (`maps`, `size`, `margin_px`, `supersample`, `rays`, `seed`, `normal_y`, `bit_depth`, `cage`, ...).
    #[serde(default = "default_module_bake_params")]
    pub bake: BakeParams,
}

impl Default for BakeModuleParams {
    fn default() -> Self {
        Self {
            high: None,
            high_ref: None,
            bake: default_module_bake_params(),
        }
    }
}

static NEXT_BAKE_BUNDLE_ID: AtomicU64 = AtomicU64::new(1);

fn bake_bundle_table() -> &'static Mutex<BTreeMap<u64, Arc<Mutex<BakeOutput>>>> {
    static TABLE: OnceLock<Mutex<BTreeMap<u64, Arc<Mutex<BakeOutput>>>>> = OnceLock::new();
    TABLE.get_or_init(|| Mutex::new(BTreeMap::new()))
}

fn register_bake_bundle(out: BakeOutput) -> u64 {
    let id = NEXT_BAKE_BUNDLE_ID.fetch_add(1, Ordering::Relaxed);
    if let Ok(mut map) = bake_bundle_table().lock() {
        while map.len() >= 16 {
            if let Some(&first_k) = map.keys().next() {
                map.remove(&first_k);
            } else {
                break;
            }
        }
        map.insert(id, Arc::new(Mutex::new(out)));
    }
    id
}

pub(crate) fn get_bake_bundle(id: u64) -> Option<Arc<Mutex<BakeOutput>>> {
    bake_bundle_table().lock().ok()?.get(&id).cloned()
}

/// Router module `bake.maps`.
pub struct BakeMaps;

/// Registered instance of [`BakeMaps`].
pub static BAKE_MAPS: BakeMaps = BakeMaps;

static INFO: ModuleInfo = ModuleInfo {
    id: "bake.maps",
    version: 1,
    kind: ModuleKind::Transform,
    classes: &[ProblemClass::Any],
    connectivity: Connectivity::Preserving,
    licence: Licence::Permissive,
    determinism: Determinism::Exact,
    cost: Cost::Heavy,
    timeout_s: None,
    weights: None,
    summary: "High-to-low surface baker (normal, height, color, position, id, ao, bent_normal, thickness, curvature, PBR) onto Main UVs; surface unchanged",
    catalogue: &[],
    bytes_per_tri: 96.0,
};

static PARAMS_DOC: &[ParamDoc] = &[
    ParamDoc {
        name: "high",
        ty: "Option<str>",
        default: "null",
        doc: "optional external high-poly mesh file path (.obj, .glb, .gltf, .ply)",
    },
    ParamDoc {
        name: "high_ref",
        ty: "Option<str>",
        default: "null",
        doc: "pinned reference surface ('source' | 'high') used as the high mesh when 'high' is null",
    },
    ParamDoc {
        name: "bake",
        ty: "BakeParams",
        default: "{...}",
        doc: "baker options: maps [normal,height,color], size 256 (16..=16384), tile_size 256, margin_px 4, supersample 2, rays 64, seed 42, normal_y opengl|directx, bit_depth auto|8|16, cage survey|auto|<float>, max_distance, match_by_name, udim, double_sided auto|on|off, backend auto|cpu|gpu",
    },
];

fn validate_high_path(raw: &str) -> Result<()> {
    if raw.is_empty() {
        return Err(Error::Invalid("bake.maps: params: high path must not be empty".into()));
    }
    let p = Path::new(raw);
    crate::io::check_regular_file("high", p).map_err(|e| match e {
        Error::Invalid(m) => Error::Invalid(format!("bake.maps: params: {m}")),
        other => Error::Invalid(format!("bake.maps: params: {other}")),
    })?;
    Registry::builtin()
        .loader_for(p)
        .map_err(|e| Error::Invalid(format!("bake.maps: params: high: {e}")))?;
    Ok(())
}

impl Module for BakeMaps {
    fn info(&self) -> &'static ModuleInfo {
        &INFO
    }

    fn params_doc(&self) -> &'static [ParamDoc] {
        PARAMS_DOC
    }

    fn default_params(&self) -> Value {
        let v = serde_json::to_value(BakeModuleParams::default()).unwrap_or_else(|_| json!({}));
        canonical_json(&v)
    }

    fn parse_params(&self, v: &Value) -> Result<Params> {
        let mut p = parse_typed::<BakeModuleParams>(INFO.id, v)?;
        let q = p.get::<BakeModuleParams>()?;
        q.bake
            .validate()
            .map_err(|e| Error::Invalid(format!("{}: params: {e}", INFO.id)))?;
        if q.high.is_some() && q.high_ref.is_some() {
            return Err(Error::Invalid(format!(
                "{}: params: cannot combine external `high` path with `high_ref`",
                INFO.id
            )));
        }
        if let Some(hr) = &q.high_ref {
            if !matches!(hr.as_str(), "source" | "high") {
                return Err(Error::Invalid(format!(
                    "{}: params: high_ref '{hr}': expected source | high",
                    INFO.id
                )));
            }
        }
        if let Some(hp) = &q.high {
            validate_high_path(hp)?;
        }
        p.canonical = canonical_json(&p.canonical);
        Ok(p)
    }

    fn inputs(&self, p: &Params) -> Vec<InputSlot> {
        let mut slots = Vec::new();
        if let Ok(q) = p.get::<BakeModuleParams>() {
            if let Some(hr) = q.high_ref.as_deref() {
                let ref_static: &'static str = if hr == "source" { "source" } else { "high" };
                slots.push(InputSlot {
                    name: "high_bvh",
                    kind: AnalysisKind::Bvh,
                    scope: SlotScope::Ref(ref_static),
                    required: true,
                });
            }
        }
        slots
    }

    fn run(&self, cx: &mut RunCtx<'_>, p: &Params) -> Result<Report> {
        cx.check_deadline()?;
        let q = p.get::<BakeModuleParams>()?;
        let low_mesh = {
            let m = cx.asset.tri()?;
            crate::io::validate(m)?;
            m.clone()
        };
        let faces_in = low_mesh.n_faces();
        let verts_out = low_mesh.n_verts();

        // Ensure low mesh has `uv0` (`V-up` in `Asset::attrs`); auto-unwrap if absent so recipe chains without an
        // explicit `uv.unwrap` step (and `framework_modules` tests) work seamlessly.
        let mut low_w = cx.asset.attrs().cloned().unwrap_or_default();
        if low_w.uv0.is_empty() {
            let mut up = crate::uv::UvParams {
                texture_size: q.bake.size.clamp(16, 16384),
                margin_px: q.bake.margin_px.unwrap_or(8).min(64).min(q.bake.size.saturating_sub(8) / 4),
                ..Default::default()
            };
            if up.validate().is_err() {
                up = crate::uv::UvParams::default();
            }
            let uo = crate::uv::unwrap(&low_mesh, &up)?;
            write_set(&mut low_w, &uo.uv, 0, VConvention::Up)?;
            cx.asset.set_attrs(Some(low_w.clone()))?;
        }

        // Resolve high mesh + optional attributes
        let (high_mesh, high_attrs, high_v_up) = if let Some(hp) = &q.high {
            let path = Path::new(hp);
            let (hm, ha) = load_attrs(path)?;
            let is_obj = path
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("obj"));
            let ha_opt = (!ha.is_empty() || ha.gltf_src.is_some() || ha.obj_src.is_some()).then_some(ha);
            (hm, ha_opt, is_obj)
        } else if let Some(hr) = &q.high_ref {
            let surf = cx.asset.reference(&RefName(hr.clone()))?;
            let hm = surf.tri()?.clone();
            crate::io::validate(&hm)?;
            // If `hr == "source"` and `cx.asset.input` points to a readable mesh with matching face count, load its
            // original textures/colours so `decimate -> uv -> bake.maps (high_ref: "source")` (source pinned at load by liveness) transfers high textures!
            let mut loaded_attrs: Option<(WedgeAttrs, bool)> = None;
            if hr == "source" {
                if let Some(inp) = &cx.asset.input {
                    if let Ok((im, ia)) = load_attrs(&inp.path) {
                        if im.n_faces() == hm.n_faces() && (!ia.is_empty() || ia.gltf_src.is_some() || ia.obj_src.is_some()) {
                            let is_obj = inp
                                .path
                                .extension()
                                .and_then(|e| e.to_str())
                                .is_some_and(|e| e.eq_ignore_ascii_case("obj"));
                            loaded_attrs = Some((ia, is_obj));
                        }
                    }
                }
            }
            match loaded_attrs {
                Some((ia, is_obj)) => (hm, Some(ia), is_obj),
                None => (hm, None, true),
            }
        } else {
            // Self-bake `Main`
            let ha = (!low_w.is_empty()).then(|| low_w.clone());
            (low_mesh.clone(), ha, true)
        };

        let mut bp = q.bake.clone();
        bp.auto_unwrap = true;
        let mut out = bake_in_memory(high_mesh, high_attrs, high_v_up, low_mesh, Some(&low_w), true, &bp)?;

        let hit_texels = out.report.maps.values().next().map_or(0, |m| m.hit_texels);
        let uv_texels = out.report.maps.values().next().map_or(0, |m| m.uv_texels);
        let hit_share = out.report.maps.values().next().map_or(0.0, |m| m.hit_share);
        let maps_written = out.png_files.len();

        // Build deterministic detail JSON WITHOUT wall-clock `seconds` so `Report::identity_json()` is strictly identical
        // across repeated 1-thread / 4-thread runs (`Determinism::Exact`).
        let det_maps: BTreeMap<String, Value> = out
            .report
            .maps
            .iter()
            .map(|(k, mr)| {
                (
                    k.clone(),
                    json!({
                        "png": mr.png,
                        "bit_depth": mr.bit_depth,
                        "channels": mr.channels,
                        "color_space": mr.color_space,
                        "hit_share": mr.hit_share,
                        "ray_miss_pct": mr.ray_miss_pct,
                        "fallback_pct": mr.fallback_pct,
                        "uv_texels": mr.uv_texels,
                        "hit_texels": mr.hit_texels,
                        "missed_texels": mr.missed_texels,
                        "gutter_texels_added": mr.gutter_texels_added,
                        "range": mr.range,
                        "midlevel": mr.midlevel,
                        "scale": mr.scale,
                        "constant": mr.constant,
                        "factor": mr.factor,
                    }),
                )
            })
            .collect();

        let warnings = out.report.warnings.clone();
        let mut detail = json!({
            "high_faces": out.report.high_faces,
            "low_faces": out.report.low_faces,
            "size": out.report.size,
            "cage": out.report.cage,
            "uv_overlap_texels": out.report.uv_overlap_texels,
            "maps": det_maps,
            "material": { "double_sided": out.report.material.double_sided },
            "glb": out.report.glb,
        });

        if out.low_baked_glb.is_some() {
            if let Some(n) = cx.asset.input.as_ref().and_then(|i| crate::bake::low_baked_note(&i.path, &low_w)) {
                detail["low_baked_note"] = json!(n);
                out.report.notes.push(n);
            }
        }
        let bundle_id = register_bake_bundle(out);
        cx.asset.put_artefact(
            "bake_dir",
            Artefact {
                surface: Some(cx.asset.surface().clone()),
                files: Vec::new(),
                json: Some(json!({ "bake_bundle_id": bundle_id })),
            },
        );

        let counts = BTreeMap::from([
            ("maps_written".to_string(), maps_written as i64),
            ("uv_texels".to_string(), uv_texels as i64),
            ("hit_texels".to_string(), hit_texels as i64),
        ]);
        let quality = BTreeMap::from([("hit_share".to_string(), hit_share)]);

        Ok(Report {
            faces_in,
            faces_out: faces_in,
            verts_out,
            counts,
            quality,
            warnings,
            detail,
            ..Report::default()
        })
    }
}

// ------------------------------------------------------------------------------------------------ bake.dir writer

/// Reject known single-file mesh/report extensions on a `bake.dir` output directory path.
pub(crate) fn check_bake_dir_ext(path: &Path) -> Result<()> {
    let ext = path.extension().and_then(|e| e.to_str()).map(|e| e.to_ascii_lowercase());
    if matches!(
        ext.as_deref(),
        Some("obj" | "glb" | "gltf" | "ply" | "stl" | "fbx" | "usd" | "usdz" | "json" | "png" | "f32")
    ) {
        return Err(Error::Invalid(format!(
            "bake.dir writes a directory of baked PNG maps and bake_report.json: pass a directory path without a file extension, got '{}'",
            path.display()
        )));
    }
    Ok(())
}

/// Directory writer `bake.dir` for `bake.maps` artefacts (`Writable::Artefact`, `extensions = &[]`).
pub struct BakeDirWriter;

/// Registered instance of [`BakeDirWriter`].
pub static BAKE_DIR_WRITER: BakeDirWriter = BakeDirWriter;

impl Writer for BakeDirWriter {
    fn id(&self) -> &'static str {
        "bake.dir"
    }

    fn extensions(&self) -> &'static [&'static str] {
        &[]
    }

    fn accepts(&self, w: &Writable<'_>) -> bool {
        let Writable::Artefact(a) = w else { return false };
        match &a.json {
            None => a.surface.is_none() && a.files.is_empty(), // plan-time `Artefact::default()` probe
            Some(j) => j.get("bake_bundle_id").and_then(Value::as_u64).is_some(),
        }
    }

    fn write(&self, path: &Path, w: &Writable<'_>) -> Result<()> {
        check_bake_dir_ext(path)?;
        let Writable::Artefact(art) = w else {
            return Err(Error::Invalid("bake.dir writes a bake_dir artefact".into()));
        };
        let bid = art
            .json
            .as_ref()
            .and_then(|j| j.get("bake_bundle_id"))
            .and_then(Value::as_u64)
            .ok_or_else(|| Error::Invalid("bake.dir: missing bake_bundle_id on artefact".into()))?;
        let arc = get_bake_bundle(bid)
            .ok_or_else(|| Error::Invalid("bake.dir: bake bundle is no longer in memory".into()))?;
        let mut guard = arc
            .lock()
            .map_err(|_| Error::Invalid("bake.dir: poisoned bake bundle lock".into()))?;
        write_bake_output_dir(&mut guard, path, &[])
    }
}
