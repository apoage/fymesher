//! FYM-A1: attribute carry-through, step 1 (docs/design/ATTRIBUTES_v01.md): load + passthrough + write of UVs, normals,
//! colours and material ids. The tables are per CORNER (wedge, corner id `3*f + c`), kept OUT-OF-BAND: `TriMesh` is
//! untouched, `load_*_attrs` return `(TriMesh, WedgeAttrs)` and the writers take `Option<&WedgeAttrs>`. Default
//! loaders / writers (`io::load`, `io::save_obj`, `io::save_glb`) are unchanged and byte-identical.
//!
//! Dropped on purpose (recorded in [`WedgeAttrs::notes`] when it happens): TEXCOORD_1+ / COLOR_1+ (design decision 3),
//! a table that not every face carries (invariant I2: never partial), OBJ UVs beyond 2 components, full MTL
//! parsing (only `newmtl` names and `Kd` come from tobj, decision 4).

pub mod clean;
pub mod decimate;
pub mod floor;
pub mod multipart;
pub mod outer;
pub(crate) mod gltf;
pub(crate) mod obj;
pub mod passthrough;
pub mod skin;
pub mod transfer;
mod sidecars;
pub(crate) use sidecars::scan_attribute_names;
mod write;

pub use sidecars::{input_attribute_names, input_scene_counts, input_sidecars, SceneCounts};

pub use passthrough::{GltfMaterialSource, MtlBlock, ObjMaterialSource, SaveOptions};
pub use write::{
    encode_glb_attrs, obj_material_renames, save_attrs, save_attrs_with, save_glb_attrs, save_glb_attrs_with, save_obj_attrs, written_material_count, written_material_samples_uv0,
    free_uv_set, input_material_samples_uv0,
};

use crate::io::GltfLimits;
use crate::Result;
use crate::mesh::TriMesh;
use std::path::Path;
use std::sync::Arc;

/// FYM-W1: extra UV sets carried besides `uv0` (`TEXCOORD_1` .. `TEXCOORD_3`).
pub const MAX_EXTRA_UV_SETS: usize = 3;

/// One entry of the material table: the OBJ `usemtl` name / glTF material name and the base colour (OBJ `Kd` with
/// alpha 1, glTF `baseColorFactor`).
#[derive(Clone, Debug, PartialEq)]
pub struct MatRef {
    pub name: Option<String>,
    pub base_color: Option<[f32; 4]>,
}

/// Per-corner attribute tables (design section 3). Every table is empty (absent) or exactly `3*n_faces` long
/// (`material`: `n_faces`); corner id = `3*f + c` over `TriMesh::triangles`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct WedgeAttrs {
    pub uv0: Vec<[f32; 2]>,
    pub normal: Vec<[f32; 3]>,
    pub color0: Vec<[f32; 4]>,
    /// Per FACE index into [`WedgeAttrs::materials`].
    pub material: Vec<u32>,
    pub materials: Vec<MatRef>,
    /// FYM-W1: extra UV sets, `uv_extra[i]` = `TEXCOORD_{i+1}` (each empty or `3*n_faces` long; at most
    /// [`MAX_EXTRA_UV_SETS`]; a set is only carried when every lower set is carried, glTF sets are contiguous).
    pub uv_extra: Vec<Vec<[f32; 2]>>,
    /// FYM-W1: the glTF input's material / texture / image / sampler JSON, carried verbatim to a glTF writer.
    pub gltf_src: Option<Arc<GltfMaterialSource>>,
    /// FYM-W1: the OBJ input's `.mtl` statements per material, carried verbatim to an OBJ writer.
    pub obj_src: Option<Arc<ObjMaterialSource>>,
    /// FYM-SK1: per-corner joint influences (`JOINTS_0..1` / `WEIGHTS_0..1`; empty or `3*n_faces` long; only together
    /// with [`WedgeAttrs::skin_src`]).
    pub skin: Vec<skin::SkinW>,
    /// FYM-SK1: the glTF input's skin, nodes and animations, carried to a glTF writer.
    pub skin_src: Option<Arc<skin::GltfSkinSource>>,
    /// What was dropped or approximated while loading, one line each (never an error).
    pub notes: Vec<String>,
}

impl WedgeAttrs {
    /// True when no table is present.
    pub fn is_empty(&self) -> bool {
        self.uv0.is_empty()
            && self.normal.is_empty()
            && self.color0.is_empty()
            && self.material.is_empty()
            && self.uv_extra.iter().all(Vec::is_empty)
            && self.skin.is_empty()
    }

    /// An empty table set that keeps this one's material table, material sources and notes (what every geometry pass
    /// carries unchanged).
    pub fn meta_only(&self) -> WedgeAttrs {
        WedgeAttrs {
            materials: self.materials.clone(),
            notes: self.notes.clone(),
            gltf_src: self.gltf_src.clone(),
            obj_src: self.obj_src.clone(),
            skin_src: self.skin_src.clone(),
            ..Default::default()
        }
    }

    /// I1 + value checks against a mesh with `n_faces` faces: lengths, finite values, material ids in range.
    pub fn validate(&self, n_faces: usize) -> Result<()> {
        let inv = |m: String| crate::Error::Invalid(format!("attributes: {m}"));
        let corners = n_faces.checked_mul(3).ok_or_else(|| inv("face count overflows".into()))?;
        let len_ok = |n: usize, want: usize| n == 0 || n == want;
        if !len_ok(self.uv0.len(), corners) {
            return Err(inv(format!("uv0 has {} entries, expected 0 or {corners} (3 per face)", self.uv0.len())));
        }
        if !len_ok(self.normal.len(), corners) {
            return Err(inv(format!("normal has {} entries, expected 0 or {corners} (3 per face)", self.normal.len())));
        }
        if !len_ok(self.color0.len(), corners) {
            return Err(inv(format!("color0 has {} entries, expected 0 or {corners} (3 per face)", self.color0.len())));
        }
        if !len_ok(self.material.len(), n_faces) {
            return Err(inv(format!("material has {} entries, expected 0 or {n_faces} (1 per face)", self.material.len())));
        }
        if self.uv0.iter().any(|u| u.iter().any(|x| !x.is_finite())) {
            return Err(inv("uv0 contains NaN/inf".into()));
        }
        if self.normal.iter().any(|u| u.iter().any(|x| !x.is_finite())) {
            return Err(inv("normal contains NaN/inf".into()));
        }
        if self.color0.iter().any(|u| u.iter().any(|x| !x.is_finite())) {
            return Err(inv("color0 contains NaN/inf".into()));
        }
        if self.materials.iter().filter_map(|m| m.base_color).any(|c| c.iter().any(|x| !x.is_finite())) {
            return Err(inv("material base_color contains NaN/inf".into()));
        }
        if self.uv_extra.len() > MAX_EXTRA_UV_SETS {
            return Err(inv(format!("{} extra UV sets, at most {MAX_EXTRA_UV_SETS}", self.uv_extra.len())));
        }
        for (i, t) in self.uv_extra.iter().enumerate() {
            if !len_ok(t.len(), corners) {
                return Err(inv(format!("uv{} has {} entries, expected 0 or {corners} (3 per face)", i + 1, t.len())));
            }
            if t.iter().any(|u| u.iter().any(|x| !x.is_finite())) {
                return Err(inv(format!("uv{} contains NaN/inf", i + 1)));
            }
        }
        if let Some(g) = &self.gltf_src {
            if g.src_of.len() != self.materials.len() {
                return Err(inv(format!("glTF material source maps {} materials, table has {}", g.src_of.len(), self.materials.len())));
            }
            if let Some(&Some(i)) = g.src_of.iter().find(|s| s.is_some_and(|i| i >= g.materials.len())) {
                return Err(inv(format!("glTF material source index {i} >= {}", g.materials.len())));
            }
        }
        if let Some(o) = &self.obj_src {
            if o.blocks.len() != self.materials.len() {
                return Err(inv(format!("OBJ material source maps {} materials, table has {}", o.blocks.len(), self.materials.len())));
            }
        }
        if !len_ok(self.skin.len(), corners) {
            return Err(inv(format!("skin has {} entries, expected 0 or {corners} (3 per face)", self.skin.len())));
        }
        if !self.skin.is_empty() {
            let Some(src) = &self.skin_src else { return Err(inv("skin influences without a skin source".into())) };
            for s in &self.skin {
                if s.weights.iter().any(|x| !x.is_finite() || *x < 0.0) {
                    return Err(inv("a skin weight is NaN/inf or negative".into()));
                }
                let sum: f64 = s.weights.iter().map(|&x| x as f64).sum();
                if !(sum.is_finite() && (sum - 1.0).abs() <= 1e-4) {
                    return Err(inv(format!("a skin weight vector sums to {sum}, expected 1")));
                }
                if s.joints.iter().zip(&s.weights).any(|(&j, &x)| x > 0.0 && j as usize >= src.n_joints) {
                    return Err(inv(format!("a skin joint index is >= {} joints", src.n_joints)));
                }
            }
        }
        if let Some(&m) = self.material.iter().find(|&&m| m as usize >= self.materials.len()) {
            return Err(inv(format!("material id {m} >= material table size {}", self.materials.len())));
        }
        Ok(())
    }
}

/// OBJ in with `vt` / `vn` / `usemtl`. Geometry matches [`crate::io::load_obj`]'s triangulation and per-run indexing.
pub fn load_obj_attrs(path: &Path) -> Result<(TriMesh, WedgeAttrs)> {
    obj::load_obj_attrs(path)
}

/// glTF/GLB in with TEXCOORD_0 / NORMAL / COLOR_0 / material per primitive. Geometry is
/// [`crate::io::load_gltf`]'s, except that the winding of a mirrored (negative-determinant) node is reversed so its
/// normals agree with its faces; normals carry the node transform's inverse transpose, renormalised.
pub fn load_gltf_attrs(path: &Path) -> Result<(TriMesh, WedgeAttrs)> {
    load_gltf_attrs_with(path, GltfLimits::default())
}

/// [`load_gltf_attrs`] with explicit caps.
pub fn load_gltf_attrs_with(path: &Path, lim: GltfLimits) -> Result<(TriMesh, WedgeAttrs)> {
    crate::io::check_regular_file("input file", path)?;
    let (m, w) = crate::io::load_gltf_collect(path, lim, true)?;
    let w = w.unwrap_or_default();
    w.validate(m.n_faces())?;
    Ok((m, w))
}

/// By extension: .obj, .glb, .gltf, .ply (FYM-IO1).
pub fn load_attrs(path: &Path) -> Result<(TriMesh, WedgeAttrs)> {
    let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
    match ext.as_str() {
        "obj" => load_obj_attrs(path),
        "glb" | "gltf" => load_gltf_attrs(path),
        "ply" => {
            crate::io::check_regular_file("input file", path)?;
            crate::io_ply::load_ply_attrs(path)
        }
        _ => Err(crate::Error::Format(ext)),
    }
}
