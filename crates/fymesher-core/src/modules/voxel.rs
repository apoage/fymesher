//! `voxel.remesh`: narrow-band surface-nets outer-shell voxel remesh with guarded projection and optional QEF sharp
//! placement (`crate::voxel::voxel_remesh`, L4a).

#![warn(missing_docs)]

use std::collections::BTreeMap;
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::asset::Surface;
use crate::bounds::{check_params, MAX_FACES, MAX_ITERATIONS};
use crate::module::{
    parse_typed, Connectivity, Cost, Determinism, Licence, Module, ModuleInfo, ModuleKind, ParamDoc, Params,
    ProblemClass, Report, RunCtx,
};
use crate::voxel::{voxel_remesh, Resolution, VoxelParams};
use crate::{Error, Result};

fn def_oversample() -> f64 {
    1.0
}
fn def_true() -> bool {
    true
}
fn def_project_max_cells() -> f64 {
    1.5
}
fn def_project_normal_min() -> f64 {
    0.3
}
fn def_project_rounds() -> usize {
    2
}
fn def_vis_dirs() -> usize {
    16
}
fn def_min_cell_rel() -> f64 {
    0.0025
}
fn def_max_cell_rel() -> f64 {
    0.02
}
fn def_band() -> f64 {
    2.0
}

/// Parameters for [`VoxelRemesh`] (`voxel.remesh`).
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct VoxelRemeshParams {
    /// Target surface-nets triangle count before `oversample` scaling (`>= 4`, mutually exclusive with `cell`).
    pub target_faces: Option<usize>,
    /// Multiplier applied to `target_faces` when choosing the surface-nets resolution (`0.1..=64.0`, default `1.0`).
    #[serde(default = "def_oversample")]
    pub oversample: f64,
    /// Explicit voxel cell size in mesh units (`> 0`, mutually exclusive with `target_faces`).
    pub cell: Option<f64>,
    /// Enable QEF sharp-feature vertex placement before projection (default `false`).
    pub sharp: bool,
    /// Project surface-nets vertices back onto the visible input mesh (default `true`).
    #[serde(default = "def_true")]
    pub project: bool,
    /// Maximum projection travel in voxel cells (`>= 0`, default `1.5`).
    #[serde(default = "def_project_max_cells")]
    pub project_max_cells: f64,
    /// Minimum normal alignment cos for projection (`-1.0..=1.0`, default `0.3`).
    #[serde(default = "def_project_normal_min")]
    pub project_normal_min: f64,
    /// Guarded projection rounds (`0..=1000`, default `2`).
    #[serde(default = "def_project_rounds")]
    pub project_rounds: usize,
    /// Fill enclosed cavities / inner shells (default `true`).
    #[serde(default = "def_true")]
    pub fill_cavities: bool,
    /// The input is a solid body: close the hollow of a shell thinner than a cell (default `false`; needs
    /// `fill_cavities`).
    pub solid: bool,
    /// Restrict band distance and projection targets to visible input faces (default `true`).
    #[serde(default = "def_true")]
    pub visibility: bool,
    /// View directions for visibility pre-pass (even, `2..=4096`, default `16`).
    #[serde(default = "def_vis_dirs")]
    pub vis_dirs: usize,
    /// Lower clamp for cell / longest bbox side (`1e-4..=0.5`, default `0.0025`).
    #[serde(default = "def_min_cell_rel")]
    pub min_cell_rel: f64,
    /// Upper clamp for cell / longest bbox side (`min_cell_rel..=0.5`, default `0.02`).
    #[serde(default = "def_max_cell_rel")]
    pub max_cell_rel: f64,
    /// Narrow-band SDF width in cells (`1.0..=16.0`, default `2.0`).
    #[serde(default = "def_band")]
    pub band: f64,
}

impl Default for VoxelRemeshParams {
    fn default() -> Self {
        VoxelRemeshParams {
            target_faces: None,
            oversample: def_oversample(),
            cell: None,
            sharp: false,
            project: def_true(),
            project_max_cells: def_project_max_cells(),
            project_normal_min: def_project_normal_min(),
            project_rounds: def_project_rounds(),
            fill_cavities: def_true(),
            solid: false,
            visibility: def_true(),
            vis_dirs: def_vis_dirs(),
            min_cell_rel: def_min_cell_rel(),
            max_cell_rel: def_max_cell_rel(),
            band: def_band(),
        }
    }
}

impl VoxelRemeshParams {
    /// The `crate::voxel::voxel_remesh` params this step runs with.
    pub fn to_voxel_params(&self) -> VoxelParams {
        let resolution = match self.cell {
            Some(c) => Resolution::Cell(c),
            None => {
                let base = self.target_faces.unwrap_or(5000);
                let scaled = ((base as f64) * self.oversample).round().clamp(4.0, (MAX_FACES * 2) as f64) as usize;
                Resolution::Faces(scaled)
            }
        };
        VoxelParams {
            resolution,
            band: self.band,
            fill_cavities: self.fill_cavities,
            solid: self.solid,
            project: self.project,
            project_max_cells: self.project_max_cells,
            project_normal_min: self.project_normal_min,
            project_rounds: self.project_rounds,
            visibility: self.visibility,
            vis_dirs: self.vis_dirs,
            sharp: self.sharp,
            min_cell_rel: self.min_cell_rel,
            max_cell_rel: self.max_cell_rel,
            ..VoxelParams::default()
        }
    }
}

/// Narrow-band surface-nets voxel outer-shell remesher (`voxel.remesh`).
pub struct VoxelRemesh;

/// Registered instance of [`VoxelRemesh`].
pub static VOXEL_REMESH: VoxelRemesh = VoxelRemesh;

static INFO: ModuleInfo = ModuleInfo {
    id: "voxel.remesh",
    version: 1,
    kind: ModuleKind::Transform,
    classes: &[
        ProblemClass::DoubleShellGenerated,
        ProblemClass::RawSoup,
        ProblemClass::MixedAssembly,
        ProblemClass::Any,
    ],
    connectivity: Connectivity::SurfaceOnly,
    licence: Licence::Permissive,
    determinism: Determinism::Exact,
    cost: Cost::Heavy,
    timeout_s: None,
    weights: None,
    summary: "Outer-shell surface-nets voxel remesh with cavity fill, guarded projection and optional QEF sharp",
    catalogue: &["H04", "J01"],
    bytes_per_tri: 210.0,
};

static PARAMS_DOC: &[ParamDoc] = &[
    ParamDoc { name: "target_faces", ty: "Option<usize>", default: "null", doc: "base face target before oversample (4..=1e7; null = 5000)" },
    ParamDoc { name: "oversample", ty: "f64", default: "1.0", doc: "multiplier on target_faces for surface-nets resolution (0.1..=64.0)" },
    ParamDoc { name: "cell", ty: "Option<f64>", default: "null", doc: "explicit voxel cell size in mesh units (> 0)" },
    ParamDoc { name: "sharp", ty: "bool", default: "false", doc: "enable QEF sharp-feature placement before projection" },
    ParamDoc { name: "project", ty: "bool", default: "true", doc: "project vertices onto visible input surface" },
    ParamDoc { name: "project_max_cells", ty: "f64", default: "1.5", doc: "maximum projection distance in cells (>= 0)" },
    ParamDoc { name: "project_normal_min", ty: "f64", default: "0.3", doc: "minimum normal cosine for projection (-1.0..=1.0)" },
    ParamDoc { name: "project_rounds", ty: "usize", default: "2", doc: "guarded projection passes (0..=1000)" },
    ParamDoc { name: "fill_cavities", ty: "bool", default: "true", doc: "fill enclosed cavities and inner shells" },
    ParamDoc { name: "solid", ty: "bool", default: "false", doc: "the input is a solid body: close the hollow of a shell thinner than a cell (needs fill_cavities)" },
    ParamDoc { name: "visibility", ty: "bool", default: "true", doc: "restrict distance/projection to visible input faces" },
    ParamDoc { name: "vis_dirs", ty: "usize", default: "16", doc: "visibility directions (even, 2..=4096)" },
    ParamDoc { name: "min_cell_rel", ty: "f64", default: "0.0025", doc: "minimum cell / longest box side (1e-4..=0.5)" },
    ParamDoc { name: "max_cell_rel", ty: "f64", default: "0.02", doc: "maximum cell / longest box side (min_cell_rel..=0.5)" },
    ParamDoc { name: "band", ty: "f64", default: "2.0", doc: "narrow-band distance clamp in cells (1.0..=16.0)" },
];

fn validate_voxel_remesh(vp: &VoxelRemeshParams) -> Result<()> {
    let bad = |f: &str, msg: &str| Err(Error::Invalid(format!("{}: params: {f} {msg}", INFO.id)));
    if vp.target_faces.is_some() && vp.cell.is_some() {
        return bad("cell", "cannot set both `cell` and `target_faces`");
    }
    if let Some(t) = vp.target_faces {
        if !(4..=MAX_FACES).contains(&t) {
            return bad("target_faces", &format!("must be in 4..={MAX_FACES}, got {t}"));
        }
    }
    if !(vp.oversample.is_finite() && (0.1..=64.0).contains(&vp.oversample)) {
        return bad("oversample", "must be finite and in 0.1..=64.0");
    }
    if let Some(c) = vp.cell {
        if !(c.is_finite() && c > 0.0) {
            return bad("cell", "must be a finite number > 0");
        }
    }
    if !(vp.project_max_cells.is_finite() && vp.project_max_cells >= 0.0) {
        return bad("project_max_cells", "must be finite and >= 0");
    }
    if !(vp.project_normal_min.is_finite() && (-1.0..=1.0).contains(&vp.project_normal_min)) {
        return bad("project_normal_min", "must be finite and in -1.0..=1.0");
    }
    if vp.project_rounds as u64 > MAX_ITERATIONS {
        return bad("project_rounds", &format!("must be <= {MAX_ITERATIONS}"));
    }
    if !(2..=4096).contains(&vp.vis_dirs) || !vp.vis_dirs.is_multiple_of(2) {
        return bad("vis_dirs", "must be an even integer in 2..=4096");
    }
    if !(vp.min_cell_rel.is_finite() && (1e-4..=0.5).contains(&vp.min_cell_rel)) {
        return bad("min_cell_rel", "must be finite and in 1e-4..=0.5");
    }
    if !(vp.max_cell_rel.is_finite() && (vp.min_cell_rel..=0.5).contains(&vp.max_cell_rel)) {
        return bad("max_cell_rel", "must be finite and in min_cell_rel..=0.5");
    }
    if !(vp.band.is_finite() && (1.0..=16.0).contains(&vp.band)) {
        return bad("band", "must be finite and in 1.0..=16.0");
    }
    if vp.solid && !vp.fill_cavities {
        return bad("solid", "needs `fill_cavities`");
    }
    check_params(&format!("{}: params", INFO.id), vp)
}

impl Module for VoxelRemesh {
    fn info(&self) -> &'static ModuleInfo {
        &INFO
    }

    fn params_doc(&self) -> &'static [ParamDoc] {
        PARAMS_DOC
    }

    fn default_params(&self) -> Value {
        serde_json::to_value(VoxelRemeshParams::default()).unwrap_or_else(|_| json!({}))
    }

    fn parse_params(&self, v: &Value) -> Result<Params> {
        let p = parse_typed::<VoxelRemeshParams>(INFO.id, v)?;
        validate_voxel_remesh(p.get::<VoxelRemeshParams>()?)?;
        Ok(p)
    }

    fn run(&self, cx: &mut RunCtx<'_>, p: &Params) -> Result<Report> {
        cx.check_deadline()?;
        let vp = p.get::<VoxelRemeshParams>()?;
        let m_ref = cx.asset.tri()?;
        crate::io::validate(m_ref)?;
        let faces_in = m_ref.n_faces();

        let core_p = vp.to_voxel_params();

        let (out, rep) = voxel_remesh(m_ref, &core_p)?;
        let (faces_out, verts_out) = (out.n_faces(), out.n_verts());
        // Compare this step's two surfaces, not the recipe input and final deliverable.
        let parts_in = crate::router::notes::part_count(m_ref);
        let parts_out = crate::router::notes::part_count(&out);
        cx.asset.replace_surface(Surface::Tri(Arc::new(out)));

        let counts = BTreeMap::from([
            ("surface_cells".to_string(), rep.surface_cells as i64),
            ("components".to_string(), rep.components as i64),
            ("parts_in".to_string(), parts_in as i64),
            ("parts_out".to_string(), parts_out as i64),
            ("sharp_moved".to_string(), rep.sharp_moved as i64),
            ("projected".to_string(), rep.projected as i64),
        ]);
        let quality = BTreeMap::from([
            ("cell".to_string(), rep.cell),
            ("cell_rel".to_string(), rep.cell_rel),
            ("hidden_area_share_in".to_string(), rep.hidden_area_share_in),
        ]);
        let detail = json!({
            "resolution_rule": rep.resolution_rule,
            "cell": rep.cell,
            "cell_rel": rep.cell_rel,
            "cell_clamped": rep.cell_clamped,
            "dims": rep.dims,
            "surface_cells": rep.surface_cells,
            "components": rep.components,
            "closed_manifold": rep.closed_manifold,
            "sharp_moved": rep.sharp_moved,
            "sharp_backed_off": rep.sharp_backed_off,
            "sharp_rejected": rep.sharp_rejected,
            "projected": rep.projected,
            "projection_backed_off": rep.projection_backed_off,
            "projection_rejected": rep.projection_rejected,
            "not_projected": rep.not_projected,
            "guard": rep.guard,
            "shell_nodes_filled": rep.shell_nodes_filled,
            "thin_shell_pieces": rep.thin_shell_pieces,
            "thin_shell_pieces_solid": rep.thin_shell_pieces_solid,
        });
        Ok(Report {
            faces_in,
            faces_out,
            verts_out,
            counts,
            quality,
            detail,
            ..Report::default()
        })
    }
}
