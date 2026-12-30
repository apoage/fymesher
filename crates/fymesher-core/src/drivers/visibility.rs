//! FYM-L1b-2 / FYM-L1b-3 (N3): the `fymesher visibility` driver (ROUTER_v02 0.1 "visibility"; the design's working
//! name was `visibility::run_checked`), split into [`check_views`] (run before loading) and [`visibility_on_mesh`]
//! (post-load `face_visibility` + `hidden_share`) so `analysis.visibility` runs on an already-loaded `Asset`
//! (`Weld::KeepFaces`) without loading twice while keeping the views check before the load.

#![warn(missing_docs)]

use std::path::Path;
use std::time::Instant;

use crate::asset::Weld;
use crate::registry::Registry;
use crate::visibility::{HiddenShare, VisParams, Visibility};
use crate::{io, mesh::TriMesh, Error, Result};

/// The mesh the scores belong to (face count and order of the input), the scores and the timings.
pub struct VisOut {
    /// the input after `weld_keep_faces` (faces in input order)
    pub mesh: TriMesh,
    /// per-face visibility
    pub vis: Visibility,
    /// `hidden_share(.., 20)`
    pub hidden: HiddenShare,
    /// seconds from `t0` to the end of the load
    pub t_load: f64,
    /// seconds from `t0` to the end of the weld
    pub t_weld: f64,
    /// seconds from `t0` to the end of the visibility
    pub t_vis: f64,
    /// seconds from `t0` to the end of the hidden-share report
    pub t_rep: f64,
}

/// Post-load visibility evaluation result (`face_visibility` + `hidden_share(.., 20)`).
pub struct VisMeshOut {
    /// per-face visibility
    pub vis: Visibility,
    /// `hidden_share(.., 20)`
    pub hidden: HiddenShare,
    /// seconds from `t0` to the end of `face_visibility`
    pub t_vis: f64,
    /// seconds from `t0` to the end of `hidden_share`
    pub t_rep: f64,
}

/// Validate `VisParams` (view directions, `MAX_DIRS` bound, finite `ground_z` / `ground_tol` / `eps`) BEFORE any
/// file load or mesh work (FYM-L1b-3 N3).
pub fn check_views(p: &VisParams) -> Result<()> {
    if let Some(z) = p.ground_z {
        if !z.is_finite() {
            return Err(Error::Invalid(format!("ground_z {z}: must be a finite number")));
        }
    }
    if !(p.ground_tol.is_finite() && p.ground_tol >= 0.0) {
        return Err(Error::Invalid(format!("ground_tol {}: must be finite and >= 0", p.ground_tol)));
    }
    if let Some(e) = p.eps {
        if !(e.is_finite() && e > 0.0) {
            return Err(Error::Invalid(format!("eps {e}: must be a finite number > 0")));
        }
    }
    crate::visibility::view_directions(p)?;
    Ok(())
}

/// Post-load half of [`visibility_checked`]: validate views, run `face_visibility` and `hidden_share(.., 20)` on an
/// already-loaded (`Weld::KeepFaces`) mesh.
pub fn visibility_on_mesh(m: &TriMesh, p: &VisParams, t0: Instant) -> Result<VisMeshOut> {
    check_views(p)?;
    let v = crate::visibility::face_visibility(m, p)?;
    let t_vis = t0.elapsed().as_secs_f64();
    let h = crate::visibility::hidden_share(m, &v, 20);
    let t_rep = t0.elapsed().as_secs_f64();
    Ok(VisMeshOut { vis: v, hidden: h, t_vis, t_rep })
}

/// `fymesher visibility` after the CLI's flag and output checks, moved verbatim from `run_visibility`: the view set
/// is checked before the load ([`check_views`]), then `io::load_checked`, `weld_keep_faces(weld)` (the unwelded
/// mesh is dropped before the visibility runs: memory), then [`visibility_on_mesh`].
pub fn visibility_checked(path: &Path, p: &VisParams, weld: f64, reg: &Registry, t0: Instant) -> Result<VisOut> {
    check_views(p)?;
    let raw = io::load_checked(path, reg)?;
    let t_load = t0.elapsed().as_secs_f64();
    let m = super::load::weld(raw, Weld::KeepFaces(weld))?;
    let t_weld = t0.elapsed().as_secs_f64();
    let ev = visibility_on_mesh(&m, p, t0)?;
    Ok(VisOut { mesh: m, vis: ev.vis, hidden: ev.hidden, t_load, t_weld, t_vis: ev.t_vis, t_rep: ev.t_rep })
}
