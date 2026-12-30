//! FYM-L1b-2: the quad route-A driver (ROUTER_v02 0.1 "quad", 1.5 `quad.route_a`): `quad_remesh_guided` (every
//! branch: plain, `symmetry_mode == "half"`, symmetric guides) plus `run_quad`'s guide check of every LOD. The file
//! layout (`work_v01.glb`, `lod<k>_*`, `quad_report.json`) stays in the CLI until the `quad.lod_dir` writer (L1b-4);
//! route B (PARKED, W2) stays a CLI path and only shares [`guide_checks`].

#![warn(missing_docs)]

use crate::mesh::TriMesh;
use crate::quad::guided::GuideCheck;
use crate::quad::poly::PolyMesh;
use crate::quad::{QuadBackend, QuadParams, QuadReport};
use crate::Result;

/// The LODs, the run report, the working copy and the guide checks.
pub struct RouteAOut {
    /// one polygon mesh per budget
    pub lods: Vec<PolyMesh>,
    /// the run report
    pub report: QuadReport,
    /// the working copy the LODs were made on
    pub work: TriMesh,
    /// (LOD index, check) of every LOD; empty without guides or without a guide report
    pub checks: Vec<(usize, GuideCheck)>,
}

/// FYM-FIX332: `m` with a consistent winding and its inward-facing closed parts turned outward, and the line saying
/// what was done. None: `m` needed nothing (every clean input: it goes through untouched).
pub fn orient_input(m: &TriMesh, what: &str) -> Option<(TriMesh, String)> {
    let (o, st) = crate::shell_orient::orient_input_outward(m)?;
    let mut note = format!("quad: the {what} was not consistently wound outward: {} face(s) reversed", st.flipped);
    if st.dropped > 0 {
        note += &format!(", {} face(s) dropped (no consistent winding exists for them)", st.dropped);
    }
    Some((o, note))
}

/// [`orient_input`] in place of the borrowed mesh, the line kept in `notes` (printed once the run succeeded).
fn oriented<'a>(m: &'a TriMesh, what: &str, notes: &mut Vec<String>) -> std::borrow::Cow<'a, TriMesh> {
    match orient_input(m, what) {
        Some((o, note)) => {
            notes.push(note);
            std::borrow::Cow::Owned(o)
        }
        None => std::borrow::Cow::Borrowed(m),
    }
}

/// The checks every route A entry makes before any work; `faces` = the face count the budgets are judged against.
fn check_run(budgets: &[usize], qp: &QuadParams, faces: usize) -> Result<()> {
    if budgets.is_empty() || budgets.contains(&0) {
        return Err(crate::Error::Invalid("budgets: every budget must be >= 1".into()));
    }
    if budgets.len() > crate::bounds::MAX_LODS {
        return Err(crate::Error::Invalid(format!(
            "--budgets: {} LODs, at most {} (each is a full LOD run)",
            budgets.len(),
            crate::bounds::MAX_LODS
        )));
    }
    crate::bounds::check_params("--params", qp)?;
    crate::quad::validate_flow_params("--params", &qp.flow)?;
    for &b in budgets {
        crate::bounds::check_faces("--budgets", b, faces)?;
    }
    Ok(())
}

fn print_notes(notes: &[String]) {
    for note in notes {
        eprintln!("note: {note}");
    }
}

/// `quad::guided::quad_remesh_guided(high, work, budgets, qp, be)` then [`guide_checks`]. `work` = the caller's
/// working copy (`--work`, loaded raw) or None (the run makes its own).
pub fn run_route_a(
    high: &TriMesh,
    work: Option<TriMesh>,
    budgets: &[usize],
    qp: &QuadParams,
    be: &dyn QuadBackend,
) -> Result<RouteAOut> {
    check_run(budgets, qp, high.n_faces())?;
    let mut notes = Vec::new();
    let high = &*oriented(high, "input", &mut notes);
    let work = work.map(|w| match orient_input(&w, "working copy") {
        Some((o, note)) => {
            notes.push(note);
            o
        }
        None => w,
    });
    let out = run_route_a_oriented(high, work, budgets, qp, be)?;
    print_notes(&notes);
    Ok(out)
}

/// [`run_route_a`] for a caller that has already put `high` and `work` through [`orient_input`] (it reports the line
/// itself, and the check is not paid twice). Every other check is made here too.
pub fn run_route_a_oriented(
    high: &TriMesh,
    work: Option<TriMesh>,
    budgets: &[usize],
    qp: &QuadParams,
    be: &dyn QuadBackend,
) -> Result<RouteAOut> {
    check_run(budgets, qp, high.n_faces())?;
    let (lods, rep, wm) = crate::quad::guided::quad_remesh_guided(high, work, budgets, qp, be)?;
    let checks = guide_checks(&lods, &rep, &wm, qp);
    Ok(RouteAOut { lods, report: rep, work: wm, checks })
}

/// As [`run_route_a`] when the working copy comes from a borrowed reference surface (`SlotScope::Ref("work")`).
pub fn run_route_a_with_work_ref(
    high: &TriMesh,
    work_ref: &TriMesh,
    budgets: &[usize],
    qp: &QuadParams,
    be: &dyn QuadBackend,
) -> Result<RouteAOut> {
    run_route_a(high, Some(work_ref.clone()), budgets, qp, be)
}

/// As [`run_route_a`] when the refit / untangle HIGH surface comes from a separate pinned reference surface
/// (`high_ref`: `"source"` | `"high"`) while the working copy is built from the current main surface (`work_src`),
/// honouring `qp.work_mode` (`"as_is"` | `"qem"` | `"s1b"`) and S1c handle closing (`qp.close`).
pub fn run_route_a_with_high_ref(
    high: &TriMesh,
    work_src: &TriMesh,
    budgets: &[usize],
    qp: &QuadParams,
    be: &dyn QuadBackend,
) -> Result<RouteAOut> {
    check_run(budgets, qp, high.n_faces().max(work_src.n_faces()))?;
    let mut notes = Vec::new();
    let high = &*oriented(high, "input", &mut notes);
    let work_src = &*oriented(work_src, "working copy", &mut notes);
    let prep = crate::quad::PreparedWork::make(work_src, budgets, qp);
    let has_sym = qp.guides.as_ref().and_then(|g| g.symmetry.as_ref()).is_some();
    let (lods, rep, wm) = if has_sym {
        crate::quad::guided::quad_remesh_guided(high, Some(prep.work), budgets, qp, be)?
    } else {
        crate::quad::quad_remesh_prepared(high, prep, budgets, qp, be)?
    };
    print_notes(&notes);
    let checks = guide_checks(&lods, &rep, &wm, qp);
    Ok(RouteAOut { lods, report: rep, work: wm, checks })
}

/// M4: the gate check of every LOD against the guides (lines projected on the working copy, as in the run), moved
/// verbatim from `run_quad`: only when `qp.guides` is set AND the report has a guide section; a symmetry the run
/// skipped (symmetry gate not applied) is not checked; each LOD's released loops are not required.
pub fn guide_checks(lods: &[PolyMesh], rep: &QuadReport, wm: &TriMesh, qp: &QuadParams) -> Vec<(usize, GuideCheck)> {
    let mut checks = Vec::new();
    if let (Some(g0), Some(gr)) = (qp.guides.as_ref(), rep.guides.as_ref()) {
        // a symmetry the run skipped (symmetry gate) is not checked
        let mut g = g0.clone();
        if gr.symmetry_gate.as_ref().map(|s| !s.applied).unwrap_or(false) {
            g.symmetry = None;
        }
        let g = &g;
        for (k, l) in lods.iter().enumerate() {
            let rel: Vec<String> = rep.lods[k].guides.as_ref().map(|x| x.released.clone()).unwrap_or_default();
            let c = crate::quad::guided::check_lod(l, g, wm, wm.bbox_diag(), gr.s0, &qp.guide, &rel);
            checks.push((k, c));
        }
    }
    checks
}
