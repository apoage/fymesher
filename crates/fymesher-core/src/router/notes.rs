//! Command notes shared by single operations and linear recipes.

use crate::asset::StepRecord;
use crate::watertight::WatertightCheck;
use serde_json::Value;

/// Pinch vertices split before decimation.
pub fn pinch(split: usize) -> Option<String> {
    (split > 0).then(|| format!("decimate: split {split} pinch vertex(es)"))
}

/// A recovery report means the pass ran, even if it made no collapses.
pub fn recovery(report: &Value) -> Option<String> {
    let n = report.pointer("/recovery/collapses").or_else(|| report.pointer("/decimate/recovery/collapses"))?.as_u64()?;
    Some(format!("decimate: stall recovery ran: {n} collapse(s) after the strict pass stalled"))
}

/// Vertex-connected parts of a triangle mesh.
pub fn part_count(m: &crate::TriMesh) -> usize {
    crate::edges::face_components_by_vertex(&m.triangles, m.n_verts(), |_| true).1.len()
}

/// Fewer vertex-connected parts after voxel remeshing.
pub fn voxel_parts(parts_in: usize, parts_out: usize) -> Option<String> {
    (parts_out < parts_in).then(|| format!("voxel: the output has {parts_out} part(s), the input {parts_in}: by design, hidden interior parts are not kept"))
}

/// A thin shell detected during this step, before any subsequent decimation.
pub fn voxel_shell(step: &str, pieces: usize, solid: usize) -> Option<String> {
    (pieces > 0).then(|| {
        let at = if step.is_empty() { String::new() } else { format!(" (step {step})") };
        format!("voxel.remesh{at}: {}", crate::voxel::thin_shell_note(pieces, solid))
    })
}

/// Fragments in the saved output of a recipe containing a voxel step.
pub fn voxel_fragments(wt: &WatertightCheck) -> Option<String> {
    let n = wt.nonpositive_volume_components;
    (n > 0).then(|| format!("voxel.remesh: {}", crate::voxel::fragments_note(n)))
}

/// Collect before the atomic run.json write. Use the actual steps, not the plan or final mesh.
pub(super) fn collect(steps: &[StepRecord], wt: Option<&WatertightCheck>) -> Vec<String> {
    let mut notes = Vec::new();
    let mut voxel = false;
    for s in steps {
        let Some(r) = &s.report else { continue };
        let d = &r.detail;
        match r.module.as_str() {
            "decimate.qem" | "decimate.qem_vis" | "decimate.work" | "decimate.qem_multipart" => {
                if let Some(&n) = r.counts.get("pinch_vertices_split") {
                    notes.extend(pinch(n as usize));
                }
                notes.extend(d.get("stats").or_else(|| d.get("work")).or_else(|| d.get("report")).and_then(recovery));
            }
            "bake.maps" => {
                if let Some(n) = d.get("low_baked_note").and_then(Value::as_str) {
                    notes.push(n.to_owned());
                }
            }
            "voxel.remesh" => {
                voxel = true;
                if let (Some(&before), Some(&after)) = (r.counts.get("parts_in"), r.counts.get("parts_out")) {
                    notes.extend(voxel_parts(before as usize, after as usize));
                }
                if let Some(n) = d.get("thin_shell_pieces").and_then(Value::as_u64) {
                    let after = d.get("thin_shell_pieces_solid").and_then(Value::as_u64).unwrap_or(0);
                    notes.extend(voxel_shell(&s.step, n as usize, after as usize));
                }
            }
            _ => {}
        }
    }
    if voxel {
        notes.extend(wt.and_then(voxel_fragments));
    }
    notes
}
