//! FYM-A15: the floor of keep-UV decimation. Synthetic meshes only; oracles are counted by hand from the construction
//! (Euler's formula per chart), not a re-run of the code under test.

use fymesher_core::attrs::decimate::*;
use fymesher_core::attrs::floor::patch_floor;
use fymesher_core::attrs::WedgeAttrs;
use fymesher_core::decimate::DecimateParams;
use fymesher_core::mesh::TriMesh;

/// `(n * k) x (n * k)` grid on `[0,1]^2`; the plane is cut into `n x n` UV charts of `k x k` cells each (every chart is
/// shifted by its own offset in UV, so the chart borders are UV seams). Shared 3D vertices (welded).
fn chart_grid(n: usize, k: usize) -> (TriMesh, WedgeAttrs) {
    let g = n * k;
    let mut pos = Vec::new();
    for j in 0..=g {
        for i in 0..=g {
            pos.push([i as f64 / g as f64, j as f64 / g as f64, 0.0]);
        }
    }
    let id = |i: usize, j: usize| (j * (g + 1) + i) as u32;
    let mut tris = Vec::new();
    let mut chart = Vec::new();
    for j in 0..g {
        for i in 0..g {
            tris.push([id(i, j), id(i + 1, j), id(i + 1, j + 1)]);
            tris.push([id(i, j), id(i + 1, j + 1), id(i, j + 1)]);
            chart.extend([(i / k, j / k), (i / k, j / k)]);
        }
    }
    let m = TriMesh::new(pos, tris);
    let mut w = WedgeAttrs::default();
    for (f, t) in m.triangles.iter().enumerate() {
        let (ci, cj) = chart[f];
        for &v in t {
            let p = m.positions[v as usize];
            // each chart keeps its own scale-1 map and sits in its own UV cell (gap 0.1 between cells)
            w.uv0.push([(p[0] + 0.1 * ci as f64) as f32, (p[1] + 0.1 * cj as f64) as f32]);
        }
    }
    (m, w)
}

fn dp(target: usize) -> DecimateParams {
    DecimateParams { target_faces: target, ..Default::default() }
}

fn locks(m: &TriMesh, seams: &[(u32, u32)]) -> Vec<bool> {
    seam_controls(seams, 0.002, None).locked_mask(m.n_verts())
}

#[test]
fn a15_patch_floor_two_charts_straight_seam() {
    // 2 x 1 charts would need a non-square grid; use 2 x 2 charts of 6 x 6 cells: 4 charts, the seam is a cross
    let (m, w) = chart_grid(2, 6);
    let seams = seam_edges(&m, &w, &AttrDecimateParams::default());
    assert_eq!(seams.len(), 4 * 6, "the cross: 2 lines of 12 edges");
    let pf = patch_floor(&m, &seams, &locks(&m, &seams));
    // each chart: one border loop with 3 locked vertices (the centre junction + 2 seam ends on the boundary; the plane
    // corner is no seam vertex) -> max(3, 3) = 3 corners, F = 3 - 4 + 2 = 1
    assert_eq!((pf.patches, pf.corners, pf.floor_faces), (4, 12, 4), "{pf:?}");
}

#[test]
fn a15_layout_floor_is_a_lower_bound_and_is_reported() {
    // 4 x 4 charts of 4 x 4 cells (512 faces). Chart corners: inner charts 4 locked junctions / seam ends on their loop
    // (F >= 2 each), the 4 plane-corner charts 3 (F >= 1): floor = 12 * 2 + 4 * 1 = 28
    let (m, w) = chart_grid(4, 4);
    let target = 4;
    for mode in [SeamMode::Locked, SeamMode::Slide] {
        let ap = AttrDecimateParams { seam_mode: mode, ..Default::default() };
        let o = decimate_attrs(&m, &w, &dp(target), &ap).unwrap();
        let f = o.report.keep_uv_floor.as_ref().unwrap_or_else(|| panic!("{mode:?}: floor report missing ({} faces)", o.mesh.n_faces()));
        assert_eq!((f.charts, f.layout_floor_faces), (16, 28), "{mode:?}: {f:?}");
        assert!(o.mesh.n_faces() >= f.layout_floor_faces, "{mode:?}: {} faces below the lower bound {}", o.mesh.n_faces(), f.layout_floor_faces);
        assert_eq!(o.report.uv_flips_out, 0);
        // census covers every output vertex
        let c = &f.at_stop;
        let used = {
            let mut u = vec![false; o.mesh.n_verts()];
            o.mesh.triangles.iter().flatten().for_each(|&v| u[v as usize] = true);
            u.iter().filter(|&&x| x).count()
        };
        assert_eq!(c.nonmanifold + c.boundary + c.material_border + c.chart_corner + c.seam_vertex + c.crease_vertex + c.interior, used);
        // 9 inner junctions of the 4 x 4 chart grid survive (the 12 seam ends lie on the boundary and count there)
        assert_eq!(c.chart_corner, 9, "{c:?}");
        assert!(f.message.contains("UV layout floor 28 faces (16 charts"), "{}", f.message);
        assert!(f.message.contains("re-bake"), "{}", f.message);
        assert!(!f.cause.is_empty());
    }
}

#[test]
fn a15_no_floor_report_when_the_budget_is_reached() {
    let (m, w) = chart_grid(2, 8);
    let o = decimate_attrs(&m, &w, &dp(m.n_faces() / 2), &AttrDecimateParams::default()).unwrap();
    assert!(o.report.budget_reached, "{}", o.report.budget_message);
    assert!(o.report.keep_uv_floor.is_none());
    let j = serde_json::to_value(&o.report).unwrap();
    assert!(j.get("keep_uv_floor").is_none(), "reached budgets keep their report bytes");
}

#[test]
fn a15_tiny_chart_counts_once_and_free_may_remove_it() {
    // one 16 x 16 chart with a tiny island chart (the two triangles of one cell moved in UV): 2 charts; the island's
    // loop has no locked vertex (3 corners, F >= 1), the big chart has 2 loops (outer boundary 3 + the hole 3), genus 0:
    // F >= 6 - 4 + 4 = 6 -> layout floor 7
    let (m, mut w) = chart_grid(1, 16);
    let cell = 2 * (8 * 16 + 8);
    for uv in &mut w.uv0[3 * cell..3 * (cell + 2)] {
        uv[0] += 5.0;
    }
    let seams = seam_edges(&m, &w, &AttrDecimateParams::default());
    assert_eq!(seams.len(), 4, "the island's square");
    let pf = patch_floor(&m, &seams, &locks(&m, &seams));
    assert_eq!((pf.patches, pf.floor_faces), (2, 7), "{pf:?}");
    let o = decimate_attrs(&m, &w, &dp(4), &AttrDecimateParams::default()).unwrap();
    let f = o.report.keep_uv_floor.as_ref().expect("4 faces is below the floor");
    assert_eq!((f.charts, f.layout_floor_faces), (2, 7));
    assert!(o.mesh.n_faces() >= 7);
}
