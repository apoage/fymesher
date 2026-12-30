//! FYM-V1: per-face visibility score + hidden-share report on exact analytic cases.
use fymesher_core::primitives::{cube, grid, icosphere};
use fymesher_core::visibility::{
    face_visibility, hidden_share, vertex_scores, weld_keep_faces, VisParams, ViewSet, Visibility, HIDDEN_THRESHOLDS,
};
use fymesher_core::{topology_report, TriMesh};

fn vis(m: &TriMesh) -> Visibility {
    face_visibility(m, &VisParams::default()).unwrap()
}

/// `a` with `b` appended (vertex ids of `b` shifted).
fn union(a: &TriMesh, b: &TriMesh) -> TriMesh {
    let off = a.positions.len() as u32;
    let mut p = a.positions.clone();
    p.extend_from_slice(&b.positions);
    let mut t = a.triangles.clone();
    t.extend(b.triangles.iter().map(|x| x.map(|v| v + off)));
    TriMesh::new(p, t)
}

fn scaled(m: &TriMesh, s: f64, off: [f64; 3]) -> TriMesh {
    TriMesh::new(m.positions.iter().map(|p| [p[0] * s + off[0], p[1] * s + off[1], p[2] * s + off[2]]).collect(), m.triangles.clone())
}

fn all_eq(v: &[f32], x: f32) -> bool {
    v.iter().all(|&y| y == x)
}

#[test]
fn unit_cube_outside_one_inside_zero() {
    let m = cube();
    let v = vis(&m);
    assert_eq!((v.directions, v.views_per_side_max), (64, 32));
    assert!(all_eq(&v.score, 1.0), "{:?}", v.score);
    assert!(all_eq(&v.outer, 1.0), "{:?}", v.outer);
    assert!(all_eq(&v.inner, 0.0), "{:?}", v.inner);
    let h = hidden_share(&m, &v, 10);
    assert_eq!(h.faces, 12);
    assert_eq!(h.total_area, 6.0);
    assert!(h.hidden.iter().all(|r| r.faces == 0 && r.area == 0.0));
    assert_eq!((h.inner_only.faces, h.mean_score, h.components, h.components_fully_hidden), (0, 1.0, 1, 0));
}

#[test]
fn inverted_cube_is_inner_only() {
    // the same cube with every face flipped: seen only from the inner side (an inside-out skin)
    let mut m = cube();
    for t in &mut m.triangles {
        t.swap(1, 2);
    }
    let v = vis(&m);
    assert!(all_eq(&v.score, 1.0) && all_eq(&v.outer, 0.0) && all_eq(&v.inner, 1.0));
    let h = hidden_share(&m, &v, 10);
    assert_eq!((h.inner_only.faces, h.inner_only.area, h.inner_only.count_share, h.inner_only.area_share), (12, 6.0, 1.0, 1.0));
}

#[test]
fn cube_in_cube_inner_hidden_exact_area() {
    let outer = cube(); // [-0.5, 0.5]^3, area 6
    let inner = scaled(&cube(), 0.5, [0.0; 3]); // [-0.25, 0.25]^3, area 1.5
    let m = union(&outer, &inner);
    let v = vis(&m);
    assert!(all_eq(&v.score[..12], 1.0) && all_eq(&v.outer[..12], 1.0) && all_eq(&v.inner[..12], 0.0));
    assert!(all_eq(&v.score[12..], 0.0) && all_eq(&v.outer[12..], 0.0) && all_eq(&v.inner[12..], 0.0));
    let h = hidden_share(&m, &v, 10);
    assert_eq!((h.faces, h.total_area), (24, 7.5));
    for r in &h.hidden {
        // every threshold: exactly the 12 inner faces, area 1.5 of 7.5 (count share 0.5, area share 0.2)
        assert_eq!((r.faces, r.area, r.count_share, r.area_share), (12, 1.5, 0.5, 1.5 / 7.5), "{r:?}");
    }
    assert_eq!(h.hidden[0].rule, "score == 0");
    assert_eq!((h.components, h.components_fully_hidden, h.fully_hidden_area), (2, 1, 1.5));
    assert_eq!(h.mean_score, 6.0 / 7.5);
    // components are ranked by face count, ties by the smallest face: the outer cube first
    let c = &h.component_rows;
    assert_eq!((c[0].faces, c[0].area, c[0].fully_hidden, c[0].mean_score), (12, 6.0, false, 1.0));
    assert_eq!((c[1].faces, c[1].area, c[1].fully_hidden, c[1].hidden_area[0], c[1].hidden_faces[2]), (12, 1.5, true, 1.5, 12));
    assert_eq!(c[1].mean_score, 0.0);
}

#[test]
fn double_shell_sphere_inner_copy_hidden() {
    let o = icosphere(1.0, 2); // 320 faces
    let m = union(&o, &scaled(&o, 0.97, [0.0; 3]));
    let v = vis(&m);
    assert!(all_eq(&v.score[..320], 1.0), "outer shell: min {:?}", v.score[..320].iter().cloned().fold(1.0f32, f32::min));
    assert!(all_eq(&v.score[320..], 0.0), "inner shell: max {:?}", v.score[320..].iter().cloned().fold(0.0f32, f32::max));
    let h = hidden_share(&m, &v, 10);
    assert_eq!(h.hidden[0].faces, 320);
    assert_eq!(h.components_fully_hidden, 1);
    assert!((h.hidden[0].area_share - 0.97f64.powi(2) / (1.0 + 0.97f64.powi(2))).abs() < 1e-12);
}

/// A 4 x 4 grid (z = 0) whose middle 2 x 2 cells are a pit 1 unit deep (open at the top): grid units 0..4.
fn plane_with_pit() -> (TriMesh, Vec<usize>) {
    let mut p: Vec<[f64; 3]> = Vec::new();
    let mut t: Vec<[u32; 3]> = Vec::new();
    let mut quad = |p: &mut Vec<[f64; 3]>, q: [[f64; 3]; 4]| {
        let b = p.len() as u32;
        p.extend_from_slice(&q);
        t.push([b, b + 1, b + 2]);
        t.push([b, b + 2, b + 3]);
    };
    for j in 0..4 {
        for i in 0..4 {
            if (1..3).contains(&i) && (1..3).contains(&j) {
                continue;
            }
            let (x, y) = (i as f64, j as f64);
            quad(&mut p, [[x, y, 0.0], [x + 1.0, y, 0.0], [x + 1.0, y + 1.0, 0.0], [x, y + 1.0, 0.0]]);
        }
    }
    let floor0 = 12 * 2;
    quad(&mut p, [[1.0, 1.0, -1.0], [3.0, 1.0, -1.0], [3.0, 3.0, -1.0], [1.0, 3.0, -1.0]]); // floor, normal +z
    // walls facing into the pit
    quad(&mut p, [[1.0, 1.0, -1.0], [1.0, 3.0, -1.0], [1.0, 3.0, 0.0], [1.0, 1.0, 0.0]]); // x = 1, normal +x
    quad(&mut p, [[3.0, 1.0, -1.0], [3.0, 1.0, 0.0], [3.0, 3.0, 0.0], [3.0, 3.0, -1.0]]); // x = 3, normal -x
    quad(&mut p, [[1.0, 1.0, -1.0], [1.0, 1.0, 0.0], [3.0, 1.0, 0.0], [3.0, 1.0, -1.0]]); // y = 1, normal +y
    quad(&mut p, [[1.0, 3.0, -1.0], [3.0, 3.0, -1.0], [3.0, 3.0, 0.0], [1.0, 3.0, 0.0]]); // y = 3, normal -y
    let mut m = TriMesh::new(p, t);
    m.weld(0.0);
    (m, vec![floor0, floor0 + 1])
}

#[test]
fn plane_with_cavity_open_on_one_side() {
    let (m, floor) = plane_with_pit();
    let v = vis(&m);
    for f in 0..24 {
        // the flat plane is seen from every view above (outer); from below the pit's walls shadow some views
        assert_eq!((v.outer[f], v.score[f]), (1.0, 1.0), "plane face {f}");
        assert!(v.inner[f] > 0.5, "plane face {f} inner {}", v.inner[f]);
    }
    for &f in &floor {
        // the pit floor is seen through the 2 x 2 opening only: some views, not all; from below it is open
        assert!(v.outer[f] > 0.0 && v.outer[f] < 1.0, "floor outer {}", v.outer[f]);
        assert_eq!(v.inner[f], 1.0);
    }
    // the walls see the opening above them: partly seen from inside the pit, fully from outside (below / beside)
    for (f, &o) in v.outer.iter().enumerate().skip(26) {
        assert!(o > 0.0 && o < 1.0, "wall {f} outer {o}");
    }
    assert_eq!(v.outer.len(), 34);
}

#[test]
fn ground_plane_zeroes_bottom_faces() {
    let m = scaled(&cube(), 1.0, [0.0, 0.0, 0.5]); // [-.5,.5]^2 x [0,1], bottom at z = 0
    let p = VisParams { ground_z: Some(0.0), ..Default::default() };
    let v = face_visibility(&m, &p).unwrap();
    assert_eq!(v.ground_faces, 2);
    assert_eq!(&v.score[..2], &[0.0, 0.0], "bottom (-z) faces");
    assert!(all_eq(&v.score[2..], 1.0));
    // within 1 cm counts, 2 cm above does not
    let up = scaled(&cube(), 1.0, [0.0, 0.0, 0.509]);
    assert_eq!(face_visibility(&up, &p).unwrap().ground_faces, 2);
    let up = scaled(&cube(), 1.0, [0.0, 0.0, 0.52]);
    assert_eq!(face_visibility(&up, &p).unwrap().ground_faces, 0);
    let h = hidden_share(&m, &v, 10);
    assert_eq!((h.ground_faces, h.hidden[0].faces, h.hidden[0].area), (2, 2, 1.0));
}

#[test]
fn cone_from_above_orders_top_side_bottom() {
    let m = cube();
    let p = VisParams { views: ViewSet::Cone { axis: [0.0, 0.0, 1.0], half_angle_deg: 60.0 }, ..Default::default() };
    let v = face_visibility(&m, &p).unwrap();
    assert_eq!((v.directions, v.views_per_side_max), (64, 64));
    let (bottom, top, sides) = (&v.score[0..2], &v.score[2..4], &v.score[4..]);
    assert_eq!(top, &[1.0, 1.0]);
    assert_eq!(bottom, &[0.0, 0.0]);
    for &s in sides {
        assert!(s > 0.3 && s < 0.7, "side {s}");
    }
    // the full sphere sees every side face completely: the cone lowered them
    assert!(all_eq(&vis(&m).score, 1.0));
}

#[test]
fn explicit_views_list() {
    let m = cube();
    // six axis cameras: each face is seen by exactly one (the others are grazing or behind): 1 / 6
    let dirs = vec![[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, -1.0]];
    let p = VisParams { views: ViewSet::Views { dirs }, ..Default::default() };
    let v = face_visibility(&m, &p).unwrap();
    assert_eq!((v.directions, v.views_per_side_max), (6, 6));
    assert!(all_eq(&v.score, (1.0f64 / 6.0) as f32), "{:?}", v.score);
    // one view straight down: only the top faces
    let p = VisParams { views: ViewSet::Views { dirs: vec![[0.0, 0.0, 5.0]] }, ..Default::default() };
    let v = face_visibility(&m, &p).unwrap();
    assert_eq!(v.score, vec![0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
}

#[test]
fn degenerate_and_empty_meshes() {
    let e = TriMesh::new(vec![], vec![]);
    let v = vis(&e);
    assert!(v.score.is_empty());
    let h = hidden_share(&e, &v, 10);
    assert_eq!((h.faces, h.total_area, h.components, h.mean_score), (0, 0.0, 0, 0.0));
    assert!(h.hidden.iter().all(|r| r.count_share == 0.0 && r.area_share == 0.0));
    // a cube plus a zero-area sliver and a face with a repeated vertex: they score 0 and are not counted
    let mut m = cube();
    m.positions.push([2.0, 0.0, 0.0]);
    m.positions.push([3.0, 0.0, 0.0]);
    m.positions.push([4.0, 0.0, 0.0]);
    m.triangles.push([8, 9, 10]);
    m.triangles.push([0, 0, 1]);
    let v = vis(&m);
    assert_eq!(v.degenerate_faces, 2);
    assert_eq!(&v.score[12..], &[0.0, 0.0]);
    assert!(all_eq(&v.score[..12], 1.0));
    let h = hidden_share(&m, &v, 10);
    assert_eq!((h.faces, h.degenerate_faces, h.hidden[0].faces, h.components), (12, 2, 0, 1));
    // only degenerate faces
    let d = TriMesh::new(vec![[0.0; 3], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]], vec![[0, 1, 2]]);
    let h = hidden_share(&d, &vis(&d), 10);
    assert_eq!((h.faces, h.degenerate_faces, h.total_area, h.mean_score), (0, 1, 0.0, 0.0));
}

#[test]
fn nonmanifold_fin_inside_cube() {
    // the diagonal quad between the vertical edges 0-4 and 2-6 shares the bottom / top diagonals 0-2 and 4-6
    // with the cube faces: those edges have 3 faces (non-manifold)
    let mut m = cube();
    m.triangles.push([0, 2, 6]);
    m.triangles.push([0, 6, 4]);
    assert!(topology_report(&m).nonmanifold_edges >= 2);
    let v = vis(&m);
    assert!(all_eq(&v.score[..12], 1.0));
    assert_eq!(&v.score[12..], &[0.0, 0.0]);
    let h = hidden_share(&m, &v, 10);
    assert_eq!((h.hidden[0].faces, h.components), (2, 1));
    assert!((h.hidden[0].area - 2f64.sqrt()).abs() < 1e-12);
}

#[test]
fn deterministic_across_thread_counts() {
    let o = icosphere(1.0, 3);
    let m = union(&union(&o, &scaled(&o, 0.97, [0.0; 3])), &scaled(&cube(), 0.3, [1.4, 0.0, 0.0]));
    let p = VisParams { dirs: 32, ..Default::default() };
    let run = |n: usize| {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(n).build().unwrap();
        pool.install(|| face_visibility(&m, &p).unwrap())
    };
    let (a, b, c) = (run(1), run(16), run(16));
    let bits = |v: &Visibility| -> Vec<u32> { v.score.iter().chain(&v.outer).chain(&v.inner).map(|x| x.to_bits()).collect() };
    assert_eq!(bits(&a), bits(&b));
    assert_eq!(bits(&b), bits(&c));
    assert_eq!(hidden_share(&m, &a, 50), hidden_share(&m, &b, 50));
    // something in between 0 and 1 exists (the cube is partly shadowed by the sphere): not a trivial all-0/1 case
    assert!(a.score.iter().any(|&s| s > 0.0 && s < 1.0));
}

#[test]
fn score_follows_the_face_under_permutation() {
    let o = icosphere(1.0, 2);
    let m = union(&union(&o, &scaled(&o, 0.5, [0.0; 3])), &scaled(&cube(), 0.4, [1.3, 0.2, 0.0]));
    let n = m.triangles.len();
    // a fixed pseudo-random permutation (LCG Fisher-Yates)
    let mut perm: Vec<usize> = (0..n).collect();
    let mut s = 12345u64;
    for i in (1..n).rev() {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        perm.swap(i, (s >> 33) as usize % (i + 1));
    }
    let pm = TriMesh::new(m.positions.clone(), perm.iter().map(|&f| m.triangles[f]).collect());
    let (a, b) = (vis(&m), vis(&pm));
    for (i, &f) in perm.iter().enumerate() {
        assert_eq!(a.score[f].to_bits(), b.score[i].to_bits(), "face {f}");
        assert_eq!(a.outer[f].to_bits(), b.outer[i].to_bits());
        assert_eq!(a.inner[f].to_bits(), b.inner[i].to_bits());
    }
    assert!(a.score.iter().any(|&s| s > 0.0 && s < 1.0));
    let (ha, hb) = (hidden_share(&m, &a, 50), hidden_share(&pm, &b, 50));
    for (x, y) in ha.hidden.iter().zip(&hb.hidden) {
        assert_eq!(x.faces, y.faces);
        assert!((x.area - y.area).abs() < 1e-12);
    }
}

#[test]
fn seam_split_soup_with_weld_matches_indexed() {
    let o = icosphere(1.0, 2);
    let m = union(&o, &scaled(&o, 0.97, [0.0; 3]));
    // every face gets its own three vertices (a seam-split / per-corner export)
    let mut p = Vec::new();
    let mut t = Vec::new();
    for tri in &m.triangles {
        let b = p.len() as u32;
        for &x in tri {
            p.push(m.positions[x as usize]);
        }
        t.push([b, b + 1, b + 2]);
    }
    let soup = TriMesh::new(p, t);
    let welded = weld_keep_faces(&soup, 0.0);
    assert_eq!(welded.n_verts(), m.n_verts());
    assert_eq!(welded.n_faces(), m.n_faces());
    let (a, b, c) = (vis(&m), vis(&welded), vis(&soup));
    assert_eq!(a, b);
    assert_eq!(a.score, c.score, "rays do not depend on the indexing");
    assert_eq!(hidden_share(&m, &a, 50), hidden_share(&welded, &b, 50));
    // without the weld every face is its own component
    assert_eq!(hidden_share(&soup, &c, 0).components, soup.n_faces());
    assert_eq!(hidden_share(&welded, &b, 0).components, 2);
    // a tolerance weld of a slightly perturbed soup also gives 2 components, and faces are never dropped
    let mut q = soup.clone();
    for (i, x) in q.positions.iter_mut().enumerate() {
        x[0] += (i % 3) as f64 * 1e-9;
    }
    let w = weld_keep_faces(&q, 1e-6);
    assert_eq!(w.n_faces(), soup.n_faces());
    assert_eq!(hidden_share(&w, &vis(&w), 0).components, 2);
}

#[test]
fn hidden_share_thresholds_and_area_vs_count() {
    // a big outer cube hiding a small inner cube: count share 0.5 but area share 1.5 / 7.5
    let m = union(&cube(), &scaled(&cube(), 0.5, [0.0; 3]));
    let mut v = vis(&m);
    // hand-set scores straddling the thresholds on the outer cube's faces
    v.score[0] = 0.04;
    v.score[1] = 0.05;
    v.score[2] = 0.2;
    v.score[3] = 0.25;
    let h = hidden_share(&m, &v, 10);
    assert_eq!(HIDDEN_THRESHOLDS, [0.0, 0.05, 0.25]);
    assert_eq!(h.hidden.iter().map(|r| r.faces).collect::<Vec<_>>(), vec![12, 13, 15]);
    // faces 0..2 have area 0.5 each
    assert_eq!(h.hidden.iter().map(|r| r.area).collect::<Vec<_>>(), vec![1.5, 2.0, 3.0]);
    assert_eq!(h.hidden[2].count_share, 15.0 / 24.0);
    assert_eq!(h.hidden[2].area_share, 3.0 / 7.5);
}

#[test]
fn vertex_scores_average_incident_faces() {
    let m = scaled(&cube(), 1.0, [0.0, 0.0, 0.5]);
    let v = face_visibility(&m, &VisParams { ground_z: Some(0.0), ..Default::default() }).unwrap();
    let vs = vertex_scores(&m, &v);
    // bottom corners: vertex 0 touches faces 0,1 (bottom, 0) + 4,5 (-y) + 8,9 (-x): (0+0+1+1+1+1)/6
    assert_eq!(vs[0], (4.0f64 / 6.0) as f32);
    // top corners touch only score-1 faces
    assert!(vs[4..].iter().all(|&s| s == 1.0));
}

#[test]
fn open_grid_seen_from_both_sides() {
    // an open sheet: every face is seen from both sides by every view (eps mutation: see the double shell test)
    let m = grid(4);
    let v = vis(&m);
    assert!(all_eq(&v.score, 1.0) && all_eq(&v.outer, 1.0) && all_eq(&v.inner, 1.0));
}

#[test]
fn visibility_glb_loads_back_with_its_attributes() {
    // `_VISIBILITY` is a glTF custom attribute: the loader must accept it (gltf feature "extras")
    let m = union(&cube(), &scaled(&cube(), 0.5, [0.0; 3]));
    let v = vis(&m);
    let dir = std::env::temp_dir().join(format!("fym_vis_glb_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let p = dir.join("v.glb");
    fymesher_core::visibility::save_visibility_glb(&p, &m, &v).unwrap();
    let back = fymesher_core::io::load(&p).unwrap();
    assert_eq!(back.triangles, m.triangles);
    assert_eq!(back.n_verts(), m.n_verts());
    // the attribute payload: one f32 per vertex, outer cube vertices 1.0, inner 0.0; colours red / green
    let b = std::fs::read(&p).unwrap();
    let jl = u32::from_le_bytes(b[12..16].try_into().unwrap()) as usize;
    let js = String::from_utf8_lossy(&b[20..20 + jl]).to_string();
    assert!(js.contains("\"_VISIBILITY\":2") && js.contains("\"COLOR_0\":1"), "{js}");
    let bin = &b[20 + jl + 8..];
    let nv = m.n_verts();
    let f = |off: usize| f32::from_le_bytes(bin[off..off + 4].try_into().unwrap());
    let (col, vis_off) = (nv * 12, nv * 24);
    for i in 0..nv {
        let s = if i < 8 { 1.0 } else { 0.0 };
        assert_eq!(f(vis_off + 4 * i), s, "vertex {i}");
        assert_eq!((f(col + 12 * i), f(col + 12 * i + 4), f(col + 12 * i + 8)), (1.0 - s, s, 0.0));
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn no_rays_leak_through_shared_edges_of_a_closed_shell() {
    // the measured case (docs/perf): a double-shell icosphere with f32 positions (as read from a GLB), 163,840
    // faces. An f32 ray-triangle test without slack let one inner face "see" out through a crack between two
    // outer triangles sharing an edge; every inner face must be never seen.
    let o = icosphere(1.0, 6);
    let m = union(&o, &scaled(&o, 0.97, [0.0; 3]));
    let m = TriMesh::new(m.positions.iter().map(|p| p.map(|x| x as f32 as f64)).collect(), m.triangles);
    let v = vis(&m);
    let n = o.n_faces();
    let leaks: Vec<usize> = (n..2 * n).filter(|&f| v.score[f] != 0.0).collect();
    assert!(leaks.is_empty(), "{} inner faces seen: {:?}", leaks.len(), &leaks[..leaks.len().min(10)]);
    assert!(all_eq(&v.score[..n], 1.0));
    assert_eq!(hidden_share(&m, &v, 2).components_fully_hidden, 1);
}

// ------------------------------------------------------------------------------------------------ FYM-V1b hardening

fn double_shell(sub: u32) -> TriMesh {
    let o = icosphere(1.0, sub);
    union(&o, &scaled(&o, 0.97, [0.0; 3]))
}

/// Exact hidden area share of the double shell (inner area / total area).
fn double_shell_share() -> f64 {
    0.97f64.powi(2) / (1.0 + 0.97f64.powi(2))
}

fn faces_changed(a: &Visibility, b: &Visibility) -> usize {
    (0..a.score.len()).filter(|&f| a.score[f] != b.score[f] || a.outer[f] != b.outer[f] || a.inner[f] != b.inner[f]).count()
}

#[test]
fn translation_invariant_double_shell_and_pit() {
    // S2: the f32 ray test ran in absolute coordinates: +1000 changed 9 faces, +1e6 gave hidden share 0.0319
    let m = double_shell(3);
    let n = m.n_faces() / 2;
    let v0 = vis(&m);
    assert!(all_eq(&v0.score[..n], 1.0) && all_eq(&v0.score[n..], 0.0));
    for (off, max_changed) in [(1e3, 0usize), (1e6, 1)] {
        let mt = scaled(&m, 1.0, [off, off, off]);
        let v = vis(&mt);
        let ch = faces_changed(&v0, &v);
        eprintln!("double shell at +{off:e}: {ch} faces changed");
        assert!(ch <= max_changed, "+{off}: {ch} faces changed");
        let h = hidden_share(&mt, &v, 2);
        assert!((h.hidden[0].area_share - double_shell_share()).abs() < 1e-6, "+{off}: hidden share {}", h.hidden[0].area_share);
    }
    let (p, _) = plane_with_pit();
    let v0 = vis(&p);
    for (off, max_changed) in [(1e3, 0usize), (1e6, 1)] {
        let ch = faces_changed(&v0, &vis(&scaled(&p, 1.0, [off, -off, off])));
        eprintln!("pit at +{off:e}: {ch} faces changed");
        assert!(ch <= max_changed, "pit +{off}: {ch} faces changed");
    }
}

#[test]
fn scale_invariant_default_eps_is_relative() {
    // S3: an absolute default eps (2e-4) jumped the 3e-5 shell gap at x0.001: hidden share 0.0 instead of 0.4848
    let m = double_shell(3);
    let n = m.n_faces() / 2;
    let v1 = vis(&m);
    for s in [1e-3, 1.0, 1e3] {
        let ms = scaled(&m, s, [0.0; 3]);
        let v = vis(&ms);
        assert!(all_eq(&v.score[..n], 1.0) && all_eq(&v.score[n..], 0.0), "x{s}");
        assert_eq!(faces_changed(&v1, &v), 0, "x{s}");
        let h = hidden_share(&ms, &v, 2);
        assert!((h.hidden[0].area_share - double_shell_share()).abs() < 1e-9, "x{s}: {}", h.hidden[0].area_share);
        // the eps actually used: 1e-4 x the bbox diagonal (2 sqrt 3 x s here), reported as relative
        let diag = 2.0 * 3f64.sqrt() * s;
        assert!((v.eps - 1e-4 * diag).abs() <= 1e-12 * diag, "x{s}: eps {}", v.eps);
        assert!(v.eps_relative);
    }
    // an explicit eps stays absolute
    let v = face_visibility(&m, &VisParams { eps: Some(2e-4), ..Default::default() }).unwrap();
    assert_eq!((v.eps, v.eps_relative), (2e-4, false));
}

/// f64 Moller-Trumbore, no slack: t > 0 hit?
fn exact_hit(o: [f64; 3], d: [f64; 3], a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> bool {
    use fymesher_core::math::{cross, dot, sub};
    let (e1, e2) = (sub(b, a), sub(c, a));
    let p = cross(d, e2);
    let det = dot(e1, p);
    if det == 0.0 {
        return false;
    }
    let s = sub(o, a);
    let u = dot(s, p) / det;
    let q = cross(s, e1);
    let v = dot(d, q) / det;
    let t = dot(e2, q) / det;
    u >= 0.0 && v >= 0.0 && u + v <= 1.0 && t > 0.0
}

#[test]
fn slack_band_does_not_grow_with_triangle_size() {
    // S4: a row of 2 mm faces 0.5-3.5 mm beside the long edge of a big triangle, 1 mm below its plane (facing up).
    // The old barycentric slack (1e-5 x the triangle's height) blocked views crossing the plane within 10 mm of the
    // edge at height 1000 (score 0.5186 instead of 0.9385). Brute force (exact f64, no slack) is the truth.
    use fymesher_core::math::{add, dot, scale};
    use fymesher_core::visibility::view_directions;
    for h in [1.0, 100.0, 1000.0] {
        let mut pos = vec![[-h, 0.0, 0.0], [h, 0.0, 0.0], [0.0, h, 0.0]];
        let mut tris = vec![[0u32, 1, 2]];
        for k in 0..7 {
            let (x, y) = (-0.006 + 0.002 * k as f64, -0.0005 - 0.0005 * k as f64); // nearest corner y
            let b = pos.len() as u32;
            pos.extend_from_slice(&[[x - 0.001, y - 0.002, -0.001], [x + 0.001, y - 0.002, -0.001], [x, y, -0.001]]);
            tris.push([b, b + 1, b + 2]);
        }
        let m = TriMesh::new(pos, tris);
        let p = VisParams { dirs: 256, eps: Some(1e-6), ..Default::default() };
        let v = face_visibility(&m, &p).unwrap();
        let (dirs, hh) = view_directions(&p).unwrap();
        let (mut tot, mut partial) = (0usize, 0usize);
        for (f, &outer) in v.outer.iter().enumerate().skip(1) {
            let (a, b, c) = m.tri(f);
            let n = [0.0, 0.0, 1.0];
            let o = add(scale(add(add(a, b), c), 1.0 / 3.0), scale(n, 1e-6));
            let seen = dirs
                .iter()
                .filter(|d| dot(**d, n) > 0.0)
                .filter(|d| !(0..m.n_faces()).any(|g| g != f && { let (x, y, z) = m.tri(g); exact_hit(o, **d, x, y, z) }))
                .count();
            let truth = (seen as f64 / hh as f64).min(1.0) as f32;
            eprintln!("height {h}: face {f} outer {outer} brute force {truth}");
            assert_eq!(outer, truth, "height {h} face {f}");
            tot += 1;
            partial += (truth > 0.0 && truth < 1.0) as usize;
        }
        assert!(partial == tot, "every small face must be partly shadowed (a meaningful case)");
    }
}

#[test]
fn non_finite_vertices_and_bad_params_are_typed_errors() {
    // S5: the Python path reached face_visibility with a NaN vertex and scored its faces 0 silently
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut m = cube();
        m.positions[3][1] = bad;
        let e = face_visibility(&m, &VisParams::default()).unwrap_err();
        assert!(matches!(e, fymesher_core::Error::Invalid(_)), "{e:?}");
        assert!(e.to_string().contains("vertex 3") && e.to_string().contains("not finite"), "{e}");
    }
    use fymesher_core::visibility::MAX_DIRS;
    assert_eq!(MAX_DIRS, 4096);
    let m = cube();
    for (p, want) in [
        (VisParams { dirs: 0, ..Default::default() }, "dirs 0"),
        (VisParams { dirs: MAX_DIRS + 2, ..Default::default() }, "4096"),
        (VisParams { dirs: 100_000_000, ..Default::default() }, "4096"),
        (VisParams { dirs: MAX_DIRS + 1, views: ViewSet::Cone { axis: [0.0, 0.0, 1.0], half_angle_deg: 60.0 }, ..Default::default() }, "4096"),
        (VisParams { views: ViewSet::Views { dirs: vec![[0.0, 0.0, 1.0]; MAX_DIRS + 1] }, ..Default::default() }, "4096"),
        (VisParams { eps: Some(0.0), ..Default::default() }, "eps"),
        (VisParams { eps: Some(-1.0), ..Default::default() }, "eps"),
        (VisParams { eps: Some(f64::NAN), ..Default::default() }, "eps"),
        (VisParams { eps: Some(f64::INFINITY), ..Default::default() }, "eps"),
        (VisParams { views: ViewSet::Cone { axis: [0.0, 0.0, 1.0], half_angle_deg: 180.5 }, ..Default::default() }, "half angle"),
        (VisParams { views: ViewSet::Cone { axis: [0.0, 0.0, 1.0], half_angle_deg: -1.0 }, ..Default::default() }, "half angle"),
        (VisParams { views: ViewSet::Cone { axis: [0.0, 0.0, 1.0], half_angle_deg: f64::NAN }, ..Default::default() }, "half angle"),
        (VisParams { views: ViewSet::Cone { axis: [f64::NAN, 0.0, 1.0], half_angle_deg: 30.0 }, ..Default::default() }, "axis"),
        (VisParams { views: ViewSet::Views { dirs: vec![[0.0, 0.0, 1.0], [0.0; 3]] }, ..Default::default() }, "view 1"),
        (VisParams { views: ViewSet::Views { dirs: vec![[0.0, f64::NAN, 1.0]] }, ..Default::default() }, "view 0"),
    ] {
        let e = face_visibility(&m, &p).unwrap_err();
        assert!(matches!(e, fymesher_core::Error::Invalid(_)) && e.to_string().contains(want), "{p:?}: {e}");
    }
    // the cap itself is accepted
    let v = face_visibility(&m, &VisParams { dirs: MAX_DIRS, ..Default::default() }).unwrap();
    assert_eq!(v.directions, MAX_DIRS);
}

#[test]
fn rays_aimed_at_shared_edges_and_vertices_never_leak() {
    // S4: the crack guard itself. Rays from points inside a closed icosphere (f32 positions, off-centre, the frame
    // of `face_visibility` after recentring) aimed exactly at edge midpoints, edge thirds and vertices must hit.
    // The plain f32 test (no slack) leaks some of them; the world-space slack closes every one.
    use fymesher_core::bvh::Bvh;
    use fymesher_core::math::{normalize, sub};
    let o = icosphere(1.0, 4);
    let m = TriMesh::new(o.positions.iter().map(|p| p.map(|x| (x * 0.7 + 0.05) as f32 as f64)).collect(), o.triangles.clone());
    let bvh = Bvh::from_mesh(&m);
    let slack = fymesher_core::visibility::RAY_SLACK_REL * 2.0 * 3f64.sqrt() * 0.7;
    let mut targets = Vec::new();
    for t in &m.triangles {
        for k in 0..3 {
            let (a, b) = (m.positions[t[k] as usize], m.positions[t[(k + 1) % 3] as usize]);
            for s in [0.5, 1.0 / 3.0, 0.123_456_789] {
                targets.push([a[0] + (b[0] - a[0]) * s, a[1] + (b[1] - a[1]) * s, a[2] + (b[2] - a[2]) * s]);
            }
        }
    }
    targets.extend_from_slice(&m.positions);
    let origins = [[0.05, 0.05, 0.05], [0.31, -0.17, 0.22], [-0.4, 0.33, -0.1]];
    let (mut rays, mut leaks, mut f32_leaks) = (0usize, 0usize, 0usize);
    for org in origins {
        for &x in &targets {
            let d = normalize(sub(x, org));
            rays += 1;
            leaks += !bvh.occluded_world_slack(org, d, 0.0, f64::INFINITY, slack) as usize;
            f32_leaks += !bvh.occluded(org, d, 0.0, f64::INFINITY) as usize;
        }
    }
    eprintln!("{rays} rays at edges / vertices: {leaks} leaks (plain f32 test: {f32_leaks})");
    assert_eq!(leaks, 0);
    assert!(rays > 20_000);
}
