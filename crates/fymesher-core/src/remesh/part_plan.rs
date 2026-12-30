//! FYM-FIX346: per-part sizing under a face budget. The plan is made once, from the input, before any remeshing; which
//! faces belong to which planned part is then carried through every stage (never guessed from positions).

use super::isotropic::{faces_at, part_boxes, PART_EDGES_ACROSS, PART_SIZING_MAX_EXTRA};
use crate::decimate::{decimate, DecimateParams};
use crate::math::*;
use crate::mesh::TriMesh;

/// A planned part is pre-decimated to this many faces per face it may keep in the output.
const PRE_FACTOR: usize = 10;

/// The fewest faces of a closed surface.
const MIN_FACES: usize = 4;

/// One part that a face budget refines.
struct PlannedPart {
    area: f64,
    /// the edge the part is remeshed at
    edge: f64,
    /// the most faces it may have in the output
    faces: usize,
    /// the part, at most [`PRE_FACTOR`] x `faces` faces
    pre: TriMesh,
}

/// Per-part sizing under a face budget `n`. A planned part's edge is its bounding-box diagonal / [`PART_EDGES_ACROSS`];
/// parts are taken largest first while the faces this adds over the model's edge at `n` stay within
/// [`PART_SIZING_MAX_EXTRA`] of the faces the other parts' area gives them at `n`, so these keep at least 75 % of theirs.
/// Not taken: a part of less than 2.5 faces' area at `n` (what the recovery retires) whose input has fewer faces than
/// it would be given, and a part that cannot be reduced to the faces it would be given.
pub(crate) struct PartPlan {
    refined: Vec<PlannedPart>,
    /// per input face: 0 = not planned, `k + 1` = planned part `k`. The same code labels the later meshes.
    pub(crate) owner: Vec<u32>,
}

/// The faces `ids` of `m` as a mesh of their own.
fn extract(m: &TriMesh, ids: &[u32]) -> TriMesh {
    let mut verts: Vec<u32> = ids.iter().flat_map(|&f| m.triangles[f as usize]).collect();
    verts.sort_unstable();
    verts.dedup();
    let at = |v: u32| verts.binary_search(&v).expect("a vertex of the part") as u32;
    let tris = ids.iter().map(|&f| m.triangles[f as usize].map(at)).collect();
    TriMesh::new(verts.iter().map(|&v| m.positions[v as usize]).collect(), tris)
}

/// The faces of `m` that `keep` takes, with unreferenced vertices removed.
pub(crate) fn faces_where(m: &TriMesh, keep: impl Fn(usize) -> bool) -> TriMesh {
    let tris = m.triangles.iter().enumerate().filter(|(f, _)| keep(*f)).map(|(_, t)| *t).collect();
    let mut out = TriMesh::new(m.positions.clone(), tris);
    out.remove_unreferenced();
    out
}

/// `part` with at most `faces` faces where the collapse guards allow it, the normal-turn guard relaxed if need be.
fn reduce(part: &TriMesh, faces: usize, crease_deg: f64) -> TriMesh {
    let mut out = part.clone();
    for max_normal_turn_deg in [60.0, 89.0] {
        if out.n_faces() > faces {
            out = decimate(&out, &DecimateParams { target_faces: faces, crease_deg, max_normal_turn_deg, ..Default::default() }).0;
        }
    }
    out.split_pinch_vertices();
    out
}

impl PartPlan {
    /// `None`: one part, or no part needs (or can be given) a shorter edge than the model's at `budget` faces.
    pub(crate) fn of(m: &TriMesh, budget: usize, crease_deg: f64) -> Option<Self> {
        let (label, b) = part_boxes(m);
        if b.len() < 2 {
            return None;
        }
        let total: f64 = b.iter().map(|x| x.0).sum();
        let model = super::edge_for_faces(total, budget);
        let mut count = vec![0usize; b.len()];
        for &k in &label {
            count[k as usize] += 1;
        }
        let debris = 2.5 * total / budget.max(1) as f64;
        let edge = |k: usize| dist(b[k].1, b[k].2) / PART_EDGES_ACROSS;
        let mut order: Vec<usize> = (0..b.len())
            .filter(|&k| {
                let (area, l) = (b[k].0, edge(k));
                area > 0.0
                    && l > 0.0
                    && l < model
                    && faces_at(area, l) >= MIN_FACES as f64
                    && (area >= debris || count[k] as f64 >= faces_at(area, l))
            })
            .collect();
        if order.is_empty() {
            return None;
        }
        order.sort_by(|&x, &y| b[y].0.total_cmp(&b[x].0).then(x.cmp(&y)));
        let mut slot = vec![usize::MAX; b.len()];
        let mut own: Vec<Vec<u32>> = Vec::with_capacity(order.len());
        for (i, &k) in order.iter().enumerate() {
            slot[k] = i;
            own.push(Vec::with_capacity(count[k]));
        }
        for (f, &k) in label.iter().enumerate() {
            if let Some(o) = own.get_mut(slot[k as usize]) {
                o.push(f as u32);
            }
        }
        let (mut refined, mut owner) = (Vec::new(), Vec::new());
        let (mut extra, mut held) = (0.0, 0.0);
        for (&k, ids) in order.iter().zip(&own) {
            let (area, l) = (b[k].0, edge(k));
            let (e, h) = (extra + faces_at(area, l) - faces_at(area, model), held + area);
            if e > PART_SIZING_MAX_EXTRA * faces_at(total - h, model) {
                continue;
            }
            let faces = faces_at(area, l) as usize;
            let pre = reduce(&extract(m, ids), PRE_FACTOR * faces, crease_deg);
            if reduce(&pre, faces, crease_deg).n_faces() > faces {
                continue;
            }
            (extra, held) = (e, h);
            refined.push(PlannedPart { area, edge: l, faces, pre });
            owner.resize(m.n_faces(), 0);
            for &f in ids {
                owner[f as usize] = refined.len() as u32;
            }
        }
        (!refined.is_empty()).then_some(PartPlan { refined, owner })
    }

    pub(crate) fn len(&self) -> usize {
        self.refined.len()
    }

    /// The most faces the planned parts may have together, and their input area.
    pub(crate) fn reserve(&self) -> (usize, f64) {
        self.refined.iter().fold((0, 0.0), |(f, a), p| (f + p.faces, a + p.area))
    }

    /// Per owner code, the factor of the model's edge `target`.
    pub(super) fn scales(&self, target: f64) -> Vec<f64> {
        std::iter::once(1.0).chain(self.refined.iter().map(|p| p.edge / target)).collect()
    }

    /// `rest` with the pre-decimated planned parts `which` appended, and the owner per face.
    pub(crate) fn join_pre(&self, rest: &TriMesh, which: impl Fn(u32) -> bool) -> (TriMesh, Vec<u32>) {
        let codes = (1..).zip(&self.refined).filter(|(c, _)| which(*c));
        join(rest, codes.map(|(c, p)| (c, &p.pre)))
    }

    /// `m` with the planned parts back within the reserve when together they are above it: each one that has more than
    /// its own faces is reduced to them.
    pub(crate) fn hold(&self, m: TriMesh, owner: Vec<u32>, crease_deg: f64) -> (TriMesh, Vec<u32>) {
        if held(&owner) <= self.reserve().0 {
            return (m, owner);
        }
        let (rest, parts) = split(&m, &owner);
        let parts: Vec<(u32, TriMesh)> =
            parts.into_iter().map(|(c, p)| (c, reduce(&p, self.refined[c as usize - 1].faces, crease_deg))).collect();
        join(&rest, parts.iter().map(|(c, p)| (*c, p)))
    }
}

/// Faces of planned parts.
pub(crate) fn held(owner: &[u32]) -> usize {
    owner.iter().filter(|&&c| c > 0).count()
}

/// The faces of no planned part, and each planned part that has faces, by code.
pub(crate) fn split(m: &TriMesh, owner: &[u32]) -> (TriMesh, Vec<(u32, TriMesh)>) {
    let mut ids: std::collections::BTreeMap<u32, Vec<u32>> = Default::default();
    for (f, &c) in owner.iter().enumerate().filter(|(_, &c)| c > 0) {
        ids.entry(c).or_default().push(f as u32);
    }
    let rest = faces_where(m, |f| owner[f] == 0);
    (rest, ids.into_iter().map(|(c, f)| (c, extract(m, &f))).collect())
}

/// `rest`, then `parts`, as one mesh, and the owner per face.
pub(crate) fn join<'a>(rest: &TriMesh, parts: impl Iterator<Item = (u32, &'a TriMesh)>) -> (TriMesh, Vec<u32>) {
    let (mut out, mut owner) = (rest.clone(), vec![0u32; rest.n_faces()]);
    for (c, p) in parts {
        let off = out.positions.len() as u32;
        out.positions.extend_from_slice(&p.positions);
        out.triangles.extend(p.triangles.iter().map(|t| t.map(|v| v + off)));
        owner.resize(out.triangles.len(), c);
    }
    (out, owner)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::super::isotropic::{remesh_isotropic_planned, IsotropicParams};
    use super::*;
    use crate::primitives::icosphere;

    fn at(mut m: TriMesh, c: V3) -> TriMesh {
        m.positions.iter_mut().for_each(|p| *p = add(*p, c));
        m
    }

    fn mesh(parts: &[TriMesh]) -> TriMesh {
        join(&parts[0], parts[1..].iter().map(|p| (0, p))).0
    }

    /// a square plate of side `2 s` with `k` x `k` square holes, `cells` grid cells wide: its topology needs far
    /// more faces than its area
    pub(crate) fn perforated(k: usize, cells: usize, s: f64) -> TriMesh {
        let n = (2 * k + 1) * cells;
        let at = |i: usize| s * (2.0 * i as f64 / n as f64 - 1.0);
        let pos = (0..=n).flat_map(|i| (0..=n).map(move |j| [at(i), at(j), 0.0])).collect();
        let mut tris = Vec::new();
        for i in 0..n {
            for j in (0..n).filter(|j| (i / cells).is_multiple_of(2) || (j / cells).is_multiple_of(2)) {
                let [a, b, c, d] = [(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)].map(|(x, y)| (x * (n + 1) + y) as u32);
                tris.extend([[a, b, c], [a, c, d]]);
            }
        }
        TriMesh::new(pos, tris)
    }

    #[test]
    fn fix346b_the_other_parts_keep_three_quarters_of_their_faces() {
        // eight equal balls at 1000 faces: 125 each, 154 when sized; sizing all of them would need more than the budget
        let balls: Vec<TriMesh> = (0..8).map(|k| at(icosphere(1.0, 3), [2.5 * k as f64, 0.0, 0.0])).collect();
        let m = mesh(&balls);
        let plan = PartPlan::of(&m, 1000, 35.0).unwrap();
        let (faces, area) = plan.reserve();
        assert!(plan.len() < 8, "{}", plan.len());
        assert!((1000 - faces) as f64 >= 0.75 * 1000.0 * (1.0 - area / m.area()) - 1.0, "{faces} faces for {area}");
        assert!(PartPlan::of(&icosphere(1.0, 3), 1000, 35.0).is_none(), "one part");
    }

    /// Whether the sized plan can fit is known before any remeshing.
    #[test]
    fn fix346b_a_part_that_cannot_go_down_to_its_own_faces_is_not_planned() {
        let big = icosphere(1.0, 4);
        let grille = at(perforated(8, 1, 0.05), [1.6, 0.0, 0.0]);
        assert!(PartPlan::of(&mesh(&[big.clone(), grille.clone()]), 3200, 35.0).is_none());
        let small = at(icosphere(0.05, 2), [-1.6, 0.0, 0.0]);
        let m = mesh(&[big, grille, small]);
        let plan = PartPlan::of(&m, 3200, 35.0).unwrap();
        assert_eq!(plan.len(), 1, "the ball is planned all the same");
        assert!(plan.owner.iter().rev().take(320).all(|&c| c == 1) && held(&plan.owner) == 320);
    }

    /// Reviewer's finding 5: the protection stays with the part itself, also beside an unplanned part at the same place
    /// and of nearly the same size, and through several warm-started runs.
    #[test]
    fn fix346b_protection_does_not_move_to_a_neighbour() {
        let (big, planned, near) = (icosphere(1.0, 4), at(icosphere(0.02, 2), [1.6, 0.0, 0.0]), at(icosphere(0.0195, 1), [1.6, 0.0, 0.0]));
        let m = mesh(&[big, near, planned]);
        let plan = PartPlan::of(&m, 3200, 35.0).unwrap();
        assert_eq!((plan.len(), held(&plan.owner)), (1, 320), "only the finer ball is planned");
        for guarded in [false, true] {
            let (mut out, mut owner) = (m.clone(), plan.owner.clone());
            for target_edge in [0.1, 0.3, 0.12] {
                let p = IsotropicParams { target_edge, iterations: 5, guarded, ..Default::default() };
                (out, _, owner) = remesh_isotropic_planned(&out, None, None, &p, Some((&plan, &owner)), None, None).unwrap();
                assert_eq!(owner.len(), out.n_faces());
                let own = split(&out, &owner).1.remove(0).1;
                let area = icosphere(0.02, 2).area();
                assert!((0.9..1.01).contains(&(own.area() / area)), "{guarded} {target_edge}: {} of {area}", own.area());
                assert_eq!(crate::edges::face_components_by_vertex(&own.triangles, own.n_verts(), |_| true).1.len(), 1);
            }
        }
    }

    /// Reviewer's finding 5: when a planned part has come apart, both halves keep the edge, and both count.
    #[test]
    fn fix346b_both_halves_of_a_part_that_came_apart_stay_protected() {
        let (big, a, b) = (icosphere(1.0, 4), at(icosphere(0.05, 3), [1.6, 0.0, 0.0]), at(icosphere(0.05, 3), [1.72, 0.0, 0.0]));
        let m = mesh(&[big.clone(), a, b]);
        let owner: Vec<u32> = (0..m.n_faces()).map(|f| u32::from(f >= big.n_faces())).collect();
        let plan = PartPlan {
            refined: vec![PlannedPart { area: 2.0 * icosphere(0.05, 3).area(), edge: 0.0125, faces: 300, pre: icosphere(0.05, 1) }],
            owner: owner.clone(),
        };
        for guarded in [false, true] {
            let p = IsotropicParams { target_edge: 0.1, iterations: 5, guarded, ..Default::default() };
            let (out, _, own) = remesh_isotropic_planned(&m, None, None, &p, Some((&plan, &owner)), None, None).unwrap();
            assert!(held(&own) > 300, "{guarded}: both halves are at the part's edge: {}", held(&own));
            let (out, own) = plan.hold(out, own, 35.0);
            assert!((200..=300).contains(&held(&own)), "{guarded}: {}", held(&own));
            for x in [1.6, 1.72] {
                let near = |f: &usize| own[*f] == 1 && (out.tri(*f).0[0] - x).abs() < 0.055;
                let area: f64 = (0..out.n_faces()).filter(near).map(|f| out.face_area(f)).sum();
                assert!(area > 0.9 * icosphere(0.05, 3).area(), "{guarded}: the half at {x} keeps {area}");
            }
        }
    }
}
