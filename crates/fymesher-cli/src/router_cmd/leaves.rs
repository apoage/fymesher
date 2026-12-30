//! Explicit UV0 mask on welded, disconnected components. No botanical inference.
use fymesher_core::attrs::{multipart, WedgeAttrs};
use fymesher_core::{bvh::Bvh, edges::face_components_by_vertex, Error, Result, TriMesh};
use serde::Deserialize;
use serde_json::{json, Value};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Mask {
    uv: [f32; 4],
    seed: u64,
}

fn bad(why: &str) -> Error {
    Error::Invalid(format!("decimate.qem: thin_leaves: {why}"))
}

impl Mask {
    pub(super) fn parse(value: Value) -> Result<Self> {
        let mask: Self = serde_json::from_value(value).map_err(|e| bad(&e.to_string()))?;
        let [l, b, r, t] = mask.uv;
        if !mask.uv.iter().all(|x| x.is_finite()) || l >= r || b >= t {
            return Err(bad(
                "expected uv: [min_u,min_v,max_u,max_v] with positive extent",
            ));
        }
        Ok(mask)
    }

    fn selected(&self, tri: &[[f32; 2]]) -> Result<bool> {
        let [l, b, r, t] = self.uv;
        if tri
            .iter()
            .all(|[x, y]| (l..=r).contains(x) && (b..=t).contains(y))
        {
            return Ok(true);
        }
        // Separating axes of the rectangle and triangle. Even a crossing with
        // all three corners outside is ambiguous, not a support triangle.
        if tri.iter().all(|p| p[0] < l)
            || tri.iter().all(|p| p[0] > r)
            || tri.iter().all(|p| p[1] < b)
            || tri.iter().all(|p| p[1] > t)
        {
            return Ok(false);
        }
        for i in 0..3 {
            let [x, y] = tri[i].map(f64::from);
            let [u, v] = tri[(i + 1) % 3].map(f64::from);
            let side =
                |[a, b]: [f32; 2]| (u - x) * (f64::from(b) - y) - (v - y) * (f64::from(a) - x);
            let s = side(tri[(i + 2) % 3]);
            let corners = [[l, b], [l, t], [r, b], [r, t]].map(side);
            if (s >= 0. && corners.iter().all(|&d| d < 0.))
                || (s <= 0. && corners.iter().all(|&d| d > 0.))
            {
                return Ok(false);
            }
        }
        Err(bad(
            "UV rectangle cuts or touches a partial triangle; isolate entire leaves",
        ))
    }
}

// SplitMix64 finalizer: a fixed permutation; no platform or library RNG state.
fn rank(seed: u64, first_face: usize) -> u64 {
    let mut x = seed.wrapping_add((first_face as u64).wrapping_mul(0x9e3779b97f4a7c15));
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
    x ^ (x >> 31)
}

pub(super) struct Split {
    wood: TriMesh,
    attrs: WedgeAttrs,
    target: usize,
    leaves: TriMesh,
    faces: Vec<usize>,
    report: Value,
}

impl Split {
    pub(super) fn new(m: &TriMesh, w: &WedgeAttrs, mask: &Mask, budget: usize) -> Result<Self> {
        w.validate(m.n_faces())?;
        if w.uv0.is_empty() {
            return Err(bad("requires UV0"));
        }
        let (labels, sizes) = face_components_by_vertex(&m.triangles, m.n_verts(), |_| true);
        let mut units = vec![Vec::new(); sizes.len()];
        let mut support = Vec::new();
        for (f, uv) in w.uv0.as_chunks::<3>().0.iter().enumerate() {
            if mask.selected(uv)? {
                units[labels[f] as usize].push(f);
            } else {
                support.push(f);
            }
        }
        if units
            .iter()
            .zip(sizes)
            .any(|(u, n)| !u.is_empty() && u.len() != n)
        {
            return Err(bad("mixed leaf and support UVs in one connected component"));
        }
        units.retain(|u| !u.is_empty());
        if units.len() < 2 || support.is_empty() {
            return Err(bad(
                "select at least two separate leaves and leave support for attachment",
            ));
        }
        units.sort_unstable_by_key(|u| rank(mask.seed, u[0]));
        // The allowance is monotone and independent of QEM stalls. Never skip
        // an expensive unit to fill a gap: that would break nested LODs.
        let allowance = (budget.min(m.n_faces()) as u64 * (m.n_faces() - support.len()) as u64
            / m.n_faces() as u64) as usize;
        let mut faces = Vec::new();
        let mut ids = Vec::new();
        for unit in &units {
            if faces.len() + unit.len() > allowance {
                break;
            }
            ids.push(unit[0]);
            faces.extend_from_slice(unit);
        }
        let kept: f64 = faces.iter().map(|&f| m.face_area(f)).sum();
        let total: f64 = units.iter().flatten().map(|&f| m.face_area(f)).sum();
        if kept <= 0. || !total.is_finite() {
            return Err(bad("no positive-area whole leaf fits this budget"));
        }
        let scale = (total / kept).sqrt().clamp(1., 2.);
        let mut remap = vec![u32::MAX; m.n_verts()];
        let mut wood = TriMesh::default();
        let mut leaves = TriMesh::default();
        let mut append = |out: &mut TriMesh, fs: &[usize], pivot: Option<[f64; 3]>| {
            for &f in fs {
                let tri = m.triangles[f].map(|v| {
                    let i = v as usize;
                    if remap[i] == u32::MAX {
                        remap[i] = out.n_verts() as u32;
                        let p = m.positions[i];
                        out.positions.push(match pivot {
                            Some(a) if scale != 1. => {
                                std::array::from_fn(|k| a[k] + scale * (p[k] - a[k]))
                            }
                            _ => p,
                        });
                    }
                    remap[i]
                });
                out.triangles.push(tri);
            }
        };
        append(&mut wood, &support, None);
        let tree = Bvh::from_mesh(&wood);
        for unit in units.iter().take(ids.len()) {
            let (_, pivot) = unit
                .iter()
                .flat_map(|&f| m.triangles[f])
                .map(|v| m.positions[v as usize])
                .filter_map(|p| tree.closest(p).map(|h| (h.dist2, p)))
                .min_by(|a, b| a.0.total_cmp(&b.0))
                .ok_or_else(|| bad("no attachment found"))?;
            append(&mut leaves, unit, Some(pivot));
        }
        let report = json!({"seed":mask.seed,"uv":mask.uv,"removed":units.len()-ids.len(),"kept":ids.len(),"scale":scale,"kept_first_faces":ids});
        Ok(Self {
            wood,
            attrs: multipart::subset_faces(w, &support),
            target: budget - faces.len(),
            leaves,
            faces,
            report,
        })
    }

    pub(super) fn reduce(
        self,
        w: &WedgeAttrs,
        dp: &fymesher_core::decimate::DecimateParams,
        ap: &fymesher_core::attrs::decimate::AttrDecimateParams,
    ) -> Result<(TriMesh, WedgeAttrs, Value)> {
        use fymesher_core::multipart::{decimate_multipart_attrs, QemMultipartParams};
        // A forest of tiny, disconnected tubes stalls single-mesh QEM at
        // the link condition. Multipart QEM can retire sub-budget parts.
        let params = QemMultipartParams {
            target_faces: self.target.min(self.wood.n_faces()),
            crease_deg: dp.crease_deg,
            crease_weight: dp.crease_weight,
            min_angle_deg: dp.min_angle_deg,
            min_edge: dp.min_edge,
            max_normal_turn_deg: dp.max_normal_turn_deg,
            stall_guard: dp
                .stall_guard
                .clone()
                .map(fymesher_core::decimate::StallGuardSpec::Params),
            ..Default::default()
        };
        let vis = fymesher_core::visibility::face_visibility(&self.wood, &Default::default())?;
        let (mut wood, attrs, support, attr_report) =
            decimate_multipart_attrs(self.wood, &self.attrs, &vis, &params, ap)?;
        let offset = wood.n_verts() as u32;
        wood.positions.extend(self.leaves.positions);
        wood.triangles
            .extend(self.leaves.triangles.iter().map(|t| t.map(|i| i + offset)));
        let r = self.report;
        eprintln!("thin_leaves: removed {}, kept {}, scale {}x; support: {} parts retired, {} faces (target {})", r["removed"], r["kept"], r["scale"], support.retired_components, support.faces_out, params.target_faces);
        let report = json!({"faces_in":w.uv0.len()/3, "faces_out":wood.n_faces(), "target_faces":dp.target_faces,
            "budget_reached":wood.n_faces()<=dp.target_faces, "thin_leaves":r, "support":support, "support_attributes":attr_report});
        Ok((
            wood,
            multipart::concat(w, &[&attrs, &multipart::subset_faces(w, &self.faces)]),
            report,
        ))
    }
}
