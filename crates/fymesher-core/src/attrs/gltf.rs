//! glTF side of the attribute loader: accessor validation (before the gltf reader touches them) and the per-primitive
//! collector that `io::load_gltf_collect` feeds.

use super::{MatRef, WedgeAttrs};
use crate::io::{check_span_pub, inv, ViewlessBudget};
use std::collections::HashMap;

type M4 = [[f64; 4]; 4];

/// Validate the attribute accessors of one primitive that the attribute loader will read: TEXCOORD_0 (VEC2 FLOAT or
/// normalized UNSIGNED_BYTE/SHORT), NORMAL (VEC3 FLOAT), COLOR_0 (VEC3/VEC4 FLOAT or normalized UNSIGNED_BYTE/SHORT),
/// each with `count == n_pos`, a bufferView, no sparse block and a byte span inside its buffer. FYM-W1: TEXCOORD_1..3
/// are read too, with the TEXCOORD_0 rules; COLOR_1+ and TEXCOORD_4+ are not read, so not validated either.
pub(crate) fn check_prim_attrs(
    fmt: &str,
    prim: &gltf::Primitive,
    buffers: &[gltf::buffer::Data],
    n_pos: usize,
    _budget: &mut ViewlessBudget,
) -> crate::Result<()> {
    use gltf::accessor::{DataType as D, Dimensions as M};
    use gltf::Semantic as S;
    for (sem, what) in [
        (S::TexCoords(0), "TEXCOORD_0"),
        (S::Normals, "NORMAL"),
        (S::Colors(0), "COLOR_0"),
        (S::TexCoords(1), "TEXCOORD_1"),
        (S::TexCoords(2), "TEXCOORD_2"),
        (S::TexCoords(3), "TEXCOORD_3"),
    ] {
        let Some(acc) = prim.get(&sem) else { continue };
        let ok = match what {
            "TEXCOORD_0" | "TEXCOORD_1" | "TEXCOORD_2" | "TEXCOORD_3" => {
                acc.dimensions() == M::Vec2
                    && (acc.data_type() == D::F32 && !acc.normalized()
                        || matches!(acc.data_type(), D::U8 | D::U16) && acc.normalized())
            }
            "NORMAL" => acc.dimensions() == M::Vec3 && acc.data_type() == D::F32 && !acc.normalized(),
            _ => {
                matches!(acc.dimensions(), M::Vec3 | M::Vec4)
                    && (acc.data_type() == D::F32 && !acc.normalized()
                        || matches!(acc.data_type(), D::U8 | D::U16) && acc.normalized())
            }
        };
        if !ok {
            return Err(inv(
                fmt,
                format!(
                    "{what} accessor {} is {}{:?} {:?}, expected {}",
                    acc.index(),
                    if acc.normalized() { "normalized " } else { "" },
                    acc.data_type(),
                    acc.dimensions(),
                    match what {
                        "TEXCOORD_0" | "TEXCOORD_1" | "TEXCOORD_2" | "TEXCOORD_3" => "VEC2 FLOAT or normalized UNSIGNED_BYTE/UNSIGNED_SHORT",
                        "NORMAL" => "VEC3 FLOAT",
                        _ => "VEC3/VEC4 FLOAT or normalized UNSIGNED_BYTE/UNSIGNED_SHORT",
                    }
                ),
            ));
        }
        if acc.count() != n_pos {
            return Err(inv(fmt, format!("{what} accessor {} has count {}, POSITION has {n_pos}", acc.index(), acc.count())));
        }
        if acc.sparse().is_some() {
            return Err(inv(fmt, format!("{what} accessor {} is sparse (not supported for attributes)", acc.index())));
        }
        let Some(view) = acc.view() else {
            return Err(inv(fmt, format!("{what} accessor {} has no bufferView (not supported for attributes)", acc.index())));
        };
        check_span_pub(fmt, what, &view, buffers, acc.offset(), acc.count(), acc.size(), acc.data_type().size())?;
    }
    // FYM-SK1v: glTF 2.0 §3.7.3.1 requires JOINTS_n and WEIGHTS_n in matching, contiguous 0..k pairs.
    let mut joint_sets = std::collections::BTreeSet::new();
    let mut weight_sets = std::collections::BTreeSet::new();
    for (sem, _) in prim.attributes() {
        match sem {
            S::Joints(k) => {
                joint_sets.insert(k);
            }
            S::Weights(k) => {
                weight_sets.insert(k);
            }
            _ => {}
        }
    }
    for &k in joint_sets.union(&weight_sets) {
        match (joint_sets.contains(&k), weight_sets.contains(&k)) {
            (true, false) => {
                return Err(inv(fmt, format!("mesh primitive {} has JOINTS_{k} without WEIGHTS_{k}", prim.index())));
            }
            (false, true) => {
                return Err(inv(fmt, format!("mesh primitive {} has WEIGHTS_{k} without JOINTS_{k}", prim.index())));
            }
            (true, true) => {}
            (false, false) => unreachable!(),
        }
    }
    if let Some(&hi) = joint_sets.iter().next_back().filter(|&&hi| (hi as usize) + 1 != joint_sets.len()) {
        let miss = (0..=hi).find(|k| !joint_sets.contains(k)).unwrap_or(0);
        return Err(inv(
            fmt,
            format!("mesh primitive {} has JOINTS_{hi}/WEIGHTS_{hi} without JOINTS_{miss}/WEIGHTS_{miss} (sets must be contiguous)", prim.index()),
        ));
    }
    Ok(())
}

#[derive(Default)]
pub(crate) struct GltfCollector {
    uv: Vec<[f32; 2]>,
    normal: Vec<[f32; 3]>,
    color: Vec<[f32; 4]>,
    material: Vec<u32>,
    materials: Vec<MatRef>,
    mat_map: HashMap<Option<usize>, u32>,
    n_faces: usize,
    n_uv_faces: usize,
    n_normal_faces: usize,
    n_color_faces: usize,
    /// FYM-W1: TEXCOORD_1..3 per corner, and how many faces carry each
    uvx: [Vec<[f32; 2]>; crate::attrs::MAX_EXTRA_UV_SETS],
    n_uvx_faces: [usize; crate::attrs::MAX_EXTRA_UV_SETS],
    /// FYM-W1: per UV set 0..=3, the input materials of the primitives that lack it (their faces hold (0, 0))
    missing_mats: [std::collections::BTreeSet<Option<usize>>; 1 + crate::attrs::MAX_EXTRA_UV_SETS],
    /// ... and of the primitives that carry it
    present_mats: [std::collections::BTreeSet<Option<usize>>; 1 + crate::attrs::MAX_EXTRA_UV_SETS],
    extra_sets: bool,
    tangents: bool,
    /// FYM-SK1: per-corner influences of skinned primitives, faces that carry them, the skins and world matrices seen
    skin: Vec<super::skin::SkinW>,
    n_skin_faces: usize,
    skin_ids: std::collections::BTreeSet<usize>,
    skin_mesh_pairs: std::collections::BTreeSet<(usize, usize)>,
    skin_world: Option<M4>,
    skin_world_differs: bool,
    skin_multi_instance: bool,
    skin_sets: usize,
    skin_renorm: usize,
    skin_trunc: usize,
    skin_zero_oor: usize,
    skin_no_joints: usize,
    n_morph_prims: usize,
}

/// `(A^-1)^T` of the upper 3x3 of a column-major world matrix, or `None` when it is the identity (normals then keep
/// their loaded bits) or singular / non-finite.
fn normal_matrix(w: &M4) -> Result<Option<[[f64; 3]; 3]>, ()> {
    // a[r][c] = w[c][r]
    let a = |r: usize, c: usize| w[c][r];
    let ident = (0..3).all(|r| (0..3).all(|c| a(r, c) == if r == c { 1.0 } else { 0.0 }));
    if ident {
        return Ok(None);
    }
    // Rescale by max_abs so uniform extreme scales (e.g. 1e-120) do not underflow/overflow det; positive scaling
    // cancels out when normals are renormalised in `tf`.
    let mut s = 0.0f64;
    for r in 0..3 {
        for c in 0..3 {
            let v = a(r, c);
            if !v.is_finite() {
                return Err(());
            }
            s = s.max(v.abs());
        }
    }
    if s == 0.0 || !s.is_finite() {
        return Err(());
    }
    let b = |r: usize, c: usize| a(r, c) / s;
    let cof = |r: usize, c: usize| {
        let (r0, r1) = ((r + 1) % 3, (r + 2) % 3);
        let (c0, c1) = ((c + 1) % 3, (c + 2) % 3);
        // cyclic indices give the cofactor sign for free
        b(r0, c0) * b(r1, c1) - b(r0, c1) * b(r1, c0)
    };
    let det = b(0, 0) * cof(0, 0) + b(0, 1) * cof(0, 1) + b(0, 2) * cof(0, 2);
    if !det.is_finite() || det == 0.0 {
        return Err(());
    }
    let mut n = [[0.0; 3]; 3];
    for (r, row) in n.iter_mut().enumerate() {
        for (c, v) in row.iter_mut().enumerate() {
            *v = cof(r, c) / det;
        }
    }
    if n.iter().flatten().any(|x| !x.is_finite()) {
        return Err(());
    }
    Ok(Some(n))
}

impl GltfCollector {
    pub(crate) fn note_skin_instance(&mut self, mesh_idx: usize, skin_idx: usize) {
        if !self.skin_mesh_pairs.insert((mesh_idx, skin_idx)) {
            self.skin_multi_instance = true;
        }
    }

    /// Add one primitive: `off` = its first vertex in the output, `tris` = the triangles it produced (global ids).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn add_prim(
        &mut self,
        fmt: &str,
        prim: &gltf::Primitive,
        buffers: &[gltf::buffer::Data],
        world: &M4,
        off: u32,
        tris: &[[u32; 3]],
        skin: Option<(usize, usize)>,
    ) -> crate::Result<()> {
        let reader = prim.reader(|b| buffers.get(b.index()).map(|d| &d.0[..]));
        let n_tris = tris.len();
        if n_tris == 0 {
            return Ok(());
        }
        self.n_faces += n_tris;
        if prim.attributes().any(|(s, _)| {
            matches!(s, gltf::Semantic::TexCoords(i) if i as usize > crate::attrs::MAX_EXTRA_UV_SETS)
                || matches!(s, gltf::Semantic::Colors(i) if i >= 1)
        }) {
            self.extra_sets = true;
        }
        if prim.get(&gltf::Semantic::Tangents).is_some() {
            self.tangents = true;
        }
        if prim.morph_targets().len() > 0 {
            self.n_morph_prims += 1;
        }
        self.add_skin(fmt, prim, buffers, world, off, tris, skin)?;
        // material
        let key = prim.material().index();
        let mid = match self.mat_map.get(&key) {
            Some(&k) => k,
            None => {
                let r = if key.is_some() {
                    let m = prim.material();
                    MatRef { name: m.name().map(str::to_owned), base_color: Some(m.pbr_metallic_roughness().base_color_factor()) }
                } else {
                    MatRef { name: None, base_color: None }
                };
                let k = self.materials.len() as u32;
                self.materials.push(r);
                self.mat_map.insert(key, k);
                k
            }
        };
        self.material.extend(std::iter::repeat_n(mid, n_tris));

        let nv = prim.get(&gltf::Semantic::Positions).map_or(0, |a| a.count());
        let corner = |t: &[u32; 3], k: usize| (t[k] - off) as usize;
        if let Some(tc) = reader.read_tex_coords(0) {
            let v: Vec<[f32; 2]> = tc.into_f32().collect();
            if v.len() != nv {
                return Err(inv(fmt, "TEXCOORD_0 accessor reads outside its buffer"));
            }
            if v.iter().flatten().any(|x| !x.is_finite()) {
                return Err(inv(fmt, "TEXCOORD_0 contains NaN/inf"));
            }
            // FYM-W1: faces of earlier primitives without TEXCOORD_0 get (0, 0) placeholders (see `finish`)
            self.uv.resize(3 * (self.n_faces - n_tris), [0.0; 2]);
            for t in tris {
                for k in 0..3 {
                    self.uv.push(v[corner(t, k)]);
                }
            }
            self.n_uv_faces += n_tris;
            self.present_mats[0].insert(key);
        } else {
            // FYM-W1: placeholder corners (only once some face has the set, so a mesh without UVs allocates nothing);
            // `finish` keeps the set only when no material of these faces samples it
            if !self.uv.is_empty() {
                self.uv.extend(std::iter::repeat_n([0.0f32; 2], 3 * n_tris));
            }
            self.missing_mats[0].insert(key);
        }
        for set in 1..=crate::attrs::MAX_EXTRA_UV_SETS {
            let Some(tc) = reader.read_tex_coords(set as u32) else {
                if !self.uvx[set - 1].is_empty() {
                    self.uvx[set - 1].extend(std::iter::repeat_n([0.0f32; 2], 3 * n_tris));
                }
                self.missing_mats[set].insert(key);
                continue;
            };
            let v: Vec<[f32; 2]> = tc.into_f32().collect();
            if v.len() != nv {
                return Err(inv(fmt, format!("TEXCOORD_{set} accessor reads outside its buffer")));
            }
            if v.iter().flatten().any(|x| !x.is_finite()) {
                return Err(inv(fmt, format!("TEXCOORD_{set} contains NaN/inf")));
            }
            let dst = &mut self.uvx[set - 1];
            // faces of earlier primitives without this set: (0, 0) placeholders (see `finish`)
            dst.resize(3 * (self.n_faces - n_tris), [0.0; 2]);
            for t in tris {
                for k in 0..3 {
                    dst.push(v[corner(t, k)]);
                }
            }
            self.n_uvx_faces[set - 1] += n_tris;
            self.present_mats[set].insert(key);
        }
        if let Some(nr) = reader.read_normals() {
            let v: Vec<[f32; 3]> = nr.collect();
            if v.len() != nv {
                return Err(inv(fmt, "NORMAL accessor reads outside its buffer"));
            }
            if v.iter().flatten().any(|x| !x.is_finite()) {
                return Err(inv(fmt, "NORMAL contains NaN/inf"));
            }
            let nm = normal_matrix(world).map_err(|()| inv(fmt, "a node transform is singular: its normals cannot be transformed"))?;
            let tf = |n: [f32; 3]| -> [f32; 3] {
                let Some(m) = &nm else { return n };
                let n = [n[0] as f64, n[1] as f64, n[2] as f64];
                let mut o = [0.0f64; 3];
                for (r, x) in o.iter_mut().enumerate() {
                    *x = m[r][0] * n[0] + m[r][1] * n[1] + m[r][2] * n[2];
                }
                let m_abs = o[0].abs().max(o[1].abs()).max(o[2].abs());
                if m_abs > 0.0 && m_abs.is_finite() {
                    let u = [o[0] / m_abs, o[1] / m_abs, o[2] / m_abs];
                    let l = (u[0] * u[0] + u[1] * u[1] + u[2] * u[2]).sqrt();
                    if l > 0.0 && l.is_finite() {
                        o = [u[0] / l, u[1] / l, u[2] / l];
                    }
                }
                [o[0] as f32, o[1] as f32, o[2] as f32]
            };
            for t in tris {
                for k in 0..3 {
                    self.normal.push(tf(v[corner(t, k)]));
                }
            }
            self.n_normal_faces += n_tris;
        }
        if let Some(cl) = reader.read_colors(0) {
            let v: Vec<[f32; 4]> = cl.into_rgba_f32().collect();
            if v.len() != nv {
                return Err(inv(fmt, "COLOR_0 accessor reads outside its buffer"));
            }
            if v.iter().flatten().any(|x| !x.is_finite()) {
                return Err(inv(fmt, "COLOR_0 contains NaN/inf"));
            }
            for t in tris {
                for k in 0..3 {
                    self.color.push(v[corner(t, k)]);
                }
            }
            self.n_color_faces += n_tris;
        }
        Ok(())
    }

    /// FYM-SK1: read the influences of a primitive of a skinned node (validated, canonical: see `attrs::skin`).
    #[allow(clippy::too_many_arguments)]
    fn add_skin(
        &mut self,
        fmt: &str,
        prim: &gltf::Primitive,
        buffers: &[gltf::buffer::Data],
        world: &M4,
        off: u32,
        tris: &[[u32; 3]],
        skin: Option<(usize, usize)>,
    ) -> crate::Result<()> {
        use gltf::accessor::{DataType as D, Dimensions as M};
        use gltf::Semantic as S;
        let n_tris = tris.len();
        let pad = |me: &mut Self| {
            if !me.skin.is_empty() {
                me.skin.resize(3 * me.n_faces, Default::default());
            }
        };
        let Some((si, n_joints)) = skin else {
            pad(self);
            return Ok(());
        };
        if prim.get(&S::Joints(0)).is_none() || prim.get(&S::Weights(0)).is_none() {
            self.skin_no_joints += 1;
            pad(self);
            return Ok(());
        }
        let nv = prim.get(&S::Positions).map_or(0, |a| a.count());
        let mut total_sets = 0usize;
        while prim.get(&S::Joints(total_sets as u32)).is_some() && prim.get(&S::Weights(total_sets as u32)).is_some() {
            total_sets += 1;
        }
        for set in 0..total_sets as u32 {
            for (sem, what, joints) in [(S::Joints(set), format!("JOINTS_{set}"), true), (S::Weights(set), format!("WEIGHTS_{set}"), false)] {
                let acc = prim.get(&sem).expect("checked above");
                let ok = acc.dimensions() == M::Vec4
                    && if joints {
                        matches!(acc.data_type(), D::U8 | D::U16) && !acc.normalized()
                    } else {
                        acc.data_type() == D::F32 && !acc.normalized() || matches!(acc.data_type(), D::U8 | D::U16) && acc.normalized()
                    };
                if !ok {
                    return Err(inv(
                        fmt,
                        format!(
                            "{what} accessor {} is {}{:?} {:?}, expected {}",
                            acc.index(),
                            if acc.normalized() { "normalized " } else { "" },
                            acc.data_type(),
                            acc.dimensions(),
                            if joints { "VEC4 UNSIGNED_BYTE/UNSIGNED_SHORT" } else { "VEC4 FLOAT or normalized UNSIGNED_BYTE/UNSIGNED_SHORT" }
                        ),
                    ));
                }
                if acc.count() != nv {
                    return Err(inv(fmt, format!("{what} accessor {} has count {}, POSITION has {nv}", acc.index(), acc.count())));
                }
                if acc.sparse().is_some() {
                    return Err(inv(fmt, format!("{what} accessor {} is sparse (not supported for attributes)", acc.index())));
                }
                let Some(view) = acc.view() else {
                    return Err(inv(fmt, format!("{what} accessor {} has no bufferView (not supported for attributes)", acc.index())));
                };
                check_span_pub(fmt, &what, &view, buffers, acc.offset(), acc.count(), acc.size(), acc.data_type().size())?;
            }
        }
        let reader = prim.reader(|b| buffers.get(b.index()).map(|d| &d.0[..]));
        let mut raw: Vec<Vec<(u32, f32)>> = vec![Vec::with_capacity(4 * total_sets); nv];
        for set in 0..total_sets as u32 {
            let j: Vec<[u16; 4]> = reader.read_joints(set).map(|r| r.into_u16().collect()).unwrap_or_default();
            let w: Vec<[f32; 4]> = reader.read_weights(set).map(|r| r.into_f32().collect()).unwrap_or_default();
            if j.len() != nv || w.len() != nv {
                return Err(inv(fmt, format!("JOINTS_{set} / WEIGHTS_{set} accessor reads outside its buffer")));
            }
            for (v, r) in raw.iter_mut().enumerate() {
                for k in 0..4 {
                    r.push((j[v][k] as u32, w[v][k]));
                }
            }
        }
        let mut per_v = Vec::with_capacity(nv);
        for (v, r) in raw.iter().enumerate() {
            let (sw, c) = super::skin::canonical(r, n_joints)
                .map_err(|e| inv(fmt, format!("skin: primitive {} vertex {v}: {e}", prim.index())))?;
            self.skin_renorm += c.renormalised as usize;
            self.skin_trunc += c.truncated as usize;
            self.skin_zero_oor += c.zero_slot_out_of_range as usize;
            per_v.push(sw);
        }
        self.skin.resize(3 * (self.n_faces - n_tris), Default::default());
        for t in tris {
            for k in 0..3 {
                self.skin.push(per_v[(t[k] - off) as usize]);
            }
        }
        self.n_skin_faces += n_tris;
        self.skin_ids.insert(si);
        self.skin_sets = self.skin_sets.max(total_sets.min(2));
        match &self.skin_world {
            None => self.skin_world = Some(*world),
            Some(w0) => {
                if w0.iter().flatten().zip(world.iter().flatten()).any(|(a, b)| a.to_bits() != b.to_bits()) {
                    self.skin_world_differs = true;
                }
            }
        }
        Ok(())
    }

    /// The tables, and per entry of `materials` the input material index (FYM-W1 material passthrough).
    /// `samples(mat, set)`: does input material `mat` sample UV set `set` (FYM-W1: a set that only some faces carry is
    /// kept, with (0, 0) on the others, when no material of those others samples it; else it is dropped as before).
    #[allow(clippy::type_complexity)]
    pub(crate) fn finish(
        self,
        n_faces: usize,
        samples: &dyn Fn(usize, usize) -> bool,
    ) -> crate::Result<(WedgeAttrs, Vec<Option<usize>>, Option<(usize, M4, usize)>)> {
        debug_assert_eq!(self.n_faces, n_faces);
        let mut w = WedgeAttrs::default();
        let mut notes = Vec::new();
        let take = |name: &str, have: usize, ok: bool, notes: &mut Vec<String>| {
            if have > 0 && !ok {
                notes.push(format!("gltf: {name} dropped: only {have} of {n_faces} faces carry it (a table is never partial unless only faces whose materials sample no texture through it lack it)"));
            }
            ok && have > 0
        };
        // FYM-W1 / FYM-W1v: a partial UV set `s` (carried by only `0 < have < n_faces` faces) may be padded with `(0, 0)`
        // on the faces that lack it ONLY when:
        //   (1) every set `0..=s` can be carried without fabricating `(0, 0)` on a face whose material samples that set
        //       (`can_prefix[s]`), AND
        //   (2) `s` or some higher contiguous carryable set `hi >= s` (`can_prefix[hi]`) is actually sampled by a
        //       material of the faces that carry `hi` (so an unsampled `TEXCOORD_0` prefix is kept when needed to reach
        //       a sampled `TEXCOORD_1`, whereas an unused partial UV table is dropped as before per I2).
        let have_all: [usize; 1 + crate::attrs::MAX_EXTRA_UV_SETS] =
            std::array::from_fn(|s| if s == 0 { self.n_uv_faces } else { self.n_uvx_faces[s - 1] });
        let safe: [bool; 1 + crate::attrs::MAX_EXTRA_UV_SETS] = std::array::from_fn(|s| {
            have_all[s] == n_faces
                || (have_all[s] > 0 && !self.missing_mats[s].iter().any(|m| m.is_some_and(|m| samples(m, s))))
        });
        let can_prefix: [bool; 1 + crate::attrs::MAX_EXTRA_UV_SETS] =
            std::array::from_fn(|s| (0..=s).all(|k| safe[k]));
        let direct_needed: [bool; 1 + crate::attrs::MAX_EXTRA_UV_SETS] =
            std::array::from_fn(|s| self.present_mats[s].iter().any(|m| m.is_some_and(|m| samples(m, s))));
        let fill_ok = |set: usize, have: usize, notes: &mut Vec<String>| -> bool {
            if have == 0 || have == n_faces {
                return have == n_faces;
            }
            let keep = can_prefix[set]
                && (set..=crate::attrs::MAX_EXTRA_UV_SETS).any(|hi| can_prefix[hi] && direct_needed[hi]);
            if keep {
                notes.push(format!(
                    "gltf: TEXCOORD_{set} carried with (0, 0) on the {} of {n_faces} faces that lack it (their materials sample no texture through it)",
                    n_faces - have
                ));
            }
            keep
        };
        let uv0_ok = fill_ok(0, self.n_uv_faces, &mut notes);
        if take("TEXCOORD_0", self.n_uv_faces, uv0_ok, &mut notes) {
            w.uv0 = self.uv;
            w.uv0.resize(3 * n_faces, [0.0; 2]);
        }
        if take("NORMAL", self.n_normal_faces, self.n_normal_faces == n_faces, &mut notes) {
            w.normal = self.normal;
        }
        if take("COLOR_0", self.n_color_faces, self.n_color_faces == n_faces, &mut notes) {
            w.color0 = self.color;
        }
        let mut src_of = Vec::new();
        if self.mat_map.keys().any(|k| k.is_some()) {
            src_of = vec![None; self.materials.len()];
            for (k, &id) in &self.mat_map {
                src_of[id as usize] = *k;
            }
            w.material = self.material;
            w.materials = self.materials;
        }
        // FYM-W1: TEXCOORD_n is carried when every face carries it (or `fill_ok`) and every lower set is carried (glTF
        // sets are contiguous); any present higher set above a missing/dropped lower set is noted explicitly.
        let mut lower_missing: Option<usize> = w.uv0.is_empty().then_some(0);
        for (i, (t, have)) in self.uvx.into_iter().zip(self.n_uvx_faces).enumerate() {
            let set = i + 1;
            let name = format!("TEXCOORD_{set}");
            if let Some(miss) = lower_missing {
                if have > 0 {
                    notes.push(format!("gltf: {name} dropped: TEXCOORD_{miss} is not carried (sets must be contiguous)"));
                }
                continue;
            }
            if have == 0 {
                lower_missing = Some(set);
                continue;
            }
            let ok = fill_ok(set, have, &mut notes);
            if take(&name, have, ok, &mut notes) {
                let mut t = t;
                t.resize(3 * n_faces, [0.0; 2]);
                w.uv_extra.push(t);
            } else {
                lower_missing = Some(set);
            }
        }
        if self.extra_sets {
            notes.push(format!(
                "gltf: TEXCOORD_{}+ / COLOR_1+ dropped (up to {} UV sets and one colour set are carried)",
                crate::attrs::MAX_EXTRA_UV_SETS + 1,
                crate::attrs::MAX_EXTRA_UV_SETS + 1
            ));
        }
        if self.tangents {
            notes.push("gltf: TANGENT not carried (stale after any geometry change; readers recompute MikkTSpace tangents when absent, glTF 2.0 3.7.2.1)".into());
        }
        // FYM-SK1: the skin is carried only when every face is skinned by ONE skin whose instances share one world
        // matrix (never partial, I2); else it is dropped as before, with a note
        let mut skin_pick = None;
        if self.n_morph_prims > 0 {
            notes.push(format!("gltf: morph targets of {} primitive(s) dropped (not carried; the base mesh is used)", self.n_morph_prims));
        }
        if self.skin_no_joints > 0 {
            notes.push(format!("gltf: {} primitive(s) of skinned nodes have no JOINTS_0 / WEIGHTS_0", self.skin_no_joints));
        }
        if self.n_skin_faces > 0 {
            let why = if self.n_skin_faces != n_faces {
                Some(format!("only {} of {n_faces} faces are skinned (a table is never partial)", self.n_skin_faces))
            } else if self.skin_ids.len() > 1 {
                Some(format!("{} different skins are used (one skin is carried)", self.skin_ids.len()))
            } else if self.skin_world_differs {
                Some("the skinned mesh is instanced under different node transforms".to_string())
            } else if self.skin_multi_instance {
                Some("a skinned mesh is instanced by more than one node".to_string())
            } else {
                None
            };
            match why {
                Some(why) => notes.push(format!("gltf: skin dropped: {why}")),
                None => {
                    if self.skin_trunc > 0 {
                        notes.push(format!(
                            "gltf: skin influences of {} vertices truncated to {} (smallest dropped)",
                            self.skin_trunc,
                            super::skin::MAX_INFLUENCES
                        ));
                    }
                    if self.skin_renorm > 0 {
                        notes.push(format!("gltf: skin weights of {} vertices renormalised to sum 1", self.skin_renorm));
                    }
                    if self.skin_zero_oor > 0 {
                        notes.push(format!("gltf: {} zero-weight joint slots pointed outside the skin (cleared)", self.skin_zero_oor));
                    }
                    let si = *self.skin_ids.iter().next().expect("one skin");
                    skin_pick = Some((si, self.skin_world.expect("a skinned face sets the world"), self.skin_sets));
                    w.skin = self.skin;
                }
            }
        }
        w.notes = notes;
        Ok((w, src_of, skin_pick))
    }
}
