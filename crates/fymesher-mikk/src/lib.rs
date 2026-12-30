// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2017 The mikktspace Library Developers
// Copyright (C) 2011 by Morten S. Mikkelsen (original C algorithm; see NOTICE)
//
// Altered source version for `fymesher` (`fymesher-mikk`): external `glam`/`nalgebra`
// dependencies replaced with internal `vec::Vec3`, plus `compute_tri_tangents` and
// Mikkelsen's exact pixel-shader inverse helper `world_to_tangent_exact`.

mod generated;
mod vec;

use vec::Vec3;

/// The interface by which MikkTSpace interacts with triangle or quad geometry.
pub trait Geometry {
    /// Returns the number of faces.
    fn num_faces(&self) -> usize;

    /// Returns the number of vertices of a face (`3` or `4`).
    fn num_vertices_of_face(&self, face: usize) -> usize;

    /// Returns the 3D position of `(face, vert)`.
    fn position(&self, face: usize, vert: usize) -> [f32; 3];

    /// Returns the shading normal of `(face, vert)`.
    fn normal(&self, face: usize, vert: usize) -> [f32; 3];

    /// Returns the 2D UV coordinate `(u, v)` of `(face, vert)` (OpenGL / Blender `V-up` convention
    /// when baking OpenGL `+Y` tangent-space normal maps with `B = sign * cross(N, T)`).
    fn tex_coord(&self, face: usize, vert: usize) -> [f32; 2];

    /// Receives the generated tangent and bitangent for `(face, vert)`.
    /// By default encodes `[tangent.x, tangent.y, tangent.z, sign]` where `sign = +1.0` when
    /// `bi_tangent_preserves_orientation` is `true` and `-1.0` otherwise (`B = sign * cross(N, T)`).
    #[allow(clippy::too_many_arguments)]
    fn set_tangent(
        &mut self,
        tangent: [f32; 3],
        _bi_tangent: [f32; 3],
        _f_mag_s: f32,
        _f_mag_t: f32,
        bi_tangent_preserves_orientation: bool,
        face: usize,
        vert: usize,
    ) {
        let sign = if bi_tangent_preserves_orientation { 1.0 } else { -1.0 };
        self.set_tangent_encoded([tangent[0], tangent[1], tangent[2], sign], face, vert);
    }

    /// Receives `[Tx, Ty, Tz, sign]` (`sign in {-1.0, +1.0}`) for `(face, vert)`.
    fn set_tangent_encoded(&mut self, _tangent: [f32; 4], _face: usize, _vert: usize) {}
}

/// Generates MikkTSpace tangents for `geometry` with the standard 180-degree angular threshold.
/// Returns `false` only when `geometry` contains zero triangles/quads.
pub fn generate_tangents<I: Geometry>(geometry: &mut I) -> bool {
    // SAFETY: `generated::genTangSpace` operates exclusively on local stack/heap buffers allocated
    // inside `genTangSpace` and accesses `geometry` only through its safe trait methods.
    unsafe { generated::genTangSpace(geometry, 180.0) }
}

/// Computes per-corner `[Tx, Ty, Tz, sign]` MikkTSpace tangents on a triangulated mesh
/// (`corner_normals.len() == 3 * triangles.len()`, `corner_uvs.len() == 3 * triangles.len()`).
/// If `triangles` is empty, returns an empty `Vec`.
pub fn compute_tri_tangents(
    positions: &[[f32; 3]],
    triangles: &[[u32; 3]],
    corner_normals: &[[f32; 3]],
    corner_uvs: &[[f32; 2]],
) -> Vec<[f32; 4]> {
    let nf = triangles.len();
    if nf == 0 {
        return Vec::new();
    }
    assert_eq!(corner_normals.len(), 3 * nf, "corner_normals must have 3 * n_faces entries");
    assert_eq!(corner_uvs.len(), 3 * nf, "corner_uvs must have 3 * n_faces entries");

    struct TriAdapter<'a> {
        pos: &'a [[f32; 3]],
        tris: &'a [[u32; 3]],
        nrm: &'a [[f32; 3]],
        uv: &'a [[f32; 2]],
        out: Vec<[f32; 4]>,
    }

    impl Geometry for TriAdapter<'_> {
        #[inline]
        fn num_faces(&self) -> usize {
            self.tris.len()
        }
        #[inline]
        fn num_vertices_of_face(&self, _face: usize) -> usize {
            3
        }
        #[inline]
        fn position(&self, face: usize, vert: usize) -> [f32; 3] {
            self.pos[self.tris[face][vert] as usize]
        }
        #[inline]
        fn normal(&self, face: usize, vert: usize) -> [f32; 3] {
            self.nrm[3 * face + vert]
        }
        #[inline]
        fn tex_coord(&self, face: usize, vert: usize) -> [f32; 2] {
            self.uv[3 * face + vert]
        }
        #[inline]
        fn set_tangent_encoded(&mut self, tangent: [f32; 4], face: usize, vert: usize) {
            self.out[3 * face + vert] = tangent;
        }
    }

    let mut ad = TriAdapter {
        pos: positions,
        tris: triangles,
        nrm: corner_normals,
        uv: corner_uvs,
        out: vec![[1.0, 0.0, 0.0, 1.0]; 3 * nf],
    };
    let _ = generate_tangents(&mut ad);
    ad.out
}

/// Mikkelsen's exact pixel-shader inverse (from `mikktspace.c` lines 82-98) for a pixel shader
/// that reconstructs `vB = sign * cross(vN, vT)` from the barycentrically interpolated
/// (unnormalized) vertex normal `vN` and vertex tangent `vT`, then evaluates
/// `vN_world = normalize(vNt.x * vT + vNt.y * vB + vNt.z * vN)`.
///
/// Returns unit tangent-space normal `[nx, ny, nz]` in OpenGL `+Y` convention (or `[0.0, 0.0, 1.0]`
/// when the interpolated frame is degenerate).
#[inline]
pub fn world_to_tangent_exact(n_world: [f64; 3], v_n: [f64; 3], v_t: [f64; 3], sign: f64) -> [f64; 3] {
    #[inline]
    fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
        [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
    }
    #[inline]
    fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
        a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
    }
    let v_b = {
        let c = cross3(v_n, v_t);
        [sign * c[0], sign * c[1], sign * c[2]]
    };
    let row0 = cross3(v_b, v_n);
    let row1 = cross3(v_n, v_t);
    let row2 = cross3(v_t, v_b);
    let det = dot3(v_t, row0);
    if !det.is_finite() || det.abs() <= 1e-20 {
        return [0.0, 0.0, 1.0];
    }
    let f_sign = if det < 0.0 { -1.0 } else { 1.0 };
    let raw = [f_sign * dot3(n_world, row0), f_sign * dot3(n_world, row1), f_sign * dot3(n_world, row2)];
    let len = (raw[0] * raw[0] + raw[1] * raw[1] + raw[2] * raw[2]).sqrt();
    if !len.is_finite() || len <= 1e-20 {
        [0.0, 0.0, 1.0]
    } else {
        [raw[0] / len, raw[1] / len, raw[2] / len]
    }
}

/// Exact forward pixel-shader MikkTSpace transform (inverse of [`world_to_tangent_exact`]):
/// `normalize(nt.x * vT + nt.y * (sign * cross(vN, vT)) + nt.z * vN)`.
#[inline]
pub fn tangent_to_world_exact(n_tangent: [f64; 3], v_n: [f64; 3], v_t: [f64; 3], sign: f64) -> [f64; 3] {
    let c = [
        v_n[1] * v_t[2] - v_n[2] * v_t[1],
        v_n[2] * v_t[0] - v_n[0] * v_t[2],
        v_n[0] * v_t[1] - v_n[1] * v_t[0],
    ];
    let v_b = [sign * c[0], sign * c[1], sign * c[2]];
    let w = [
        n_tangent[0] * v_t[0] + n_tangent[1] * v_b[0] + n_tangent[2] * v_n[0],
        n_tangent[0] * v_t[1] + n_tangent[1] * v_b[1] + n_tangent[2] * v_n[1],
        n_tangent[0] * v_t[2] + n_tangent[1] * v_b[2] + n_tangent[2] * v_n[2],
    ];
    let len = (w[0] * w[0] + w[1] * w[1] + w[2] * w[2]).sqrt();
    if !len.is_finite() || len <= 1e-20 {
        v_n
    } else {
        [w[0] / len, w[1] / len, w[2] / len]
    }
}

fn get_position<I: Geometry>(geometry: &mut I, index: usize) -> Vec3 {
    let (face, vert) = index_to_face_vert(index);
    geometry.position(face, vert).into()
}

fn get_tex_coord<I: Geometry>(geometry: &mut I, index: usize) -> Vec3 {
    let (face, vert) = index_to_face_vert(index);
    let [u, v] = geometry.tex_coord(face, vert);
    Vec3::new(u, v, 1.0)
}

fn get_normal<I: Geometry>(geometry: &mut I, index: usize) -> Vec3 {
    let (face, vert) = index_to_face_vert(index);
    geometry.normal(face, vert).into()
}

#[inline]
fn index_to_face_vert(index: usize) -> (usize, usize) {
    (index >> 2, index & 0x3)
}

#[inline]
fn face_vert_to_index(face: usize, vert: usize) -> usize {
    (face << 2) | (vert & 0x3)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flat_quad_and_mirrored_island_have_exact_mikktspace_signs_and_roundtrip() {
        let pos = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        let tris = [[0, 1, 2]];
        let nrm = [[0.0, 0.0, 1.0]; 3];
        // Right-handed UV island: u along +X, v along +Y -> T = +X, sign = +1
        let uv_rh = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]];
        let t_rh = compute_tri_tangents(&pos, &tris, &nrm, &uv_rh);
        for tc in &t_rh {
            assert!((tc[0] - 1.0).abs() < 1e-6 && tc[1].abs() < 1e-6 && tc[2].abs() < 1e-6);
            assert_eq!(tc[3], 1.0);
        }
        // Mirrored UV island: u decreases along +X -> T = -X, sign = -1 so B = sign * (N x T) = -1 * (0, -1, 0) = +Y!
        let uv_lh = [[1.0, 0.0], [0.0, 0.0], [1.0, 1.0]];
        let t_lh = compute_tri_tangents(&pos, &tris, &nrm, &uv_lh);
        for tc in &t_lh {
            assert!((tc[0] + 1.0).abs() < 1e-6 && tc[1].abs() < 1e-6 && tc[2].abs() < 1e-6);
            assert_eq!(tc[3], -1.0);
        }
        // Verify exact pixel-shader inverse roundtrip on skewed interpolated non-unit vN / vT
        let v_n = [0.12, -0.08, 0.94];
        let v_t = [0.88, 0.19, -0.05];
        let target_world = {
            let r = [0.31f64, -0.42, 0.85];
            let l = (r[0] * r[0] + r[1] * r[1] + r[2] * r[2]).sqrt();
            [r[0] / l, r[1] / l, r[2] / l]
        };
        for sign in [1.0, -1.0] {
            let nt = world_to_tangent_exact(target_world, v_n, v_t, sign);
            let back = tangent_to_world_exact(nt, v_n, v_t, sign);
            for k in 0..3 {
                assert!((back[k] - target_world[k]).abs() < 1e-12, "sign={sign} k={k}: {back:?} vs {target_world:?}");
            }
        }
    }
}
