//! FYM-P3: synthetic big-mesh generator (no python). Builds a scan-like / hard-surface / generated-like input of
//! about N faces from a public base mesh: exact weld, uniform n x n triangle split with shared edge vertices (closed in
//! -> closed out), deterministic small displacement noise along the vertex normal, optional K translated copies
//! (separate components, "generated-like"). Writes <prefix>.obj, <prefix>.glb and <prefix>.ply (binary LE).
//!
//! Usage: `cargo run --release -p fymesher-core --example bigmesh_gen -- <base mesh> <target faces> <noise frac of
//! bbox diag> <copies> <out prefix>`. The output is the same bytes for the same arguments.

use fymesher_core::TriMesh;
use std::collections::HashMap;
use std::io::Write;
use std::path::Path;

fn weld_exact(m: &TriMesh) -> TriMesh {
    let mut map: HashMap<[u64; 3], u32> = HashMap::new();
    let mut remap = vec![0u32; m.positions.len()];
    let mut pos = Vec::new();
    for (i, p) in m.positions.iter().enumerate() {
        let k = [p[0].to_bits(), p[1].to_bits(), p[2].to_bits()];
        remap[i] = *map.entry(k).or_insert_with(|| {
            pos.push(*p);
            (pos.len() - 1) as u32
        });
    }
    let tris = m
        .triangles
        .iter()
        .map(|t| [remap[t[0] as usize], remap[t[1] as usize], remap[t[2] as usize]])
        .filter(|t| t[0] != t[1] && t[1] != t[2] && t[0] != t[2])
        .collect();
    TriMesh::new(pos, tris)
}

/// Uniform 1 -> n^2 split; edge vertices are shared through a canonical (lo, hi) edge key.
fn split(m: &TriMesh, n: usize) -> TriMesh {
    if n <= 1 {
        return m.clone();
    }
    let mut pos = m.positions.clone();
    let mut edge_start: HashMap<(u32, u32), u32> = HashMap::new();
    for t in &m.triangles {
        for i in 0..3 {
            let (a, b) = (t[i], t[(i + 1) % 3]);
            let key = (a.min(b), a.max(b));
            edge_start.entry(key).or_insert_with(|| {
                let s = pos.len() as u32;
                let (pa, pb) = (m.positions[key.0 as usize], m.positions[key.1 as usize]);
                for j in 1..n {
                    let w = j as f64 / n as f64;
                    pos.push([pa[0] + (pb[0] - pa[0]) * w, pa[1] + (pb[1] - pa[1]) * w, pa[2] + (pb[2] - pa[2]) * w]);
                }
                s
            });
        }
    }
    let mut tris = Vec::with_capacity(m.triangles.len() * n * n);
    let mut grid: Vec<u32> = Vec::new();
    for t in &m.triangles {
        // barycentric lattice point (i, j): i steps from corner 0 toward 1, j toward 2; k = n - i - j
        let edge_vert = |a: u32, b: u32, step: usize| -> u32 {
            // vertex at `step` / n from a toward b
            if step == 0 {
                return a;
            }
            if step == n {
                return b;
            }
            let s = edge_start[&(a.min(b), a.max(b))];
            if a < b {
                s + step as u32 - 1
            } else {
                s + (n - step) as u32 - 1
            }
        };
        let idx = |i: usize, j: usize| i * (n + 1) + j;
        grid.clear();
        grid.resize((n + 1) * (n + 1), u32::MAX);
        let (p0, p1, p2) = (m.positions[t[0] as usize], m.positions[t[1] as usize], m.positions[t[2] as usize]);
        for i in 0..=n {
            for j in 0..=(n - i) {
                let k = n - i - j;
                let v = if j == 0 {
                    edge_vert(t[0], t[1], i)
                } else if i == 0 {
                    edge_vert(t[0], t[2], j)
                } else if k == 0 {
                    edge_vert(t[1], t[2], j)
                } else {
                    let (wi, wj) = (i as f64 / n as f64, j as f64 / n as f64);
                    let wk = 1.0 - wi - wj;
                    pos.push([
                        p0[0] * wk + p1[0] * wi + p2[0] * wj,
                        p0[1] * wk + p1[1] * wi + p2[1] * wj,
                        p0[2] * wk + p1[2] * wi + p2[2] * wj,
                    ]);
                    (pos.len() - 1) as u32
                };
                grid[idx(i, j)] = v;
            }
        }
        for i in 0..n {
            for j in 0..(n - i) {
                tris.push([grid[idx(i, j)], grid[idx(i + 1, j)], grid[idx(i, j + 1)]]);
                if i + j + 1 < n {
                    tris.push([grid[idx(i + 1, j)], grid[idx(i + 1, j + 1)], grid[idx(i, j + 1)]]);
                }
            }
        }
    }
    TriMesh::new(pos, tris)
}

fn displace(m: &mut TriMesh, amp: f64) {
    if amp == 0.0 {
        return;
    }
    let mut nrm = vec![[0.0f64; 3]; m.positions.len()];
    for t in &m.triangles {
        let (a, b, c) = (m.positions[t[0] as usize], m.positions[t[1] as usize], m.positions[t[2] as usize]);
        let u = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        let v = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
        let n = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
        for &i in t {
            for (acc, x) in nrm[i as usize].iter_mut().zip(&n) {
                *acc += x;
            }
        }
    }
    let diag = m.bbox_diag().max(1e-12);
    // smooth deterministic noise: sum of 6 plane waves (fixed directions / phases) + a per-vertex hash jitter (scan grain)
    let waves: [([f64; 3], f64, f64); 6] = [
        ([0.82, 0.41, 0.40], 17.0, 0.3),
        ([-0.27, 0.91, 0.31], 23.0, 1.1),
        ([0.35, -0.22, 0.91], 31.0, 2.3),
        ([0.60, 0.60, -0.53], 47.0, 0.7),
        ([-0.71, 0.12, 0.69], 71.0, 1.9),
        ([0.11, -0.83, 0.55], 113.0, 2.9),
    ];
    for (i, p) in m.positions.iter_mut().enumerate() {
        let n = nrm[i];
        let l = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
        if l == 0.0 {
            continue;
        }
        let mut s = 0.0;
        for (d, f, ph) in &waves {
            s += ((d[0] * p[0] + d[1] * p[1] + d[2] * p[2]) / diag * f + ph).sin() / 6.0;
        }
        let mut h = (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        h ^= h >> 31;
        h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
        h ^= h >> 29;
        let jitter = (h >> 11) as f64 / (1u64 << 53) as f64 - 0.5;
        let d = amp * (0.8 * s + 0.2 * jitter);
        for (pk, nk) in p.iter_mut().zip(&n) {
            *pk += nk / l * d;
        }
    }
}

fn copies(m: &TriMesh, k: usize) -> TriMesh {
    if k <= 1 {
        return m.clone();
    }
    let (lo, hi) = m.bbox();
    let step = [(hi[0] - lo[0]) * 1.25, (hi[1] - lo[1]) * 1.25];
    let side = (k as f64).sqrt().ceil() as usize;
    let mut out = TriMesh::default();
    for c in 0..k {
        let off = out.positions.len() as u32;
        let (gx, gy) = ((c % side) as f64, (c / side) as f64);
        out.positions.extend(m.positions.iter().map(|p| [p[0] + gx * step[0], p[1] + gy * step[1], p[2]]));
        out.triangles.extend(m.triangles.iter().map(|t| [t[0] + off, t[1] + off, t[2] + off]));
    }
    out
}

fn save_ply(path: &Path, m: &TriMesh) -> std::io::Result<()> {
    let mut w = std::io::BufWriter::new(std::fs::File::create(path)?);
    write!(
        w,
        "ply\nformat binary_little_endian 1.0\ncomment fymesher bigmesh_gen\nelement vertex {}\nproperty float x\n\
property float y\nproperty float z\nelement face {}\nproperty list uchar int vertex_indices\nend_header\n",
        m.n_verts(),
        m.n_faces()
    )?;
    for p in &m.positions {
        for x in p {
            w.write_all(&(*x as f32).to_le_bytes())?;
        }
    }
    for t in &m.triangles {
        w.write_all(&[3u8])?;
        for v in t {
            w.write_all(&(*v as i32).to_le_bytes())?;
        }
    }
    w.flush()
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() != 6 {
        eprintln!("usage: bigmesh_gen <base mesh> <target faces> <noise frac of bbox diag> <copies> <out prefix>");
        std::process::exit(2);
    }
    let base = fymesher_core::io::load(Path::new(&a[1])).expect("load base");
    let target: usize = a[2].parse().expect("target faces");
    let noise: f64 = a[3].parse().expect("noise");
    let k: usize = a[4].parse().expect("copies");
    let base = weld_exact(&base);
    let per = target as f64 / k.max(1) as f64;
    let n = ((per / base.n_faces() as f64).sqrt().round() as usize).max(1);
    let mut m = split(&base, n);
    displace(&mut m, noise * base.bbox_diag());
    let m = copies(&m, k);
    eprintln!("base faces {} split n={} -> faces {} verts {}", base.n_faces(), n, m.n_faces(), m.n_verts());
    let pre = &a[5];
    fymesher_core::io::save_glb(Path::new(&format!("{pre}.glb")), &m).expect("glb");
    fymesher_core::io::save_obj(Path::new(&format!("{pre}.obj")), &m).expect("obj");
    save_ply(Path::new(&format!("{pre}.ply")), &m).expect("ply");
}
