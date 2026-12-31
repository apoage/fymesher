//! Sample the first surface from both ends of each ray. Keep the hidden layers:
//! moving a front face can expose an unrelated back face without turning either.
use crate::math::*;
use crate::mesh::TriMesh;

pub(super) const MAX_FACES: usize = 40_000;
const SIDE: usize = 80;
const LAYERS: usize = 64;
const DIRECTIONS: [V3; 7] = [
    [1., 0., 0.],
    [0., 1., 0.],
    [0., 0., 1.],
    [1., 1., 1.],
    [1., -1., 1.],
    [-1., 1., 1.],
    [-1., -1., 1.],
];

#[derive(Clone, Debug, PartialEq)]
struct Hit {
    face: u32,
    z: f64,
    positive: bool,
}

// Keep exact coverage even when the stack is too deep to store.
#[derive(Clone, Debug, Default, PartialEq)]
struct Ray {
    count: usize,
    hits: Vec<Hit>,
}

fn backs(ray: &Ray) -> i32 {
    let ray = &ray.hits;
    if ray.is_empty() {
        return 0;
    }
    let (mut near, mut far) = (&ray[0], &ray[0]);
    for h in &ray[1..] {
        if (h.z, h.face) < (near.z, near.face) {
            near = h;
        }
        if (h.z, h.face) > (far.z, far.face) {
            far = h;
        }
    }
    i32::from(near.positive) + i32::from(!far.positive)
}

pub(super) struct Screen {
    center: V3,
    frames: [[V3; 3]; 7],
    rays: Vec<Ray>,
    saved: Vec<Option<Ray>>,
    touched: Vec<usize>,
}

impl Screen {
    pub(super) fn new(pos: &[V3], tris: &[[u32; 3]], live: &[bool]) -> Self {
        let mut lo = [f64::INFINITY; 3];
        let mut hi = [f64::NEG_INFINITY; 3];
        for p in pos {
            for i in 0..3 {
                lo[i] = lo[i].min(p[i]);
                hi[i] = hi[i].max(p[i]);
            }
        }
        let s = (SIDE - 2) as f64 / dist(lo, hi).max(1e-100);
        let frames = DIRECTIONS.map(|dir| {
            let z = normalize(dir);
            let x = normalize(cross(
                z,
                if z[2] == 1. {
                    [0., 1., 0.]
                } else {
                    [0., 0., 1.]
                },
            ));
            [scale(x, s), scale(cross(z, x), s), z]
        });
        let mut screen = Self {
            center: scale(add(lo, hi), 0.5),
            frames,
            rays: vec![Ray::default(); frames.len() * SIDE * SIDE],
            saved: Vec::new(),
            touched: Vec::new(),
        };
        for (i, t) in tris.iter().enumerate() {
            if live[i] {
                screen.draw(i as u32, t.map(|v| pos[v as usize]), true);
            }
        }
        screen.saved.resize(screen.rays.len(), None);
        screen
    }

    fn draw(&mut self, face: u32, pts: [V3; 3], insert: bool) {
        let pts = pts.map(|p| sub(p, self.center));
        for (k, frame) in self.frames.iter().enumerate() {
            let [a, b, c] = pts.map(|p| frame.map(|axis| dot(p, axis)));
            let u = sub(b, a);
            let v = sub(c, a);
            let det = u[0] * v[1] - u[1] * v[0];
            if det.abs() < 1e-12 {
                continue;
            }
            let origin = (SIDE as f64 - 1.) * 0.5;
            let span = |i: usize| {
                let start = (a[i].min(b[i]).min(c[i]) + origin).ceil() as usize;
                let end = (a[i].max(b[i]).max(c[i]) + origin + 1.) as usize;
                start..end.min(SIDE)
            };
            for y in span(1) {
                for x in span(0) {
                    let dx = x as f64 - origin - a[0];
                    let dy = y as f64 - origin - a[1];
                    let l = (dx * v[1] - dy * v[0]) / det;
                    let m = (dy * u[0] - dx * u[1]) / det;
                    if l < 0. || m < 0. || l + m > 1. {
                        continue;
                    }
                    let idx = (k * SIDE + y) * SIDE + x;
                    let ray = &mut self.rays[idx];
                    if !self.saved.is_empty() && self.saved[idx].is_none() {
                        self.saved[idx] = Some(ray.clone());
                        self.touched.push(idx);
                    }
                    if insert {
                        ray.count += 1;
                        if ray.count > LAYERS {
                            ray.hits.clear();
                            continue;
                        }
                        let at = ray.hits.partition_point(|h| h.face < face);
                        ray.hits.insert(
                            at,
                            Hit {
                                face,
                                z: a[2] + l * u[2] + m * v[2],
                                positive: det > 0.,
                            },
                        );
                    } else {
                        ray.count -= 1;
                        if let Some(i) = ray.hits.iter().position(|h| h.face == face) {
                            ray.hits.remove(i);
                        }
                    }
                }
            }
        }
    }

    // Run after the other placement tests. Keep the trial on acceptance; the
    // caller discards the cache if the final volume floor vetoes the collapse.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn accept(
        &mut self,
        a: u32,
        b: u32,
        np: V3,
        pos: &[V3],
        tris: &[[u32; 3]],
        vt: &[Vec<u32>],
        live: &[bool],
        dropped: impl Fn(u32) -> bool,
    ) -> bool {
        let moved = |x: u32| {
            if x == a || x == b {
                np
            } else {
                pos[x as usize]
            }
        };
        // Remove the entire old star first, so transient overlap cannot overflow.
        for insert in [false, true] {
            for vertex in [a, b] {
                for &f in &vt[vertex as usize] {
                    let t = tris[f as usize];
                    if !live[f as usize] || (vertex == b && t.contains(&a)) {
                        continue;
                    }
                    if !insert {
                        self.draw(f, t.map(|x| pos[x as usize]), false);
                    } else if !dropped(f) {
                        self.draw(f, t.map(moved), true);
                    }
                }
            }
        }
        let mut delta = 0;
        let mut rebuild = false;
        for &idx in &self.touched {
            let old = self.saved[idx].as_ref().unwrap();
            let new = &self.rays[idx];
            if new.count <= LAYERS {
                if old.count <= LAYERS {
                    delta += backs(new) - backs(old);
                } else {
                    rebuild = true;
                }
            }
        }
        for idx in self.touched.drain(..) {
            let old = self.saved[idx].take().unwrap();
            if delta > 0 {
                self.rays[idx] = old;
            }
        }
        if delta <= 0 && rebuild {
            // A previously excluded ray became measurable. Recover its hidden
            // faces in the same frame, only after the trial has been accepted.
            self.saved.clear();
            self.rays.fill(Ray::default());
            for (i, t) in tris.iter().enumerate() {
                if live[i] && !dropped(i as u32) {
                    self.draw(i as u32, t.map(moved), true);
                }
            }
            self.saved.resize(self.rays.len(), None);
        }
        delta <= 0
    }
}

/// Fraction of first hits facing away in 14 orthographic views (80² pixels).
/// Omit expensive outputs and empty samples. Open sheets can legitimately show backs.
pub fn visible_backface_share(mesh: &TriMesh) -> Option<f64> {
    if mesh.n_faces() > MAX_FACES || mesh.triangles.is_empty() {
        return None;
    }
    let screen = Screen::new(
        &mesh.positions,
        &mesh.triangles,
        &vec![true; mesh.n_faces()],
    );
    let mut total = 0;
    let mut back = 0;
    for ray in &screen.rays {
        if !ray.hits.is_empty() {
            total += 2;
            back += backs(ray);
        }
    }
    (total > 0).then(|| back as f64 / total as f64)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decimate_overflow_cannot_pay_for_new_backs() {
        let pos = [
            [0.; 3],
            [1., 0., 0.],
            [0., 1., 0.],
            [0., 0., 0.],
            [0., 1.1, 0.],
        ];
        let mut tris = vec![[0, 1, 2]; LAYERS];
        tris.push([0, 1, 3]);
        let live = vec![true; tris.len()];
        let vt = [vec![], vec![], vec![], vec![LAYERS as u32], vec![]];
        let mut screen = Screen::new(&pos, &tris, &live);
        let before = screen.rays.clone();
        // Most of the new triangle saturates existing rays. Only the strip
        // outside the stack counts, and it adds backs on previously empty rays.
        for _ in 0..2 {
            assert!(!screen.accept(3, 4, pos[4], &pos, &tris, &vt, &live, |_| false));
            assert_eq!(screen.rays, before);
        }
    }

    #[test]
    fn decimate_fold_trials_match_rebuilt_layers() {
        let mut seed = 365u32;
        for layers in [63, 64, 65, 72] {
            // Fixed bounds, overlapping sheets and one independently moving corner.
            let mut pos = vec![
                [0., 0., 0.],
                [1., 0., 0.],
                [0., 1., 0.],
                [0., 1., 0.],
                [-4.; 3],
                [4.; 3],
            ];
            let mut tris = vec![[0, 1, 2]; layers - 1];
            tris.push([0, 1, 3]);
            let live = vec![true; layers];
            let mut vt = vec![vec![]; pos.len()];
            vt[3].push((layers - 1) as u32);
            let mut screen = Screen::new(&pos, &tris, &live);
            let mut outcomes = [0; 2];
            for step in 0..32 {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                let np = match step % 4 {
                    0 => [0., 1., 0.5],
                    1 => [0., 0.5, 0.],
                    2 => [0., 1., 0.],
                    _ => [0., (seed % 180) as f64 / 100., (seed >> 31) as f64],
                };
                let before = screen.rays.clone();
                let mut next = pos.clone();
                next[3] = np;
                let rebuilt = Screen::new(&next, &tris, &live);
                let delta: i32 = before
                    .iter()
                    .zip(&rebuilt.rays)
                    .filter(|(a, b)| a.count.max(b.count) <= LAYERS)
                    .map(|(a, b)| backs(b) - backs(a))
                    .sum();
                let ok = screen.accept(3, 5, np, &pos, &tris, &vt, &live, |_| false);
                assert_eq!(ok, delta <= 0, "{layers} layers, step {step}");
                outcomes[ok as usize] += 1;
                let expected = if ok {
                    pos = next;
                    &rebuilt.rays
                } else {
                    &before
                };
                for (ray, want) in screen.rays.iter().zip(expected) {
                    assert_eq!(ray, want, "{layers} layers, step {step}");
                    assert_eq!(backs(ray), backs(want));
                    assert!(ray.hits.windows(2).all(|p| p[0].face < p[1].face));
                }
            }
            assert!(outcomes.iter().all(|&n| n > 0));
        }
    }
}
