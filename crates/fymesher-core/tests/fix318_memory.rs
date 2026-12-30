//! FYM-FIX318: big-mesh memory. A counting global allocator measures the live-bytes peak of one call; the tests hold a
//! lock (the counters are process wide) and run the work in a 1-thread rayon pool.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};
use std::sync::Mutex;

use fymesher_core::bvh::Bvh;
use fymesher_core::clean::{clean, CleanParams};
use fymesher_core::primitives::icosphere;
use fymesher_core::TriMesh;

struct Counting;
static LIVE: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);

// SAFETY: every call is forwarded to the system allocator unchanged; the counters never allocate.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        PEAK.fetch_max(LIVE.fetch_add(l.size(), SeqCst) + l.size(), SeqCst);
        System.alloc(l)
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        LIVE.fetch_sub(l.size(), SeqCst);
        System.dealloc(p, l)
    }
}
#[global_allocator]
static ALLOC: Counting = Counting;

static ONE_AT_A_TIME: Mutex<()> = Mutex::new(());

/// `(peak above the start, bytes the result still holds, result)` of `f` on one rayon thread.
fn measure<T: Send>(f: impl FnOnce() -> T + Send) -> (usize, usize, T) {
    let pool = rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap();
    pool.install(|| {
        let base = LIVE.load(SeqCst);
        PEAK.store(base, SeqCst);
        let r = f();
        (PEAK.load(SeqCst).saturating_sub(base), LIVE.load(SeqCst).saturating_sub(base), r)
    })
}

/// Closed axis box, `n` x `n` quads per side, shared vertices (12 n^2 triangles).
fn closed_box(n: u32) -> TriMesh {
    let mut ids = std::collections::HashMap::new();
    let mut pos = Vec::new();
    let mut tris = Vec::new();
    let mut vert = |c: [u32; 3]| {
        *ids.entry(c).or_insert_with(|| {
            pos.push(c.map(|x| f64::from(x) / f64::from(n)));
            pos.len() as u32 - 1
        })
    };
    for axis in 0..3 {
        let (u, v) = ((axis + 1) % 3, (axis + 2) % 3);
        for side in [0, n] {
            for i in 0..n {
                for j in 0..n {
                    let mut q = [0u32; 4];
                    for (k, (di, dj)) in [(0, 0), (1, 0), (1, 1), (0, 1)].into_iter().enumerate() {
                        let mut c = [0; 3];
                        c[axis] = side;
                        c[u] = i + di;
                        c[v] = j + dj;
                        q[k] = vert(c);
                    }
                    if side == 0 {
                        q.reverse();
                    }
                    tris.push([q[0], q[1], q[2]]);
                    tris.push([q[0], q[2], q[3]]);
                }
            }
        }
    }
    TriMesh::new(pos, tris)
}

#[test]
fn fix318_f2_bvh_build_drops_the_boxes_before_the_ray_copy() {
    let _g = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let m = icosphere(1.0, 7);
    let n = m.n_faces();
    let (pos, tris) = (m.positions, m.triangles);
    let (peak, held, bvh) = measure(move || Bvh::from_parts(pos, tris));
    assert_eq!(bvh.len(), n);
    let extra = (peak - held) as f64 / n as f64;
    assert!(extra < 4.0, "the build holds {extra:.1} bytes per triangle above what the tree keeps");
}

#[test]
fn fix318_f3_clean_of_a_closed_mesh_keeps_no_snapshot_in_memory() {
    let _g = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let closed = closed_box(204); // 499 392 triangles
    let mut open = closed.clone();
    open.triangles.pop();
    let p = CleanParams::default();
    let (pc, _, (_, rep)) = measure(|| clean(&closed, &p, &|_| {}));
    assert!(rep.closed_retry.is_none());
    let (po, _, _) = measure(|| clean(&open, &p, &|_| {}));
    let gap = (pc as f64 - po as f64) / closed.n_faces() as f64;
    println!("peak closed {pc}, open {po}, closed - open {gap:.1} bytes per triangle");
    assert!(gap < 8.0, "closed - open peak = {gap:.1} bytes per triangle (closed {pc}, open {po})");
}

/// FNV-1a over the bit patterns of a mesh.
fn fingerprint(m: &TriMesh) -> u64 {
    let words = m.positions.iter().flat_map(|p| p.map(f64::to_bits)).chain(m.triangles.iter().flat_map(|t| t.map(u64::from)));
    words.fold(0xcbf2_9ce4_8422_2325, |h, w| {
        w.to_le_bytes().iter().fold(h, |h, &b| (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3))
    })
}

/// The retry reads the snapshot back from the scratch file: its output is pinned to the bytes of the in-memory snapshot
/// (the value was recorded on main 18087c58, on FYM-C2's fixture).
#[test]
fn fix318_f3_retry_output_is_the_recorded_one() {
    let _g = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let mut m = icosphere(1.0, 4);
    for (i, p) in m.positions.iter_mut().enumerate() {
        let mut x = ((i as u64).wrapping_mul(2_654_435_761).wrapping_add(12_345)) & 0xffff_ffff;
        x ^= x >> 13;
        x = (x.wrapping_mul(0x5bd1_e995)) & 0xffff_ffff;
        x ^= x >> 15;
        let k = 1.0 + 0.6 * (x as f64 / 4_294_967_296.0 - 0.5);
        *p = [p[0] * k, p[1] * k, p[2] * k];
    }
    let (out, rep) = clean(&m, &CleanParams { eps: 0.08, ..CleanParams::default() }, &|_| {});
    assert!(rep.closed_retry.as_ref().is_some_and(|r| r.accepted), "the retry must run and be accepted");
    println!("retry fingerprint {:#x} faces {}", fingerprint(&out), out.n_faces());
    assert_eq!(fingerprint(&out), RETRY_FINGERPRINT);
}
const RETRY_FINGERPRINT: u64 = 0x073d_d6b5_325c_e0cd;
