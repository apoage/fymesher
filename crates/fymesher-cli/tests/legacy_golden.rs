//! FYM-L1a: golden capture of the legacy CLI's outputs, recorded BEFORE the module/router migration
//! (docs/design/ROUTER_v01.md section 1.5 "Byte-identity of the migration", lane L1a of section 6.1, plus the
//! REV-FYM-A1 review's corrected L1a row). The migration (L1b) must change NO output byte: this test runs the REAL
//! `fymesher` binary on meshes generated here (no mesh blobs are committed), hashes every output file, stdout and
//! stderr, and compares with `tests/golden/legacy_v1.json`.
//!
//! Modes:
//! - normal: compare. `libm_profile` selects a fixed delta for two measured trig implementations before comparison.
//!   Per mismatch it prints the invocation, which output differed, the old and new hash, and the
//!   path of the run directory, which is then KEPT (deleted on success).
//! - `FYM_GOLDEN_UPDATE=1 cargo test -p fymesher-cli --test legacy_golden`: rewrites the golden file (sorted keys, one
//!   entry per line, so diffs are reviewable). Refuses when the binary lacks route B (the file would lose entries).
//! - `FYM_GOLDEN_BIN=<path to fymesher>`: runs that binary instead of the test build's (e.g. the dev-profile
//!   `target/debug/fymesher` or `target/release/fymesher`); same golden file. The gate uses the test profile (opt-level 2,
//!   19-39 s); an opt-0 `target/debug/fymesher` takes about 200 s.
//!
//! Every invocation runs once with `RAYON_NUM_THREADS=1`; the ten cases in `SAMPLE_4_THREADS` run a second time with
//! `RAYON_NUM_THREADS=4` and must give the same hashes. Invocations run in parallel (one process per worker thread,
//! each single-threaded), with the run root as the working directory and relative paths only.
//!
//! Hash: FNV-1a 64 (the determinism harness' hash), written as 16 hex digits. Mesh and binary files: the raw bytes.
//! JSON (stdout and `*.json` files) and stderr: after the normalisation in the block "Normalisation" below, the one
//! place that lists what is removed.
//!
//! PLATFORM NOTE: the hashes are for x86_64 Linux with the toolchain pinned by rust-toolchain(.toml) / CI and the
//! dependency versions in Cargo.lock (debug and release give the same bytes: Rust never contracts or reorders float
//! operations at any opt-level). What can legitimately change them without a behaviour change: float code generation on
//! another target (aarch64 FMA use inside libm / faer kernels, different `f64::sin`/`cos` libm implementations), a
//! dependency bump (faer, gltf, serde_json's float printing, rayon's split points where a reduction is order
//! sensitive), or a different std float formatting. Such a change is regenerated with FYM_GOLDEN_UPDATE=1 on the
//! unmigrated code first, never together with a code move.
//!
//! The `#[ignore]`d `legacy_rss_baseline` records the peak-RSS baseline (not a hash) in
//! `tests/golden/legacy_rss_v1.json`; see its doc comment.

use fymesher_core::primitives::icosphere;
use fymesher_core::TriMesh;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Arc, Mutex};

const FORMAT: &str = "fymesher-legacy-golden/1";

// ---------------------------------------------------------------------------------------------------------------------
// Normalisation: the ONE place listing what is removed before hashing.
// ---------------------------------------------------------------------------------------------------------------------

/// JSON object members whose VALUE is masked (at any depth) in every JSON output: stdout and `*.json` files. The key
/// stays, so renaming, adding or removing such a member still changes the hash. A scalar value becomes the string
/// [`VOLATILE_PLACEHOLDER`]; an object or array value keeps its keys and shape, with every scalar inside masked.
/// A key is volatile only when it is in this EXACT list (the 16 keys found in the outputs of the legacy CLI: wall-clock
/// floats and MB). A key that contains `seconds` or `rss` but is NOT in the list is not masked and FAILS the test
/// ([`suspect_key`]), so a new timing member is noticed instead of silently masked or silently hashed.
const VOLATILE_KEYS_EXACT: &[&str] = &[
    "seconds", "peak_rss_mb", "seconds_total", "seconds_constraints", "seconds_assemble", "seconds_factor", "seconds_solve",
    "seconds_smooth", "seconds_position", "seconds_extract", "seconds_field", "seconds_work", "seconds_features",
    "seconds_predecimate", "load_seconds", "solve_seconds",
];
/// Output keys containing `seconds` / `rss` that are not in [`VOLATILE_KEYS_EXACT`] (collected by the normaliser).
static SUSPECT_KEYS: Mutex<BTreeSet<String>> = Mutex::new(BTreeSet::new());
fn is_suspect(k: &str) -> bool {
    !VOLATILE_KEYS_EXACT.contains(&k) && (k.contains("seconds") || k.contains("rss"))
}
fn suspect_key(k: &str) {
    if is_suspect(k) {
        SUSPECT_KEYS.lock().unwrap().insert(k.to_string());
    }
}
const VOLATILE_PLACEHOLDER: &str = "<V>";
/// Absolute paths: every invocation runs with the run root as its working directory and gets relative paths only, so
/// outputs hold none. As a guard, the absolute run root inside JSON / stdout / stderr text becomes this placeholder.
const ROOT_PLACEHOLDER: &str = "<ROOT>";
/// stderr: clean's log prefix `[    1.2s] ` becomes `[<T>s] ` (its width depends on the value), then every duration token
/// (a decimal number directly followed by `s`, e.g. "done in 3.1s") becomes `<T>s`. No line is dropped: warnings,
/// notes, errors and progress lines are all hashed.
const STDERR_RULE: &str = "clean's '[ N.Ns] ' prefix -> '[<T>s] '; every '<digits>.<digits>s' duration token -> '<T>s'; no line dropped";

fn fnv(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf29ce484222325u64, |h, &b| (h ^ b as u64).wrapping_mul(0x100000001b3))
}

fn hex(h: u64) -> String {
    format!("{h:016x}")
}

fn volatile(key: &[u8]) -> bool {
    let k = std::str::from_utf8(key).unwrap_or("");
    suspect_key(k);
    VOLATILE_KEYS_EXACT.contains(&k)
}

/// Text-preserving JSON filter: copies the document byte for byte except the VALUES under a volatile key, which are
/// masked (see [`VOLATILE_KEYS_EXACT`]). Formatting, keys and key order stay as written, so a formatting, ordering or
/// key change still shows.
struct Js<'a> {
    s: &'a [u8],
    i: usize,
}

impl Js<'_> {
    fn ws(&mut self, out: &mut Vec<u8>) {
        while self.i < self.s.len() && matches!(self.s[self.i], b' ' | b'\n' | b'\r' | b'\t') {
            out.push(self.s[self.i]);
            self.i += 1;
        }
    }
    /// Copies a string literal (or skips it, when `copy` is false); returns the span of its content.
    fn string(&mut self, out: &mut Vec<u8>, copy: bool) -> (usize, usize) {
        let st = self.i;
        self.i += 1;
        while self.s[self.i] != b'"' {
            if self.s[self.i] == b'\\' {
                self.i += 1;
            }
            self.i += 1;
        }
        self.i += 1;
        if copy {
            out.extend_from_slice(&self.s[st..self.i]);
        }
        (st + 1, self.i - 1)
    }
    /// One value; with `mask`, every scalar in it (at any depth) is written as the placeholder string.
    fn value(&mut self, out: &mut Vec<u8>, mask: bool) {
        match self.s[self.i] {
            b'{' => self.object(out, mask),
            b'[' => self.array(out, mask),
            b'"' => {
                self.string(out, !mask);
                if mask {
                    out.extend_from_slice(format!("\"{VOLATILE_PLACEHOLDER}\"").as_bytes());
                }
            }
            _ => {
                let st = self.i;
                while self.i < self.s.len() && !matches!(self.s[self.i], b',' | b'}' | b']' | b' ' | b'\n' | b'\r' | b'\t') {
                    self.i += 1;
                }
                if mask {
                    out.extend_from_slice(format!("\"{VOLATILE_PLACEHOLDER}\"").as_bytes());
                } else {
                    out.extend_from_slice(&self.s[st..self.i]);
                }
            }
        }
    }
    fn array(&mut self, out: &mut Vec<u8>, mask: bool) {
        out.push(b'[');
        self.i += 1;
        self.ws(out);
        if self.s[self.i] == b']' {
            out.push(b']');
            self.i += 1;
            return;
        }
        loop {
            self.value(out, mask);
            self.ws(out);
            let c = self.s[self.i];
            out.push(c);
            self.i += 1;
            if c == b']' {
                return;
            }
            self.ws(out);
        }
    }
    fn object(&mut self, out: &mut Vec<u8>, mask: bool) {
        out.push(b'{');
        self.i += 1;
        self.ws(out);
        if self.s[self.i] == b'}' {
            out.push(b'}');
            self.i += 1;
            return;
        }
        loop {
            let (a, b) = self.string(out, true);
            let m = mask || volatile(&self.s[a..b]);
            self.ws(out);
            out.push(b':');
            self.i += 1;
            self.ws(out);
            self.value(out, m);
            self.ws(out);
            let c = self.s[self.i];
            out.push(c);
            self.i += 1;
            if c == b'}' {
                return;
            }
            self.ws(out);
        }
    }
}

fn replace_root(bytes: Vec<u8>, root: &str) -> Vec<u8> {
    match String::from_utf8(bytes) {
        Ok(t) if t.contains(root) => t.replace(root, ROOT_PLACEHOLDER).into_bytes(),
        Ok(t) => t.into_bytes(),
        Err(e) => e.into_bytes(),
    }
}

/// JSON with the volatile values masked (formatting kept); anything that is not valid JSON: unchanged.
fn norm_json(bytes: &[u8], root: &str) -> Vec<u8> {
    if serde_json::from_slice::<serde_json::Value>(bytes).is_err() {
        return replace_root(bytes.to_vec(), root);
    }
    let mut out = Vec::with_capacity(bytes.len());
    let mut p = Js { s: bytes, i: 0 };
    p.ws(&mut out);
    p.value(&mut out, false);
    out.extend_from_slice(&bytes[p.i..]);
    replace_root(out, root)
}

/// `line` with every duration token (`<digits>.<digits>s`; NOT glued on the left to a letter, digit, `_`, `/`, `-` or `.`,
/// nor on the right to a letter or digit) replaced by `<T>s`.
fn mask_durations(line: &str) -> String {
    let b = line.as_bytes();
    let mut out = String::with_capacity(line.len());
    let (mut i, mut copied) = (0, 0);
    while i < b.len() {
        if b[i].is_ascii_digit() && (i == 0 || !(b[i - 1].is_ascii_alphanumeric() || matches!(b[i - 1], b'_' | b'/' | b'-' | b'.'))) {
            let mut j = i;
            while j < b.len() && b[j].is_ascii_digit() {
                j += 1;
            }
            if j + 1 < b.len() && b[j] == b'.' && b[j + 1].is_ascii_digit() {
                j += 1;
                while j < b.len() && b[j].is_ascii_digit() {
                    j += 1;
                }
                if j < b.len() && b[j] == b's' && (j + 1 == b.len() || !b[j + 1].is_ascii_alphanumeric()) {
                    out.push_str(&line[copied..i]);
                    out.push_str("<T>");
                    copied = j; // the 's' is kept
                }
            }
            i = j.max(i + 1);
        } else {
            i += 1;
        }
    }
    out.push_str(&line[copied..]);
    out
}

/// Length of clean's log prefix in its exact form `[ *\d+\.\ds] ` (spaces, digits, '.', ONE digit, "s] "), else None.
fn clean_prefix_len(l: &str) -> Option<usize> {
    let b = l.as_bytes();
    if b.first() != Some(&b'[') {
        return None;
    }
    let mut i = 1;
    while i < b.len() && b[i] == b' ' {
        i += 1;
    }
    let d = i;
    while i < b.len() && b[i].is_ascii_digit() {
        i += 1;
    }
    if i == d || b.get(i) != Some(&b'.') || !b.get(i + 1).is_some_and(u8::is_ascii_digit) || !l[i + 2..].starts_with("s] ") {
        return None;
    }
    Some(i + 5)
}

fn norm_stderr(bytes: &[u8], root: &str) -> Vec<u8> {
    let t = String::from_utf8_lossy(bytes);
    let mut out = String::new();
    for line in t.lines() {
        let mut l = line;
        if let Some(k) = clean_prefix_len(l) {
            l = &l[k..];
            out.push_str("[<T>s] ");
        }
        out.push_str(&mask_durations(l));
        out.push('\n');
    }
    replace_root(out.into_bytes(), root)
}

// ---------------------------------------------------------------------------------------------------------------------
// Fixtures: generated meshes (written as OBJ with Rust's shortest round-trip float text) + small JSON files.
// ---------------------------------------------------------------------------------------------------------------------

fn obj_text(m: &TriMesh) -> String {
    let mut s = String::new();
    for p in &m.positions {
        writeln!(s, "v {} {} {}", p[0], p[1], p[2]).unwrap();
    }
    for t in &m.triangles {
        writeln!(s, "f {} {} {}", t[0] + 1, t[1] + 1, t[2] + 1).unwrap();
    }
    s
}

/// Closed, capped cylinder as examples/guides/make_cylinder.py (radius 0.3, z in [-0.5, 0.5], same vertex and face
/// order; the float text differs: Rust shortest round-trip instead of %.9g). Fits examples/guides/barrel_v01.json.
fn cylinder(n: usize, m: usize) -> TriMesh {
    let (r, h) = (0.3f64, 1.0f64);
    let mut v = Vec::new();
    let mut f = Vec::new();
    for j in 0..=m {
        let z = -h / 2.0 + h * j as f64 / m as f64;
        for i in 0..n {
            let a = 2.0 * std::f64::consts::PI * i as f64 / n as f64;
            v.push([r * a.cos(), r * a.sin(), z]);
        }
    }
    let (bot, top) = (v.len() as u32, v.len() as u32 + 1);
    v.push([0.0, 0.0, -h / 2.0]);
    v.push([0.0, 0.0, h / 2.0]);
    let (n32, m32) = (n as u32, m as u32);
    for j in 0..m32 {
        for i in 0..n32 {
            let (a, b) = (j * n32 + i, j * n32 + (i + 1) % n32);
            f.push([a, b, b + n32]);
            f.push([a, b + n32, a + n32]);
        }
    }
    for i in 0..n32 {
        let i2 = (i + 1) % n32;
        f.push([bot, i2, i]);
        f.push([top, m32 * n32 + i, m32 * n32 + i2]);
    }
    TriMesh::new(v, f)
}

/// Cube surface subdivided n x n per face, shared vertices (as tests/determinism.rs in fymesher-core).
fn grid_cube(n: usize) -> TriMesh {
    let mut idx: BTreeMap<(usize, usize, usize), u32> = BTreeMap::new();
    let mut pos: Vec<[f64; 3]> = Vec::new();
    let mut tri = Vec::new();
    let mut vid = |c: (usize, usize, usize), pos: &mut Vec<[f64; 3]>| -> u32 {
        *idx.entry(c).or_insert_with(|| {
            pos.push([c.0 as f64 / n as f64 - 0.5, c.1 as f64 / n as f64 - 0.5, c.2 as f64 / n as f64 - 0.5]);
            (pos.len() - 1) as u32
        })
    };
    for axis in 0..3 {
        for side in [0usize, n] {
            for i in 0..n {
                for j in 0..n {
                    let at = |a: usize, b: usize| {
                        let mut c = [0usize; 3];
                        c[axis] = side;
                        c[(axis + 1) % 3] = a;
                        c[(axis + 2) % 3] = b;
                        (c[0], c[1], c[2])
                    };
                    let q = [vid(at(i, j), &mut pos), vid(at(i + 1, j), &mut pos), vid(at(i + 1, j + 1), &mut pos), vid(at(i, j + 1), &mut pos)];
                    if side == 0 {
                        tri.push([q[0], q[2], q[1]]);
                        tri.push([q[0], q[3], q[2]]);
                    } else {
                        tri.push([q[0], q[1], q[2]]);
                        tri.push([q[0], q[2], q[3]]);
                    }
                }
            }
        }
    }
    TriMesh::new(pos, tri)
}

/// Torus with seeded radial noise (2 % of the tube radius), as tests/determinism.rs.
fn noisy_torus() -> TriMesh {
    let (nu, nv) = (48usize, 24usize);
    let (big, small) = (1.0, 0.35);
    let mut st = 42u64;
    let mut rnd = || {
        st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((st >> 11) as f64) / ((1u64 << 53) as f64) - 0.5
    };
    let mut pos = Vec::new();
    for i in 0..nu {
        for j in 0..nv {
            let (u, v) = (i as f64 / nu as f64 * std::f64::consts::TAU, j as f64 / nv as f64 * std::f64::consts::TAU);
            let r = small * (1.0 + 0.04 * rnd());
            pos.push([(big + r * v.cos()) * u.cos(), (big + r * v.cos()) * u.sin(), r * v.sin()]);
        }
    }
    let id = |i: usize, j: usize| ((i % nu) * nv + (j % nv)) as u32;
    let mut tri = Vec::new();
    for i in 0..nu {
        for j in 0..nv {
            let (a, b, c, d) = (id(i, j), id(i + 1, j), id(i + 1, j + 1), id(i, j + 1));
            tri.push([a, b, c]);
            tri.push([a, c, d]);
        }
    }
    TriMesh::new(pos, tri)
}

/// `a` followed by `b` (vertex ids of `b` shifted), `b` transformed by `f`.
fn join(a: &TriMesh, b: &TriMesh, f: impl Fn([f64; 3]) -> [f64; 3]) -> TriMesh {
    let n = a.positions.len() as u32;
    let mut pos = a.positions.clone();
    pos.extend(b.positions.iter().map(|&p| f(p)));
    let mut tri = a.triangles.clone();
    tri.extend(b.triangles.iter().map(|t| [t[0] + n, t[1] + n, t[2] + n]));
    TriMesh::new(pos, tri)
}

/// Keep the faces passing `keep`, drop unreferenced vertices (first-use order).
fn subset(m: &TriMesh, keep: impl Fn(&TriMesh, usize) -> bool) -> TriMesh {
    let mut map = vec![u32::MAX; m.positions.len()];
    let mut pos = Vec::new();
    let mut tri = Vec::new();
    for f in 0..m.triangles.len() {
        if !keep(m, f) {
            continue;
        }
        let mut t = [0u32; 3];
        for k in 0..3 {
            let v = m.triangles[f][k] as usize;
            if map[v] == u32::MAX {
                map[v] = pos.len() as u32;
                pos.push(m.positions[v]);
            }
            t[k] = map[v];
        }
        tri.push(t);
    }
    TriMesh::new(pos, tri)
}

/// Every triangle with its own three vertices (a glTF-style seam-split soup).
fn soup(m: &TriMesh) -> TriMesh {
    let mut pos = Vec::new();
    let mut tri = Vec::new();
    for t in &m.triangles {
        let b = pos.len() as u32;
        for k in 0..3 {
            pos.push(m.positions[t[k] as usize]);
        }
        tri.push([b, b + 1, b + 2]);
    }
    TriMesh::new(pos, tri)
}

/// Closed prism over a polygon whose ten side edges have the turning (= feature) angles `turns` (degrees, the first at
/// vertex 0; the rest of 360 is shared equally by the other nine). Side lengths are corrected (least squares) so the
/// polygon closes; each side is split into `w` columns and `h` rows, caps are fans. Same face pattern as [`cylinder`].
fn prism(first_turn_deg: f64, w: usize, h: usize) -> TriMesh {
    let k = 10usize;
    let rest = (360.0 - first_turn_deg) / (k - 1) as f64;
    // edge j leaves vertex j with direction theta_j; the turn at vertex j (j >= 1) is `rest`, at vertex 0 `first_turn_deg`
    let u: Vec<[f64; 2]> = (0..k).map(|j| {
        let t = (rest * j as f64).to_radians();
        [t.cos(), t.sin()]
    }).collect();
    let (mut s, mut m) = ([0.0f64; 2], [[0.0f64; 2]; 2]);
    for d in &u {
        s[0] += d[0];
        s[1] += d[1];
        for a in 0..2 {
            for b in 0..2 {
                m[a][b] += d[a] * d[b];
            }
        }
    }
    let det = m[0][0] * m[1][1] - m[0][1] * m[1][0];
    let wv = [(m[1][1] * s[0] - m[0][1] * s[1]) / det, (m[0][0] * s[1] - m[1][0] * s[0]) / det];
    let mut poly = vec![[0.0f64; 2]];
    for d in u.iter().take(k - 1) {
        let l = 1.0 - (d[0] * wv[0] + d[1] * wv[1]);
        let p = *poly.last().unwrap();
        poly.push([p[0] + l * d[0], p[1] + l * d[1]]);
    }
    let c = poly.iter().fold([0.0, 0.0], |a, p| [a[0] + p[0] / k as f64, a[1] + p[1] / k as f64]);
    let poly: Vec<[f64; 2]> = poly.iter().map(|p| [(p[0] - c[0]) * 0.3, (p[1] - c[1]) * 0.3]).collect();
    let mut ring = Vec::new();
    for j in 0..k {
        let (a, b) = (poly[j], poly[(j + 1) % k]);
        for s in 0..w {
            let t = s as f64 / w as f64;
            ring.push([a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])]);
        }
    }
    let n = ring.len();
    let mut v = Vec::new();
    let mut f = Vec::new();
    for j in 0..=h {
        let z = -0.5 + j as f64 / h as f64;
        v.extend(ring.iter().map(|p| [p[0], p[1], z]));
    }
    let (bot, top) = (v.len() as u32, v.len() as u32 + 1);
    v.push([0.0, 0.0, -0.5]);
    v.push([0.0, 0.0, 0.5]);
    let (n32, h32) = (n as u32, h as u32);
    for j in 0..h32 {
        for i in 0..n32 {
            let (a, b) = (j * n32 + i, j * n32 + (i + 1) % n32);
            f.push([a, b, b + n32]);
            f.push([a, b + n32, a + n32]);
        }
    }
    for i in 0..n32 {
        let i2 = (i + 1) % n32;
        f.push([bot, i2, i]);
        f.push([top, h32 * n32 + i, h32 * n32 + i2]);
    }
    TriMesh::new(v, f)
}

/// Every vertex moved by a seeded random offset of length `lo..hi` in a random direction.
fn jitter(m: &TriMesh, lo: f64, hi: f64, seed: u64) -> TriMesh {
    let mut st = seed;
    let mut rnd = || {
        st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((st >> 11) as f64) / ((1u64 << 53) as f64)
    };
    let pos = m.positions.iter().map(|p| {
        let d = loop {
            let d = [rnd() * 2.0 - 1.0, rnd() * 2.0 - 1.0, rnd() * 2.0 - 1.0];
            let l = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
            if (0.1..=1.0).contains(&l) {
                break [d[0] / l, d[1] / l, d[2] / l];
            }
        };
        let r = lo + (hi - lo) * rnd();
        [p[0] + r * d[0], p[1] + r * d[1], p[2] + r * d[2]]
    }).collect();
    TriMesh::new(pos, m.triangles.clone())
}

fn double_shell(sub: u32) -> TriMesh {
    let o = icosphere(1.0, sub);
    join(&o, &o, |p| [p[0] * 0.97, p[1] * 0.97, p[2] * 0.97])
}

/// Writes every fixture into `<root>/fx`; returns name -> FNV of its bytes (recorded as `fixture/<name>`).
fn write_fixtures(root: &Path) -> BTreeMap<String, String> {
    let fx = root.join("fx");
    std::fs::create_dir_all(fx.join("guides")).unwrap();
    let mut files: Vec<(String, Vec<u8>)> = Vec::new();
    let mut obj = |name: &str, m: &TriMesh| files.push((format!("{name}.obj"), obj_text(m).into_bytes()));
    let cyl = cylinder(48, 24);
    let ico2 = icosphere(1.0, 2);
    let gc = grid_cube(8);
    obj("ico2", &ico2);
    obj("ico3", &icosphere(1.0, 3));
    obj("ico6", &icosphere(1.0, 6));
    obj("cyl", &cyl);
    obj("cube", &fymesher_core::primitives::cube());
    obj("gridcube", &gc);
    obj("torus", &noisy_torus());
    // two-component assembly: a box and an interpenetrating sphere (off-centre, so nothing is mirror-exact)
    obj("assembly", &join(&grid_cube(6), &icosphere(0.4, 2), |p| [p[0] + 0.6, p[1] + 0.1, p[2] + 0.05]));
    obj("dshell", &double_shell(3));
    obj("ds6", &double_shell(6)); // the design's 163,840-tri double shell (scripts/perf/double_shell_ico.py 6)
    obj("open", &subset(&icosphere(1.0, 3), |m, f| {
        let (a, b, c) = m.tri(f);
        (a[2] + b[2] + c[2]) / 3.0 > -0.3
    }));
    let ico2_soup = soup(&ico2);
    obj("soup", &ico2_soup);
    // a non-manifold edge: a fin triangle on an existing edge of a grid cube (3 faces on that edge)
    let mut nm = grid_cube(4);
    let t0 = nm.triangles[0];
    let (pa, pb) = (nm.positions[t0[0] as usize], nm.positions[t0[1] as usize]);
    nm.positions.push([(pa[0] + pb[0]) * 0.8, (pa[1] + pb[1]) * 0.8, (pa[2] + pb[2]) * 0.8 - 0.3]);
    let nv = nm.positions.len() as u32 - 1;
    nm.triangles.push([t0[0], t0[1], nv]);
    obj("nm", &nm);
    // weld tolerance (REV-FYM-L1a MUST 1): the ico2 soup with every corner copy moved by a seeded 2e-6..4e-6 offset, so
    // --weld 1e-5 merges all copies of a vertex (at most 8e-6 apart) and --weld 1e-6 keeps most of them apart
    obj("jsoup", &jitter(&ico2_soup, 2e-6, 4e-6, 7));
    // pinch vertex + budget exhaustion (MUST 2): two grid cubes sharing one corner (exactly: -0.5 + 1 == 0.5)
    obj("bowtie", &join(&grid_cube(4), &grid_cube(4), |p| [p[0] + 1.0, p[1] + 1.0, p[2] + 1.0]));
    // default feature angle 35 deg (MUST 3): one side edge at 35.5 deg, the other nine at 36.06 deg
    obj("prism", &prism(35.5, 3, 6));
    // an inconsistently oriented closed mesh (remesh refuses it): ico2 with face 0 reversed
    let mut flipped = ico2.clone();
    flipped.triangles[0].swap(1, 2);
    obj("flipped", &flipped);
    // REV-FYM-L1ar: a mesh entirely in the negative octant (GLB accessor min/max)
    let gc4 = grid_cube(4);
    obj("neg", &TriMesh::new(gc4.positions.iter().map(|p| [p[0] - 2.0, p[1] - 2.0, p[2] - 2.0]).collect(), gc4.triangles.clone()));
    // REV-FYM-L1as: a cube of side 2e-5: --weld in 1e-4..1e-3 collapses it (the weld message's number format, R8)
    let cb = fymesher_core::primitives::cube();
    obj("tiny", &TriMesh::new(cb.positions.iter().map(|p| [p[0] * 1e-5, p[1] * 1e-5, p[2] * 1e-5]).collect(), cb.triangles.clone()));
    drop(obj);
    // load_raw refusals (SHOULD 3)
    files.push(("bad/nofaces.obj".into(), b"v 0 0 0\nv 1 0 0\nv 0 1 0\n".to_vec()));
    files.push(("bad/nan.obj".into(), b"v 0 0 0\nv 1 0 0\nv nan 1 0\nf 1 2 3\n".to_vec()));
    files.push(("bad/huge.obj".into(), b"v 0 0 0\nv 1e39 0 0\nv 0 1 0\nf 1 2 3\n".to_vec()));
    files.push(("bad/oob.obj".into(), b"v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\nf 1 2 9\n".to_vec()));
    files.push(("bad/zeroarea.obj".into(), b"v 0 0 0\nv 1 0 0\nv 2 0 0\nf 1 2 3\n".to_vec()));
    files.push(("bad/cube.ply".into(), b"ply\nformat ascii 1.0\nend_header\n".to_vec()));
    let repo = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    files.push(("quickstart.obj".into(), std::fs::read(repo.join("examples/quickstart/icosphere.obj")).unwrap()));
    // GLB inputs through the core writer (float32 positions, as glTF props arrive)
    for (name, m) in [("cyl.glb", &cyl), ("soup.glb", &ico2_soup)] {
        let p = fx.join(name);
        fymesher_core::io::save_glb(&p, m).unwrap();
        files.push((name.into(), std::fs::read(&p).unwrap()));
    }
    // REV-FYM-L1as: a .gltf input (JSON + external tet.bin in the same directory): the load_raw extension gate (R1)
    let pb: Vec<u8> = [[0f32, 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]].iter().flat_map(|p| p.iter().flat_map(|x| x.to_le_bytes())).collect();
    let ib: Vec<u8> = [0u32, 2, 1, 0, 1, 3, 0, 3, 2, 1, 2, 3].iter().flat_map(|i| i.to_le_bytes()).collect();
    let tet = format!(concat!(r#"{{"asset":{{"version":"2.0"}},"scene":0,"scenes":[{{"nodes":[0]}}],"nodes":[{{"mesh":0}}],"#,
        r#""meshes":[{{"primitives":[{{"attributes":{{"POSITION":0}},"indices":1}}]}}],"buffers":[{{"byteLength":{},"uri":"tet.bin"}}],"#,
        r#""bufferViews":[{{"buffer":0,"byteOffset":0,"byteLength":{}}},{{"buffer":0,"byteOffset":{},"byteLength":{}}}],"#,
        r#""accessors":[{{"bufferView":0,"componentType":5126,"count":4,"type":"VEC3","min":[0,0,0],"max":[1,1,1]}},"#,
        r#"{{"bufferView":1,"componentType":5125,"count":12,"type":"SCALAR"}}]}}"#), pb.len() + ib.len(), pb.len(), pb.len(), ib.len());
    files.push(("tet.bin".into(), [pb, ib].concat()));
    files.push(("tet.gltf".into(), tet.into_bytes()));
    // every example guide file, plus two derived from barrel_v01 (no symmetry; a symmetry plane the cylinder is not
    // mirror-symmetric at, so the symmetry gate skips it)
    let mut gl: Vec<PathBuf> = std::fs::read_dir(repo.join("examples/guides")).unwrap().map(|e| e.unwrap().path())
        .filter(|p| p.extension().map(|e| e == "json").unwrap_or(false)).collect();
    gl.sort();
    for p in &gl {
        files.push((format!("guides/{}", p.file_name().unwrap().to_str().unwrap()), std::fs::read(p).unwrap()));
    }
    let barrel: serde_json::Value = serde_json::from_slice(&std::fs::read(repo.join("examples/guides/barrel_v01.json")).unwrap()).unwrap();
    let mut nosym = barrel.clone();
    nosym.as_object_mut().unwrap().remove("symmetry");
    let mut asym = barrel.clone();
    asym["symmetry"]["offset"] = serde_json::json!(0.05);
    files.push(("guides_derived/barrel_nosym.json".into(), serde_json::to_string_pretty(&nosym).unwrap().into_bytes()));
    files.push(("guides_derived/barrel_asym.json".into(), serde_json::to_string_pretty(&asym).unwrap().into_bytes()));
    files.push(("guides_derived/bad.json".into(), b"{bad".to_vec()));
    files.push(("views.json".into(), br#"{"views": [[0, 0, 1], [1, 0, 0], [0, 1, 0], [-1, -1, 0.5]]}"#.to_vec()));
    files.push(("frame.json".into(), br#"{"frame": {"scale": 1.25, "offset": [0.01, 0.0, -0.02]}}"#.to_vec()));
    // bench specs: paths relative to the run root (the working directory of every invocation)
    files.push(("bench.json".into(), br#"{"version": 1, "out_dir": "o/bench/out", "dist_samples": 2000,
 "arms": ["tri_iso", "tri_qem", "quad_a", "quad_guides", "route_b_lod0"],
 "props": [{"id": "cylinder", "short": "cyl", "class": "moulded", "clean_high": "fx/cyl.obj", "budgets": [600],
            "guides": "fx/guides/barrel_v01.json"}]}"#.to_vec()));
    files.push(("bench2.json".into(), br#"{"version": 1, "out_dir": "o/bench2/unused", "dist_samples": 2000, "arms": ["tri_iso", "tri_qem"],
 "props": [{"id": "cylinder", "short": "cyl", "class": "moulded", "clean_high": "fx/cyl.obj", "budgets": [600]},
           {"id": "sphere", "short": "ico", "class": "organic", "clean_high": "fx/ico2.obj", "budgets": [200, 80]}]}"#.to_vec()));
    std::fs::create_dir_all(fx.join("guides_derived")).unwrap();
    std::fs::create_dir_all(fx.join("bad")).unwrap();
    let mut h = BTreeMap::new();
    for (name, bytes) in files {
        std::fs::write(fx.join(&name), &bytes).unwrap();
        h.insert(format!("fixture/{name}"), hex(fnv(&bytes)));
    }
    // output-collision inputs (SHOULD 3): a directory with a mesh extension, and a hard link to cube.obj
    std::fs::create_dir_all(fx.join("dir.obj")).unwrap();
    std::fs::hard_link(fx.join("cube.obj"), fx.join("cube_link.obj")).unwrap();
    h.insert("fixture/cube_link.obj".into(), h["fixture/cube.obj"].clone());
    h
}

// ---------------------------------------------------------------------------------------------------------------------
// The invocation table. A case is a list of steps run in order in one directory `o/<case>` (`{c}` in the args);
// cases run in parallel. Args are split on spaces (JSON args are written without spaces). A step named `err*` must
// exit 2 (a refusal: its stdout error JSON and stderr are hashed); every other step must exit 0.
// `{json:PATH:/POINTER}` is replaced by the JSON value at POINTER in the file PATH written by an earlier step.
// ---------------------------------------------------------------------------------------------------------------------

struct Case {
    name: &'static str,
    steps: Vec<(&'static str, &'static str)>,
}

fn c(name: &'static str, steps: &[(&'static str, &'static str)]) -> Case {
    Case { name, steps: steps.to_vec() }
}

/// Cases that run a second time at RAYON_NUM_THREADS=4 (one step each: ten invocations).
const SAMPLE_4_THREADS: &[&str] = &["clean_ds6", "vis_ds6", "remesh_autopre", "quad_torus", "quad_rb_params", "quad_half",
    "decimate_ds6", "features_ds6", "field_predec", "remesh_cyl_guides", "remesh_rm1_t4"];

fn table() -> Vec<Case> {
    vec![
        // ---- heavy single-step cases first (the scheduler takes cases in table order) ----
        c("clean_ds6", &[("s", "clean fx/ds6.obj -o {c}/ds6.glb --report {c}/ds6_report.json")]),
        c("vis_ds6", &[("s", "visibility fx/ds6.obj --scores {c}/scores.json")]),
        c("bench", &[
            ("dry", "bench fx/bench.json --dry-run"),
            ("run", "bench fx/bench.json"),
            ("resume", "bench fx/bench.json"),
            ("only", "bench fx/bench2.json --only ico --out {c}/only"),
        ]),
        c("quad_guides_seam", &[
            ("quad", "quad fx/cyl.obj -o {c}/q --budgets 800,300 --guides fx/guides/barrel_v01.json"),
            ("check_obj_report", "guide-check {c}/q/lod1_quads_v01.obj --guides fx/guides/barrel_v01.json --surface {c}/q/work_v01.glb --s0 {json:{c}/q/quad_report.json:/report/guides/s0} --report {c}/q/quad_report.json --lod 1"),
            ("check_glb", "guide-check {c}/q/lod0_v01.glb --guides fx/guides/barrel_v01.json --surface {c}/q/work_v01.glb --s0 0.05"),
            ("check_params", "guide-check {c}/q/lod0_quads_v01.obj --guides fx/guides/barrel_v01.json --surface {c}/q/work_v01.glb --s0 0.05 --params {\"check_tol_rel\":0.01}"),
            ("work_guides", "quad fx/cyl.obj -o {c}/qw --budgets 600 --work {c}/q/work_v01.glb --guides fx/guides/barrel_v01.json"),
        ]),
        c("quad_cyl_work", &[
            ("quad", "quad fx/cyl.obj -o {c}/q --budgets 800,300"),
            ("work", "quad fx/cyl.obj -o {c}/qw --budgets 500 --work {c}/q/work_v01.glb"),
        ]),
        c("quad_rb_cyl", &[
            ("quad", "quad fx/cyl.obj -o {c}/q --budgets 800,300 --backend route-b"),
            ("work", "quad fx/cyl.obj -o {c}/qw --budgets 500 --backend route-b --work {c}/q/work_v01.glb"),
        ]),
        c("quad_guides_asym", &[
            ("quad", "quad fx/cyl.obj -o {c}/q --budgets 800 --guides fx/guides_derived/barrel_asym.json"),
            ("check_report", "guide-check {c}/q/lod0_quads_v01.obj --guides fx/guides_derived/barrel_asym.json --surface {c}/q/work_v01.glb --s0 {json:{c}/q/quad_report.json:/report/guides/s0} --report {c}/q/quad_report.json --lod 0"),
        ]),
        // pre-decimate rule (40 t).max(60000): t = 500 pins the 60000 floor, t = 1600 pins the factor (64000 < 81920)
        c("remesh_autopre", &[("s", "remesh fx/ico6.obj -o {c}/out.obj --target-faces 500")]),
        c("remesh_autopre_factor", &[("s", "remesh fx/ico6.obj -o {c}/out.obj --target-faces 1600")]),
        c("quad_torus", &[("s", "quad fx/torus.obj -o {c}/q --budgets 600")]),
        c("quad_rb_params", &[("s", "quad fx/torus.obj -o {c}/q --budgets 600 --backend route-b --mode quad --rb-params {\"select\":false}")]),
        c("quad_half", &[("s", "quad fx/cyl.obj -o {c}/q --budgets 800 --guides fx/guides/barrel_v01.json --params {\"guide\":{\"symmetry_mode\":\"half\"}}")]),
        c("quad_nosym", &[("s", "quad fx/cyl.obj -o {c}/q --budgets 800,300 --guides fx/guides_derived/barrel_nosym.json")]),
        c("quad_cyl_quad", &[("s", "quad fx/cyl.obj -o {c}/q --mode quad --budgets 600")]),
        c("quad_ico3", &[("s", "quad fx/ico3.obj -o {c}/q --budgets 400")]),
        c("quad_gridcube", &[("s", "quad fx/gridcube.obj -o {c}/q --budgets 300,100")]),
        c("quad_params", &[("s", "quad fx/cyl.obj -o {c}/q --budgets 500 --params {\"feature_angle\":25,\"relax_iters\":2}")]),
        c("quad_open", &[("s", "quad fx/open.obj -o {c}/q --budgets 400")]),
        c("quad_assembly", &[("s", "quad fx/assembly.obj -o {c}/q --budgets 600")]),
        c("remesh_quad", &[("s", "remesh fx/cyl.obj -o {c}/rq --mode quad --target-faces 600")]),
        c("remesh_quad_dominant_guides", &[("s", "remesh fx/cyl.obj -o {c}/rq --mode quad-dominant --target-faces 600 --guides fx/guides/barrel_v01.json")]),
        c("remesh_quad_rb_guides", &[("s", "remesh fx/cyl.obj -o {c}/rq --mode quad --target-faces 600 --backend route-b --guides fx/guides/barrel_v01.json")]),
        c("remesh_quad_ignored", &[("s", "remesh fx/ico3.obj -o {c}/rq --mode quad-dominant --target-faces 400 --weld 0 --iterations 3 --features voting")]),
        c("quad_errors", &[
            ("err_budgets", "quad fx/cube.obj -o {c}/x --budgets 0"),
            ("err_out_is_file", "quad fx/cube.obj -o fx/frame.json --budgets 10"),
            ("err_rb_guides", "quad fx/cube.obj -o {c}/x --budgets 10 --backend route-b --guides fx/guides/barrel_v01.json"),
            ("err_backend", "quad fx/cube.obj -o {c}/x --budgets 10 --backend route-c"),
            ("err_remesh_ext", "remesh fx/cube.obj -o {c}/x.obj --mode quad --target-faces 100"),
            ("err_remesh_nobudget", "remesh fx/cube.obj -o {c}/rqx --mode quad"),
        ]),
        c("decimate_ds6", &[("s", "decimate fx/ds6.obj -o {c}/ds6.glb --target-faces 5000")]),
        c("features_ds6", &[("s", "features fx/ds6.obj --mode voting")]),
        c("field_predec", &[("s", "field fx/torus.obj -o {c}/f --predecimate 1000 --features dihedral --feature-angle 30")]),
        c("remesh_cyl_guides", &[("s", "remesh fx/cyl.obj -o {c}/out.obj --target-faces 1000 --guides fx/guides/barrel_v01.json")]),
        c("field", &[
            ("default", "field fx/cyl.obj -o {c}/f1"),
            ("none_nothin", "field fx/ico3.obj -o {c}/f3 --features none --thin-bands 0"),
            ("nms_guides", "field fx/cyl.obj -o {c}/f4 --parallel-nms 1.5 --guides fx/guides/barrel_v01.json --thin-min-edges 5"),
            ("raw_params", "field fx/gridcube.obj -o {c}/f5 --weld -1 --feature-params {\"angle_hi\":30} --params {\"hard_features\":false}"),
        ]),
        c("clean", &[
            ("dshell_report", "clean fx/dshell.obj -o {c}/a.obj --report {c}/a.json"),
            ("assembly_report", "clean fx/assembly.obj -o {c}/b.glb --report {c}/b.json"),
            ("nm", "clean fx/nm.obj -o {c}/c.obj"),
            ("open_report", "clean fx/open.obj -o {c}/d.obj --report {c}/d.json"),
            ("soup", "clean fx/soup.obj -o {c}/e.obj"),
            ("glb", "clean fx/cyl.glb -o {c}/f.glb"),
            ("params_open", "clean fx/open.obj -o {c}/g.obj --params {\"passes\":1,\"seal\":false}"),
            ("params_soup", "clean fx/soup.obj -o {c}/h.obj --params {\"weld\":0.0001}"),
            ("err_params", "clean fx/cube.obj -o {c}/x.obj --params {oops"),
        ]),
        c("visibility", &[
            ("dshell", "visibility fx/dshell.obj"),
            ("dirs16", "visibility fx/assembly.obj --dirs 16"),
            ("cone_ground", "visibility fx/cyl.obj --cone z,60 --ground-z -0.5"),
            ("cone_vec", "visibility fx/cyl.obj --cone 1,1,0,45 --dirs 32"),
            ("views", "visibility fx/gridcube.obj --views fx/views.json"),
            ("seed_eps", "visibility fx/torus.obj --seed 7 --eps 0.001"),
            ("weld_soup", "visibility fx/soup.obj --weld 0.000001 --scores {c}/ws.json -o {c}/ws.obj"),
            ("outputs", "visibility fx/dshell.obj --scores {c}/s.json --glb {c}/v.glb -o {c}/m.glb"),
            ("nm", "visibility fx/nm.obj --scores {c}/nm.json"),
            ("open", "visibility fx/open.obj --glb {c}/open.glb"),
            ("err_odd", "visibility fx/cube.obj --dirs 7"),
            ("err_dirs_max", "visibility fx/cube.obj --dirs 5000"),                                               // R2
            ("err_glb_ext", "visibility fx/cube.obj --glb {c}/x.obj"),
            ("err_same", "visibility fx/cube.obj -o fx/cube.obj"),
        ]),
        c("remesh_a", &[
            ("cyl_faces", "remesh fx/cyl.obj -o {c}/a.obj --target-faces 1000"),
            ("torus_edge", "remesh fx/torus.obj -o {c}/b.obj --target-edge 0.1"),
            ("ico3_default", "remesh fx/ico3.obj -o {c}/c.obj"),
            ("gridcube_rel_dihedral", "remesh fx/gridcube.obj -o {c}/d.obj --target-rel 0.05 --features dihedral"),
            ("cyl_predec", "remesh fx/cyl.obj -o {c}/e.obj --target-faces 600 --predecimate 1500"),
            ("torus_nobudget", "remesh fx/torus.obj -o {c}/f.obj --target-faces 200 --budget-iterations 0"),
        ]),
        // FYM-RM1 / RM1f: the opt-in guarded budget remesh (--guarded), which repairs input first; the default keeps the
        // pre-RM1 refusal (err_nm / err_remesh_flipped, and err_nm_default here)
        c("remesh_rm1", &[
            ("err_nm_default", "remesh fx/nm.obj -o {c}/x.obj --target-faces 100"),
            ("flipped_guarded", "remesh fx/flipped.obj -o {c}/y.obj --target-faces 100 --guarded"),
            ("cyl_guarded", "remesh fx/cyl.obj -o {c}/a.obj --target-faces 1000 --guarded"),
            ("open_guarded", "remesh fx/open.obj -o {c}/k.obj --target-faces 600 --guarded"),
            ("assembly_guarded", "remesh fx/assembly.obj -o {c}/n.obj --target-faces 800 --guarded"),
            ("ico6_guarded", "remesh fx/ico6.obj -o {c}/z.obj --target-faces 500 --guarded"),
            ("nm_guarded", "remesh fx/nm.obj -o {c}/w.obj --target-faces 100 --guarded"),
        ]),
        c("remesh_rm1_t4", &[("s", "remesh fx/cyl.obj -o {c}/out.obj --target-faces 1000 --guarded")]),
        c("remesh_b", &[
            ("ico2_refine", "remesh fx/ico2.obj -o {c}/g.obj --target-faces 2000"),
            ("cyl_angle_iter", "remesh fx/cyl.obj -o {c}/i.obj --target-faces 800 --feature-angle 20 --iterations 3"),
            ("soup_weld", "remesh fx/soup.obj -o {c}/j.obj --target-faces 500 --weld 0.000001"),
            ("open", "remesh fx/open.obj -o {c}/k.obj --target-faces 600"),
            ("dshell", "remesh fx/dshell.obj -o {c}/l.obj --target-faces 1500"),
            ("glb", "remesh fx/cyl.glb -o {c}/m.glb --target-faces 700"),
            ("assembly", "remesh fx/assembly.obj -o {c}/n.obj --target-faces 800"),
            ("quickstart", "remesh fx/quickstart.obj -o {c}/q.obj --target-faces 500"),
            ("err_nm", "remesh fx/nm.obj -o {c}/x.obj --target-faces 100"),
            ("err_mode", "remesh fx/cube.obj -o {c}/x.obj --mode hex"),
        ]),
        // FYM-DC1: the pre-DC1 plain decimate (= builtin:decimate, which keeps those defaults) for the router cases
        c("decimate_legacy", &[
            ("gridcube", "decimate fx/gridcube.obj -o {c}/gc.obj --target-faces 200 --crease-deg 35 --crease-weight 100 --max-normal-turn-deg 60 --stall-recovery off"),
            ("cyl", "decimate fx/cyl.obj -o {c}/cyl.obj --target-faces 500 --crease-deg 35 --crease-weight 100 --max-normal-turn-deg 60 --stall-recovery off"),
            ("torus", "decimate fx/torus.obj -o {c}/torus.obj --target-faces 300 --crease-deg 35 --crease-weight 100 --max-normal-turn-deg 60 --stall-recovery off"),
            ("open", "decimate fx/open.obj -o {c}/open.obj --target-faces 400 --crease-deg 35 --crease-weight 100 --max-normal-turn-deg 60 --stall-recovery off"),
            ("assembly", "decimate fx/assembly.obj -o {c}/asm.obj --target-faces 300 --crease-deg 35 --crease-weight 100 --max-normal-turn-deg 60 --stall-recovery off"),
            ("prism", "decimate fx/prism.obj -o {c}/d.obj --target-faces 150 --crease-deg 35 --crease-weight 100 --max-normal-turn-deg 60 --stall-recovery off"),
        ]),
        c("decimate", &[
            ("gridcube", "decimate fx/gridcube.obj -o {c}/gc.obj --target-faces 200"),
            ("cyl", "decimate fx/cyl.obj -o {c}/cyl.obj --target-faces 500"),
            ("glb_crease", "decimate fx/cyl.glb -o {c}/cyl_cr.glb --target-faces 500 --crease-deg 20 --crease-weight 10"),
            ("torus", "decimate fx/torus.obj -o {c}/torus.obj --target-faces 300"),
            ("nm", "decimate fx/nm.obj -o {c}/nm.obj --target-faces 100"),
            ("dshell", "decimate fx/dshell.obj -o {c}/ds.obj --target-faces 1000"),
            ("open", "decimate fx/open.obj -o {c}/open.obj --target-faces 400"),
            ("assembly", "decimate fx/assembly.obj -o {c}/asm.obj --target-faces 300"),
            ("soup", "decimate fx/soup.obj -o {c}/soup.obj --target-faces 200"),
            ("over_target", "decimate fx/cube.obj -o {c}/cube.obj --target-faces 100"),
            ("work_default", "decimate fx/cyl.obj -o {c}/w0.obj --target-faces 500 --work {}"),
            ("work_chains_fair", "decimate fx/torus.obj -o {c}/w1.obj --target-faces 400 --work {\"creases\":\"chains\",\"fair\":true}"),
            ("work_none", "decimate fx/gridcube.obj -o {c}/w2.glb --target-faces 200 --work {\"creases\":\"none\",\"min_edge_rel\":0.2}"),
            ("err_ext", "decimate fx/cube.obj -o {c}/x.ply --target-faces 4"),
        ]),
        c("features", &[
            ("dihedral", "features fx/gridcube.obj"),
            ("dihedral_angle", "features fx/cyl.obj --angle 20"),
            ("dihedral_dump", "features fx/gridcube.obj --dump {c}/dihedral_edges.json"),
            ("voting_dump", "features fx/gridcube.obj --mode voting --dump {c}/voting_edges.json"),
            ("voting_torus", "features fx/torus.obj --mode voting"),
            ("voting_params", "features fx/cyl.obj --mode voting --params {\"angle_hi\":30,\"rings\":2}"),
            ("voting_guides", "features fx/cyl.obj --mode voting --guides fx/guides/barrel_v01.json --dump {c}/vg.json"),
            ("raw_soup", "features fx/soup.obj --weld -1 --dump {c}/raw.json"),
            ("weld_soup", "features fx/soup.obj --weld 0.000001 --mode voting"),
            ("nm", "features fx/nm.obj --mode voting"),
            ("open", "features fx/open.obj --dump {c}/open.json"),
            ("assembly", "features fx/assembly.obj --mode voting"),
            ("err_mode", "features fx/cube.obj --mode nope"),
        ]),
        c("info", &[
            ("ico2", "info fx/ico2.obj"),
            ("cube", "info fx/cube.obj"),
            ("cyl_glb", "info fx/cyl.glb"),
            ("soup", "info fx/soup.obj"),
            ("soup_weld", "info fx/soup.obj --weld 0.000001"),
            ("soup_glb_weld", "info fx/soup.glb --weld 0.00001"),
            ("tet_gltf", "info fx/tet.gltf"),                                                                     // R1
            ("nm", "info fx/nm.obj"),
            ("open", "info fx/open.obj"),
            ("dshell", "info fx/dshell.obj"),
            ("assembly", "info fx/assembly.obj"),
            ("quickstart", "info fx/quickstart.obj"),
            ("torus_weld_neg", "info fx/torus.obj --weld -1"),
            ("ds6", "info fx/ds6.obj"),
            ("err_missing", "info fx/nope.obj"),
        ]),
        c("metrics", &[
            ("dist", "dist fx/cyl.obj fx/cyl.glb --samples 5000"),
            ("dist_frame", "dist fx/ico3.obj fx/ico2.obj --samples 3000 --cand-bench-frame fx/frame.json"),
            ("dist_default", "dist fx/torus.obj fx/torus.obj"),
            ("score", "score fx/ico3.obj fx/ico2.obj"),
            ("score_weld", "score fx/ico2.obj fx/soup.obj --weld 0.000001"),
            ("score_glb", "score fx/cyl.obj fx/cyl.glb"),
            ("mirror_x", "mirror-asym fx/cyl.obj --samples 5000"),
            ("mirror_z_offset", "mirror-asym fx/cyl.obj --axis z --offset 0.1 --samples 5000"),
            ("mirror_y_default", "mirror-asym fx/assembly.obj --axis y"),
            ("err_mirror_axis", "mirror-asym fx/cyl.obj --axis w"),
        ]),
        c("validate_guides", &[
            ("barrel_v01", "validate-guides fx/guides/barrel_v01.json"),
            ("barrel_hoops_v02", "validate-guides fx/guides/barrel_hoops_v02.json"),
            ("barrel_hoops_v03", "validate-guides fx/guides/barrel_hoops_v03.json"),
            ("barrel_hoops_v04", "validate-guides fx/guides/barrel_hoops_v04.json"),
            ("barrel_hoops_v05", "validate-guides fx/guides/barrel_hoops_v05.json"),
            ("barrel_hoops_nosym_v02", "validate-guides fx/guides/barrel_hoops_nosym_v02.json"),
            ("barrel_hoops_nosym_v03", "validate-guides fx/guides/barrel_hoops_nosym_v03.json"),
            ("barrel_hoops_nosym_v04", "validate-guides fx/guides/barrel_hoops_nosym_v04.json"),
            ("barrel_hoops_nosym_v05", "validate-guides fx/guides/barrel_hoops_nosym_v05.json"),
            ("shambler_v01", "validate-guides fx/guides/shambler_v01.json"),
            ("shambler_v02", "validate-guides fx/guides/shambler_v02.json"),
            ("nosym", "validate-guides fx/guides_derived/barrel_nosym.json"),
            ("asym", "validate-guides fx/guides_derived/barrel_asym.json"),
            ("err_bad", "validate-guides fx/guides_derived/bad.json"),
        ]),
        // ---- REV-FYM-L1a MUST 1: the weld TOLERANCE (jsoup's copies are 2e-6..4e-6 off: 1e-5 merges, 1e-6 does not) ----
        c("weld_tol", &[
            ("info_1e5", "info fx/jsoup.obj --weld 0.00001"),
            ("info_1e6", "info fx/jsoup.obj --weld 0.000001"),
            ("info_exact", "info fx/jsoup.obj"),
            ("features_1e5", "features fx/jsoup.obj --weld 0.00001 --dump {c}/f5.json"),
            ("features_1e6", "features fx/jsoup.obj --weld 0.000001 --dump {c}/f6.json"),
            ("vis_1e5", "visibility fx/jsoup.obj --weld 0.00001 --scores {c}/v5.json"),
            ("vis_1e6", "visibility fx/jsoup.obj --weld 0.000001 --scores {c}/v6.json -o {c}/v6.obj"),
            ("remesh_1e5", "remesh fx/jsoup.obj -o {c}/r5.obj --target-faces 300 --weld 0.00001"),
        ]),
        // ---- MUST 2: a pinch vertex in remesh + a budget loop that uses all its iterations ----
        c("pinch", &[
            ("remesh", "remesh fx/bowtie.obj -o {c}/r.obj --target-faces 300"),
            ("decimate", "decimate fx/bowtie.obj -o {c}/d.obj --target-faces 100"),
            ("info", "info fx/bowtie.obj"),
            ("field_predec", "field fx/bowtie.obj -o {c}/fb --predecimate 300"),                                   // N3
            ("field_predec_eq", "field fx/bowtie.obj -o {c}/fbe --predecimate 384"),                               // R5 (384 = bowtie faces)
        ]),
        // ---- MUST 3: the 35 deg defaults of features / remesh / field (`decimate` moved to 60 deg in FYM-DC1; prism: one side edge at 35.5 deg, the others at 36.06 deg) ----
        c("angle_default", &[
            ("remesh_voting", "remesh fx/prism.obj -o {c}/rv.obj --target-faces 400"),
            ("remesh_dihedral", "remesh fx/prism.obj -o {c}/rd.obj --target-faces 400 --features dihedral"),
            ("features", "features fx/prism.obj --dump {c}/fd.json"),
            ("features_voting", "features fx/prism.obj --mode voting"),
            ("decimate", "decimate fx/prism.obj -o {c}/d.obj --target-faces 150"),
            ("field", "field fx/prism.obj -o {c}/f"),
            ("field_dihedral", "field fx/prism.obj -o {c}/fd --features dihedral"),
            ("field_predec_angle", "field fx/prism.obj -o {c}/fpa --predecimate 150 --features dihedral --feature-angle 35.8"), // N2
            ("field_nms", "field fx/prism.obj -o {c}/fn --parallel-nms 1.5"),                                      // N6
            ("decimate_neg_glb", "decimate fx/neg.obj -o {c}/neg.glb --target-faces 50"),                          // C3
        ]),
        // ---- SHOULD 3: load refusals (load_raw), the remesh orientation refusal, visibility output collisions ----
        c("load_errors", &[
            ("err_nofaces", "info fx/bad/nofaces.obj"),
            ("err_nan", "info fx/bad/nan.obj"),
            ("err_huge", "info fx/bad/huge.obj"),
            ("err_oob", "info fx/bad/oob.obj"),
            ("err_zeroarea", "info fx/bad/zeroarea.obj"),
            ("err_weld_collapse", "info fx/cube.obj --weld 10"),                                                   // N1
            ("err_weld_tiny", "info fx/tiny.obj --weld 0.0005"),                                                  // R8
            ("err_ply", "info fx/bad/cube.ply"),
            ("err_raw_nan", "features fx/bad/nan.obj --weld -1"),
            ("err_vis_oob", "visibility fx/bad/oob.obj"),
            ("err_remesh_ply", "remesh fx/bad/cube.ply -o {c}/x.obj --target-faces 100"),
            ("err_remesh_flipped", "remesh fx/flipped.obj -o {c}/x.obj --target-faces 100"),
        ]),
        c("vis_outputs", &[
            ("err_scores_glb_same", "visibility fx/cube.obj --scores {c}/same.glb --glb {c}/same.glb"),
            ("err_glb_o_same", "visibility fx/cube.obj --glb {c}/v.glb -o {c}/v.glb"),
            ("err_o_dir", "visibility fx/cube.obj -o fx/dir.obj"),
            ("err_scores_dir", "visibility fx/cube.obj --scores fx/dir.obj"),
            ("err_o_noext", "visibility fx/cube.obj -o {c}"),
            ("err_hardlink", "visibility fx/cube.obj -o fx/cube_link.obj"),
            ("err_scores_views", "visibility fx/gridcube.obj --views fx/views.json --scores fx/views.json"),       // N4
            ("err_cone_dirs", "visibility fx/cube.obj --cone z,60 --dirs 5000"),                                   // N5
        ]),
    ]
}

/// Cases that need the route-B backend (cargo feature `route-b`, on by default).
fn needs_route_b(case: &Case) -> bool {
    case.name == "bench" || case.steps.iter().any(|(_, a)| a.contains("route-b"))
}

fn route_b_built() -> bool {
    cfg!(feature = "route-b")
}

// ---------------------------------------------------------------------------------------------------------------------
// Runner
// ---------------------------------------------------------------------------------------------------------------------

fn hash_tree(dir: &Path, base: &Path, root: &str, out: &mut BTreeMap<String, String>) {
    let mut es: Vec<PathBuf> = match std::fs::read_dir(dir) {
        Ok(r) => r.map(|e| e.unwrap().path()).collect(),
        Err(_) => return,
    };
    es.sort();
    for p in es {
        if p.is_dir() {
            hash_tree(&p, base, root, out);
        } else {
            let b = std::fs::read(&p).unwrap();
            let is_json = p.extension().map(|e| e == "json").unwrap_or(false);
            let h = if is_json { fnv(&norm_json(&b, root)) } else { fnv(&b) };
            out.insert(p.strip_prefix(base).unwrap().to_string_lossy().into_owned(), hex(h));
        }
    }
}

fn expand(arg: &str, case_dir: &str, root: &Path) -> String {
    let a = arg.replace("{c}", case_dir);
    if let Some(inner) = a.strip_prefix("{json:").and_then(|x| x.strip_suffix('}')) {
        let (path, ptr) = inner.split_once(':').unwrap();
        let v: serde_json::Value = serde_json::from_slice(&std::fs::read(root.join(path)).unwrap()).unwrap();
        return v.pointer(ptr).unwrap_or_else(|| panic!("{ptr} missing in {path}")).to_string();
    }
    a
}

struct RunOut {
    hashes: BTreeMap<String, String>,
    invocations: BTreeMap<String, String>,
    /// step id -> (expected exit, actual exit)
    exits: Vec<(String, i32, i32)>,
}

fn run_case(bin: &Path, root: &Path, case: &Case, threads: usize) -> RunOut {
    let case_dir = format!("o/{}", case.name);
    let abs_case = root.join(&case_dir);
    std::fs::create_dir_all(&abs_case).unwrap();
    let root_s = root.to_string_lossy().into_owned();
    let mut r = RunOut { hashes: BTreeMap::new(), invocations: BTreeMap::new(), exits: Vec::new() };
    let mut snap: BTreeMap<String, String> = BTreeMap::new();
    for (step, args) in &case.steps {
        let id = format!("{}/{}", case.name, step);
        let argv: Vec<String> = args.split(' ').map(|a| expand(a, &case_dir, root)).collect();
        let mut cmd = Command::new(bin);
        cmd.args(&argv).current_dir(root).env("RAYON_NUM_THREADS", threads.to_string());
        for (k, _) in std::env::vars() {
            if k.starts_with("FYM_") || k == "RUST_BACKTRACE" || k == "RUST_LOG" {
                cmd.env_remove(k);
            }
        }
        let o = cmd.output().unwrap();
        let code = o.status.code().unwrap_or(-1);
        let want = if step.starts_with("err") { 2 } else { 0 };
        r.exits.push((id.clone(), want, code));
        r.invocations.insert(id.clone(), format!("fymesher {}", args.replace("{c}", &case_dir)));
        r.hashes.insert(format!("{id}/exit"), code.to_string());
        r.hashes.insert(format!("{id}/stdout"), hex(fnv(&norm_json(&o.stdout, &root_s))));
        r.hashes.insert(format!("{id}/stderr"), hex(fnv(&norm_stderr(&o.stderr, &root_s))));
        // every file this step created or changed in the case directory
        let mut now = BTreeMap::new();
        hash_tree(&abs_case, &abs_case, &root_s, &mut now);
        for (f, h) in &now {
            if snap.get(f) != Some(h) {
                r.hashes.insert(format!("{id}/file/{f}"), h.clone());
            }
        }
        for f in snap.keys() {
            if !now.contains_key(f) {
                r.hashes.insert(format!("{id}/deleted/{f}"), "deleted".into());
            }
        }
        snap = now;
    }
    r
}

fn run_all(bin: &Path, root: &Path, cases: Vec<&Case>, threads: usize) -> RunOut {
    let workers = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).clamp(1, 16);
    let next = Arc::new(Mutex::new(0usize));
    let acc = Arc::new(Mutex::new(RunOut { hashes: BTreeMap::new(), invocations: BTreeMap::new(), exits: Vec::new() }));
    std::thread::scope(|s| {
        for _ in 0..workers.min(cases.len()) {
            let (next, acc, cases) = (next.clone(), acc.clone(), &cases);
            s.spawn(move || loop {
                let k = {
                    let mut n = next.lock().unwrap();
                    *n += 1;
                    *n - 1
                };
                let Some(case) = cases.get(k) else { return };
                let r = run_case(bin, root, case, threads);
                let mut a = acc.lock().unwrap();
                a.hashes.extend(r.hashes);
                a.invocations.extend(r.invocations);
                a.exits.extend(r.exits);
            });
        }
    });
    Arc::try_unwrap(acc).ok().unwrap().into_inner().unwrap()
}

/// Files and directories under the run root that no case owns (SHOULD 4 of REV-FYM-L1a): anything outside `o/<case>/`
/// that is not an unchanged fixture, i.e. a file a step wrote next to its input, into `fx/`, into the working directory
/// or under `o/` outside its case dir. Recorded as `outside/<path>` (raw-byte FNV, `dir` for a directory) plus
/// `outside/deleted/<path>` for a vanished fixture and `outside/count`. Steps run in parallel, so the entry names the
/// path, not the step.
fn outside_files(root: &Path, fixtures: &BTreeMap<String, String>, cases: &[&Case]) -> BTreeMap<String, String> {
    fn walk(dir: &Path, root: &Path, out: &mut Vec<(String, Option<Vec<u8>>)>) {
        let mut es: Vec<PathBuf> = std::fs::read_dir(dir).unwrap().map(|e| e.unwrap().path()).collect();
        es.sort();
        for p in es {
            let rel = p.strip_prefix(root).unwrap().to_string_lossy().into_owned();
            if p.is_dir() {
                out.push((rel, None));
                walk(&p, root, out);
            } else {
                out.push((rel, Some(std::fs::read(&p).unwrap())));
            }
        }
    }
    let mut all = Vec::new();
    walk(root, root, &mut all);
    let owned = |rel: &str| cases.iter().any(|c| rel == format!("o/{}", c.name) || rel.starts_with(&format!("o/{}/", c.name)));
    let fixture_dirs = ["o", "fx", "fx/guides", "fx/guides_derived", "fx/bad", "fx/dir.obj"];
    let mut r = BTreeMap::new();
    let mut seen = std::collections::BTreeSet::new();
    for (rel, bytes) in &all {
        if owned(rel) {
            continue;
        }
        match bytes {
            None if fixture_dirs.contains(&rel.as_str()) => {}
            None => {
                r.insert(format!("outside/{rel}"), "dir".to_string());
            }
            Some(b) => {
                let h = hex(fnv(b));
                let fx_key = rel.strip_prefix("fx/").map(|n| format!("fixture/{n}"));
                if let Some(k) = &fx_key {
                    seen.insert(k.clone());
                    if fixtures.get(k) == Some(&h) {
                        continue;
                    }
                }
                r.insert(format!("outside/{rel}"), h);
            }
        }
    }
    for k in fixtures.keys().filter(|k| !seen.contains(*k)) {
        r.insert(format!("outside/deleted/fx/{}", k.strip_prefix("fixture/").unwrap()), "deleted".to_string());
    }
    let n = r.len();
    r.insert("outside/count".into(), n.to_string());
    r
}

fn golden_path() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/golden/legacy_v1.json")
}

fn temp_root(tag: &str) -> PathBuf {
    let t = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
    let p = std::env::temp_dir().join(format!("fym_legacy_golden_{tag}_{}_{t}", std::process::id()));
    std::fs::create_dir_all(&p).unwrap();
    // canonical, so the root-placeholder guard matches what a binary would print after canonicalising
    p.canonicalize().unwrap()
}

fn write_golden(hashes: &BTreeMap<String, String>, invocations: &BTreeMap<String, String>) {
    let doc = serde_json::json!({
        "format": FORMAT,
        "regenerate": "FYM_GOLDEN_UPDATE=1 cargo test --locked -p fymesher-cli --test legacy_golden",
        "platform": "x86_64 Linux, pinned toolchain + Cargo.lock (see the header of crates/fymesher-cli/tests/legacy_golden.rs)",
        "hash": "FNV-1a 64, hex",
        "normalisation": {
            "json_volatile_keys_exact": VOLATILE_KEYS_EXACT,
            "json_volatile_value_placeholder": VOLATILE_PLACEHOLDER,
            "outside": "files / dirs outside o/<case>/ that are not unchanged fixtures: outside/<path>, outside/count",
            "root_placeholder": ROOT_PLACEHOLDER,
            "stderr": STDERR_RULE,
        },
        "threads": {"all": 1, "also_at_4": SAMPLE_4_THREADS},
        "invocations": invocations,
        "hashes": hashes,
    });
    let p = golden_path();
    std::fs::create_dir_all(p.parent().unwrap()).unwrap();
    std::fs::write(&p, serde_json::to_string_pretty(&doc).unwrap() + "\n").unwrap();
}

// Select from independent arithmetic, NEVER from the CLI output or a failed comparison.
// The probes are the first divergent atan2 (non-FMA) and sincos (glibc 2.35) in
// `field fx/prism.obj`. Both the normal and amd64v3 builds of glibc 2.43 use
// the original hashes. Unknown results must also face the original gate.
fn libm_profile() -> Option<&'static str> {
    use std::hint::black_box;
    let a = black_box(0.08563274355255596_f64).atan2(black_box(0.14298535242968052));
    let (_, c) = black_box(black_box(-5.5205368807194315_f64).sin_cos());
    match (a.to_bits(), c.to_bits()) {
        (0x3fe14470015aa98a, 0x3fe722e396861602) => Some("scalar"),
        (0x3fe14470015aa98b, 0x3fe722e396861602) => Some("older"),
        _ => None,
    }
}

// In addition to exact per-profile hashes, bound drift against the reference
// output without committing mesh blobs. The torus can be reindexed, so use
// the second moment about the origin, not a zip of two vertex arrays.
fn check_libm_geometry(root: &Path) {
    for (file, sum, tol) in [("field/f3", -0.8995434170353658, 2e-4), ("angle_default/fpa", 40.55145850955715, 1e-12)] {
        let bytes = std::fs::read(root.join(file).join("field_dirs.f32")).unwrap();
        let (values, tail) = bytes.as_chunks::<4>();
        assert!(tail.is_empty(), "{file}: truncated direction");
        let got: f64 = values.iter().map(|&b| f32::from_le_bytes(b) as f64).sum();
        assert!((got - sum).abs() <= tol, "{file}: direction component sum {got} vs {sum}");
    }
    for (file, faces, quads, moment, tol) in [
        ("quad_ico3/q", 186, 180, 188.08973456901253, 3e-6),
        ("remesh_quad_ignored/rq", 186, 180, 188.08973456901253, 3e-6),
        ("quad_torus/q", 278, 274, 333.7059732018673, 5e-4),
    ] {
        let obj = std::fs::read_to_string(root.join(file).join("lod0_quads_v01.obj")).unwrap();
        let polygons = obj.lines().filter(|s| s.starts_with("f "));
        assert_eq!(polygons.clone().count(), faces, "{file}");
        assert_eq!(polygons.filter(|s| s.split_whitespace().count() == 5).count(), quads, "{file}");
        let got: f64 = obj.lines().filter_map(|s| s.strip_prefix("v ")).flat_map(str::split_whitespace)
            .map(|s| s.parse::<f64>().unwrap().powi(2)).sum();
        assert!((got - moment).abs() <= tol, "{file}: squared radius sum {got} vs {moment}");
    }
}

fn read_golden() -> (BTreeMap<String, String>, BTreeMap<String, String>) {
    let p = golden_path();
    let t = std::fs::read_to_string(&p).unwrap_or_else(|e| panic!("{}: {e} (create it with FYM_GOLDEN_UPDATE=1)", p.display()));
    let v: serde_json::Value = serde_json::from_str(&t).unwrap();
    assert_eq!(v["format"], FORMAT, "golden format");
    let m = |k: &str| -> BTreeMap<String, String> {
        v[k].as_object().unwrap().iter().map(|(a, b)| (a.clone(), b.as_str().unwrap().to_string())).collect()
    };
    let mut hashes = m("hashes");
    if let Some(profile) = libm_profile() {
        let variants: BTreeMap<String, BTreeMap<String, String>> =
            serde_json::from_str(include_str!("golden/legacy_libm.json")).unwrap();
        eprintln!("libm profile {profile}: exact alternate hashes for {} outputs", variants[profile].len());
        for (key, value) in &variants[profile] {
            *hashes.get_mut(key).expect("libm delta without primary golden") = value.clone();
        }
    }
    (hashes, m("invocations"))
}

/// Mismatches between `want` and `got` restricted to keys accepted by `scope`, as printable lines.
fn diff(want: &BTreeMap<String, String>, got: &BTreeMap<String, String>, inv: &BTreeMap<String, String>, kept: &Path,
        scope: &dyn Fn(&str) -> bool) -> Vec<String> {
    let mut out = Vec::new();
    let keys: std::collections::BTreeSet<&String> = want.keys().chain(got.keys()).filter(|k| scope(k)).collect();
    for k in keys {
        let (a, b) = (want.get(k), got.get(k));
        if a == b {
            continue;
        }
        let step: String = k.split('/').take(2).collect::<Vec<_>>().join("/");
        let what = k.split('/').skip(2).collect::<Vec<_>>().join("/");
        let case = k.split('/').next().unwrap();
        out.push(format!(
            "MISMATCH {step}: output '{what}'\n  invocation: {}\n  old: {}\n  new: {}\n  kept dir: {}",
            inv.get(&step).map(String::as_str).unwrap_or("(fixture)"),
            a.map(String::as_str).unwrap_or("(absent)"),
            b.map(String::as_str).unwrap_or("(absent)"),
            match case {
                "fixture" => kept.join("fx").display().to_string(),
                "outside" => kept.display().to_string(),
                _ => kept.join("o").join(case).display().to_string(),
            },
        ));
    }
    out
}

#[test]
fn legacy_golden() {
    // FYM_GOLDEN_BIN: check another build of the CLI (a dev-profile or release binary) against the same golden file
    let bin = std::env::var_os("FYM_GOLDEN_BIN").map(PathBuf::from).unwrap_or_else(|| PathBuf::from(env!("CARGO_BIN_EXE_fymesher")));
    let update = std::env::var("FYM_GOLDEN_UPDATE").map(|v| v == "1").unwrap_or(false);
    let rb = route_b_built();
    assert!(rb || !update, "FYM_GOLDEN_UPDATE needs the route-b feature (default build): the golden file would lose entries");
    let all = table();
    {
        let mut seen = std::collections::BTreeSet::new();
        for c in &all {
            assert!(seen.insert(c.name), "duplicate case {}", c.name);
        }
        for s in SAMPLE_4_THREADS {
            let c = all.iter().find(|c| c.name == *s).unwrap_or_else(|| panic!("sample case {s} missing"));
            assert_eq!(c.steps.len(), 1, "sample case {s}: one step");
        }
    }
    let skipped: Vec<&str> = all.iter().filter(|c| !rb && needs_route_b(c)).map(|c| c.name).collect();
    let cases: Vec<&Case> = all.iter().filter(|c| rb || !needs_route_b(c)).collect();
    let t0 = std::time::Instant::now();
    let root = temp_root("t1");
    let mut hashes = write_fixtures(&root);
    let fixtures = hashes.clone();
    let r1 = run_all(&bin, &root, cases.clone(), 1);
    let t1 = t0.elapsed().as_secs_f64();
    hashes.extend(r1.hashes);
    hashes.extend(outside_files(&root, &fixtures, &cases));
    let invocations = r1.invocations;
    // every step exited as the table says (0, or 2 for err* refusals): never record a crash as golden
    let bad: Vec<String> = r1.exits.iter().filter(|(_, w, g)| w != g).map(|(id, w, g)| format!("{id}: exit {g}, want {w}")).collect();
    // the 4-thread sample
    let sample: Vec<&Case> = cases.iter().copied().filter(|c| SAMPLE_4_THREADS.contains(&c.name)).collect();
    let root4 = temp_root("t4");
    write_fixtures(&root4);
    let r4 = run_all(&bin, &root4, sample.clone(), 4);
    let in_sample = |k: &str| sample.iter().any(|c| k.starts_with(&format!("{}/", c.name)));
    let thread_diff = diff(&hashes, &r4.hashes, &invocations, &root4, &in_sample);
    eprintln!(
        "legacy_golden [{}]: {} invocations in {} cases ({:.1} s at 1 thread), {} re-run at 4 threads ({:.1} s total){}",
        bin.display(), invocations.len(), cases.len(), t1, r4.invocations.len(), t0.elapsed().as_secs_f64(),
        if skipped.is_empty() { String::new() } else { format!("; NOT covered in this build (no route-b): {skipped:?}") }
    );
    let mut fails = Vec::new();
    fails.extend(SUSPECT_KEYS.lock().unwrap().iter().map(|k| format!("output key '{k}' contains 'seconds'/'rss' but is not in VOLATILE_KEYS_EXACT")));
    fails.extend(bad.iter().cloned());
    fails.extend(thread_diff.iter().map(|d| format!("[1 vs 4 threads] {d}")));
    if update {
        assert!(libm_profile().is_none(), "update the primary golden only on the reference libm");
        assert!(fails.is_empty(), "refusing to write the golden file:\n{}", fails.join("\n"));
        write_golden(&hashes, &invocations);
        eprintln!("legacy_golden: wrote {} ({} hashes)", golden_path().display(), hashes.len());
    } else {
        let (want, want_inv) = read_golden();
        let skip = |k: &str| skipped.iter().any(|s| k.starts_with(&format!("{s}/")));
        fails.extend(diff(&want, &hashes, &invocations, &root, &|k| !skip(k)));
        let inv_diff: Vec<String> = want_inv.keys().chain(invocations.keys()).filter(|k| !skip(k))
            .collect::<std::collections::BTreeSet<_>>().into_iter()
            .filter(|k| want_inv.get(*k) != invocations.get(*k))
            .map(|k| format!("TABLE CHANGED {k}: golden '{}' vs test '{}' (regenerate on the unmigrated code)",
                want_inv.get(k).map(String::as_str).unwrap_or("(absent)"), invocations.get(k).map(String::as_str).unwrap_or("(absent)")))
            .collect();
        fails.extend(inv_diff);
        if fails.is_empty() {
            check_libm_geometry(&root.join("o"));
        }
    }
    if fails.is_empty() {
        let _ = std::fs::remove_dir_all(&root);
        let _ = std::fs::remove_dir_all(&root4);
    } else {
        panic!("legacy_golden: {} mismatch(es); run dirs kept: {} and {}\n{}", fails.len(), root.display(), root4.display(), fails.join("\n"));
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// FYM-L1b-3: second golden test (ROUTER_v02 1.5, 6.1 L1b-3) — `fymesher run builtin:X` reproduces the exact output-file
// hashes of `legacy_v1.json` (and exact report JSON payloads for stdout-only metrics) across the golden fixtures.
// ---------------------------------------------------------------------------------------------------------------------

struct RouterFileCase {
    id: &'static str,
    args: Vec<String>,
    /// `(saved_rel_path_in_out_dir, legacy_v1_hash_key)`
    files: Vec<(&'static str, &'static str)>,
    also_4_threads: bool,
}

#[test]
fn router_builtin_golden() {
    let bin = std::env::var_os("FYM_GOLDEN_BIN")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(env!("CARGO_BIN_EXE_fymesher")));
    let (want, _) = read_golden();
    let root = temp_root("router");
    let root_s = root.to_string_lossy().into_owned();
    write_fixtures(&root);

    let barrel_compact = {
        let raw = std::fs::read(root.join("fx/guides/barrel_v01.json")).unwrap();
        let v: serde_json::Value = serde_json::from_slice(&raw).unwrap();
        serde_json::to_string(&v).unwrap()
    };
    let frame_compact = {
        let raw = std::fs::read(root.join("fx/frame.json")).unwrap();
        let v: serde_json::Value = serde_json::from_slice(&raw).unwrap();
        serde_json::to_string(&v["frame"]).unwrap()
    };
    let views_compact = {
        let raw = std::fs::read(root.join("fx/views.json")).unwrap();
        let v: serde_json::Value = serde_json::from_slice(&raw).unwrap();
        serde_json::to_string(&serde_json::json!({"kind": "views", "dirs": v["views"]})).unwrap()
    };

    let s = |xs: &[&str]| -> Vec<String> { xs.iter().map(|x| (*x).to_string()).collect() };
    let file_cases: Vec<RouterFileCase> = vec![
        // ---- builtin:clean ----
        RouterFileCase {
            id: "r_clean_ds6",
            args: s(&["run", "builtin:clean", "fx/ds6.obj", "--set", "out.path=ds6.glb"]),
            files: vec![("ds6.glb", "clean_ds6/s/file/ds6.glb")],
            also_4_threads: true,
        },
        RouterFileCase {
            id: "r_clean_dshell",
            args: s(&["run", "builtin:clean", "fx/dshell.obj", "--set", "out.path=a.obj"]),
            files: vec![("a.obj", "clean/dshell_report/file/a.obj")],
            also_4_threads: false,
        },
        RouterFileCase {
            id: "r_clean_assembly",
            args: s(&["run", "builtin:clean", "fx/assembly.obj", "--set", "out.path=b.glb"]),
            files: vec![("b.glb", "clean/assembly_report/file/b.glb")],
            also_4_threads: false,
        },
        RouterFileCase {
            id: "r_clean_nm",
            args: s(&["run", "builtin:clean", "fx/nm.obj", "--set", "out.path=c.obj"]),
            files: vec![("c.obj", "clean/nm/file/c.obj")],
            also_4_threads: false,
        },
        RouterFileCase {
            id: "r_clean_open",
            args: s(&["run", "builtin:clean", "fx/open.obj", "--set", "out.path=d.obj"]),
            files: vec![("d.obj", "clean/open_report/file/d.obj")],
            also_4_threads: false,
        },
        RouterFileCase {
            id: "r_clean_soup",
            args: s(&["run", "builtin:clean", "fx/soup.obj", "--set", "out.path=e.obj"]),
            files: vec![("e.obj", "clean/soup/file/e.obj")],
            also_4_threads: false,
        },
        RouterFileCase {
            id: "r_clean_glb",
            args: s(&["run", "builtin:clean", "fx/cyl.glb", "--set", "out.path=f.glb"]),
            files: vec![("f.glb", "clean/glb/file/f.glb")],
            also_4_threads: false,
        },
        RouterFileCase {
            id: "r_clean_params_open",
            args: s(&["run", "builtin:clean", "fx/open.obj", "--set", "clean.passes=1", "--set", "clean.seal=false", "--set", "out.path=g.obj"]),
            files: vec![("g.obj", "clean/params_open/file/g.obj")],
            also_4_threads: false,
        },
        RouterFileCase {
            id: "r_clean_params_soup",
            args: s(&["run", "builtin:clean", "fx/soup.obj", "--set", "clean.weld=0.0001", "--set", "out.path=h.obj"]),
            files: vec![("h.obj", "clean/params_soup/file/h.obj")],
            also_4_threads: false,
        },
        // ---- builtin:decimate ----
        RouterFileCase {
            id: "r_decimate_ds6",
            args: s(&["run", "builtin:decimate", "fx/ds6.obj", "--set", "decimate.target_faces=5000", "--set", "out.path=ds6.glb"]),
            files: vec![("ds6.glb", "decimate_ds6/s/file/ds6.glb")],
            also_4_threads: true,
        },
        RouterFileCase {
            id: "r_decimate_gridcube",
            args: s(&["run", "builtin:decimate", "fx/gridcube.obj", "--set", "decimate.target_faces=200", "--set", "out.path=gc.obj"]),
            files: vec![("gc.obj", "decimate_legacy/gridcube/file/gc.obj")],
            also_4_threads: false,
        },
        RouterFileCase {
            id: "r_decimate_cyl",
            args: s(&["run", "builtin:decimate", "fx/cyl.obj", "--set", "decimate.target_faces=500", "--set", "out.path=cyl.obj"]),
            files: vec![("cyl.obj", "decimate_legacy/cyl/file/cyl.obj")],
            also_4_threads: false,
        },
        RouterFileCase {
            id: "r_decimate_glb_crease",
            args: s(&[
                "run", "builtin:decimate", "fx/cyl.glb",
                "--set", "decimate.target_faces=500",
                "--set", "decimate.crease_deg=20",
                "--set", "decimate.crease_weight=10",
                "--set", "out.path=cyl_cr.glb",
            ]),
            files: vec![("cyl_cr.glb", "decimate/glb_crease/file/cyl_cr.glb")],
            also_4_threads: false,
        },
        RouterFileCase {
            id: "r_decimate_torus",
            args: s(&["run", "builtin:decimate", "fx/torus.obj", "--set", "decimate.target_faces=300", "--set", "out.path=torus.obj"]),
            files: vec![("torus.obj", "decimate_legacy/torus/file/torus.obj")],
            also_4_threads: false,
        },
        RouterFileCase {
            id: "r_decimate_nm",
            args: s(&["run", "builtin:decimate", "fx/nm.obj", "--set", "decimate.target_faces=100", "--set", "out.path=nm.obj"]),
            files: vec![("nm.obj", "decimate/nm/file/nm.obj")],
            also_4_threads: false,
        },
        RouterFileCase {
            id: "r_decimate_dshell",
            args: s(&["run", "builtin:decimate", "fx/dshell.obj", "--set", "decimate.target_faces=1000", "--set", "out.path=ds.obj"]),
            files: vec![("ds.obj", "decimate/dshell/file/ds.obj")],
            also_4_threads: false,
        },
        RouterFileCase {
            id: "r_decimate_open",
            args: s(&["run", "builtin:decimate", "fx/open.obj", "--set", "decimate.target_faces=400", "--set", "out.path=open.obj"]),
            files: vec![("open.obj", "decimate_legacy/open/file/open.obj")],
            also_4_threads: false,
        },
        RouterFileCase {
            id: "r_decimate_assembly",
            args: s(&["run", "builtin:decimate", "fx/assembly.obj", "--set", "decimate.target_faces=300", "--set", "out.path=asm.obj"]),
            files: vec![("asm.obj", "decimate_legacy/assembly/file/asm.obj")],
            also_4_threads: false,
        },
        RouterFileCase {
            id: "r_decimate_soup",
            args: s(&["run", "builtin:decimate", "fx/soup.obj", "--set", "decimate.target_faces=200", "--set", "out.path=soup.obj"]),
            files: vec![("soup.obj", "decimate/soup/file/soup.obj")],
            also_4_threads: false,
        },
        RouterFileCase {
            id: "r_decimate_over_target",
            args: s(&["run", "builtin:decimate", "fx/cube.obj", "--set", "decimate.target_faces=100", "--set", "out.path=cube.obj"]),
            files: vec![("cube.obj", "decimate/over_target/file/cube.obj")],
            also_4_threads: false,
        },
        RouterFileCase {
            id: "r_decimate_pinch",
            args: s(&["run", "builtin:decimate", "fx/bowtie.obj", "--set", "decimate.target_faces=100", "--set", "out.path=d.obj"]),
            files: vec![("d.obj", "pinch/decimate/file/d.obj")],
            also_4_threads: false,
        },
        RouterFileCase {
            id: "r_decimate_prism",
            args: s(&["run", "builtin:decimate", "fx/prism.obj", "--set", "decimate.target_faces=150", "--set", "out.path=d.obj"]),
            files: vec![("d.obj", "decimate_legacy/prism/file/d.obj")],
            also_4_threads: false,
        },
        RouterFileCase {
            id: "r_decimate_neg_glb",
            args: s(&["run", "builtin:decimate", "fx/neg.obj", "--set", "decimate.target_faces=50", "--set", "out.path=neg.glb"]),
            files: vec![("neg.glb", "angle_default/decimate_neg_glb/file/neg.glb")],
            also_4_threads: false,
        },
        // ---- builtin:work ----
        RouterFileCase {
            id: "r_work_default",
            args: s(&["run", "builtin:work", "fx/cyl.obj", "--set", "work.target_faces=500", "--set", "out.path=w0.obj"]),
            files: vec![("w0.obj", "decimate/work_default/file/w0.obj")],
            also_4_threads: false,
        },
        RouterFileCase {
            id: "r_work_chains_fair",
            args: s(&[
                "run", "builtin:work", "fx/torus.obj",
                "--set", "work.target_faces=400",
                "--set", "work.creases=chains",
                "--set", "work.fair=true",
                "--set", "out.path=w1.obj",
            ]),
            files: vec![("w1.obj", "decimate/work_chains_fair/file/w1.obj")],
            also_4_threads: false,
        },
        RouterFileCase {
            id: "r_work_none",
            args: s(&[
                "run", "builtin:work", "fx/gridcube.obj",
                "--set", "work.target_faces=200",
                "--set", "work.creases=none",
                "--set", "work.min_edge_rel=0.2",
                "--set", "out.path=w2.glb",
            ]),
            files: vec![("w2.glb", "decimate/work_none/file/w2.glb")],
            also_4_threads: false,
        },
        // ---- builtin:visibility ----
        RouterFileCase {
            id: "r_vis_ds6",
            args: s(&["run", "builtin:visibility", "fx/ds6.obj", "--save", "scores=scores.json"]),
            files: vec![("scores.json", "vis_ds6/s/file/scores.json")],
            also_4_threads: true,
        },
        RouterFileCase {
            id: "r_vis_weld_soup",
            args: s(&["run", "builtin:visibility", "fx/soup.obj", "--weld", "0.000001", "--save", "scores=ws.json", "--save", "ws.obj"]),
            files: vec![
                ("ws.json", "visibility/weld_soup/file/ws.json"),
                ("ws.obj", "visibility/weld_soup/file/ws.obj"),
            ],
            also_4_threads: false,
        },
        RouterFileCase {
            id: "r_vis_outputs",
            args: s(&[
                "run", "builtin:visibility", "fx/dshell.obj",
                "--save", "scores=s.json",
                "--save", "visibility_glb=v.glb",
                "--save", "m.glb",
            ]),
            files: vec![
                ("s.json", "visibility/outputs/file/s.json"),
                ("v.glb", "visibility/outputs/file/v.glb"),
                ("m.glb", "visibility/outputs/file/m.glb"),
            ],
            also_4_threads: false,
        },
        RouterFileCase {
            id: "r_vis_nm",
            args: s(&["run", "builtin:visibility", "fx/nm.obj", "--save", "scores=nm.json"]),
            files: vec![("nm.json", "visibility/nm/file/nm.json")],
            also_4_threads: false,
        },
        RouterFileCase {
            id: "r_vis_open",
            args: s(&["run", "builtin:visibility", "fx/open.obj", "--save", "visibility_glb=open.glb"]),
            files: vec![("open.glb", "visibility/open/file/open.glb")],
            also_4_threads: false,
        },
        RouterFileCase {
            id: "r_vis_tol_1e5",
            args: s(&["run", "builtin:visibility", "fx/jsoup.obj", "--weld", "0.00001", "--save", "scores=v5.json"]),
            files: vec![("v5.json", "weld_tol/vis_1e5/file/v5.json")],
            also_4_threads: false,
        },
        RouterFileCase {
            id: "r_vis_tol_1e6",
            args: s(&["run", "builtin:visibility", "fx/jsoup.obj", "--weld", "0.000001", "--save", "scores=v6.json", "--save", "v6.obj"]),
            files: vec![
                ("v6.json", "weld_tol/vis_1e6/file/v6.json"),
                ("v6.obj", "weld_tol/vis_1e6/file/v6.obj"),
            ],
            also_4_threads: false,
        },
        // ---- builtin:features & builtin:features-voting ----
        RouterFileCase {
            id: "r_feat_dihedral_dump",
            args: s(&["run", "builtin:features", "fx/gridcube.obj", "--save", "features=dihedral_edges.json"]),
            files: vec![("dihedral_edges.json", "features/dihedral_dump/file/dihedral_edges.json")],
            also_4_threads: false,
        },
        RouterFileCase {
            id: "r_feat_voting_dump",
            args: s(&["run", "builtin:features-voting", "fx/gridcube.obj", "--save", "features=voting_edges.json"]),
            files: vec![("voting_edges.json", "features/voting_dump/file/voting_edges.json")],
            also_4_threads: true,
        },
        RouterFileCase {
            id: "r_feat_voting_guides",
            args: vec![
                "run".into(),
                "builtin:features-voting".into(),
                "fx/cyl.obj".into(),
                "--set".into(),
                format!("features.guides={barrel_compact}"),
                "--save".into(),
                "features=vg.json".into(),
            ],
            files: vec![("vg.json", "features/voting_guides/file/vg.json")],
            also_4_threads: false,
        },
        RouterFileCase {
            id: "r_feat_raw_soup",
            args: s(&["run", "builtin:features", "fx/soup.obj", "--weld", "-1", "--save", "features=raw.json"]),
            files: vec![("raw.json", "features/raw_soup/file/raw.json")],
            also_4_threads: false,
        },
        RouterFileCase {
            id: "r_feat_open",
            args: s(&["run", "builtin:features", "fx/open.obj", "--save", "features=open.json"]),
            files: vec![("open.json", "features/open/file/open.json")],
            also_4_threads: false,
        },
        RouterFileCase {
            id: "r_feat_tol_1e5",
            args: s(&["run", "builtin:features", "fx/jsoup.obj", "--weld", "0.00001", "--save", "features=f5.json"]),
            files: vec![("f5.json", "weld_tol/features_1e5/file/f5.json")],
            also_4_threads: false,
        },
        RouterFileCase {
            id: "r_feat_tol_1e6",
            args: s(&["run", "builtin:features", "fx/jsoup.obj", "--weld", "0.000001", "--save", "features=f6.json"]),
            files: vec![("f6.json", "weld_tol/features_1e6/file/f6.json")],
            also_4_threads: false,
        },
        RouterFileCase {
            id: "r_feat_prism",
            args: s(&["run", "builtin:features", "fx/prism.obj", "--save", "features=fd.json"]),
            files: vec![("fd.json", "angle_default/features/file/fd.json")],
            also_4_threads: false,
        },
    ];

    let exec_router = |case: &RouterFileCase, threads: usize| -> Result<(), String> {
        let out_rel = format!("ro/{}_t{threads}", case.id);
        let out_abs = root.join(&out_rel);
        let mut argv = case.args.clone();
        argv.push("-o".into());
        argv.push(out_rel);
        let mut cmd = Command::new(&bin);
        cmd.args(&argv).current_dir(&root).env("RAYON_NUM_THREADS", threads.to_string());
        let o = cmd.output().map_err(|e| format!("{}: spawn: {e}", case.id))?;
        if !o.status.success() {
            return Err(format!("{}: exited {:?}: {}", case.id, o.status.code(), String::from_utf8_lossy(&o.stderr)));
        }
        // Run stdout and `run.json` through `norm_json` so `SUSPECT_KEYS` enforces the volatile-key contract on router JSON too,
        // and verify `run.json` steps, stdout parity, and absence of unexpected warnings/panics on stderr.
        let norm_out = norm_json(&o.stdout, &root_s);
        let run_json_bytes = std::fs::read(out_abs.join("run.json")).map_err(|e| format!("{}: run.json: {e}", case.id))?;
        let norm_rj = norm_json(&run_json_bytes, &root_s);
        check_router_run(case.id, &norm_out, &norm_rj, &o.stderr)?;

        for &(rel, golden_key) in &case.files {
            let want_hash = want
                .get(golden_key)
                .ok_or_else(|| format!("{}: missing golden key '{golden_key}' in legacy_v1.json", case.id))?;
            let bytes = std::fs::read(out_abs.join(rel)).map_err(|e| format!("{}: missing output '{rel}': {e}", case.id))?;
            let is_json = Path::new(rel).extension().is_some_and(|e| e == "json");
            let got_hash = hex(if is_json { fnv(&norm_json(&bytes, &root_s)) } else { fnv(&bytes) });
            if &got_hash != want_hash {
                return Err(format!(
                    "MISMATCH {} (threads={threads}) on '{rel}' vs '{golden_key}': want {want_hash}, got {got_hash}",
                    case.id
                ));
            }
        }
        Ok(())
    };

    let workers = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).clamp(1, 16);
    let jobs: Vec<(&RouterFileCase, usize)> = file_cases
        .iter()
        .flat_map(|c| {
            let mut v = vec![(c, 1usize)];
            if c.also_4_threads {
                v.push((c, 4usize));
            }
            v
        })
        .collect();
    let next = Arc::new(Mutex::new(0usize));
    let errs: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
    std::thread::scope(|sc| {
        for _ in 0..workers.min(jobs.len()) {
            let (next, errs, jobs) = (next.clone(), errs.clone(), &jobs);
            sc.spawn(move || loop {
                let k = {
                    let mut n = next.lock().unwrap();
                    *n += 1;
                    *n - 1
                };
                let Some((case, th)) = jobs.get(k) else { return };
                if let Err(e) = exec_router(case, *th) {
                    errs.lock().unwrap().push(e);
                }
            });
        }
    });
    let mut fails = Arc::try_unwrap(errs).unwrap().into_inner().unwrap();

    // ---- Report-only wrapped commands (`info`, `score`, `dist`, `mirror-asym`, `guide-check`, plus cone/views `visibility`
    //      and `features` params): verify legacy stdout matches `legacy_v1.json` AND `run.json` `steps[0].report.detail`
    //      matches every shared payload field of legacy stdout JSON! ----
    // First generate `o/r_quad_gc` via legacy `quad` so `builtin:guide-check` has the exact quad OBJ + working copy surface.
    let q_out = Command::new(&bin)
        .args(["quad", "fx/cyl.obj", "-o", "ro/q_gc", "--budgets", "800,300", "--guides", "fx/guides/barrel_v01.json"])
        .current_dir(&root)
        .env("RAYON_NUM_THREADS", "1")
        .output()
        .unwrap();
    assert!(q_out.status.success(), "quad setup for guide-check failed: {}", String::from_utf8_lossy(&q_out.stderr));

    struct DetailParity<'a> {
        name: &'a str,
        legacy_args: Vec<String>,
        golden_stdout_key: Option<&'a str>,
        router_args: Vec<String>,
        compare_keys: &'a [&'a str],
    }

    let detail_cases: Vec<DetailParity<'_>> = vec![
        DetailParity {
            name: "info_tet_gltf",
            legacy_args: s(&["info", "fx/tet.gltf"]),
            golden_stdout_key: Some("info/tet_gltf/stdout"),
            router_args: s(&["run", "builtin:info", "fx/tet.gltf"]),
            compare_keys: &["topology", "quality", "bbox_diag", "area"],
        },
        DetailParity {
            name: "info_jsoup_1e5",
            legacy_args: s(&["info", "fx/jsoup.obj", "--weld", "0.00001"]),
            golden_stdout_key: Some("weld_tol/info_1e5/stdout"),
            router_args: s(&["run", "builtin:info", "fx/jsoup.obj", "--weld", "0.00001"]),
            compare_keys: &["topology", "quality", "bbox_diag", "area"],
        },
        DetailParity {
            name: "info_jsoup_1e6",
            legacy_args: s(&["info", "fx/jsoup.obj", "--weld", "0.000001"]),
            golden_stdout_key: Some("weld_tol/info_1e6/stdout"),
            router_args: s(&["run", "builtin:info", "fx/jsoup.obj", "--weld", "0.000001"]),
            compare_keys: &["topology", "quality", "bbox_diag", "area"],
        },
        DetailParity {
            name: "score_weld",
            legacy_args: s(&["score", "fx/ico2.obj", "fx/soup.obj", "--weld", "0.000001"]),
            golden_stdout_key: Some("metrics/score_weld/stdout"),
            router_args: s(&["run", "builtin:score", "fx/ico2.obj", "--candidate", "fx/soup.obj", "--weld", "0.000001"]),
            compare_keys: &["distance", "quality", "bbox_diag"],
        },
        DetailParity {
            name: "dist_frame",
            legacy_args: s(&["dist", "fx/ico3.obj", "fx/ico2.obj", "--samples", "3000", "--cand-bench-frame", "fx/frame.json"]),
            golden_stdout_key: Some("metrics/dist_frame/stdout"),
            router_args: vec![
                "run".into(),
                "builtin:dist".into(),
                "fx/ico3.obj".into(),
                "--candidate".into(),
                "fx/ico2.obj".into(),
                "--set".into(),
                "dist.samples=3000".into(),
                "--set".into(),
                format!("dist.cand_frame={frame_compact}"),
            ],
            compare_keys: &["samples", "candidate_faces", "distance", "bbox_diag", "candidate_bbox"],
        },
        DetailParity {
            name: "mirror_z_offset",
            legacy_args: s(&["mirror-asym", "fx/cyl.obj", "--axis", "z", "--offset", "0.1", "--samples", "5000"]),
            golden_stdout_key: Some("metrics/mirror_z_offset/stdout"),
            router_args: s(&[
                "run", "builtin:mirror-asym", "fx/cyl.obj",
                "--set", "mirror.axis=z",
                "--set", "mirror.offset=0.1",
                "--set", "mirror.samples=5000",
            ]),
            compare_keys: &["axis", "offset", "samples", "faces", "bbox_diag", "hausdorff_rel", "distance"],
        },
        DetailParity {
            name: "guide_check_quad_lod0",
            legacy_args: s(&[
                "guide-check", "ro/q_gc/lod0_quads_v01.obj",
                "--guides", "fx/guides/barrel_v01.json",
                "--surface", "ro/q_gc/work_v01.glb",
                "--s0", "0.05",
                "--params", r#"{"check_tol_rel":0.01}"#,
            ]),
            golden_stdout_key: None,
            router_args: vec![
                "run".into(),
                "builtin:guide-check".into(),
                "ro/q_gc/work_v01.glb".into(),
                "--candidate".into(),
                "ro/q_gc/lod0_quads_v01.obj".into(),
                "--set".into(),
                format!("check.guides={barrel_compact}"),
                "--set".into(),
                "check.s0=0.05".into(),
                "--set".into(),
                "check.guide_params.check_tol_rel=0.01".into(),
            ],
            compare_keys: &["released", "check"],
        },
        DetailParity {
            name: "visibility_views",
            legacy_args: s(&["visibility", "fx/gridcube.obj", "--views", "fx/views.json"]),
            golden_stdout_key: Some("visibility/views/stdout"),
            router_args: vec![
                "run".into(),
                "builtin:visibility".into(),
                "fx/gridcube.obj".into(),
                "--set".into(),
                format!("vis.views={views_compact}"),
            ],
            compare_keys: &["faces", "vertices", "params", "directions", "views_per_side_max", "hidden_share"],
        },
        DetailParity {
            name: "features_voting_params",
            legacy_args: s(&["features", "fx/cyl.obj", "--mode", "voting", "--params", r#"{"angle_hi":30,"rings":2}"#]),
            golden_stdout_key: Some("features/voting_params/stdout"),
            router_args: s(&[
                "run", "builtin:features-voting", "fx/cyl.obj",
                "--set", "features.angle_hi=30",
                "--set", "features.rings=2",
            ]),
            compare_keys: &["mode", "faces", "feature_edges", "corners", "feature_length"],
        },
    ];

    for dc in &detail_cases {
        let lo = Command::new(&bin)
            .args(&dc.legacy_args)
            .current_dir(&root)
            .env("RAYON_NUM_THREADS", "1")
            .output()
            .unwrap();
        if !lo.status.success() {
            fails.push(format!("{} legacy failed: {}", dc.name, String::from_utf8_lossy(&lo.stderr)));
            continue;
        }
        if let Some(gk) = dc.golden_stdout_key {
            let got_h = hex(fnv(&norm_json(&lo.stdout, &root_s)));
            if want.get(gk) != Some(&got_h) {
                fails.push(format!("{}: legacy stdout hash {} != golden {:?}", dc.name, got_h, want.get(gk)));
            }
        }
        let legacy_j: serde_json::Value = serde_json::from_slice(&lo.stdout).unwrap();

        let out_rel = format!("ro/detail_{}", dc.name);
        let mut r_argv = dc.router_args.clone();
        r_argv.push("-o".into());
        r_argv.push(out_rel.clone());
        let ro = Command::new(&bin)
            .args(&r_argv)
            .current_dir(&root)
            .env("RAYON_NUM_THREADS", "1")
            .output()
            .unwrap();
        if !ro.status.success() {
            fails.push(format!("{} router failed: {}", dc.name, String::from_utf8_lossy(&ro.stderr)));
            continue;
        }
        let norm_out = norm_json(&ro.stdout, &root_s);
        let run_bytes = std::fs::read(root.join(&out_rel).join("run.json")).unwrap();
        let norm_rj = norm_json(&run_bytes, &root_s);
        if let Err(e) = check_router_run(dc.name, &norm_out, &norm_rj, &ro.stderr) {
            fails.push(e);
            continue;
        }
        let run_j: serde_json::Value = serde_json::from_slice(&run_bytes).unwrap();
        let detail = &run_j["steps"][0]["report"]["detail"];
        for &k in dc.compare_keys {
            if detail.get(k) != legacy_j.get(k) {
                fails.push(format!(
                    "{}: detail[{k:?}] mismatch:\n  legacy: {:?}\n  router: {:?}",
                    dc.name,
                    legacy_j.get(k),
                    detail.get(k)
                ));
            }
        }
    }

    fails.extend(
        SUSPECT_KEYS
            .lock()
            .unwrap()
            .iter()
            .map(|k| format!("output key '{k}' contains 'seconds'/'rss' but is not in VOLATILE_KEYS_EXACT")),
    );

    if fails.is_empty() {
        let _ = std::fs::remove_dir_all(&root);
    } else {
        panic!(
            "router_builtin_golden: {} mismatch(es); kept dir: {}\n{}",
            fails.len(),
            root.display(),
            fails.join("\n")
        );
    }
}

/// FYM-L1b-4: second-golden verification that `fymesher run builtin:<name>` reproduces the exact `legacy_v1.json`
/// hashes for every newly wrapped legacy command (`remesh` tri/quad/quad-dominant, `field`, `field --predecimate`,
/// and route-A `quad`, including symmetry seam, `symmetry_mode=half`, asymmetric gate skip, `quad --work`,
/// `remesh --guides`, pinch vertices, and 1-vs-4 thread sample cases). Pure addition: zero existing cases modified.
#[test]
fn router_l1b4_builtin_golden() {
    SUSPECT_KEYS.lock().unwrap().clear();
    let bin = std::env::var_os("FYM_GOLDEN_BIN")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(env!("CARGO_BIN_EXE_fymesher")));
    let (want, _) = read_golden();

    let root = temp_root("router_l1b4_golden");
    write_fixtures(&root);
    let root_s = root.canonicalize().unwrap().to_string_lossy().into_owned();

    let s = |xs: &[&str]| -> Vec<String> { xs.iter().map(|x| (*x).to_string()).collect() };

    struct L1b4Case {
        id: &'static str,
        /// Explicit `-o` relative path inside the run root (`None` = `"ro/<id>_t<threads>"`).
        /// Using `"o/<legacy_case>"` for `quad` cases makes even `quad_report.json`'s `"files"` array match
        /// `legacy_v1.json` byte-for-byte!
        out_dir: Option<&'static str>,
        args: Vec<String>,
        files: Vec<(&'static str, &'static str)>,
        also_4_threads: bool,
    }

    let field_files = |prefix: &'static str, sub: &'static str| -> Vec<(&'static str, &'static str)> {
        let leak = |x: String| -> &'static str { Box::leak(x.into_boxed_str()) };
        vec![
            ("features.json", leak(format!("{prefix}/file/{sub}/features.json"))),
            ("field_dirs.f32", leak(format!("{prefix}/file/{sub}/field_dirs.f32"))),
            ("singularities.json", leak(format!("{prefix}/file/{sub}/singularities.json"))),
            ("field_report.json", leak(format!("{prefix}/file/{sub}/field_report.json"))),
        ]
    };
    let field_predec_files = |prefix: &'static str, sub: &'static str| -> Vec<(&'static str, &'static str)> {
        let leak = |x: String| -> &'static str { Box::leak(x.into_boxed_str()) };
        let mut v = field_files(prefix, sub);
        v.push(("work.glb", leak(format!("{prefix}/file/{sub}/work.glb"))));
        v
    };
    let quad_files = |sub: &'static str, prefix: &'static str, lods: usize, has_work: bool, has_guides: bool| -> Vec<(&'static str, &'static str)> {
        let leak = |x: String| -> &'static str { Box::leak(x.into_boxed_str()) };
        let mut v = vec![(
            leak(format!("{sub}/quad_report.json")),
            leak(format!("{prefix}/file/{sub}/quad_report.json")),
        )];
        if has_work {
            v.push((
                leak(format!("{sub}/work_v01.glb")),
                leak(format!("{prefix}/file/{sub}/work_v01.glb")),
            ));
        }
        for k in 0..lods {
            v.push((
                leak(format!("{sub}/lod{k}_v01.glb")),
                leak(format!("{prefix}/file/{sub}/lod{k}_v01.glb")),
            ));
            v.push((
                leak(format!("{sub}/lod{k}_quads_v01.obj")),
                leak(format!("{prefix}/file/{sub}/lod{k}_quads_v01.obj")),
            ));
            if has_guides {
                v.push((
                    leak(format!("{sub}/lod{k}_guides_check_v01.json")),
                    leak(format!("{prefix}/file/{sub}/lod{k}_guides_check_v01.json")),
                ));
                v.push((
                    leak(format!("{sub}/lod{k}_seams_v01.json")),
                    leak(format!("{prefix}/file/{sub}/lod{k}_seams_v01.json")),
                ));
            }
        }
        v
    };

    // Independent cases (run in parallel across worker threads).
    let cases: Vec<L1b4Case> = vec![
        // ---- builtin:remesh (`remesh.tri`) ----
        L1b4Case {
            id: "r_remesh_autopre",
            out_dir: None,
            args: s(&["run", "builtin:remesh", "fx/ico6.obj", "--set", "remesh.target_faces=500", "--set", "out.path=out.obj"]),
            files: vec![("out.obj", "remesh_autopre/s/file/out.obj")],
            also_4_threads: true,
        },
        L1b4Case {
            id: "r_remesh_autopre_factor",
            out_dir: None,
            args: s(&["run", "builtin:remesh", "fx/ico6.obj", "--set", "remesh.target_faces=1600", "--set", "out.path=out.obj"]),
            files: vec![("out.obj", "remesh_autopre_factor/s/file/out.obj")],
            also_4_threads: false,
        },
        L1b4Case {
            id: "r_remesh_cyl_guides",
            out_dir: None,
            args: s(&[
                "run", "builtin:remesh", "fx/cyl.obj",
                "--set", "remesh.target_faces=1000",
                "--set", "remesh.guides=fx/guides/barrel_v01.json",
                "--set", "out.path=out.obj",
            ]),
            files: vec![("out.obj", "remesh_cyl_guides/s/file/out.obj")],
            also_4_threads: true,
        },
        L1b4Case {
            id: "r_remesh_a_cyl_faces",
            out_dir: None,
            args: s(&["run", "builtin:remesh", "fx/cyl.obj", "--set", "remesh.target_faces=1000", "--set", "out.path=a.obj"]),
            files: vec![("a.obj", "remesh_a/cyl_faces/file/a.obj")],
            also_4_threads: false,
        },
        L1b4Case {
            id: "r_remesh_a_torus_edge",
            out_dir: None,
            args: s(&["run", "builtin:remesh", "fx/torus.obj", "--set", "remesh.target_edge=0.1", "--set", "out.path=b.obj"]),
            files: vec![("b.obj", "remesh_a/torus_edge/file/b.obj")],
            also_4_threads: false,
        },
        L1b4Case {
            id: "r_remesh_a_ico3_default",
            out_dir: None,
            args: s(&["run", "builtin:remesh", "fx/ico3.obj", "--set", "out.path=c.obj"]),
            files: vec![("c.obj", "remesh_a/ico3_default/file/c.obj")],
            also_4_threads: false,
        },
        L1b4Case {
            id: "r_remesh_a_gridcube_rel_dihedral",
            out_dir: None,
            args: s(&[
                "run", "builtin:remesh", "fx/gridcube.obj",
                "--set", "remesh.target_rel=0.05",
                "--set", "remesh.features=dihedral",
                "--set", "out.path=d.obj",
            ]),
            files: vec![("d.obj", "remesh_a/gridcube_rel_dihedral/file/d.obj")],
            also_4_threads: false,
        },
        L1b4Case {
            id: "r_remesh_a_cyl_predec",
            out_dir: None,
            args: s(&[
                "run", "builtin:remesh", "fx/cyl.obj",
                "--set", "remesh.target_faces=600",
                "--set", "remesh.predecimate=1500",
                "--set", "out.path=e.obj",
            ]),
            files: vec![("e.obj", "remesh_a/cyl_predec/file/e.obj")],
            also_4_threads: false,
        },
        L1b4Case {
            id: "r_remesh_a_torus_nobudget",
            out_dir: None,
            args: s(&[
                "run", "builtin:remesh", "fx/torus.obj",
                "--set", "remesh.target_faces=200",
                "--set", "remesh.budget_iterations=0",
                "--set", "out.path=f.obj",
            ]),
            files: vec![("f.obj", "remesh_a/torus_nobudget/file/f.obj")],
            also_4_threads: false,
        },
        L1b4Case {
            id: "r_remesh_b_ico2_refine",
            out_dir: None,
            args: s(&["run", "builtin:remesh", "fx/ico2.obj", "--set", "remesh.target_faces=2000", "--set", "out.path=g.obj"]),
            files: vec![("g.obj", "remesh_b/ico2_refine/file/g.obj")],
            also_4_threads: false,
        },
        L1b4Case {
            id: "r_remesh_b_cyl_angle_iter",
            out_dir: None,
            args: s(&[
                "run", "builtin:remesh", "fx/cyl.obj",
                "--set", "remesh.target_faces=800",
                "--set", "remesh.feature_angle=20",
                "--set", "remesh.iterations=3",
                "--set", "out.path=i.obj",
            ]),
            files: vec![("i.obj", "remesh_b/cyl_angle_iter/file/i.obj")],
            also_4_threads: false,
        },
        L1b4Case {
            id: "r_remesh_b_soup_weld",
            out_dir: None,
            args: s(&[
                "run", "builtin:remesh", "fx/soup.obj",
                "--weld", "0.000001",
                "--set", "remesh.target_faces=500",
                "--set", "out.path=j.obj",
            ]),
            files: vec![("j.obj", "remesh_b/soup_weld/file/j.obj")],
            also_4_threads: false,
        },
        L1b4Case {
            id: "r_remesh_b_open",
            out_dir: None,
            args: s(&["run", "builtin:remesh", "fx/open.obj", "--set", "remesh.target_faces=600", "--set", "out.path=k.obj"]),
            files: vec![("k.obj", "remesh_b/open/file/k.obj")],
            also_4_threads: false,
        },
        L1b4Case {
            id: "r_remesh_b_dshell",
            out_dir: None,
            args: s(&["run", "builtin:remesh", "fx/dshell.obj", "--set", "remesh.target_faces=1500", "--set", "out.path=l.obj"]),
            files: vec![("l.obj", "remesh_b/dshell/file/l.obj")],
            also_4_threads: false,
        },
        L1b4Case {
            id: "r_remesh_b_glb",
            out_dir: None,
            args: s(&["run", "builtin:remesh", "fx/cyl.glb", "--set", "remesh.target_faces=700", "--set", "out.path=m.glb"]),
            files: vec![("m.glb", "remesh_b/glb/file/m.glb")],
            also_4_threads: false,
        },
        L1b4Case {
            id: "r_remesh_b_assembly",
            out_dir: None,
            args: s(&["run", "builtin:remesh", "fx/assembly.obj", "--set", "remesh.target_faces=800", "--set", "out.path=n.obj"]),
            files: vec![("n.obj", "remesh_b/assembly/file/n.obj")],
            also_4_threads: false,
        },
        L1b4Case {
            id: "r_remesh_b_quickstart",
            out_dir: None,
            args: s(&["run", "builtin:remesh", "fx/quickstart.obj", "--set", "remesh.target_faces=500", "--set", "out.path=q.obj"]),
            files: vec![("q.obj", "remesh_b/quickstart/file/q.obj")],
            also_4_threads: false,
        },
        L1b4Case {
            id: "r_remesh_weld_1e5",
            out_dir: None,
            args: s(&[
                "run", "builtin:remesh", "fx/jsoup.obj",
                "--weld", "0.00001",
                "--set", "remesh.target_faces=300",
                "--set", "out.path=r5.obj",
            ]),
            files: vec![("r5.obj", "weld_tol/remesh_1e5/file/r5.obj")],
            also_4_threads: false,
        },
        L1b4Case {
            id: "r_remesh_pinch",
            out_dir: None,
            args: s(&["run", "builtin:remesh", "fx/bowtie.obj", "--set", "remesh.target_faces=300", "--set", "out.path=r.obj"]),
            files: vec![("r.obj", "pinch/remesh/file/r.obj")],
            also_4_threads: false,
        },
        L1b4Case {
            id: "r_remesh_prism_voting",
            out_dir: None,
            args: s(&["run", "builtin:remesh", "fx/prism.obj", "--set", "remesh.target_faces=400", "--set", "out.path=rv.obj"]),
            files: vec![("rv.obj", "angle_default/remesh_voting/file/rv.obj")],
            also_4_threads: false,
        },
        L1b4Case {
            id: "r_remesh_prism_dihedral",
            out_dir: None,
            args: s(&[
                "run", "builtin:remesh", "fx/prism.obj",
                "--set", "remesh.target_faces=400",
                "--set", "remesh.features=dihedral",
                "--set", "out.path=rd.obj",
            ]),
            files: vec![("rd.obj", "angle_default/remesh_dihedral/file/rd.obj")],
            also_4_threads: false,
        },

        // ---- builtin:field & builtin:field-predec (`field.cross`) ----
        L1b4Case {
            id: "r_field_default",
            out_dir: None,
            args: s(&["run", "builtin:field", "fx/cyl.obj"]),
            files: field_files("field/default", "f1"),
            also_4_threads: false,
        },
        L1b4Case {
            id: "r_field_none_nothin",
            out_dir: None,
            args: s(&["run", "builtin:field", "fx/ico3.obj", "--set", "field.features=none", "--set", "field.thin_bands=0"]),
            files: field_files("field/none_nothin", "f3"),
            also_4_threads: false,
        },
        L1b4Case {
            id: "r_field_nms_guides",
            out_dir: None,
            args: s(&[
                "run", "builtin:field", "fx/cyl.obj",
                "--set", "field.parallel_nms=1.5",
                "--set", "field.guides=fx/guides/barrel_v01.json",
                "--set", "field.thin_min_edges=5",
            ]),
            files: field_files("field/nms_guides", "f4"),
            also_4_threads: false,
        },
        L1b4Case {
            id: "r_field_raw_params",
            out_dir: None,
            args: s(&[
                "run", "builtin:field", "fx/gridcube.obj",
                "--weld", "-1",
                "--set", "field.feature_params.angle_hi=30",
                "--set", "field.params.hard_features=false",
            ]),
            files: field_files("field/raw_params", "f5"),
            also_4_threads: false,
        },
        L1b4Case {
            id: "r_field_predec",
            out_dir: None,
            args: s(&[
                "run", "builtin:field-predec", "fx/torus.obj",
                "--set", "budget.tris=1000",
                "--set", "field.features=dihedral",
                "--set", "field.feature_angle=30",
            ]),
            files: field_predec_files("field_predec/s", "f"),
            also_4_threads: true,
        },
        L1b4Case {
            id: "r_field_pinch_predec",
            out_dir: None,
            args: s(&["run", "builtin:field-predec", "fx/bowtie.obj", "--set", "budget.tris=300"]),
            files: field_predec_files("pinch/field_predec", "fb"),
            also_4_threads: false,
        },
        L1b4Case {
            id: "r_field_pinch_predec_eq",
            out_dir: None,
            args: s(&["run", "builtin:field-predec", "fx/bowtie.obj", "--set", "budget.tris=384"]),
            files: field_predec_files("pinch/field_predec_eq", "fbe"),
            also_4_threads: false,
        },
        L1b4Case {
            id: "r_field_prism",
            out_dir: None,
            args: s(&["run", "builtin:field", "fx/prism.obj"]),
            files: field_files("angle_default/field", "f"),
            also_4_threads: false,
        },
        L1b4Case {
            id: "r_field_prism_dihedral",
            out_dir: None,
            args: s(&["run", "builtin:field", "fx/prism.obj", "--set", "field.features=dihedral"]),
            files: field_files("angle_default/field_dihedral", "fd"),
            also_4_threads: false,
        },
        L1b4Case {
            id: "r_field_prism_predec_angle",
            out_dir: None,
            args: s(&[
                "run", "builtin:field-predec", "fx/prism.obj",
                "--set", "budget.tris=150",
                "--set", "field.features=dihedral",
                "--set", "field.feature_angle=35.8",
            ]),
            files: field_predec_files("angle_default/field_predec_angle", "fpa"),
            also_4_threads: false,
        },
        L1b4Case {
            id: "r_field_prism_nms",
            out_dir: None,
            args: s(&["run", "builtin:field", "fx/prism.obj", "--set", "field.parallel_nms=1.5"]),
            files: field_files("angle_default/field_nms", "fn"),
            also_4_threads: false,
        },

        // ---- builtin:quad, builtin:quad-all, builtin:remesh-quad, builtin:remesh-quad-dominant (`quad.route_a`) ----
        L1b4Case {
            id: "r_quad_torus",
            out_dir: Some("o/quad_torus"),
            args: s(&["run", "builtin:quad", "fx/torus.obj", "--set", "quad.budgets=[600]", "--set", "out.path=q"]),
            files: quad_files("q", "quad_torus/s", 1, true, false),
            also_4_threads: true,
        },
        L1b4Case {
            id: "r_quad_half",
            out_dir: Some("o/quad_half"),
            args: s(&[
                "run", "builtin:quad", "fx/cyl.obj",
                "--set", "quad.budgets=[800]",
                "--set", "quad.guides=fx/guides/barrel_v01.json",
                "--set", "quad.guide.symmetry_mode=half",
                "--set", "out.path=q",
            ]),
            files: quad_files("q", "quad_half/s", 1, true, true),
            also_4_threads: true,
        },
        L1b4Case {
            id: "r_quad_guides_asym",
            out_dir: Some("o/quad_guides_asym"),
            args: s(&[
                "run", "builtin:quad", "fx/cyl.obj",
                "--set", "quad.budgets=[800]",
                "--set", "quad.guides=fx/guides_derived/barrel_asym.json",
                "--set", "out.path=q",
            ]),
            files: quad_files("q", "quad_guides_asym/quad", 1, true, true),
            also_4_threads: false,
        },
        L1b4Case {
            id: "r_quad_nosym",
            out_dir: Some("o/quad_nosym"),
            args: s(&[
                "run", "builtin:quad", "fx/cyl.obj",
                "--set", "quad.budgets=[800,300]",
                "--set", "quad.guides=fx/guides_derived/barrel_nosym.json",
                "--set", "out.path=q",
            ]),
            files: quad_files("q", "quad_nosym/s", 2, true, true),
            also_4_threads: false,
        },
        L1b4Case {
            id: "r_quad_cyl_quad",
            out_dir: Some("o/quad_cyl_quad"),
            args: s(&["run", "builtin:quad-all", "fx/cyl.obj", "--set", "quad.budgets=[600]", "--set", "out.path=q"]),
            files: quad_files("q", "quad_cyl_quad/s", 1, true, false),
            also_4_threads: false,
        },
        L1b4Case {
            id: "r_quad_ico3",
            out_dir: Some("o/quad_ico3"),
            args: s(&["run", "builtin:quad", "fx/ico3.obj", "--set", "quad.budgets=[400]", "--set", "out.path=q"]),
            files: quad_files("q", "quad_ico3/s", 1, true, false),
            also_4_threads: false,
        },
        L1b4Case {
            id: "r_quad_gridcube",
            out_dir: Some("o/quad_gridcube"),
            args: s(&["run", "builtin:quad", "fx/gridcube.obj", "--set", "quad.budgets=[300,100]", "--set", "out.path=q"]),
            files: quad_files("q", "quad_gridcube/s", 2, true, false),
            also_4_threads: false,
        },
        L1b4Case {
            id: "r_quad_params",
            out_dir: Some("o/quad_params"),
            args: s(&[
                "run", "builtin:quad", "fx/cyl.obj",
                "--set", "quad.budgets=[500]",
                "--set", "quad.feature_angle=25",
                "--set", "quad.relax_iters=2",
                "--set", "out.path=q",
            ]),
            files: quad_files("q", "quad_params/s", 1, true, false),
            also_4_threads: false,
        },
        L1b4Case {
            id: "r_quad_open",
            out_dir: Some("o/quad_open"),
            args: s(&["run", "builtin:quad", "fx/open.obj", "--set", "quad.budgets=[400]", "--set", "out.path=q"]),
            files: quad_files("q", "quad_open/s", 1, true, false),
            also_4_threads: false,
        },
        L1b4Case {
            id: "r_quad_assembly",
            out_dir: Some("o/quad_assembly"),
            args: s(&["run", "builtin:quad", "fx/assembly.obj", "--set", "quad.budgets=[600]", "--set", "out.path=q"]),
            files: quad_files("q", "quad_assembly/s", 1, true, false),
            also_4_threads: false,
        },
        L1b4Case {
            id: "r_remesh_quad",
            out_dir: Some("o/remesh_quad"),
            args: s(&["run", "builtin:remesh-quad", "fx/cyl.obj", "--set", "budget.tris=600", "--set", "out.path=rq"]),
            files: quad_files("rq", "remesh_quad/s", 1, true, false),
            also_4_threads: false,
        },
        L1b4Case {
            id: "r_remesh_quad_dominant_guides",
            out_dir: Some("o/remesh_quad_dominant_guides"),
            args: s(&[
                "run", "builtin:remesh-quad-dominant", "fx/cyl.obj",
                "--set", "budget.tris=600",
                "--set", "quad.guides=fx/guides/barrel_v01.json",
                "--set", "out.path=rq",
            ]),
            files: quad_files("rq", "remesh_quad_dominant_guides/s", 1, true, true),
            also_4_threads: false,
        },
    ];

    let root_t4 = temp_root("router_l1b4_golden_t4");
    write_fixtures(&root_t4);
    let root_t4_s = root_t4.canonicalize().unwrap().to_string_lossy().into_owned();

    let exec_case = |case: &L1b4Case, threads: usize| -> Result<(), String> {
        let (run_root, run_root_s) = if threads == 1 { (&root, &root_s) } else { (&root_t4, &root_t4_s) };
        let out_rel = case
            .out_dir
            .map(String::from)
            .unwrap_or_else(|| format!("ro/{}_t{threads}", case.id));
        let out_abs = run_root.join(&out_rel);
        let mut argv = case.args.clone();
        argv.push("-o".into());
        argv.push(out_rel);
        let o = Command::new(&bin)
            .args(&argv)
            .current_dir(run_root)
            .env("RAYON_NUM_THREADS", threads.to_string())
            .output()
            .map_err(|e| format!("{}: spawn: {e}", case.id))?;
        if !o.status.success() {
            return Err(format!(
                "{} (threads={threads}): exited {:?}: {}",
                case.id,
                o.status.code(),
                String::from_utf8_lossy(&o.stderr)
            ));
        }
        let norm_out = norm_json(&o.stdout, run_root_s);
        let run_json_bytes =
            std::fs::read(out_abs.join("run.json")).map_err(|e| format!("{}: run.json: {e}", case.id))?;
        let norm_rj = norm_json(&run_json_bytes, run_root_s);
        check_router_run(case.id, &norm_out, &norm_rj, &o.stderr)?;

        for &(rel, golden_key) in &case.files {
            let want_hash = want
                .get(golden_key)
                .ok_or_else(|| format!("{}: missing golden key '{golden_key}' in legacy_v1.json", case.id))?;
            let bytes =
                std::fs::read(out_abs.join(rel)).map_err(|e| format!("{}: missing output '{rel}': {e}", case.id))?;
            let is_json = Path::new(rel).extension().is_some_and(|e| e == "json");
            let got_hash = hex(if is_json { fnv(&norm_json(&bytes, run_root_s)) } else { fnv(&bytes) });
            if &got_hash != want_hash {
                return Err(format!(
                    "MISMATCH {} (threads={threads}) on '{rel}' vs '{golden_key}': want {want_hash}, got {got_hash}",
                    case.id
                ));
            }
        }
        Ok(())
    };

    let workers = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).clamp(1, 16);
    let jobs: Vec<(&L1b4Case, usize)> = cases
        .iter()
        .flat_map(|c| {
            let mut v = vec![(c, 1usize)];
            if c.also_4_threads {
                v.push((c, 4usize));
            }
            v
        })
        .collect();
    let next = Arc::new(Mutex::new(0usize));
    let errs: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
    std::thread::scope(|sc| {
        for _ in 0..workers.min(jobs.len()) {
            let (next, errs, jobs) = (next.clone(), errs.clone(), &jobs);
            sc.spawn(move || loop {
                let k = {
                    let mut n = next.lock().unwrap();
                    *n += 1;
                    *n - 1
                };
                let Some((case, th)) = jobs.get(k) else { return };
                if let Err(e) = exec_case(case, *th) {
                    errs.lock().unwrap().push(e);
                }
            });
        }
    });
    let mut fails = Arc::try_unwrap(errs).unwrap().into_inner().unwrap();

    // Two-step dependent cases (`quad_guides_seam` seam symmetry + `quad --work` + guides; `quad_cyl_work` plain + `quad --work`).
    let two_step_chains: Vec<Vec<L1b4Case>> = vec![
        vec![
            L1b4Case {
                id: "r_quad_guides_seam_step1",
                out_dir: Some("o/quad_guides_seam"),
                args: s(&[
                    "run", "builtin:quad", "fx/cyl.obj",
                    "--set", "quad.budgets=[800,300]",
                    "--set", "quad.guides=fx/guides/barrel_v01.json",
                    "--set", "out.path=q",
                ]),
                files: quad_files("q", "quad_guides_seam/quad", 2, true, true),
                also_4_threads: false,
            },
            L1b4Case {
                id: "r_quad_guides_seam_work_guides",
                out_dir: Some("o/quad_guides_seam"),
                args: s(&[
                    "run", "builtin:quad", "fx/cyl.obj",
                    "--set", "quad.budgets=[600]",
                    "--set", "quad.work_mesh=o/quad_guides_seam/q/work_v01.glb",
                    "--set", "quad.guides=fx/guides/barrel_v01.json",
                    "--set", "out.path=qw",
                ]),
                files: quad_files("qw", "quad_guides_seam/work_guides", 1, false, true),
                also_4_threads: false,
            },
        ],
        vec![
            L1b4Case {
                id: "r_quad_cyl_work_step1",
                out_dir: Some("o/quad_cyl_work"),
                args: s(&[
                    "run", "builtin:quad", "fx/cyl.obj",
                    "--set", "quad.budgets=[800,300]",
                    "--set", "out.path=q",
                ]),
                files: quad_files("q", "quad_cyl_work/quad", 2, true, false),
                also_4_threads: false,
            },
            L1b4Case {
                id: "r_quad_cyl_work_step2",
                out_dir: Some("o/quad_cyl_work"),
                args: s(&[
                    "run", "builtin:quad", "fx/cyl.obj",
                    "--set", "quad.budgets=[500]",
                    "--set", "quad.work_mesh=o/quad_cyl_work/q/work_v01.glb",
                    "--set", "out.path=qw",
                ]),
                files: quad_files("qw", "quad_cyl_work/work", 1, false, false),
                also_4_threads: false,
            },
        ],
    ];

    for chain in &two_step_chains {
        for step_case in chain {
            if let Err(e) = exec_case(step_case, 1) {
                fails.push(e);
                break;
            }
        }
    }

    fails.extend(
        SUSPECT_KEYS
            .lock()
            .unwrap()
            .iter()
            .map(|k| format!("output key '{k}' contains 'seconds'/'rss' but is not in VOLATILE_KEYS_EXACT")),
    );

    let _ = std::fs::remove_dir_all(&root_t4);
    if fails.is_empty() {
        let _ = std::fs::remove_dir_all(&root);
    } else {
        panic!(
            "router_l1b4_builtin_golden: {} mismatch(es); kept dir: {}\n{}",
            fails.len(),
            root.display(),
            fails.join("\n")
        );
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Normaliser unit tests (REV-FYM-L1ar adversarial strings)
// ---------------------------------------------------------------------------------------------------------------------

#[test]
fn normaliser_durations() {
    let m = mask_durations;
    // glued: must stay as written
    for s in ["bolt_0.5s", "a/0.5s", "a-0.5s", "v0.5s", "1.2.3s", "x.0.5s", "1.5ms", "12s", "3.0 s", "0.5sec", "1.5e-3s", "0.5s2"] {
        assert_eq!(m(s), s, "must not mask {s}");
    }
    // masked
    assert_eq!(m("done in 3.1s"), "done in <T>s");
    assert_eq!(m("(0.5s)"), "(<T>s)");
    assert_eq!(m("2.5s-shaped"), "<T>s-shaped");
    assert_eq!(m("--weld 0.5s"), "--weld <T>s");
    assert_eq!(m("a 1.5s b 22.25s"), "a <T>s b <T>s");
}

#[test]
fn normaliser_prefix_and_keys() {
    let n = |s: &str| String::from_utf8(norm_stderr(s.as_bytes(), "/nonexistent-root")).unwrap();
    assert_eq!(n("[    1.2s] pass 1\n"), "[<T>s] pass 1\n");
    assert_eq!(n("[123.4s] x\n"), "[<T>s] x\n");
    // not the exact prefix form: kept (only duration tokens inside are masked)
    assert_eq!(n("[12s] x\n"), "[12s] x\n");
    assert_eq!(n("[1.25s] x\n"), "[<T>s] x\n"); // not the prefix form, but a duration token
    assert_eq!(n("[ab1.2s] x\n"), "[ab1.2s] x\n");
    assert_eq!(n("[1.2s]x\n"), "[<T>s]x\n"); // no prefix (no space), duration token only
    // (pure checks only: `volatile` records suspects in a global the golden test reads)
    let all_volatile = serde_json::Value::Object(
        VOLATILE_KEYS_EXACT.iter().map(|k| ((*k).to_string(), serde_json::json!(1.5))).collect(),
    );
    let masked_all: serde_json::Value = serde_json::from_slice(&norm_json(&serde_json::to_vec(&all_volatile).unwrap(), "/r")).unwrap();
    for &k in VOLATILE_KEYS_EXACT {
        assert_eq!(masked_all.get(k), Some(&serde_json::json!("<V>")), "norm_json failed to mask volatile key {k}");
    }
    let mixed = br#"{"Seconds": 1.5, "faces": 4}"#;
    let masked_mixed: serde_json::Value = serde_json::from_slice(&norm_json(mixed, "/r")).unwrap();
    assert_eq!(masked_mixed["Seconds"], serde_json::json!(1.5), "must not mask non-exact key Seconds");
    assert_eq!(masked_mixed["faces"], serde_json::json!(4));
    assert!(is_suspect("max_seconds") && is_suspect("timeout_seconds") && is_suspect("secondsish") && is_suspect("rss_kb"));
    assert!(!is_suspect("seconds") && !is_suspect("peak_rss_mb") && !is_suspect("faces"));
    // masking keeps keys and shape
    let j = br#"{"a": 1, "seconds": {"x": 1.5, "y": [2, 3]}, "peak_rss_mb": 12.5}"#;
    let out = String::from_utf8(norm_json(j, "/r")).unwrap();
    assert_eq!(out, r#"{"a": 1, "seconds": {"x": "<V>", "y": ["<V>", "<V>"]}, "peak_rss_mb": "<V>"}"#);
}

fn check_router_run(id: &str, norm_stdout: &[u8], norm_run_json: &[u8], stderr: &[u8]) -> Result<(), String> {
    let err = String::from_utf8_lossy(stderr);
    if err.contains("panicked") || err.lines().any(|l| l.starts_with("warning:")) {
        return Err(format!("{id}: unexpected stderr line: {err}"));
    }
    let rj: serde_json::Value = serde_json::from_slice(norm_run_json).map_err(|e| format!("{id}: invalid run.json: {e}"))?;
    let so: serde_json::Value = serde_json::from_slice(norm_stdout).map_err(|e| format!("{id}: invalid stdout JSON: {e}"))?;
    let steps = rj["steps"].as_array().ok_or_else(|| format!("{id}: run.json missing steps array"))?;
    if steps.is_empty() {
        return Err(format!("{id}: run.json has empty steps"));
    }
    for (i, st) in steps.iter().enumerate() {
        let dec = st["decision"].as_str().unwrap_or("");
        if dec != "run" && dec != "cache-hit" && !dec.starts_with("save: ") {
            return Err(format!("{id}: step {i} unexpected decision '{dec}'"));
        }
        if st.get("exit").and_then(serde_json::Value::as_i64).is_some_and(|c| c != 0) {
            return Err(format!("{id}: step {i} non-zero exit {:?}", st.get("exit")));
        }
    }
    if rj["recipe"].as_str().is_none_or(str::is_empty) {
        return Err(format!("{id}: run.json missing recipe"));
    }
    if !rj["faces_in"].is_u64() || !rj["faces_out"].is_u64() {
        return Err(format!("{id}: run.json missing faces_in/faces_out"));
    }
    if so["recipe"] != rj["recipe"] || so["faces_out"] != rj["faces_out"] || so["steps"].as_array().map(Vec::len) != Some(steps.len()) {
        return Err(format!("{id}: stdout JSON disagrees with run.json"));
    }
    Ok(())
}

// ---------------------------------------------------------------------------------------------------------------------
// Peak-RSS baseline (a measurement, not a hash)
// ---------------------------------------------------------------------------------------------------------------------

/// Peak-RSS baseline for the migration's acceptance ("peak RSS <= this + 3 %"): `/usr/bin/time -v` maximum resident
/// set of clean, info, features (dihedral and voting), decimate, remesh and visibility on the 2.6 M-tri double shell
/// (`scripts/perf/double_shell_ico.py <tmp>/ds8.glb 8`), RELEASE CLI, RAYON_NUM_THREADS=8, 3 runs each; writes median +
/// spread to `tests/golden/legacy_rss_v1.json`. The mesh is generated into $TMPDIR and deleted after. Run once, under
/// the machine lease:
/// `orch-res run heavy -- cargo test --locked --release -p fymesher-cli --test legacy_golden -- --ignored legacy_rss_baseline`
/// (FYM_GOLDEN_BIN=<release fymesher> runs that binary instead, e.g. a copy taken while holding the cargo lease when
/// the target directory is shared between worktrees.)
#[test]
#[ignore = "measurement (2.6 M tris, minutes, release build): run explicitly, see the doc comment"]
fn legacy_rss_baseline() {
    if cfg!(debug_assertions) {
        panic!("run with --release: the baseline is for the release CLI");
    }
    let bin = std::env::var_os("FYM_GOLDEN_BIN").map(PathBuf::from).unwrap_or_else(|| PathBuf::from(env!("CARGO_BIN_EXE_fymesher")));
    let repo = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..").canonicalize().unwrap();
    let tmp = temp_root("rss");
    let mesh = tmp.join("ds8.glb");
    let st = Command::new("python3").arg(repo.join("scripts/perf/double_shell_ico.py")).arg(&mesh).arg("8").status().unwrap();
    assert!(st.success(), "double_shell_ico.py failed");
    let mesh_bytes = std::fs::read(&mesh).unwrap();
    let mesh_hash = hex(fnv(&mesh_bytes));
    let m = mesh.to_str().unwrap();
    let o = |f: &str| tmp.join(f).to_str().unwrap().to_string();
    let cmds: Vec<(&str, Vec<String>)> = vec![
        ("clean", vec!["clean".into(), m.into(), "-o".into(), o("clean.glb")]),
        ("info", vec!["info".into(), m.into()]),
        ("features_dihedral", vec!["features".into(), m.into()]),
        ("features_voting", vec!["features".into(), m.into(), "--mode".into(), "voting".into()]),
        ("decimate", vec!["decimate".into(), m.into(), "-o".into(), o("decimate.glb"), "--target-faces".into(), "100000".into()]),
        ("remesh", vec!["remesh".into(), m.into(), "-o".into(), o("remesh.glb"), "--target-faces".into(), "20000".into()]),
        ("visibility", vec!["visibility".into(), m.into()]),
    ];
    let threads = 8;
    let mut res = serde_json::Map::new();
    for (name, args) in &cmds {
        let mut kb = Vec::new();
        for _ in 0..3 {
            let out = Command::new("/usr/bin/time").arg("-v").arg(&bin).args(args)
                .env("RAYON_NUM_THREADS", threads.to_string()).output().unwrap();
            assert!(out.status.success(), "{name}: {}", String::from_utf8_lossy(&out.stderr));
            let err = String::from_utf8_lossy(&out.stderr);
            let v: u64 = err.lines().find_map(|l| l.trim().strip_prefix("Maximum resident set size (kbytes):"))
                .map(|x| x.trim().parse().unwrap()).expect("no 'Maximum resident set size' in /usr/bin/time -v output");
            kb.push(v);
        }
        let mut s = kb.clone();
        s.sort_unstable();
        let (med, lo, hi) = (s[1], s[0], s[2]);
        res.insert(name.to_string(), serde_json::json!({
            "args": args.iter().map(|a| a.replace(tmp.to_str().unwrap(), "<TMP>")).collect::<Vec<_>>(),
            "peak_rss_kb_runs": kb, "median_kb": med, "spread_kb": hi - lo,
            "spread_pct_of_median": ((hi - lo) as f64 / med as f64 * 1000.0).round() / 10.0,
            "accept_max_kb": (med as f64 * 1.03).floor() as u64,
        }));
    }
    let host = |c: &str, a: &[&str]| Command::new(c).args(a).output().map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string()).unwrap_or_default();
    let doc = serde_json::json!({
        "format": "fymesher-legacy-rss/1",
        "what": "peak RSS (/usr/bin/time -v 'Maximum resident set size') of the legacy release CLI; acceptance of the migration: median of 3 new runs <= accept_max_kb (median + 3 %)",
        "mesh": {"generator": "python3 scripts/perf/double_shell_ico.py <tmp>/ds8.glb 8", "triangles": 2621440, "bytes": mesh_bytes.len(), "fnv1a64": mesh_hash},
        "binary": "release (cargo test --release: the [profile.release] of the workspace)",
        "rayon_threads": threads, "runs": 3,
        "host": {"nproc": host("nproc", &[]), "kernel": host("uname", &["-r"]), "date": host("date", &["-u", "+%Y-%m-%d"])},
        "commands": res,
    });
    drop(mesh_bytes);
    let p = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/golden/legacy_rss_v1.json");
    std::fs::write(&p, serde_json::to_string_pretty(&doc).unwrap() + "\n").unwrap();
    std::fs::remove_dir_all(&tmp).unwrap();
    eprintln!("wrote {}", p.display());
}

/// FYM-G7: peak RSS of `clean` per input triangle on the 2.6 M-tri double shell stays under `CLEAN_BYTES_PER_TRI_MAX`
/// (measured 2026-12-12: about 168 B/tri after the BVH take-over + `clean_owned`; 216 B/tri before; the bound leaves
/// about 15 % of noise room and still fails at the old figure). Catches a copy creeping back into `clean`.
/// `orch-res run heavy -- cargo test --locked --release -p fymesher-cli --test legacy_golden -- --ignored clean_bytes_per_triangle_bound`
/// (FYM_GOLDEN_BIN=<release fymesher> runs that binary instead).
const CLEAN_BYTES_PER_TRI_MAX: f64 = 190.0;

#[test]
#[ignore = "measurement (2.6 M tris, about a minute, release build): run explicitly, see the doc comment"]
fn clean_bytes_per_triangle_bound() {
    if cfg!(debug_assertions) {
        panic!("run with --release: the bound is for the release CLI");
    }
    let bin = std::env::var_os("FYM_GOLDEN_BIN").map(PathBuf::from).unwrap_or_else(|| PathBuf::from(env!("CARGO_BIN_EXE_fymesher")));
    let repo = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..").canonicalize().unwrap();
    let tmp = temp_root("clean_bpt");
    let mesh = tmp.join("ds8.glb");
    let st = Command::new("python3").arg(repo.join("scripts/perf/double_shell_ico.py")).arg(&mesh).arg("8").status().unwrap();
    assert!(st.success(), "double_shell_ico.py failed");
    let out = Command::new("/usr/bin/time").arg("-v").arg(&bin).arg("clean").arg(&mesh).arg("-o").arg(tmp.join("clean.glb"))
        .env("RAYON_NUM_THREADS", "8").output().unwrap();
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "clean: {err}");
    let kb: f64 = err.lines().find_map(|l| l.trim().strip_prefix("Maximum resident set size (kbytes):"))
        .map(|x| x.trim().parse().unwrap()).expect("no 'Maximum resident set size' in /usr/bin/time -v output");
    let per_tri = kb * 1024.0 / 2_621_440.0;
    let _ = std::fs::remove_dir_all(&tmp);
    assert!(per_tri <= CLEAN_BYTES_PER_TRI_MAX, "clean peak RSS {per_tri:.1} B per input triangle > {CLEAN_BYTES_PER_TRI_MAX}");
}
