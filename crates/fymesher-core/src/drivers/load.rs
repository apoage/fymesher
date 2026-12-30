//! FYM-L1b-2: load + weld (ROUTER_v02 0.1 "load"): `io::load_checked` then one of the four weld semantics of the
//! legacy CLI, as `Weld` data.

#![warn(missing_docs)]

use std::collections::HashMap;
use std::io::BufRead;
use std::path::Path;

use crate::asset::Weld;
use crate::quad::poly::PolyMesh;
use crate::registry::Registry;
use crate::{io, mesh::TriMesh, Error, Result};

/// Mapping from an input file's 0-based vertex order to the exact-welded [`TriMesh`] vertex array.
///
/// - **OBJ**: 0-based order of `v` statements across the file (`0..n_file_verts`).
/// - **glTF / GLB**: concatenated `POSITION` accessor order across all loaded `TRIANGLES` primitives in scene-graph
///   pre-order DFS (default scene if present, else all scenes in order; for a single-mesh, single-primitive file this
///   is the primitive's `POSITION` accessor order `0..count`).
///
/// Each entry is `Some(loaded_vid)` when that file vertex is referenced by at least one surviving face (exact-duplicate
/// positions map to their surviving welded vertex), or `None` when the file vertex is unreferenced (used by no
/// surviving face).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FileVertexMap {
    /// `file_to_loaded[file_id]`: surviving loaded vertex id, or `None` if unreferenced.
    pub file_to_loaded: Vec<Option<u32>>,
}

impl FileVertexMap {
    /// Number of vertices in the input file's vertex order.
    pub fn len(&self) -> usize {
        self.file_to_loaded.len()
    }

    /// True when the input file has 0 vertices.
    pub fn is_empty(&self) -> bool {
        self.file_to_loaded.is_empty()
    }

    /// Resolve a 0-based file vertex id `v` to its loaded welded vertex id, or return a typed error naming `who` and
    /// `what` when `v` is out of range or unreferenced by any surviving face.
    pub fn resolve(&self, who: &str, what: &str, v: u32) -> Result<u32> {
        let n = self.file_to_loaded.len();
        match self.file_to_loaded.get(v as usize) {
            None => Err(Error::Invalid(format!("{who}: {what} = {v} is out of range for {n} vertices"))),
            Some(None) => Err(Error::Invalid(format!("{who}: {what} = {v} is not referenced by any face"))),
            Some(Some(lv)) => Ok(*lv),
        }
    }
}

#[inline]
fn canon_pos_key(p: [f64; 3]) -> [u64; 3] {
    let c = |x: f64| if x == 0.0 { 0u64 } else { x.to_bits() };
    [c(p[0]), c(p[1]), c(p[2])]
}

/// Scan an already-validated OBJ file to extract its 0-based `v` positions (matching `tobj 4.0.5` including optional
/// homogeneous `w`) and which `v` lines are referenced by at least one face (`f` with >= 3 vertices).
fn scan_obj_file_vertices(path: &Path) -> Result<(Vec<[f64; 3]>, Vec<bool>)> {
    let f = std::fs::File::open(path)?;
    let reader = std::io::BufReader::new(f);
    let mut positions: Vec<[f64; 3]> = Vec::new();
    let mut used_indices: Vec<usize> = Vec::new();
    for line in reader.lines() {
        let line = line?;
        let mut words = line.split_whitespace();
        match words.next() {
            Some("v") => {
                let (Some(sx), Some(sy), Some(sz)) = (words.next(), words.next(), words.next()) else {
                    continue;
                };
                let (Ok(mut x), Ok(mut y), Ok(mut z)) = (sx.parse::<f64>(), sy.parse::<f64>(), sz.parse::<f64>()) else {
                    continue;
                };
                // Match tobj 4.0.5: 1 extra token is homogeneous `w`; 3 extra tokens are RGB colors.
                if let Some(first) = words.next() {
                    if words.next().is_none() {
                        if let Ok(w) = first.parse::<f64>() {
                            if w != 0.0 {
                                x /= w;
                                y /= w;
                                z /= w;
                            }
                        }
                    }
                }
                positions.push([x, y, z]);
            }
            Some("f") => {
                let toks: Vec<&str> = words.collect();
                if toks.len() < 3 {
                    continue;
                }
                let nv_so_far = positions.len() as isize;
                for tok in toks {
                    let head = tok.split('/').next().unwrap_or("");
                    if let Ok(vi) = head.parse::<isize>() {
                        if vi > 0 {
                            used_indices.push((vi - 1) as usize);
                        } else if vi < 0 {
                            let idx = nv_so_far + vi;
                            if idx >= 0 {
                                used_indices.push(idx as usize);
                            }
                        }
                    }
                }
            }
            _ => {}
        }
    }
    let mut used = vec![false; positions.len()];
    for idx in used_indices {
        if idx < used.len() {
            used[idx] = true;
        }
    }
    Ok((positions, used))
}

/// Load a mesh with exact-duplicate welding (`Weld::Exact`) and also return the [`FileVertexMap`] mapping 0-based
/// input-file vertex indices to the welded mesh's vertex indices (GLM-R1 d-1).
///
/// The returned [`TriMesh`] is byte-identical to [`load`] with [`Weld::Exact`].
pub fn load_exact_with_vertex_map(path: &Path, reg: &Registry) -> Result<(TriMesh, FileVertexMap)> {
    let mut m = io::load_checked(path, reg)?;
    // which file entries a triangle uses BEFORE the weld: an unreferenced entry that duplicates a referenced position
    // must stay unreferenced (the same rule as the OBJ branch below)
    let mut used_pre_weld = vec![false; m.n_verts()];
    for t in &m.triangles {
        for &v in t {
            used_pre_weld[v as usize] = true;
        }
    }
    let loaded = m.n_faces();
    let weld_remap = m.weld(0.0);
    note_weld(path, loaded, m.n_faces());
    let mut v_used_in_mesh = vec![false; m.n_verts()];
    for t in &m.triangles {
        for &v in t {
            v_used_in_mesh[v as usize] = true;
        }
    }
    let file_to_loaded = if path.extension().is_some_and(|e| e.eq_ignore_ascii_case("obj")) {
        let (file_pos, file_used) = scan_obj_file_vertices(path)?;
        let mut pos_to_vid: HashMap<[u64; 3], u32> = HashMap::with_capacity(m.n_verts());
        for (vi, &p) in m.positions.iter().enumerate() {
            pos_to_vid.entry(canon_pos_key(p)).or_insert(vi as u32);
        }
        file_pos
            .iter()
            .zip(file_used)
            .map(|(p, used)| {
                if !used {
                    return None;
                }
                pos_to_vid
                    .get(&canon_pos_key(*p))
                    .copied()
                    .filter(|&lv| v_used_in_mesh[lv as usize])
            })
            .collect()
    } else {
        weld_remap
            .into_iter()
            .zip(used_pre_weld)
            .map(|(lv, used)| (used && v_used_in_mesh[lv as usize]).then_some(lv))
            .collect()
    };
    Ok((m, FileVertexMap { file_to_loaded }))
}

/// `io::load_checked` (loader by extension + the CLI's checks), then [`weld`].
pub fn load(path: &Path, w: Weld, reg: &Registry) -> Result<TriMesh> {
    let raw = io::load_checked(path, reg)?;
    let loaded = raw.n_faces();
    let m = weld(raw, w)?;
    note_weld(path, loaded, m.n_faces());
    Ok(m)
}

/// FYM-FIX329: the same line as the CLI's `load` prints.
fn note_weld(path: &Path, loaded: usize, kept: usize) {
    if loaded > kept {
        io::load_note(path, format_args!("the weld dropped {} degenerate face(s) of {loaded}", loaded - kept));
    }
}

/// A polygon mesh from an OBJ (`v` + `f` lines; `f a/b/c` takes the vertex index, preserving quad / n-gon faces) or,
/// for any other registered mesh file, its triangles (`io::load_checked`). Moved verbatim from `main.rs` `load_poly`
/// so `guide-check` and `fymesher run builtin:guide-check` share one loader.
pub fn load_poly(path: &Path, reg: &Registry) -> Result<PolyMesh> {
    if path.extension().map(|e| e.eq_ignore_ascii_case("obj")).unwrap_or(false) {
        io::check_regular_file("mesh", path)?;
        match std::fs::File::open(path) {
            Ok(_) => {}
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                return Err(Error::Invalid(format!("mesh '{}' not found", path.display())));
            }
            Err(e) => return Err(Error::Invalid(format!("cannot read mesh '{}': {e}", path.display()))),
        }
        let mut pm = PolyMesh::default();
        let bad = |ln: usize, why: String| Error::Invalid(format!("'{}' line {ln}: {why}", path.display()));
        let mut lines_of: Vec<usize> = Vec::new();
        let text = std::fs::read_to_string(path).map_err(|e| Error::Invalid(format!("cannot read '{}': {e}", path.display())))?;
        for (ln, line) in text.lines().enumerate() {
            let ln = ln + 1;
            let mut it = line.split_whitespace();
            match it.next() {
                Some("v") => {
                    let c: Vec<f64> = it.take(3).filter_map(|x| x.parse().ok()).collect();
                    if c.len() != 3 {
                        return Err(bad(ln, "a vertex needs 3 numeric coordinates".into()));
                    }
                    pm.positions.push([c[0], c[1], c[2]]);
                }
                Some("f") => {
                    let n = pm.positions.len() as i64;
                    let mut f: Vec<u32> = Vec::new();
                    for tok in it {
                        let t = tok.split('/').next().unwrap_or("");
                        let i: i64 = t.parse().map_err(|_| bad(ln, format!("face index '{t}' is not an integer")))?;
                        let z = match i {
                            0 => return Err(bad(ln, "face index 0 is invalid (OBJ indices start at 1)".into())),
                            i if i < -n => return Err(bad(ln, format!("face index {i} is out of range ({n} vertices before this line)"))),
                            i if i < 0 => n + i,
                            i => i - 1,
                        };
                        f.push(u32::try_from(z).map_err(|_| bad(ln, format!("face index {i} is out of range")))?);
                    }
                    if f.len() < 3 {
                        return Err(bad(ln, format!("a face needs at least 3 vertices, got {}", f.len())));
                    }
                    pm.faces.push(f);
                    lines_of.push(ln);
                }
                _ => {}
            }
        }
        let n = pm.positions.len();
        for (f, &ln) in pm.faces.iter().zip(&lines_of) {
            if let Some(&z) = f.iter().find(|&&z| z as usize >= n) {
                return Err(bad(ln, format!("face index {} is out of range 1..={n} ({n} vertices)", z as u64 + 1)));
            }
        }
        check_poly(&pm, &format!("'{}'", path.display()))?;
        Ok(pm)
    } else {
        Ok(PolyMesh::from_tri(&io::load_checked(path, reg)?))
    }
}

/// FYM-FIX342: the checks of `io::load_checked` for the polygon OBJ that [`load_poly`] reads itself, so a checker
/// never passes a mesh with nothing in it or with coordinates that are not numbers. Face indices are checked by the
/// caller.
fn check_poly(pm: &PolyMesh, who: &str) -> Result<()> {
    if pm.faces.is_empty() {
        let why = match pm.positions.len() {
            0 => "has no vertices and no faces (empty file or no geometry)".to_string(),
            n => format!("has no faces ({n} vertices, but no 'f' line)"),
        };
        return Err(Error::Invalid(format!("{who} {why}")));
    }
    io::check_coords(&pm.positions, who)?;
    // the faces as a fan each: only "is there any area at all" is asked
    let area = pm.faces.iter().any(|f| {
        let p = |i: u32| pm.positions[i as usize];
        f.windows(2).skip(1).any(|w| TriMesh::new(vec![p(f[0]), p(w[0]), p(w[1])], vec![[0, 1, 2]]).area() > 0.0)
    });
    if !area {
        return Err(Error::Invalid(format!("{who} is degenerate: all {} faces have zero area", pm.faces.len())));
    }
    Ok(())
}

/// The legacy CLI's weld variants (moved from `main.rs` `load` and `run_visibility`):
/// - `Raw`: unchanged (features / field `--weld < 0`, clean, guide-check surfaces, quad `--work`);
/// - `Exact`: `TriMesh::weld(0.0)` (exact duplicates);
/// - `Tol(t)`, `t > 0`: `TriMesh::weld(t)`; `Err(Invalid)` when that leaves 0 faces (message names `--weld`, the
///   CLI flag it came from); `Tol(t)` with `t <= 0` or NaN welds exact duplicates, like the CLI's `--weld <= 0`;
/// - `KeepFaces(t)`: `visibility::weld_keep_faces` (face count and order kept); the unwelded mesh is dropped before
///   returning.
pub fn weld(mut m: TriMesh, w: Weld) -> Result<TriMesh> {
    match w {
        Weld::Raw => Ok(m),
        Weld::Tol(weld) if weld > 0.0 => {
            m.weld(weld);
            if m.n_faces() == 0 {
                let w = if (1e-4..1e6).contains(&weld) { weld.to_string() } else { format!("{weld:e}") };
                return Err(Error::Invalid(format!(
                    "--weld {w} collapsed the mesh to 0 faces (use a tolerance well below the mesh size)"
                )));
            }
            Ok(m)
        }
        Weld::Exact | Weld::Tol(_) => {
            m.weld(0.0); // exact duplicates only
            Ok(m)
        }
        Weld::KeepFaces(tol) => {
            let k = crate::visibility::weld_keep_faces(&m, tol);
            drop(m);
            Ok(k)
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::asset::{Asset, LoadOpts, Provenance, Weld};
    use crate::registry::Registry;

    /// `Asset::load` makes a fresh asset each time (`from_mesh`): a new epoch, gen 0, so a value cached on one load is
    /// never served on another (`run_step` compares (epoch, gen)).
    #[test]
    fn asset_load_gives_a_fresh_epoch_per_load() {
        let d = std::env::temp_dir().join(format!("fym_load_epoch_{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        let p = d.join("m.obj");
        crate::io::save_obj(&p, &crate::primitives::icosphere(1.0, 1)).unwrap();
        let opts = LoadOpts { weld: Weld::Exact, provenance: Provenance::Unknown };
        let reg = Registry::builtin();
        let (a, b) = (Asset::load(&p, &opts, &reg).unwrap(), Asset::load(&p, &opts, &reg).unwrap());
        let (va, vb) = (a.validity(), b.validity());
        assert_eq!((va.1, vb.1), (0, 0));
        assert!(va.0 >= 1 && vb.0 >= 1 && va.0 != vb.0, "{va:?} {vb:?}");
        let _ = std::fs::remove_dir_all(&d);
    }

    /// A malformed `v` line must be an error naming its line, not silently dropped (dropping shifts every later
    /// face index onto the wrong vertex).
    #[test]
    fn load_poly_rejects_malformed_vertex_line() {
        let d = std::env::temp_dir().join(format!("fym_load_badv_{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        let p = d.join("m.obj");
        std::fs::write(&p, "v 0 0 0\nv 1 x 0\nv 0 1 0\nf 1 2 3\n").unwrap();
        let e = super::load_poly(&p, &Registry::builtin()).expect_err("malformed v line must fail").to_string();
        assert!(e.contains("line 2"), "{e}");
        let _ = std::fs::remove_dir_all(&d);
    }
}
