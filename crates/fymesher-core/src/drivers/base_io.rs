//! FYM-L1b-2: the base loaders (obj, gltf; FYM-IO1: ply) and writers (obj, glb) of `Registry::builtin` (M5). They call the
//! existing `io` functions unchanged; validation is `io::load_checked`'s job, path wording in write errors the
//! caller's.

#![warn(missing_docs)]

use std::path::Path;

use crate::registry::{Loader, Writable, Writer};
use crate::{io, mesh::TriMesh, Error, Result};

/// Wavefront OBJ (`io::load_obj`: tobj, triangulated).
pub struct ObjLoader;
/// glTF 2.0, binary (.glb) or JSON (.gltf) (`io::load_gltf`).
pub struct GltfLoader;
/// Stanford PLY, ascii or binary (`io_ply::load_ply`, FYM-IO1; reader only).
pub struct PlyLoader;
/// OBJ writer (`io::save_obj`), triangle meshes.
pub struct ObjWriter;
/// GLB writer (`io::save_glb`), triangle meshes.
pub struct GlbWriter;
/// Coloured `_VISIBILITY` GLB writer (`visibility::save_visibility_glb`), `Writable::Visibility`.
pub struct GlbVisibilityWriter;

/// The registered instances (`Registry::builtin` lists them in this order: obj, gltf, ply; obj, glb, glb.visibility, quad.lod_dir).
pub static OBJ_LOADER: ObjLoader = ObjLoader;
/// See [`OBJ_LOADER`].
pub static GLTF_LOADER: GltfLoader = GltfLoader;
/// See [`OBJ_LOADER`].
pub static PLY_LOADER: PlyLoader = PlyLoader;
/// See [`OBJ_LOADER`].
pub static OBJ_WRITER: ObjWriter = ObjWriter;
/// See [`OBJ_LOADER`].
pub static GLB_WRITER: GlbWriter = GlbWriter;
/// See [`OBJ_LOADER`].
pub static GLB_VISIBILITY_WRITER: GlbVisibilityWriter = GlbVisibilityWriter;

impl Loader for ObjLoader {
    fn id(&self) -> &'static str {
        "obj"
    }
    fn extensions(&self) -> &'static [&'static str] {
        &["obj"]
    }
    fn load(&self, path: &Path) -> Result<TriMesh> {
        io::load_obj(path)
    }
}

impl Loader for PlyLoader {
    fn id(&self) -> &'static str {
        "ply"
    }
    fn extensions(&self) -> &'static [&'static str] {
        &["ply"]
    }
    fn load(&self, path: &Path) -> Result<TriMesh> {
        crate::io_ply::load_ply(path)
    }
}

impl Loader for GltfLoader {
    fn id(&self) -> &'static str {
        "gltf"
    }
    fn extensions(&self) -> &'static [&'static str] {
        &["glb", "gltf"]
    }
    fn load(&self, path: &Path) -> Result<TriMesh> {
        io::load_gltf(path)
    }
}

fn tri<'a>(id: &str, path: &Path, w: &Writable<'a>) -> Result<&'a TriMesh> {
    match w {
        Writable::Tri(m) => Ok(m),
        _ => Err(Error::Invalid(format!("writer {id} cannot write this output to '{}'", path.display()))),
    }
}

fn require_ext(id: &str, want: &str, path: &Path) -> Result<()> {
    if !path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case(want))
    {
        return Err(Error::Invalid(format!(
            "writer {id} requires a .{want} path, got '{}'",
            path.display()
        )));
    }
    Ok(())
}

impl Writer for ObjWriter {
    fn id(&self) -> &'static str {
        "obj"
    }
    fn extensions(&self) -> &'static [&'static str] {
        &["obj"]
    }
    fn accepts(&self, w: &Writable<'_>) -> bool {
        matches!(w, Writable::Tri(_))
    }
    fn write(&self, path: &Path, w: &Writable<'_>) -> Result<()> {
        let m = tri(self.id(), path, w)?;
        require_ext(self.id(), "obj", path)?;
        io::save_obj(path, m)
    }
}

impl Writer for GlbWriter {
    fn id(&self) -> &'static str {
        "glb"
    }
    fn extensions(&self) -> &'static [&'static str] {
        &["glb"]
    }
    fn accepts(&self, w: &Writable<'_>) -> bool {
        matches!(w, Writable::Tri(_))
    }
    fn write(&self, path: &Path, w: &Writable<'_>) -> Result<()> {
        let m = tri(self.id(), path, w)?;
        require_ext(self.id(), "glb", path)?;
        io::save_glb(path, m)
    }
}

impl Writer for GlbVisibilityWriter {
    fn id(&self) -> &'static str {
        "glb.visibility"
    }
    fn extensions(&self) -> &'static [&'static str] {
        &["glb"]
    }
    fn accepts(&self, w: &Writable<'_>) -> bool {
        matches!(w, Writable::Visibility(_, _))
    }
    fn write(&self, path: &Path, w: &Writable<'_>) -> Result<()> {
        let Writable::Visibility(m, vis) = w else {
            return Err(Error::Invalid(format!(
                "writer {} cannot write this output to '{}'",
                self.id(),
                path.display()
            )));
        };
        // N6: check extension even when selected explicitly by writer id
        require_ext(self.id(), "glb", path)?;
        // one score per face; a shorter vector would index out of bounds (panic) while scoring vertices
        if vis.score.len() != m.n_faces() {
            return Err(Error::Invalid(format!(
                "cannot write '{}': visibility has {} face scores but the mesh has {} faces",
                path.display(),
                vis.score.len(),
                m.n_faces()
            )));
        }
        if path.is_dir() {
            return Err(Error::Invalid(format!("cannot write '{}': it is a directory", path.display())));
        }
        if std::fs::symlink_metadata(path).is_ok_and(|md| md.file_type().is_symlink()) {
            return Err(Error::Invalid(format!("cannot write '{}': refusing to follow symlink", path.display())));
        }
        crate::visibility::save_visibility_glb(path, m, vis).map_err(|e| match e {
            Error::Io(io_err) => Error::Invalid(format!("cannot write '{}': {io_err}", path.display())),
            other => other,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::visibility::Visibility;

    #[test]
    fn visibility_writer_rejects_score_count_mismatch_without_panic_or_file() {
        let m = TriMesh::new(vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], vec![[0, 1, 2]]);
        let vis = Visibility::default(); // 0 scores for 1 face
        let path = std::env::temp_dir().join(format!("fym_baseio_vis_mismatch_{}.glb", std::process::id()));
        let _ = std::fs::remove_file(&path);
        let r = GLB_VISIBILITY_WRITER.write(&path, &Writable::Visibility(&m, &vis));
        assert!(matches!(r, Err(Error::Invalid(ref s)) if s.contains("face scores")), "{r:?}");
        assert!(!path.exists());
    }
}
