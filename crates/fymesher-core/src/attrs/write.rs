//! Attribute writers: OBJ (`v` / `vt` / `vn`, triple-indexed faces, `usemtl` runs, stub .mtl beside the file) and
//! GLB (per-material primitive split, TEXCOORD_0 / NORMAL / COLOR_0 accessors, materials with name + baseColorFactor).
//! With `None` (or an empty table set) both fall back to the legacy writers, byte for byte.

use super::passthrough::{emit_gltf, emit_obj_as_gltf, mtl_block_lines, out_dir, SaveOptions};
use super::WedgeAttrs;
use crate::io::check_output_file;
use crate::mesh::TriMesh;
use crate::Result;
use std::collections::HashMap;
use std::io::Write;
use std::path::Path;

fn live<'a>(m: &TriMesh, w: Option<&'a WedgeAttrs>) -> Result<Option<&'a WedgeAttrs>> {
    match w {
        Some(w) if !w.is_empty() => {
            w.validate(m.n_faces())?;
            if m.triangles.iter().flatten().any(|&v| v as usize >= m.positions.len()) {
                return Err(crate::Error::Invalid("attributes: a face references a missing vertex".into()));
            }
            Ok(Some(w))
        }
        _ => Ok(None),
    }
}

/// FYM-T42: how many materials the writer for `ext` ("obj" | "glb") puts in the file for `w`. The GLB writer keeps only
/// the materials some face still uses (a decimation can delete every face of one); the OBJ writer lists every material
/// in the `.mtl`. 0 when `w` carries no per-face materials.
pub fn written_material_count(w: &WedgeAttrs, ext: &str) -> usize {
    if w.material.is_empty() || w.materials.is_empty() {
        return 0;
    }
    if ext == "glb" {
        w.material.iter().collect::<std::collections::BTreeSet<_>>().len()
    } else {
        w.materials.len()
    }
}

/// FYM-FIX307: does a material that the writer for `ext` ("obj" | "glb") puts in the file sample a texture through UV set
/// 0? glTF materials count by `texCoord` (GLB output only: the OBJ writer emits stubs for them); OBJ `.mtl` statements
/// count when written (OBJ: every texture statement but `refl`; GLB: `map_Kd` / `map_Ke`, the two that are mapped).
pub fn written_material_samples_uv0(w: &WedgeAttrs, ext: &str) -> bool {
    if w.material.is_empty() || w.materials.is_empty() {
        return false;
    }
    let used: std::collections::BTreeSet<usize> = w.material.iter().map(|&m| m as usize).collect();
    if let (Some(g), "glb") = (&w.gltf_src, ext) {
        return used.iter().any(|&m| g.src_of[m].is_some_and(|i| super::passthrough::samples_uv(&g.materials[i], 0)));
    }
    let Some(o) = &w.obj_src else { return false };
    o.blocks
        .iter()
        .enumerate()
        .filter(|(i, _)| ext == "obj" || used.contains(i))
        .filter_map(|(_, b)| b.as_ref())
        .flat_map(|b| &b.lines)
        .filter_map(|l| super::passthrough::mtl_texture_parts(l))
        .any(|(kw, _, _)| if ext == "obj" { kw != "refl" } else { matches!(kw, "map_Kd" | "map_Ke") })
}

/// FYM-FIX326: does a material of the INPUT (one that a face uses) sample a texture through UV set 0? glTF by `texCoord`;
/// OBJ: by what the writer for `ext` emits (FYM-FIX328; into a .glb that is `map_Kd` / `map_Ke` only, so a material
/// with just a bump map does not count; into an .obj every texture statement but `refl`).
pub fn input_material_samples_uv0(w: &WedgeAttrs, ext: &str) -> bool {
    if w.gltf_src.is_some() || ext == "glb" {
        return written_material_samples_uv0(w, "glb");
    }
    let used: std::collections::BTreeSet<usize> = w.material.iter().map(|&m| m as usize).collect();
    let Some(o) = &w.obj_src else { return false };
    used.iter()
        .filter_map(|&i| o.blocks.get(i)?.as_ref())
        .flat_map(|b| &b.lines)
        .filter_map(|l| super::passthrough::mtl_texture_parts(l))
        .any(|(kw, _, _)| kw != "refl")
}

/// FYM-FIX326: the lowest UV set that does not exist yet and that no material samples. Sets are contiguous, so only the
/// first missing one qualifies: `None` when all [`super::MAX_EXTRA_UV_SETS`] extras exist or a material already names it.
pub fn free_uv_set(w: &WedgeAttrs) -> Option<usize> {
    let set = 1 + w.uv_extra.iter().take_while(|t| !t.is_empty()).count();
    let named = w.gltf_src.as_ref().is_some_and(|g| {
        w.material.iter().any(|&m| g.src_of[m as usize].is_some_and(|i| super::passthrough::samples_uv(&g.materials[i], set)))
    });
    (set <= super::MAX_EXTRA_UV_SETS && !named).then_some(set)
}

/// By extension: .obj, .glb.
pub fn save_attrs(path: &Path, m: &TriMesh, w: Option<&WedgeAttrs>) -> Result<()> {
    save_attrs_with(path, m, w, &SaveOptions::default()).map(|_| ())
}

/// [`save_attrs`] with options; returns the writer's notes (what was rewritten, embedded or not mapped).
pub fn save_attrs_with(path: &Path, m: &TriMesh, w: Option<&WedgeAttrs>, opts: &SaveOptions) -> Result<Vec<String>> {
    let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
    match ext.as_str() {
        "obj" => save_obj_attrs(path, m, w).map(|_| Vec::new()),
        "glb" => save_glb_attrs_with(path, m, w, opts),
        _ => Err(crate::Error::Format(format!("{ext} (writers: .obj, .glb)"))),
    }
}

/// Unique OBJ-safe material names: whitespace / control characters and the two characters the OBJ / MTL parser treats
/// specially inside a name (`#` starts a comment, `\` continues the line) become `_`, empty names become `material_<i>`,
/// a repeated name gets `_<i>` appended.
fn obj_names(w: &WedgeAttrs) -> Vec<String> {
    let mut seen = std::collections::HashSet::new();
    w.materials
        .iter()
        .enumerate()
        .map(|(i, m)| {
            let base: String = m.name.as_deref().unwrap_or("").chars().map(|c| if c.is_whitespace() || c.is_control() || c == '#' || c == '\\' { '_' } else { c }).collect();
            let stem = if base.is_empty() { format!("material_{i}") } else { base };
            let mut n = stem.clone();
            let mut suffix = i;
            while !seen.insert(n.clone()) {
                n = format!("{stem}_{suffix}");
                suffix += 1;
            }
            n
        })
        .collect()
}

/// FYM-T38 (audit D6 P3-4): one note per material the OBJ writer renames (`usemtl` / `newmtl` names are made
/// OBJ-safe and unique, see `obj_names`): `obj: material <i> renamed '<old>' -> '<new>'` (`'<unnamed>'` for a material
/// without a name). Empty when nothing is renamed or the output has no materials.
pub fn obj_material_renames(w: &WedgeAttrs) -> Vec<String> {
    if w.material.is_empty() || w.materials.is_empty() {
        return Vec::new();
    }
    let names = obj_names(w);
    w.materials
        .iter()
        .zip(&names)
        .enumerate()
        .filter(|(_, (m, new))| m.name.as_deref() != Some(new.as_str()))
        .map(|(i, (m, new))| {
            let old = match m.name.as_deref() {
                Some(o) if !o.is_empty() => o,
                _ => "<unnamed>",
            };
            format!("obj: material {i} renamed '{old}' -> '{new}'")
        })
        .collect()
}

pub fn save_obj_attrs(path: &Path, m: &TriMesh, w: Option<&WedgeAttrs>) -> Result<()> {
    let Some(w) = live(m, w)? else { return crate::io::save_obj(path, m) };
    check_output_file("output file", path)?;
    let has_mat = !w.material.is_empty() && !w.materials.is_empty();
    let names = obj_names(w);
    let mtl_path = path.with_extension("mtl");
    if has_mat {
        check_output_file("output file", &mtl_path)?;
        if mtl_path == path {
            return Err(crate::Error::Invalid("attributes: the .mtl would overwrite the output file".into()));
        }
    }
    // tables, first-use order
    let mut vt: Vec<[f32; 2]> = Vec::new();
    let mut vt_map: HashMap<[u32; 2], u32> = HashMap::new();
    let mut vn: Vec<[f32; 3]> = Vec::new();
    let mut vn_map: HashMap<[u32; 3], u32> = HashMap::new();
    let mut ti = Vec::with_capacity(w.uv0.len());
    for u in &w.uv0 {
        let k = [u[0].to_bits(), u[1].to_bits()];
        let id = *vt_map.entry(k).or_insert_with(|| {
            vt.push(*u);
            vt.len() as u32
        });
        ti.push(id);
    }
    let mut ni = Vec::with_capacity(w.normal.len());
    for n in &w.normal {
        let k = [n[0].to_bits(), n[1].to_bits(), n[2].to_bits()];
        let id = *vn_map.entry(k).or_insert_with(|| {
            vn.push(*n);
            vn.len() as u32
        });
        ni.push(id);
    }
    crate::io::atomic_write(path, |f| {
        let mut o = std::io::BufWriter::new(f);
        writeln!(o, "# fymesher {} v={} f={}", env!("CARGO_PKG_VERSION"), m.n_verts(), m.n_faces())?;
        if has_mat {
            let name = mtl_path.file_name().and_then(|n| n.to_str()).unwrap_or("out.mtl");
            writeln!(o, "mtllib {name}")?;
        }
        for p in &m.positions {
            writeln!(o, "v {} {} {}", p[0], p[1], p[2])?;
        }
        for t in &vt {
            // FYM-FIX307: the f64 of the f32, so a reader that parses f64 gets exactly the checked value
            writeln!(o, "vt {} {}", f64::from(t[0]), f64::from(t[1]))?;
        }
        for n in &vn {
            writeln!(o, "vn {} {} {}", n[0], n[1], n[2])?;
        }
        let mut cur_mat: Option<u32> = None;
        for (fi, t) in m.triangles.iter().enumerate() {
            if !w.material.is_empty() && cur_mat != Some(w.material[fi]) {
                cur_mat = Some(w.material[fi]);
                writeln!(o, "usemtl {}", names[w.material[fi] as usize])?;
            }
            write!(o, "f")?;
            for (c, &v) in t.iter().enumerate() {
                let k = 3 * fi + c;
                match (ti.get(k), ni.get(k)) {
                    (Some(a), Some(b)) => write!(o, " {}/{}/{}", v + 1, a, b)?,
                    (Some(a), None) => write!(o, " {}/{}", v + 1, a)?,
                    (None, Some(b)) => write!(o, " {}//{}", v + 1, b)?,
                    (None, None) => write!(o, " {}", v + 1)?,
                }
            }
            writeln!(o)?;
        }
        o.flush()
    })?;
    if has_mat {
        // FYM-W1: a material with an input `.mtl` block is written verbatim (texture names rewritten relative to the
        // output); the others get the stub (name + Kd)
        let blocks = w.obj_src.as_ref().map(|o| &o.blocks);
        let dir = if blocks.is_some_and(|b| b.iter().any(Option::is_some)) { Some(out_dir(&mtl_path)?) } else { None };
        crate::io::atomic_write(&mtl_path, |f| {
            let mut mt = std::io::BufWriter::new(f);
            if dir.is_some() {
                writeln!(mt, "# fymesher {} materials (input .mtl statements carried)", env!("CARGO_PKG_VERSION"))?;
            } else {
                writeln!(mt, "# fymesher {} stub materials (name + Kd)", env!("CARGO_PKG_VERSION"))?;
            }
            for (i, r) in w.materials.iter().enumerate() {
                writeln!(mt, "newmtl {}", names[i])?;
                match (blocks.and_then(|b| b.get(i)).and_then(Option::as_ref), dir.as_deref()) {
                    (Some(b), Some(d)) => {
                        for l in mtl_block_lines(b, d) {
                            writeln!(mt, "{l}")?;
                        }
                    }
                    _ => {
                        let c = r.base_color.unwrap_or([0.8, 0.8, 0.8, 1.0]);
                        writeln!(mt, "Kd {} {} {}", c[0], c[1], c[2])?;
                    }
                }
            }
            mt.flush()
        })?;
    }
    Ok(())
}

/// GLB with attributes. Faces are grouped by material id (ascending; one primitive per used id, `material` = that id);
/// without a material table there is one primitive. Inside a primitive a vertex is a distinct (position, UV, normal,
/// colour) tuple, in first-use order.
pub fn save_glb_attrs(path: &Path, m: &TriMesh, w: Option<&WedgeAttrs>) -> Result<()> {
    save_glb_attrs_with(path, m, w, &SaveOptions::default()).map(|_| ())
}

/// [`save_glb_attrs`] with options (FYM-W1: material passthrough, image embedding); returns the writer's notes.
pub fn save_glb_attrs_with(path: &Path, m: &TriMesh, w: Option<&WedgeAttrs>, opts: &SaveOptions) -> Result<Vec<String>> {
    let Some(w) = live(m, w)? else { return crate::io::save_glb(path, m).map(|_| Vec::new()) };
    check_output_file("output file", path)?;
    let (bytes, notes) = encode_glb_attrs(path, m, w, opts)?;
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        crate::progress::create_dir_all_tracked(parent)?;
    }
    crate::io::atomic_write_bytes(path, &bytes)?;
    Ok(notes)
}

/// Serialize a GLB with attributes in memory before touching the filesystem, so a validation or image-embedding /
/// `--link-images` refusal never creates directories or partial output files.
pub fn encode_glb_attrs(path: &Path, m: &TriMesh, w: &WedgeAttrs, opts: &SaveOptions) -> Result<(Vec<u8>, Vec<String>)> {
    let mut notes = Vec::new();
    let nf = m.n_faces();
    let has_mats = !w.material.is_empty() && !w.materials.is_empty();
    let mut groups: Vec<(Option<u32>, Vec<usize>)> = Vec::new();
    if !has_mats {
        groups.push((None, (0..nf).collect()));
    } else {
        let mut by: std::collections::BTreeMap<u32, Vec<usize>> = Default::default();
        for (f, &mid) in w.material.iter().enumerate() {
            by.entry(mid).or_default().push(f);
        }
        groups.extend(by.into_iter().map(|(k, v)| (Some(k), v)));
        if groups.is_empty() {
            groups.push((None, Vec::new()));
        }
    }
    let used_mids: Vec<usize> = groups.iter().filter_map(|(m, _)| m.map(|x| x as usize)).collect();
    // FYM-SK1: influences are written only together with their skin source
    let skin_src = w.skin_src.as_ref().filter(|_| !w.skin.is_empty());
    let skin_sets = skin_src.map_or(0, |s| s.sets);
    let mut bin: Vec<u8> = Vec::new();
    let mut views = Vec::new();
    let mut accessors = Vec::new();
    let mut prims = Vec::new();
    let mut add_view = |bin: &mut Vec<u8>, from: usize, target: u32| {
        views.push(serde_json::json!({"buffer": 0, "byteOffset": from, "byteLength": bin.len() - from, "target": target}));
        views.len() - 1
    };
    let f32s = |bin: &mut Vec<u8>, xs: &[f32]| {
        for x in xs {
            bin.extend_from_slice(&x.to_le_bytes());
        }
    };
    for (gi, (mat, faces)) in groups.iter().enumerate() {
        type Key = (u32, [u32; 2], [u32; 3], [u32; 4], [[u32; 2]; super::MAX_EXTRA_UV_SETS], [u32; 2 * super::skin::MAX_INFLUENCES]);
        let mut map: HashMap<Key, u32> = HashMap::new();
        let mut verts: Vec<usize> = Vec::new(); // first corner id of each local vertex
        let mut idx: Vec<u32> = Vec::with_capacity(faces.len() * 3);
        for &f in faces {
            for (c, &vtx) in m.triangles[f].iter().enumerate() {
                let k = 3 * f + c;
                let key: Key = (
                    vtx,
                    w.uv0.get(k).map_or([0; 2], |u| [u[0].to_bits(), u[1].to_bits()]),
                    w.normal.get(k).map_or([0; 3], |n| [n[0].to_bits(), n[1].to_bits(), n[2].to_bits()]),
                    w.color0.get(k).map_or([0; 4], |q| [q[0].to_bits(), q[1].to_bits(), q[2].to_bits(), q[3].to_bits()]),
                    std::array::from_fn(|s| w.uv_extra.get(s).and_then(|t| t.get(k)).map_or([0; 2], |u| [u[0].to_bits(), u[1].to_bits()])),
                    w.skin.get(k).map_or([0; 2 * super::skin::MAX_INFLUENCES], super::skin::SkinW::bits),
                );
                let id = *map.entry(key).or_insert_with(|| {
                    verts.push(k);
                    verts.len() as u32 - 1
                });
                idx.push(id);
            }
        }
        let mut attrs = serde_json::Map::new();
        // POSITION
        let from = bin.len();
        let (mut lo, mut hi) = ([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]);
        for &k in &verts {
            let p = m.positions[m.triangles[k / 3][k % 3] as usize];
            let q = [p[0] as f32, p[1] as f32, p[2] as f32];
            for a in 0..3 {
                lo[a] = lo[a].min(q[a]);
                hi[a] = hi[a].max(q[a]);
            }
            f32s(&mut bin, &q);
        }
        if verts.is_empty() {
            (lo, hi) = ([0.0; 3], [0.0; 3]);
        }
        let v = add_view(&mut bin, from, 34962);
        accessors.push(serde_json::json!({"bufferView": v, "componentType": 5126, "count": verts.len(), "type": "VEC3", "min": lo, "max": hi}));
        attrs.insert("POSITION".into(), (accessors.len() - 1).into());
        let mut push_attr = |name: &str, ty: &str, bin: &mut Vec<u8>, write: &dyn Fn(&mut Vec<u8>, usize)| {
            let from = bin.len();
            for &k in &verts {
                write(bin, k);
            }
            let v = add_view(bin, from, 34962);
            accessors.push(serde_json::json!({"bufferView": v, "componentType": 5126, "count": verts.len(), "type": ty}));
            attrs.insert(name.into(), (accessors.len() - 1).into());
        };
        if !w.uv0.is_empty() {
            push_attr("TEXCOORD_0", "VEC2", &mut bin, &|b, k| f32s(b, &w.uv0[k]));
        }
        if !w.normal.is_empty() {
            push_attr("NORMAL", "VEC3", &mut bin, &|b, k| f32s(b, &w.normal[k]));
        }
        if !w.color0.is_empty() {
            push_attr("COLOR_0", "VEC4", &mut bin, &|b, k| f32s(b, &w.color0[k]));
        }
        for (s, t) in w.uv_extra.iter().enumerate().take_while(|(_, t)| !t.is_empty()) {
            push_attr(&format!("TEXCOORD_{}", s + 1), "VEC2", &mut bin, &|b, k| f32s(b, &t[k]));
        }
        // FYM-SK1: WEIGHTS_n as f32 VEC4, JOINTS_n as u16 VEC4 (n < the input's influence sets)
        for set in 0..skin_sets {
            push_attr(&format!("WEIGHTS_{set}"), "VEC4", &mut bin, &|b, k| f32s(b, &w.skin[k].weights[4 * set..4 * set + 4]));
        }
        for set in 0..skin_sets {
            let from = bin.len();
            for &k in &verts {
                for j in &w.skin[k].joints[4 * set..4 * set + 4] {
                    bin.extend_from_slice(&j.to_le_bytes());
                }
            }
            let v = add_view(&mut bin, from, 34962);
            accessors.push(serde_json::json!({"bufferView": v, "componentType": 5123, "count": verts.len(), "type": "VEC4"}));
            attrs.insert(format!("JOINTS_{set}"), (accessors.len() - 1).into());
        }
        let from = bin.len();
        for i in &idx {
            bin.extend_from_slice(&i.to_le_bytes());
        }
        let v = add_view(&mut bin, from, 34963);
        accessors.push(serde_json::json!({"bufferView": v, "componentType": 5125, "count": idx.len(), "type": "SCALAR"}));
        let mut p = serde_json::json!({"attributes": attrs, "indices": accessors.len() - 1, "mode": 4});
        if mat.is_some() {
            p["material"] = (gi as u32).into();
        }
        prims.push(p);
    }
    // FYM-W1 / FYM-W1v: materials from the input's material side (glTF verbatim, OBJ mapped), compacted to surviving
    // `used_mids`, images appended to the BIN chunk
    let n_uv = if w.uv0.is_empty() { 0 } else { 1 + w.uv_extra.iter().take_while(|t| !t.is_empty()).count() };
    let mat_out = match (&w.gltf_src, &w.obj_src) {
        (Some(g), _) if !used_mids.is_empty() => {
            Some(emit_gltf(g, &used_mids, &out_dir(path)?, opts, n_uv, &mut bin, &mut views, &mut notes)?)
        }
        (None, Some(o)) if !used_mids.is_empty() => {
            Some(emit_obj_as_gltf(w, o, &used_mids, &out_dir(path)?, opts, &mut bin, &mut views, &mut notes)?)
        }
        _ => None,
    };
    let skin_out = skin_src.map(|src| super::skin::emit(src, &mut bin, &mut views, &mut accessors));
    let mut json = serde_json::json!({
        "asset": {"version": "2.0", "generator": format!("fymesher {}", env!("CARGO_PKG_VERSION"))},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0, "name": "fymesher"}],
        "meshes": [{"name": "fymesher", "primitives": prims}],
        "buffers": [{"byteLength": bin.len()}],
        "bufferViews": views,
        "accessors": accessors
    });
    if let Some(mo) = mat_out {
        json["materials"] = mo.materials.into();
        for (key, v) in [("textures", mo.textures), ("images", mo.images), ("samplers", mo.samplers)] {
            if !v.is_empty() {
                json[key] = v.into();
            }
        }
        for (key, v) in [("extensionsUsed", mo.extensions_used), ("extensionsRequired", mo.extensions_required)] {
            if !v.is_empty() {
                json[key] = v.into();
            }
        }
        json["buffers"][0]["byteLength"] = bin.len().into();
    } else if !used_mids.is_empty() {
        let mats: Vec<_> = used_mids
            .iter()
            .map(|&mid| {
                let r = &w.materials[mid];
                let mut o = serde_json::Map::new();
                if let Some(n) = &r.name {
                    o.insert("name".into(), n.clone().into());
                }
                if let Some(c) = r.base_color {
                    o.insert("pbrMetallicRoughness".into(), serde_json::json!({"baseColorFactor": c}));
                }
                serde_json::Value::Object(o)
            })
            .collect();
        json["materials"] = mats.into();
    }
    if let Some((nodes, roots, skin, animations)) = skin_out {
        json["nodes"] = nodes.into();
        json["scenes"] = serde_json::json!([{ "nodes": roots }]);
        json["skins"] = serde_json::json!([skin]);
        if !animations.is_empty() {
            json["animations"] = animations.into();
        }
        json["buffers"][0]["byteLength"] = bin.len().into();
    }
    let mut js = serde_json::to_vec(&json)?;
    while !js.len().is_multiple_of(4) {
        js.push(b' ');
    }
    while !bin.len().is_multiple_of(4) {
        bin.push(0);
    }
    let total = 12 + 8 + js.len() + 8 + bin.len();
    if total > u32::MAX as usize {
        return Err(crate::Error::Invalid("attributes: GLB larger than 4 GiB".into()));
    }
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(b"glTF");
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&(total as u32).to_le_bytes());
    out.extend_from_slice(&(js.len() as u32).to_le_bytes());
    out.extend_from_slice(b"JSON");
    out.extend_from_slice(&js);
    out.extend_from_slice(&(bin.len() as u32).to_le_bytes());
    out.extend_from_slice(b"BIN\0");
    out.extend_from_slice(&bin);
    Ok((out, notes))
}
