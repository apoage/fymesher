//! PNG (8-bit / 16-bit big-endian) encoder, `CONST_LSB = 1` PBR constant-factor collapse, self-contained
//! `low_baked.glb` binary glTF 2.0 writer, and safe output file helpers for [`crate::bake`].

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use serde_json::{json, Map, Value};

use crate::bake::cage::LowScene;
use crate::bake::material::AlphaMode;
use crate::{Error, Result};

/// A channel span `<= CONST_LSB` (1 step in 8-bit `[0..255]`) across all hit texels collapses to a scalar glTF factor
/// unless `--force-textures` or `--orm` is set (matches `scripts/bake/_blender_bake.py`).
pub const CONST_LSB: i32 = 1;

#[inline]
pub fn quantize_u8(v: f32) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0 + 0.5).floor() as u8
}

#[inline]
pub fn quantize_u16(v: f32) -> u16 {
    (v.clamp(0.0, 1.0) * 65535.0 + 0.5).floor() as u16
}

/// Encode a `V-up` float32 image (`height * width * channels`, row 0 = bottom) into an 8-bit or 16-bit PNG in memory,
/// flipping rows top-down on the fly without duplicating the full float image.
pub fn encode_png_vup(
    data: &[f32],
    width: u32,
    height: u32,
    channels: usize,
    bit_depth: u8,
) -> Result<Vec<u8>> {
    let color_type = match channels {
        1 => png::ColorType::Grayscale,
        3 => png::ColorType::Rgb,
        4 => png::ColorType::Rgba,
        other => return Err(Error::Invalid(format!("bake: unsupported PNG channel count {other}"))),
    };
    let png_depth = match bit_depth {
        8 => png::BitDepth::Eight,
        16 => png::BitDepth::Sixteen,
        other => return Err(Error::Invalid(format!("bake: unsupported PNG bit depth {other} (expected 8 or 16)"))),
    };
    let mut buf = Vec::new();
    {
        let mut enc = png::Encoder::new(&mut buf, width, height);
        enc.set_color(color_type);
        enc.set_depth(png_depth);
        enc.set_compression(png::Compression::Fast);
        let mut writer = enc
            .write_header()
            .map_err(|e| Error::Invalid(format!("bake: PNG header error: {e}")))?;
        let mut stream = writer
            .stream_writer()
            .map_err(|e| Error::Invalid(format!("bake: PNG stream error: {e}")))?;

        let w = width as usize;
        let h = height as usize;
        let row_elems = w * channels;
        if bit_depth == 8 {
            let mut row_buf = vec![0u8; row_elems];
            for png_y in 0..h {
                let vup_y = h - 1 - png_y;
                let src = &data[vup_y * row_elems..(vup_y + 1) * row_elems];
                for (dst_b, &val) in row_buf.iter_mut().zip(src.iter()) {
                    *dst_b = quantize_u8(val);
                }
                std::io::Write::write_all(&mut stream, &row_buf)
                    .map_err(|e| Error::Invalid(format!("bake: PNG write error: {e}")))?;
            }
        } else {
            let mut row_buf = vec![0u8; row_elems * 2];
            for png_y in 0..h {
                let vup_y = h - 1 - png_y;
                let src = &data[vup_y * row_elems..(vup_y + 1) * row_elems];
                for (i, &val) in src.iter().enumerate() {
                    let be = quantize_u16(val).to_be_bytes();
                    row_buf[2 * i] = be[0];
                    row_buf[2 * i + 1] = be[1];
                }
                std::io::Write::write_all(&mut stream, &row_buf)
                    .map_err(|e| Error::Invalid(format!("bake: PNG write error: {e}")))?;
            }
        }
        stream
            .finish()
            .map_err(|e| Error::Invalid(format!("bake: PNG finish error: {e}")))?;
    }
    Ok(buf)
}

/// Per-channel `(min_u8, max_u8)` over `hit` texels (`None` when `hit` has zero `true` entries).
pub fn hit_u8_range(data: &[f32], hit: &[bool], channels: usize) -> Option<(Vec<i32>, Vec<i32>)> {
    let mut lo = vec![255i32; channels];
    let mut hi = vec![0i32; channels];
    let mut any = false;
    for (i, &h) in hit.iter().enumerate() {
        if !h {
            continue;
        }
        any = true;
        let base = i * channels;
        for c in 0..channels {
            let q = quantize_u8(data[base + c]) as i32;
            lo[c] = lo[c].min(q);
            hi[c] = hi[c].max(q);
        }
    }
    any.then_some((lo, hi))
}

/// Inputs for building the self-contained `low_baked.glb` material & embedded textures.
#[derive(Default)]
pub struct GlbMaterialPack<'a> {
    pub basecolor_png8: Option<&'a [u8]>,
    pub normal_png8: Option<&'a [u8]>,
    pub metalrough_png8: Option<&'a [u8]>,
    pub ao_png8: Option<&'a [u8]>,
    pub emission_png8: Option<&'a [u8]>,
    pub orm_shared: bool,
    pub metallic_factor: Option<f32>,
    pub roughness_factor: Option<f32>,
    pub emissive_factor: Option<[f32; 3]>,
    pub emissive_strength: Option<f32>,
    pub alpha_mode: Option<(AlphaMode, f32)>,
    pub double_sided: bool,
}

/// Build a self-contained binary glTF 2.0 (`low_baked.glb`) holding `low` with its exact MikkTSpace shading normals,
/// `V-down` `TEXCOORD_0`, and embedded baked PNG textures.
pub fn encode_low_baked_glb(low: &LowScene, pack: &GlbMaterialPack<'_>) -> Result<Vec<u8>> {
    let n_faces = low.mesh.n_faces();
    // Deduplicate corners with identical `(pos, normal, uv_gltf)` bits so smooth shading & exact seams are preserved
    #[derive(Hash, PartialEq, Eq)]
    struct CornerKey {
        pos: [u32; 3],
        nrm: [u32; 3],
        uv: [u32; 2],
    }

    let mut vert_map: HashMap<CornerKey, u32> = HashMap::with_capacity(low.mesh.n_verts() * 2);
    let mut positions: Vec<[f32; 3]> = Vec::new();
    let mut normals: Vec<[f32; 3]> = Vec::new();
    let mut uvs: Vec<[f32; 2]> = Vec::new();
    let mut indices: Vec<u32> = Vec::with_capacity(3 * n_faces);

    let mut pos_min = [f32::INFINITY; 3];
    let mut pos_max = [f32::NEG_INFINITY; 3];

    for f in 0..n_faces {
        let tri = low.mesh.triangles[f];
        for c in 0..3 {
            let ci = 3 * f + c;
            let p64 = low.mesh.positions[tri[c] as usize];
            let pf = [p64[0] as f32, p64[1] as f32, p64[2] as f32];
            let nf = low.corner_normals[ci];
            let uv_up = low.corner_uvs[ci];
            // glTF `TEXCOORD_0` is V-down (`(0,0)` top-left): `v_gltf = 1.0 - v_up`
            let uv_gltf = [uv_up[0], 1.0 - uv_up[1]];
            let key = CornerKey {
                pos: [pf[0].to_bits(), pf[1].to_bits(), pf[2].to_bits()],
                nrm: [nf[0].to_bits(), nf[1].to_bits(), nf[2].to_bits()],
                uv: [uv_gltf[0].to_bits(), uv_gltf[1].to_bits()],
            };
            let next_v = positions.len() as u32;
            let vid = *vert_map.entry(key).or_insert_with(|| {
                for k in 0..3 {
                    pos_min[k] = pos_min[k].min(pf[k]);
                    pos_max[k] = pos_max[k].max(pf[k]);
                }
                positions.push(pf);
                normals.push(nf);
                uvs.push(uv_gltf);
                next_v
            });
            indices.push(vid);
        }
    }

    let n_verts = positions.len();
    let mut bin: Vec<u8> = Vec::with_capacity(n_verts * 32 + indices.len() * 4 + 65536);
    let mut views: Vec<Value> = Vec::new();
    let mut accessors: Vec<Value> = Vec::new();

    let pad4 = |b: &mut Vec<u8>| {
        while !b.len().is_multiple_of(4) {
            b.push(0);
        }
    };

    // BufferView 0: POSITION (FLOAT VEC3, target ARRAY_BUFFER = 34962)
    let pos_off = bin.len();
    for p in &positions {
        for &x in p {
            bin.extend_from_slice(&x.to_le_bytes());
        }
    }
    let pos_len = bin.len() - pos_off;
    views.push(json!({"buffer": 0, "byteOffset": pos_off, "byteLength": pos_len, "target": 34962}));
    accessors.push(json!({
        "bufferView": 0,
        "componentType": 5126,
        "count": n_verts,
        "type": "VEC3",
        "min": [pos_min[0], pos_min[1], pos_min[2]],
        "max": [pos_max[0], pos_max[1], pos_max[2]],
    }));

    // BufferView 1: NORMAL (FLOAT VEC3)
    pad4(&mut bin);
    let nrm_off = bin.len();
    for n in &normals {
        for &x in n {
            bin.extend_from_slice(&x.to_le_bytes());
        }
    }
    let nrm_len = bin.len() - nrm_off;
    views.push(json!({"buffer": 0, "byteOffset": nrm_off, "byteLength": nrm_len, "target": 34962}));
    accessors.push(json!({
        "bufferView": 1,
        "componentType": 5126,
        "count": n_verts,
        "type": "VEC3",
    }));

    // BufferView 2: TEXCOORD_0 (FLOAT VEC2)
    pad4(&mut bin);
    let uv_off = bin.len();
    for u in &uvs {
        for &x in u {
            bin.extend_from_slice(&x.to_le_bytes());
        }
    }
    let uv_len = bin.len() - uv_off;
    views.push(json!({"buffer": 0, "byteOffset": uv_off, "byteLength": uv_len, "target": 34962}));
    accessors.push(json!({
        "bufferView": 2,
        "componentType": 5126,
        "count": n_verts,
        "type": "VEC2",
    }));

    // BufferView 3: INDICES (UNSIGNED_INT SCALAR, target ELEMENT_ARRAY_BUFFER = 34963)
    pad4(&mut bin);
    let idx_off = bin.len();
    for &i in &indices {
        bin.extend_from_slice(&i.to_le_bytes());
    }
    let idx_len = bin.len() - idx_off;
    views.push(json!({"buffer": 0, "byteOffset": idx_off, "byteLength": idx_len, "target": 34963}));
    accessors.push(json!({
        "bufferView": 3,
        "componentType": 5125,
        "count": indices.len(),
        "type": "SCALAR",
    }));

    // Embedded PNG textures
    let mut images: Vec<Value> = Vec::new();
    let mut textures: Vec<Value> = Vec::new();
    let mut push_png_tex = |name: &str, png_bytes: &[u8]| -> usize {
        pad4(&mut bin);
        let off = bin.len();
        bin.extend_from_slice(png_bytes);
        let bv_idx = views.len();
        views.push(json!({"buffer": 0, "byteOffset": off, "byteLength": png_bytes.len()}));
        let img_idx = images.len();
        images.push(json!({"name": name, "mimeType": "image/png", "bufferView": bv_idx}));
        let tex_idx = textures.len();
        textures.push(json!({"sampler": 0, "source": img_idx}));
        tex_idx
    };

    let mut pbr = Map::new();
    if let Some(bc) = pack.basecolor_png8 {
        let tid = push_png_tex("basecolor", bc);
        pbr.insert("baseColorTexture".into(), json!({"index": tid}));
    } else {
        pbr.insert("baseColorFactor".into(), json!([0.8, 0.8, 0.8, 1.0]));
    }

    let mut mr_tex_id: Option<usize> = None;
    if let Some(mr) = pack.metalrough_png8 {
        let tid = push_png_tex(if pack.orm_shared { "orm" } else { "metallicRoughness" }, mr);
        pbr.insert("metallicRoughnessTexture".into(), json!({"index": tid}));
        mr_tex_id = Some(tid);
    } else {
        pbr.insert("metallicFactor".into(), json!(pack.metallic_factor.unwrap_or(0.0)));
        pbr.insert("roughnessFactor".into(), json!(pack.roughness_factor.unwrap_or(1.0)));
    }

    let mut mat = Map::new();
    mat.insert("name".into(), json!("baked"));
    mat.insert("doubleSided".into(), json!(pack.double_sided));
    mat.insert("pbrMetallicRoughness".into(), Value::Object(pbr));

    if let Some(nm) = pack.normal_png8 {
        let tid = push_png_tex("normal", nm);
        mat.insert("normalTexture".into(), json!({"index": tid}));
    }
    if pack.orm_shared {
        if let Some(tid) = mr_tex_id {
            mat.insert("occlusionTexture".into(), json!({"index": tid}));
        }
    } else if let Some(ao) = pack.ao_png8 {
        let tid = push_png_tex("ao", ao);
        mat.insert("occlusionTexture".into(), json!({"index": tid}));
    }
    if let Some(em) = pack.emission_png8 {
        let tid = push_png_tex("emission", em);
        mat.insert("emissiveTexture".into(), json!({"index": tid}));
        mat.insert("emissiveFactor".into(), json!([1.0, 1.0, 1.0]));
    } else if let Some(ef) = pack.emissive_factor {
        mat.insert("emissiveFactor".into(), json!([ef[0], ef[1], ef[2]]));
    }

    let mut ext_used: Vec<&'static str> = Vec::new();
    if let Some(str_val) = pack.emissive_strength.filter(|&s| (s - 1.0).abs() > 1e-5) {
        mat.insert(
            "extensions".into(),
            json!({
                "KHR_materials_emissive_strength": {
                    "emissiveStrength": str_val
                }
            }),
        );
        ext_used.push("KHR_materials_emissive_strength");
    }

    if let Some((am, cutoff)) = pack.alpha_mode {
        match am {
            AlphaMode::Opaque => {}
            AlphaMode::Blend => {
                mat.insert("alphaMode".into(), json!("BLEND"));
            }
            AlphaMode::Mask => {
                mat.insert("alphaMode".into(), json!("MASK"));
                mat.insert("alphaCutoff".into(), json!(cutoff));
            }
        }
    }

    pad4(&mut bin);
    let mut root = Map::new();
    root.insert("asset".into(), json!({"version": "2.0", "generator": "fymesher bake"}));
    if !ext_used.is_empty() {
        root.insert("extensionsUsed".into(), json!(ext_used));
    }
    root.insert("scene".into(), json!(0));
    root.insert("scenes".into(), json!([{"nodes": [0]}]));
    root.insert("nodes".into(), json!([{"mesh": 0, "name": "low_baked"}]));
    root.insert(
        "meshes".into(),
        json!([{
            "name": "low_baked",
            "primitives": [{
                "attributes": {
                    "POSITION": 0,
                    "NORMAL": 1,
                    "TEXCOORD_0": 2
                },
                "indices": 3,
                "material": 0,
                "mode": 4
            }]
        }]),
    );
    root.insert("materials".into(), json!([Value::Object(mat)]));
    if !textures.is_empty() {
        root.insert(
            "samplers".into(),
            json!([{"magFilter": 9729, "minFilter": 9987, "wrapS": 10497, "wrapT": 10497}]),
        );
        root.insert("textures".into(), Value::Array(textures));
        root.insert("images".into(), Value::Array(images));
    }
    root.insert("accessors".into(), Value::Array(accessors));
    root.insert("bufferViews".into(), Value::Array(views));
    root.insert("buffers".into(), json!([{"byteLength": bin.len()}]));

    let mut json_bytes = serde_json::to_vec(&Value::Object(root))?;
    while !json_bytes.len().is_multiple_of(4) {
        json_bytes.push(b' ');
    }

    let total_len = 12 + 8 + json_bytes.len() + 8 + bin.len();
    let mut glb = Vec::with_capacity(total_len);
    glb.extend_from_slice(b"glTF");
    glb.extend_from_slice(&2u32.to_le_bytes());
    glb.extend_from_slice(&(total_len as u32).to_le_bytes());
    glb.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
    glb.extend_from_slice(&0x4E4F_534Au32.to_le_bytes()); // JSON
    glb.extend_from_slice(&json_bytes);
    glb.extend_from_slice(&(bin.len() as u32).to_le_bytes());
    glb.extend_from_slice(&0x004E_4942u32.to_le_bytes()); // BIN\0
    glb.extend_from_slice(&bin);
    Ok(glb)
}

/// Write all files of one bake, or none (FYM-FIX222): every file is first written completely to a temp file beside
/// its target, and only then are the temps renamed into place. A write that fails (read-only target, full disk) leaves
/// the outputs of an earlier bake as they were.
pub fn write_bake_files(files: &[(PathBuf, &[u8])]) -> Result<()> {
    let fail = |path: &Path, e: std::io::Error| Error::Invalid(format!("cannot write '{}': {e}", path.display()));
    let mut staged: Vec<(PathBuf, &Path)> = Vec::with_capacity(files.len());
    let mut guards = Vec::with_capacity(files.len());
    let result = (|| {
        for (i, (path, bytes)) in files.iter().enumerate() {
            if path.is_dir() {
                return Err(Error::Invalid(format!("cannot write '{}': it is a directory", path.display())));
            }
            crate::io::refuse_symlink_output(path)?;
            crate::io::check_output_file("output file", path)?;
            let old = std::fs::symlink_metadata(path).ok();
            if old.is_some() {
                // without truncating: a read-only existing output fails here and stays untouched
                std::fs::OpenOptions::new().write(true).open(path).map_err(|e| fail(path, e))?;
            }
            let tmp = path.with_file_name(format!(".fymesher-tmp-bake-{}-{i}", std::process::id()));
            let mut f =
                std::fs::OpenOptions::new().write(true).create_new(true).open(&tmp).map_err(|e| fail(path, e))?;
            guards.push(crate::progress::guard_temp(tmp.clone()));
            staged.push((tmp, path));
            if let Some(md) = old {
                let _ = f.set_permissions(md.permissions());
            }
            std::io::Write::write_all(&mut f, bytes).map_err(|e| fail(path, e))?;
        }
        crate::progress::checkpoint();
        for (tmp, path) in &staged {
            if std::fs::symlink_metadata(path).is_err() {
                crate::progress::register_output(path.to_path_buf());
            }
            std::fs::rename(tmp, path).map_err(|e| fail(path, e))?;
        }
        Ok(())
    })();
    if result.is_err() {
        for (tmp, _) in &staged {
            let _ = std::fs::remove_file(tmp);
        }
    }
    result
}
