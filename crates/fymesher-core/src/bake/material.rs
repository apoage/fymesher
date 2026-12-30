//! High-mesh scene & PBR material evaluator for [`crate::bake`].
//!
//! Memory discipline (H5, 17–50 M triangle inputs):
//! - Geometry moves directly into [`crate::bvh::Bvh::from_parts`] without cloning (`~80 B/tri`).
//! - Untextured / scan meshes without wedge attributes allocate zero per-corner tables (`0 extra B/tri`): geometric
//!   normals and surface curvature probes are computed on the fly from `Bvh`.
//! - When the high mesh carries glTF (`gltf_src`, including `EXT_texture_webp`, `KHR_texture_transform`,
//!   `KHR_materials_emissive_strength`, `TEXCOORD_0..3`, `normalTexture`) or OBJ/MTL (`obj_src`) textures, images are
//!   decoded once into linear-ready 8-bit buffers and sampled with bilinear wrap modes in linear light.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use serde_json::Value;

use crate::attrs::{obj::mtl_map_operand, passthrough::resolve_mtl_texture, GltfMaterialSource, ObjMaterialSource, WedgeAttrs};
use crate::bvh::Bvh;
use crate::math::*;
use crate::mesh::TriMesh;
use crate::{Error, Result};

/// sRGB `[0, 1]` -> scene-linear `[0, 1]` (IEC 61966-2-1).
#[inline]
pub fn srgb_to_linear(c: f32) -> f32 {
    let x = c.clamp(0.0, 1.0);
    if x <= 0.04045 {
        x / 12.92
    } else {
        ((x + 0.055) / 1.055).powf(2.4)
    }
}

/// Scene-linear `[0, 1]` -> sRGB `[0, 1]` (IEC 61966-2-1).
#[inline]
pub fn linear_to_srgb(c: f32) -> f32 {
    let x = c.clamp(0.0, 1.0);
    if x <= 0.003_130_8 {
        x * 12.92
    } else {
        1.055 * x.powf(1.0 / 2.4) - 0.055
    }
}

/// Fast 256-entry lookup table for `u8` sRGB -> `f32` linear.
#[inline]
fn srgb_u8_to_linear(b: u8) -> f32 {
    static LUT: std::sync::OnceLock<[f32; 256]> = std::sync::OnceLock::new();
    let lut = LUT.get_or_init(|| {
        let mut t = [0.0f32; 256];
        for (i, slot) in t.iter_mut().enumerate() {
            *slot = srgb_to_linear(i as f32 / 255.0);
        }
        t
    });
    lut[b as usize]
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WrapMode {
    Repeat,
    ClampToEdge,
    MirroredRepeat,
}

impl WrapMode {
    fn from_gltf(code: Option<u64>) -> Self {
        match code {
            Some(33071) => Self::ClampToEdge,
            Some(33648) => Self::MirroredRepeat,
            _ => Self::Repeat,
        }
    }

    #[inline]
    fn apply(self, x: f64) -> f64 {
        match self {
            Self::Repeat => x.rem_euclid(1.0),
            Self::ClampToEdge => x.clamp(0.0, 1.0),
            Self::MirroredRepeat => {
                let m = x.rem_euclid(2.0);
                if m <= 1.0 { m } else { 2.0 - m }
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FilterMode {
    Linear,
    Nearest,
}

/// Decoded RGBA8 image stored top-down (glTF / PNG row 0 = top).
pub struct DecodedImage {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}

impl DecodedImage {
    pub fn from_bytes(label: &str, bytes: &[u8]) -> Result<Self> {
        let dyn_img = image::load_from_memory(bytes)
            .map_err(|e| Error::Invalid(format!("bake: cannot decode texture {label}: {e}")))?;
        let rgba8 = dyn_img.to_rgba8();
        let (width, height) = rgba8.dimensions();
        if width == 0 || height == 0 {
            return Err(Error::Invalid(format!("bake: decoded texture {label} has zero dimensions")));
        }
        Ok(Self { width, height, rgba: rgba8.into_raw() })
    }

    pub fn from_file(path: &Path) -> Result<Self> {
        crate::io::check_regular_file("texture file", path)?;
        let bytes = std::fs::read(path)
            .map_err(|e| Error::Invalid(format!("bake: cannot read texture '{}': {e}", path.display())))?;
        Self::from_bytes(&path.display().to_string(), &bytes)
    }

    #[inline]
    fn fetch_texel(&self, ix: u32, iy: u32, srgb: bool) -> [f32; 4] {
        let idx = ((iy as usize) * (self.width as usize) + (ix as usize)) * 4;
        let p = &self.rgba[idx..idx + 4];
        if srgb {
            [
                srgb_u8_to_linear(p[0]),
                srgb_u8_to_linear(p[1]),
                srgb_u8_to_linear(p[2]),
                p[3] as f32 / 255.0,
            ]
        } else {
            [
                p[0] as f32 / 255.0,
                p[1] as f32 / 255.0,
                p[2] as f32 / 255.0,
                p[3] as f32 / 255.0,
            ]
        }
    }

    /// Sample `(u, v_top_down)` in `[0, 1]^2` (after wrap) in linear light.
    pub fn sample(
        &self,
        u: f64,
        v_top_down: f64,
        wrap_s: WrapMode,
        wrap_t: WrapMode,
        filter: FilterMode,
        srgb: bool,
    ) -> [f32; 4] {
        let uw = wrap_s.apply(u);
        let vw = wrap_t.apply(v_top_down);
        let w = self.width as i64;
        let h = self.height as i64;
        match filter {
            FilterMode::Nearest => {
                let ix = ((uw * w as f64).floor() as i64).clamp(0, w - 1) as u32;
                let iy = ((vw * h as f64).floor() as i64).clamp(0, h - 1) as u32;
                self.fetch_texel(ix, iy, srgb)
            }
            FilterMode::Linear => {
                let fx = uw * (w as f64) - 0.5;
                let fy = vw * (h as f64) - 0.5;
                let x0 = fx.floor() as i64;
                let y0 = fy.floor() as i64;
                let tx = (fx - x0 as f64) as f32;
                let ty = (fy - y0 as f64) as f32;
                let map_coord = |c: i64, dim: i64, wrap: WrapMode| -> u32 {
                    match wrap {
                        WrapMode::Repeat => c.rem_euclid(dim) as u32,
                        WrapMode::ClampToEdge => c.clamp(0, dim - 1) as u32,
                        WrapMode::MirroredRepeat => {
                            let m = c.rem_euclid(2 * dim);
                            (if m < dim { m } else { 2 * dim - 1 - m }) as u32
                        }
                    }
                };
                let ix0 = map_coord(x0, w, wrap_s);
                let ix1 = map_coord(x0 + 1, w, wrap_s);
                let iy0 = map_coord(y0, h, wrap_t);
                let iy1 = map_coord(y0 + 1, h, wrap_t);
                let c00 = self.fetch_texel(ix0, iy0, srgb);
                let c10 = self.fetch_texel(ix1, iy0, srgb);
                let c01 = self.fetch_texel(ix0, iy1, srgb);
                let c11 = self.fetch_texel(ix1, iy1, srgb);
                let mut out = [0.0f32; 4];
                for k in 0..4 {
                    let top = c00[k] + tx * (c10[k] - c00[k]);
                    let bot = c01[k] + tx * (c11[k] - c01[k]);
                    out[k] = top + ty * (bot - top);
                }
                out
            }
        }
    }
}

/// Optional `KHR_texture_transform` parameters in raw UV coordinates.
#[derive(Clone, Copy, Debug)]
pub struct TexBinding {
    pub image_idx: usize,
    pub tex_coord: usize,
    pub offset: [f64; 2],
    pub rotation: f64,
    pub scale: [f64; 2],
    pub normal_scale: f32,
    pub wrap_s: WrapMode,
    pub wrap_t: WrapMode,
    pub filter: FilterMode,
    /// True if stored UVs are `V-up` (OBJ `vt`), so image top-down `v = 1.0 - v_tf`.
    pub v_up_uv: bool,
}

impl TexBinding {
    #[inline]
    pub fn transform_uv(&self, uv: [f64; 2]) -> (f64, f64) {
        let su = uv[0] * self.scale[0];
        let sv = uv[1] * self.scale[1];
        let (u_tf, v_tf) = if self.rotation.abs() > 1e-15 {
            // glTF KHR_texture_transform spec (V-down): u' = cos(r)*su + sin(r)*sv + offset.x,
            // v' = -sin(r)*su + cos(r)*sv + offset.y
            let (sin_r, cos_r) = self.rotation.sin_cos();
            (cos_r * su + sin_r * sv + self.offset[0], -sin_r * su + cos_r * sv + self.offset[1])
        } else {
            (su + self.offset[0], sv + self.offset[1])
        };
        let v_top = if self.v_up_uv { 1.0 - v_tf } else { v_tf };
        (u_tf, v_top)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AlphaMode {
    Opaque,
    Mask,
    Blend,
}

impl AlphaMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Opaque => "OPAQUE",
            Self::Mask => "MASK",
            Self::Blend => "BLEND",
        }
    }
}

#[derive(Clone, Debug)]
pub struct BakedHighMaterial {
    pub base_color_factor: [f32; 4],
    pub base_color_tex: Option<TexBinding>,
    pub metallic_factor: f32,
    pub roughness_factor: f32,
    pub metal_rough_tex: Option<TexBinding>,
    pub normal_tex: Option<TexBinding>,
    pub emissive_factor: [f32; 3],
    pub emissive_strength: f32,
    pub emissive_tex: Option<TexBinding>,
    pub alpha_mode: AlphaMode,
    pub alpha_cutoff: f32,
    pub double_sided: bool,
}

impl Default for BakedHighMaterial {
    fn default() -> Self {
        Self {
            base_color_factor: [0.8, 0.8, 0.8, 1.0],
            base_color_tex: None,
            metallic_factor: 0.0,
            roughness_factor: 1.0,
            metal_rough_tex: None,
            normal_tex: None,
            emissive_factor: [0.0, 0.0, 0.0],
            emissive_strength: 1.0,
            emissive_tex: None,
            alpha_mode: AlphaMode::Opaque,
            alpha_cutoff: 0.5,
            double_sided: true,
        }
    }
}

/// Sampled PBR properties at a hit point on the high mesh (all colors in scene-linear `[0, 1]`).
#[derive(Clone, Copy, Debug)]
pub struct HighShadingSample {
    pub world_normal: V3,
    pub geom_normal: V3,
    pub base_color_lin: [f32; 4],
    pub metallic: f32,
    pub roughness: f32,
    pub emission_lin: [f32; 3],
    pub mat_id: u32,
}

/// High-mesh scene ready for ray queries and material evaluation.
pub struct HighScene {
    pub bvh: Bvh,
    pub bbox_min: V3,
    pub bbox_max: V3,
    pub bbox_diag: f64,
    /// Per-corner shading normals (`3 * n_faces`) when present in input; empty (`0 B/tri`) otherwise.
    pub corner_normals: Vec<[f32; 3]>,
    /// Per UV set, per-corner MikkTSpace tangents (`3 * n_faces`) built from THAT set (FYM-BK5, GLM-LF1-1: a normal
    /// map bound to `TEXCOORD_n` is decoded in the tangent basis of set `n`). A set gets tangents ONLY when a material
    /// samples a normal map through it and a requested map needs the normal map; every other entry is empty.
    pub tangent_sets: Vec<Vec<[f32; 4]>>,
    /// `uv_sets[0]` = `uv0`, `uv_sets[1..]` = `TEXCOORD_1..3` (each empty or `3 * n_faces`).
    pub uv_sets: Vec<Vec<[f32; 2]>>,
    /// True if `uv_sets[0]` is `V-up` (OBJ), false if `V-down` (glTF).
    pub uv_v_up: bool,
    /// Per-corner linear RGBA vertex colors (`3 * n_faces`) when present.
    pub color0: Vec<[f32; 4]>,
    /// Per-face material index (`n_faces`) when present.
    pub face_material: Vec<u32>,
    pub materials: Vec<BakedHighMaterial>,
    pub images: Vec<DecodedImage>,
    /// One line per texture that a material names, a requested map samples, and that cannot be read.
    pub missing_textures: Vec<String>,
    /// Global emission scale `max(1.0, max_mat emissive_strength)` matching `_blender_bake.py`.
    pub emission_scale: f32,
    pub any_alpha: Option<(AlphaMode, f32)>,
    /// True when at least one material is alpha-MASK (cut-outs pass correspondence AND hemisphere rays, FYM-BK5).
    pub has_mask: bool,
    pub has_multiple_materials: bool,
    /// Some face of the high mesh is double-sided (the `--double-sided auto` answer).
    pub double_sided: bool,
    /// Optional per-face part group id for `--match-by-name` (empty in single-part bakes).
    pub face_part: Vec<u32>,
}

/// Which high-mesh texture slots the requested maps sample (FYM-BK5: a texture no requested map samples is not decoded).
/// The base-colour texture of an alpha-MASK material is decoded whatever the maps: its alpha decides which texels a ray
/// passes through.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TextureNeeds {
    pub base_color: bool,
    pub metal_rough: bool,
    pub normal: bool,
    pub emissive: bool,
}

impl TextureNeeds {
    /// Every slot (the probe and callers that evaluate every channel).
    pub const ALL: Self = Self { base_color: true, metal_rough: true, normal: true, emissive: true };
}

fn decode_data_uri(uri: &str) -> Option<Vec<u8>> {
    let rest = uri.strip_prefix("data:")?;
    let (meta, payload) = rest.split_once(',')?;
    if !meta.ends_with(";base64") {
        return None;
    }
    fn val(b: u8) -> Option<u8> {
        match b {
            b'A'..=b'Z' => Some(b - b'A'),
            b'a'..=b'z' => Some(b - b'a' + 26),
            b'0'..=b'9' => Some(b - b'0' + 52),
            b'+' => Some(62),
            b'/' => Some(63),
            _ => None,
        }
    }
    let clean: Vec<u8> = payload.bytes().filter(|b| !b.is_ascii_whitespace()).collect();
    let mut out = Vec::with_capacity(clean.len() * 3 / 4);
    for chunk in clean.chunks(4) {
        if chunk.len() < 2 {
            break;
        }
        let a = val(chunk[0])?;
        let b = val(chunk[1])?;
        out.push((a << 2) | (b >> 4));
        if chunk.len() > 2 && chunk[2] != b'=' {
            let c = val(chunk[2])?;
            out.push((b << 4) | (c >> 2));
            if chunk.len() > 3 && chunk[3] != b'=' {
                let d = val(chunk[3])?;
                out.push((c << 6) | d);
            }
        }
    }
    Some(out)
}

fn parse_f64_arr<const N: usize>(v: Option<&Value>, def: [f64; N]) -> [f64; N] {
    let Some(arr) = v.and_then(Value::as_array) else { return def };
    if arr.len() < N {
        return def;
    }
    let mut out = def;
    for k in 0..N {
        if let Some(x) = arr[k].as_f64().filter(|x| x.is_finite()) {
            out[k] = x;
        }
    }
    out
}

fn parse_gltf_materials(
    g: &GltfMaterialSource,
    attrs: &WedgeAttrs,
    needs: TextureNeeds,
    missing: &mut Vec<String>,
) -> Result<(Vec<BakedHighMaterial>, Vec<DecodedImage>)> {
    let mut img_remap: HashMap<usize, usize> = HashMap::new();
    let mut images: Vec<DecodedImage> = Vec::new();

    let mut load_img = |orig_idx: usize| -> Result<Option<usize>> {
        if let Some(&mapped) = img_remap.get(&orig_idx) {
            return Ok(Some(mapped));
        }
        if orig_idx >= g.images.len() {
            note_missing(missing, format!("gltf image {orig_idx}: not in the file's image list"));
            return Ok(None);
        }
        let decoded = if let Some(bytes) = g.image_bytes.get(orig_idx).and_then(|b| b.as_ref()) {
            DecodedImage::from_bytes(&format!("gltf image {orig_idx}"), bytes)?
        } else if let Some(file) = g.image_files.get(orig_idx).and_then(|f| f.as_ref()) {
            if !file.is_file() {
                note_missing(missing, format!("gltf image {orig_idx}: file '{}' not found", file.display()));
                return Ok(None);
            }
            DecodedImage::from_file(file)?
        } else if let Some(uri) = g.images[orig_idx].get("uri").and_then(Value::as_str) {
            if let Some(bytes) = decode_data_uri(uri) {
                DecodedImage::from_bytes(&format!("gltf data-uri image {orig_idx}"), &bytes)?
            } else {
                note_missing(missing, format!("gltf image {orig_idx}: its data URI cannot be decoded"));
                return Ok(None);
            }
        } else {
            note_missing(missing, format!("gltf image {orig_idx}: no image data"));
            return Ok(None);
        };
        let idx = images.len();
        images.push(decoded);
        img_remap.insert(orig_idx, idx);
        Ok(Some(idx))
    };

    let mut parse_tex_info = |info: Option<&Value>| -> Result<Option<TexBinding>> {
        let Some(info) = info.and_then(Value::as_object) else { return Ok(None) };
        let Some(tex_idx) = info.get("index").and_then(Value::as_u64).map(|x| x as usize) else {
            return Ok(None);
        };
        let Some(tex_obj) = g.textures.get(tex_idx) else { return Ok(None) };
        // Prefer standard `source`, else `extensions.EXT_texture_webp.source`
        let img_orig = tex_obj
            .get("source")
            .and_then(Value::as_u64)
            .or_else(|| tex_obj.pointer("/extensions/EXT_texture_webp/source").and_then(Value::as_u64))
            .map(|x| x as usize);
        let Some(img_orig) = img_orig else { return Ok(None) };
        let Some(image_idx) = load_img(img_orig)? else { return Ok(None) };

        let smp = tex_obj
            .get("sampler")
            .and_then(Value::as_u64)
            .and_then(|si| g.samplers.get(si as usize));
        let wrap_s = WrapMode::from_gltf(smp.and_then(|s| s.get("wrapS")).and_then(Value::as_u64));
        let wrap_t = WrapMode::from_gltf(smp.and_then(|s| s.get("wrapT")).and_then(Value::as_u64));
        let mag = smp.and_then(|s| s.get("magFilter")).and_then(Value::as_u64);
        let filter = if mag == Some(9728) { FilterMode::Nearest } else { FilterMode::Linear };

        let mut tex_coord = info.get("texCoord").and_then(Value::as_u64).unwrap_or(0) as usize;
        let mut offset = [0.0, 0.0];
        let mut rotation = 0.0;
        let mut scale = [1.0, 1.0];
        if let Some(tf) = info.get("extensions").and_then(|e| e.get("KHR_texture_transform")) {
            offset = parse_f64_arr(tf.get("offset"), [0.0, 0.0]);
            scale = parse_f64_arr(tf.get("scale"), [1.0, 1.0]);
            rotation = tf.get("rotation").and_then(Value::as_f64).filter(|x| x.is_finite()).unwrap_or(0.0);
            if let Some(tc) = tf.get("texCoord").and_then(Value::as_u64) {
                tex_coord = tc as usize;
            }
        }
        let normal_scale = info
            .get("scale")
            .and_then(Value::as_f64)
            .filter(|x| x.is_finite())
            .unwrap_or(1.0) as f32;
        Ok(Some(TexBinding {
            image_idx,
            tex_coord,
            offset,
            rotation,
            scale,
            normal_scale,
            wrap_s,
            wrap_t,
            filter,
            v_up_uv: false,
        }))
    };

    let mut mats = Vec::with_capacity(attrs.materials.len().max(1));
    for (mid, mref) in attrs.materials.iter().enumerate() {
        let Some(src_idx) = g.src_of.get(mid).copied().flatten() else {
            let mut dm = BakedHighMaterial::default();
            if let Some(bc) = mref.base_color {
                dm.base_color_factor = bc;
            }
            mats.push(dm);
            continue;
        };
        let mv = &g.materials[src_idx];
        let pbr = mv.get("pbrMetallicRoughness");
        let alpha_mode = match mv.get("alphaMode").and_then(Value::as_str) {
            Some("MASK") => AlphaMode::Mask,
            Some("BLEND") => AlphaMode::Blend,
            _ => AlphaMode::Opaque,
        };
        // FYM-BK5: only the slots a requested map samples are parsed (and their images decoded)
        fn want(need: bool, info: Option<&Value>) -> Option<&Value> {
            if need { info } else { None }
        }
        let bc4 = parse_f64_arr(pbr.and_then(|p| p.get("baseColorFactor")), [1.0, 1.0, 1.0, 1.0]);
        let metallic = pbr
            .and_then(|p| p.get("metallicFactor"))
            .and_then(Value::as_f64)
            .filter(|x| x.is_finite())
            .unwrap_or(1.0) as f32;
        let roughness = pbr
            .and_then(|p| p.get("roughnessFactor"))
            .and_then(Value::as_f64)
            .filter(|x| x.is_finite())
            .unwrap_or(1.0) as f32;
        let base_color_tex = parse_tex_info(want(
            needs.base_color || alpha_mode == AlphaMode::Mask,
            pbr.and_then(|p| p.get("baseColorTexture")),
        ))?;
        let metal_rough_tex =
            parse_tex_info(want(needs.metal_rough, pbr.and_then(|p| p.get("metallicRoughnessTexture"))))?;
        let normal_tex = parse_tex_info(want(needs.normal, mv.get("normalTexture")))?;
        let emissive_tex = parse_tex_info(want(needs.emissive, mv.get("emissiveTexture")))?;
        let em3 = parse_f64_arr(mv.get("emissiveFactor"), [0.0, 0.0, 0.0]);
        let em_strength = mv
            .pointer("/extensions/KHR_materials_emissive_strength/emissiveStrength")
            .and_then(Value::as_f64)
            .filter(|x| x.is_finite() && *x >= 0.0)
            .unwrap_or(1.0) as f32;
        let alpha_cutoff = mv
            .get("alphaCutoff")
            .and_then(Value::as_f64)
            .filter(|x| x.is_finite())
            .unwrap_or(0.5) as f32;
        mats.push(BakedHighMaterial {
            base_color_factor: [bc4[0] as f32, bc4[1] as f32, bc4[2] as f32, bc4[3] as f32],
            base_color_tex,
            metallic_factor: metallic.clamp(0.0, 1.0),
            roughness_factor: roughness.clamp(0.0, 1.0),
            metal_rough_tex,
            normal_tex,
            emissive_factor: [em3[0] as f32, em3[1] as f32, em3[2] as f32],
            emissive_strength: em_strength,
            emissive_tex,
            alpha_mode,
            alpha_cutoff,
            double_sided: mv.get("doubleSided").and_then(Value::as_bool).unwrap_or(false),
        });
    }
    if mats.is_empty() {
        mats.push(BakedHighMaterial::default());
    }
    Ok((mats, images))
}

/// FYM-FIX211: record a texture a material names but that cannot be read (the bake then uses the flat factor).
fn note_missing(missing: &mut Vec<String>, what: String) {
    let msg = format!("{what}: the channel is baked without this texture");
    if !missing.contains(&msg) {
        missing.push(msg);
    }
}

/// Finite `f32` tokens of an MTL value line (Rust's parser accepts `nan` / `inf`; those must not reach the bake).
fn parse_mtl_finite_nums(rest: &str) -> Vec<f32> {
    rest.split_whitespace().filter_map(|t| t.parse::<f32>().ok()).filter(|x| x.is_finite()).collect()
}

fn parse_mtl_finite_one(rest: &str) -> Option<f32> {
    rest.parse::<f32>().ok().filter(|x| x.is_finite())
}

fn parse_obj_materials(
    o: &ObjMaterialSource,
    attrs: &WedgeAttrs,
    needs: TextureNeeds,
    missing: &mut Vec<String>,
) -> Result<(Vec<BakedHighMaterial>, Vec<DecodedImage>)> {
    let mut img_cache: HashMap<PathBuf, usize> = HashMap::new();
    let mut images: Vec<DecodedImage> = Vec::new();
    let mut load_obj_tex = |lib_dir: &Path, raw_name: &str| -> Result<Option<TexBinding>> {
        let (resolved, exists) = resolve_mtl_texture("obj", raw_name, lib_dir)?;
        if !exists {
            note_missing(missing, format!("obj: texture '{}' not found", resolved.display()));
            return Ok(None);
        }
        let idx = if let Some(&i) = img_cache.get(&resolved) {
            i
        } else {
            let dec = DecodedImage::from_file(&resolved)?;
            let i = images.len();
            images.push(dec);
            img_cache.insert(resolved, i);
            i
        };
        Ok(Some(TexBinding {
            image_idx: idx,
            tex_coord: 0,
            offset: [0.0, 0.0],
            rotation: 0.0,
            scale: [1.0, 1.0],
            normal_scale: 1.0,
            wrap_s: WrapMode::Repeat,
            wrap_t: WrapMode::Repeat,
            filter: FilterMode::Linear,
            v_up_uv: true,
        }))
    };

    let mut mats = Vec::with_capacity(attrs.materials.len().max(1));
    for (mid, mref) in attrs.materials.iter().enumerate() {
        let mut bm = BakedHighMaterial::default();
        if let Some(bc) = mref.base_color {
            // Wavefront MTL `Kd` values are authored in sRGB when paired without a texture in Blender's OBJ importer,
            // or as tint multipliers; convert Kd only if untextured? Wait: Blender's OBJ importer feeds Kd directly
            // into Principled BSDF Base Color (linear socket!). Keep linear float verbatim!
            bm.base_color_factor = bc;
        }
        if let Some(Some(blk)) = o.blocks.get(mid) {
            for line in &blk.lines {
                let trimmed = line.trim();
                let Some((kw, rest)) = trimmed.split_once(char::is_whitespace) else { continue };
                let rest = rest.trim();
                match kw {
                    "Kd" => {
                        let nums = parse_mtl_finite_nums(rest);
                        if nums.len() >= 3 {
                            bm.base_color_factor[0] = nums[0];
                            bm.base_color_factor[1] = nums[1];
                            bm.base_color_factor[2] = nums[2];
                        }
                    }
                    "d" => {
                        if let Some(a) = parse_mtl_finite_one(rest) {
                            bm.base_color_factor[3] = a.clamp(0.0, 1.0);
                            if a < 1.0 {
                                bm.alpha_mode = AlphaMode::Blend;
                            }
                        }
                    }
                    "Pm" => {
                        if let Some(pm) = parse_mtl_finite_one(rest) {
                            bm.metallic_factor = pm.clamp(0.0, 1.0);
                        }
                    }
                    "Pr" => {
                        if let Some(pr) = parse_mtl_finite_one(rest) {
                            bm.roughness_factor = pr.clamp(0.0, 1.0);
                        }
                    }
                    "Ke" => {
                        let nums = parse_mtl_finite_nums(rest);
                        if nums.len() >= 3 {
                            bm.emissive_factor = [nums[0], nums[1], nums[2]];
                        }
                    }
                    "map_Kd" if needs.base_color => {
                        if let Some(fname) = mtl_map_operand(rest) {
                            if let Some(tb) = load_obj_tex(&blk.lib_dir, fname)? {
                                bm.base_color_tex = Some(tb);
                                // Blender's OBJ importer sets Base Color factor to (1,1,1) when map_Kd is linked unless Kd overrides
                                if mref.base_color.is_none() {
                                    bm.base_color_factor = [1.0, 1.0, 1.0, bm.base_color_factor[3]];
                                }
                            }
                        }
                    }
                    "map_Ke" if needs.emissive => {
                        if let Some(fname) = mtl_map_operand(rest) {
                            if let Some(tb) = load_obj_tex(&blk.lib_dir, fname)? {
                                bm.emissive_tex = Some(tb);
                                if bm.emissive_factor == [0.0, 0.0, 0.0] {
                                    bm.emissive_factor = [1.0, 1.0, 1.0];
                                }
                            }
                        }
                    }
                    "map_Bump" | "bump" | "norm" if needs.normal => {
                        if let Some(fname) = mtl_map_operand(rest) {
                            bm.normal_tex = load_obj_tex(&blk.lib_dir, fname)?;
                        }
                    }
                    _ => {}
                }
            }
        }
        mats.push(bm);
    }
    if mats.is_empty() {
        mats.push(BakedHighMaterial::default());
    }
    Ok((mats, images))
}

impl HighScene {
    /// Build a [`HighScene`] by moving `mesh` directly into `Bvh::from_parts` (no geometry clone), decoding every
    /// texture slot.
    pub fn build(mesh: TriMesh, attrs: Option<WedgeAttrs>, uv_v_up: bool) -> Result<Self> {
        Self::build_with_needs(mesh, attrs, uv_v_up, TextureNeeds::ALL)
    }

    /// [`Self::build`], decoding only the texture slots in `needs` (FYM-BK5).
    pub fn build_with_needs(
        mesh: TriMesh,
        attrs: Option<WedgeAttrs>,
        uv_v_up: bool,
        needs: TextureNeeds,
    ) -> Result<Self> {
        crate::io::validate(&mesh)?;
        if mesh.n_faces() == 0 {
            return Err(Error::Invalid("bake: high mesh has 0 faces".into()));
        }
        let mut missing_textures = Vec::new();
        let (bbox_min, bbox_max) = mesh.bbox();
        let bbox_diag = dist(bbox_min, bbox_max).max(1e-12);
        let n_faces = mesh.n_faces();

        let (
            corner_normals,
            uv_sets,
            color0,
            face_material,
            materials,
            images,
        ) = if let Some(mut w) = attrs {
            w.validate(n_faces)?;
            let (mats, imgs) = if let Some(g) = &w.gltf_src {
                parse_gltf_materials(g, &w, needs, &mut missing_textures)?
            } else if let Some(o) = &w.obj_src {
                parse_obj_materials(o, &w, needs, &mut missing_textures)?
            } else if !w.materials.is_empty() {
                let ms = w
                    .materials
                    .iter()
                    .map(|mr| BakedHighMaterial {
                        base_color_factor: mr.base_color.unwrap_or([0.8, 0.8, 0.8, 1.0]),
                        ..Default::default()
                    })
                    .collect();
                (ms, Vec::new())
            } else {
                let mut dm = BakedHighMaterial::default();
                if !w.color0.is_empty() {
                    dm.base_color_factor = [1.0, 1.0, 1.0, 1.0];
                }
                (vec![dm], Vec::new())
            };
            // FYM-BK5 (GLM-LF1-1): keep the set numbering even when `TEXCOORD_0` is absent (`uv_sets[n]` = set `n`)
            let mut uvs = Vec::new();
            if !w.uv0.is_empty() || w.uv_extra.iter().any(|t| !t.is_empty()) {
                uvs.push(std::mem::take(&mut w.uv0));
                for ext in std::mem::take(&mut w.uv_extra) {
                    uvs.push(ext);
                }
            }
            (
                std::mem::take(&mut w.normal),
                uvs,
                std::mem::take(&mut w.color0),
                std::mem::take(&mut w.material),
                mats,
                imgs,
            )
        } else {
            (Vec::new(), Vec::new(), Vec::new(), Vec::new(), vec![BakedHighMaterial::default()], Vec::new())
        };

        // Compute high-mesh MikkTSpace tangents ONLY for the UV sets a normal map samples (0 B/tri on 50M scans!).
        let mut tangent_sets: Vec<Vec<[f32; 4]>> = vec![Vec::new(); uv_sets.len()];
        let mut sets_needed: Vec<usize> = materials
            .iter()
            .filter_map(|m| m.normal_tex.as_ref().map(|t| t.tex_coord))
            .filter(|&s| uv_sets.get(s).is_some_and(|u| !u.is_empty()))
            .collect();
        sets_needed.sort_unstable();
        sets_needed.dedup();
        if !sets_needed.is_empty() {
            let pos32: Vec<[f32; 3]> = mesh
                .positions
                .iter()
                .map(|p| [p[0] as f32, p[1] as f32, p[2] as f32])
                .collect();
            let nrm32: Vec<[f32; 3]> = if !corner_normals.is_empty() {
                corner_normals.clone()
            } else {
                let mut fnrm = Vec::with_capacity(3 * n_faces);
                for f in 0..n_faces {
                    let (a, b, c) = mesh.tri(f);
                    let raw = tri_normal_raw(a, b, c);
                    let len = norm(raw);
                    let u = if len > 1e-300 { scale(raw, 1.0 / len) } else { [0.0, 0.0, 1.0] };
                    let uf = [u[0] as f32, u[1] as f32, u[2] as f32];
                    fnrm.extend_from_slice(&[uf, uf, uf]);
                }
                fnrm
            };
            for set in sets_needed {
                let uv_vup: Vec<[f32; 2]> = if uv_v_up {
                    uv_sets[set].clone()
                } else {
                    uv_sets[set].iter().map(|u| [u[0], 1.0 - u[1]]).collect()
                };
                tangent_sets[set] = fymesher_mikk::compute_tri_tangents(&pos32, &mesh.triangles, &nrm32, &uv_vup);
            }
        }

        // FYM-FIX347: double-sided when any face uses a double-sided (or no) material; unused materials do not count
        let ds = |m: u32| materials.get(m as usize).is_none_or(|m| m.double_sided);
        let double_sided = if face_material.is_empty() { ds(0) } else { face_material.iter().any(|&m| ds(m)) };

        let bvh = Bvh::from_parts(mesh.positions, mesh.triangles);

        let mut emission_scale = 1.0f32;
        let mut any_alpha = None;
        for m in &materials {
            if m.emissive_strength > emission_scale {
                emission_scale = m.emissive_strength;
            }
            if m.alpha_mode != AlphaMode::Opaque && any_alpha.is_none() {
                any_alpha = Some((m.alpha_mode, m.alpha_cutoff));
            }
        }
        let has_multiple_materials = materials.len() > 1;
        let has_mask = materials.iter().any(|m| m.alpha_mode == AlphaMode::Mask);

        Ok(Self {
            bvh,
            bbox_min,
            bbox_max,
            bbox_diag,
            corner_normals,
            tangent_sets,
            uv_sets,
            uv_v_up,
            color0,
            face_material,
            materials,
            images,
            missing_textures,
            emission_scale,
            any_alpha,
            has_mask,
            has_multiple_materials,
            double_sided,
            face_part: Vec::new(),
        })
    }

    /// Total heap bytes held by `HighScene` (BVH + any optional wedge tables + decoded textures).
    pub fn heap_bytes(&self) -> usize {
        let img_bytes: usize = self.images.iter().map(|im| im.rgba.len()).sum();
        let uv_bytes: usize = self.uv_sets.iter().map(|u| u.len() * 8).sum();
        self.bvh.heap_bytes()
            + self.corner_normals.len() * 12
            + self.tangent_sets.iter().map(|t| t.len() * 16).sum::<usize>()
            + uv_bytes
            + self.color0.len() * 16
            + self.face_material.len() * 4
            + self.face_part.len() * 4
            + img_bytes
    }

    #[inline]
    fn interp_uv(&self, set: usize, prim: u32, bary: [f64; 3]) -> Option<[f64; 2]> {
        let uvs = self.uv_sets.get(set)?;
        if uvs.is_empty() {
            return None;
        }
        let base = 3 * (prim as usize);
        let (u0, u1, u2) = (uvs[base], uvs[base + 1], uvs[base + 2]);
        Some([
            bary[0] * u0[0] as f64 + bary[1] * u1[0] as f64 + bary[2] * u2[0] as f64,
            bary[0] * u0[1] as f64 + bary[1] * u1[1] as f64 + bary[2] * u2[1] as f64,
        ])
    }

    #[inline]
    fn sample_tex(&self, tb: &TexBinding, prim: u32, bary: [f64; 3], srgb: bool) -> Option<[f32; 4]> {
        let uv = self.interp_uv(tb.tex_coord, prim, bary)?;
        let (u, v_top) = tb.transform_uv(uv);
        Some(self.images[tb.image_idx].sample(u, v_top, tb.wrap_s, tb.wrap_t, tb.filter, srgb))
    }

    /// FYM-BK3v (GLM-LC1 (c) item 2): true when `(prim, bary)` lies on a cut-out part of an alpha-MASK material
    /// (glTF `alphaMode: MASK`, alpha = baseColorFactor.a x baseColorTexture.a x COLOR_0.a below `alphaCutoff`).
    /// Correspondence rays pass through such texels (a foliage card's transparent part is not surface).
    pub fn is_cutout(&self, prim: u32, bary: [f64; 3]) -> bool {
        if !self.has_mask {
            return false;
        }
        let mat_id = self.face_material.get(prim as usize).copied().unwrap_or(0);
        let Some(mat) = self.materials.get(mat_id as usize) else {
            return false;
        };
        if mat.alpha_mode != AlphaMode::Mask {
            return false;
        }
        let mut a = mat.base_color_factor[3];
        if let Some(tb) = &mat.base_color_tex {
            if let Some(tex) = self.sample_tex(tb, prim, bary, true) {
                a *= tex[3];
            }
        }
        if !self.color0.is_empty() {
            let base = 3 * (prim as usize);
            let (c0, c1, c2) = (self.color0[base], self.color0[base + 1], self.color0[base + 2]);
            a *= (bary[0] * c0[3] as f64 + bary[1] * c1[3] as f64 + bary[2] * c2[3] as f64) as f32;
        }
        a < mat.alpha_cutoff
    }

    /// Evaluate shading normal (including high-mesh normal map when present) and linear-light PBR channels at `(prim, bary)`.
    pub fn evaluate(&self, prim: u32, bary: [f64; 3]) -> HighShadingSample {
        let geom_normal = self.bvh.tri_unit_normal(prim);
        let base = 3 * (prim as usize);
        let interp_n = if !self.corner_normals.is_empty() {
            let (n0, n1, n2) = (
                self.corner_normals[base],
                self.corner_normals[base + 1],
                self.corner_normals[base + 2],
            );
            let raw = [
                bary[0] * n0[0] as f64 + bary[1] * n1[0] as f64 + bary[2] * n2[0] as f64,
                bary[0] * n0[1] as f64 + bary[1] * n1[1] as f64 + bary[2] * n2[1] as f64,
                bary[0] * n0[2] as f64 + bary[1] * n1[2] as f64 + bary[2] * n2[2] as f64,
            ];
            let l = norm(raw);
            if l > 1e-20 { scale(raw, 1.0 / l) } else { geom_normal }
        } else {
            geom_normal
        };

        let mat_id = self.face_material.get(prim as usize).copied().unwrap_or(0);
        let mat = self.materials.get(mat_id as usize).unwrap_or(&self.materials[0]);

        // Compose high-mesh tangent-space normal map if present
        let world_normal = if let Some(ntb) = &mat.normal_tex {
            let tangents = self.tangent_sets.get(ntb.tex_coord).map_or(&[][..], |t| t.as_slice());
            if !tangents.is_empty() {
                if let Some(rgba) = self.sample_tex(ntb, prim, bary, false) {
                    let s = ntb.normal_scale as f64;
                    let nx = (2.0 * rgba[0] as f64 - 1.0) * s;
                    let ny = (2.0 * rgba[1] as f64 - 1.0) * s;
                    let nz = 2.0 * rgba[2] as f64 - 1.0;
                    let nl = (nx * nx + ny * ny + nz * nz).sqrt();
                    let nt = if nl > 1e-20 { [nx / nl, ny / nl, nz / nl] } else { [0.0, 0.0, 1.0] };
                    let (t0, t1, t2) = (tangents[base], tangents[base + 1], tangents[base + 2]);
                    let v_t = [
                        bary[0] * t0[0] as f64 + bary[1] * t1[0] as f64 + bary[2] * t2[0] as f64,
                        bary[0] * t0[1] as f64 + bary[1] * t1[1] as f64 + bary[2] * t2[1] as f64,
                        bary[0] * t0[2] as f64 + bary[1] * t1[2] as f64 + bary[2] * t2[2] as f64,
                    ];
                    let v_n = if !self.corner_normals.is_empty() {
                        let (n0, n1, n2) = (
                            self.corner_normals[base],
                            self.corner_normals[base + 1],
                            self.corner_normals[base + 2],
                        );
                        [
                            bary[0] * n0[0] as f64 + bary[1] * n1[0] as f64 + bary[2] * n2[0] as f64,
                            bary[0] * n0[1] as f64 + bary[1] * n1[1] as f64 + bary[2] * n2[1] as f64,
                            bary[0] * n0[2] as f64 + bary[1] * n1[2] as f64 + bary[2] * n2[2] as f64,
                        ]
                    } else {
                        interp_n
                    };
                    let sign = if t0[3] < 0.0 { -1.0 } else { 1.0 };
                    fymesher_mikk::tangent_to_world_exact(nt, v_n, v_t, sign)
                } else {
                    interp_n
                }
            } else {
                interp_n
            }
        } else {
            interp_n
        };

        // Base color (linear RGBA) = baseColorFactor * baseColorTexture(sRGB->lin) * COLOR_0(lin)
        let mut bc = mat.base_color_factor;
        if let Some(tb) = &mat.base_color_tex {
            if let Some(tex) = self.sample_tex(tb, prim, bary, true) {
                for k in 0..4 {
                    bc[k] *= tex[k];
                }
            }
        }
        if !self.color0.is_empty() {
            let (c0, c1, c2) = (self.color0[base], self.color0[base + 1], self.color0[base + 2]);
            for k in 0..4 {
                let vc = (bary[0] * c0[k] as f64 + bary[1] * c1[k] as f64 + bary[2] * c2[k] as f64) as f32;
                bc[k] *= vc;
            }
        }
        for c in &mut bc {
            *c = c.clamp(0.0, 1.0);
        }

        // Metallic / Roughness (glTF G = Roughness, B = Metallic)
        let (mut metallic, mut roughness) = (mat.metallic_factor, mat.roughness_factor);
        if let Some(tb) = &mat.metal_rough_tex {
            if let Some(mr) = self.sample_tex(tb, prim, bary, false) {
                roughness = (roughness * mr[1]).clamp(0.0, 1.0);
                metallic = (metallic * mr[2]).clamp(0.0, 1.0);
            }
        }

        // Emission (linear RGB scaled by strength / global emission_scale)
        let mut em = mat.emissive_factor;
        if let Some(tb) = &mat.emissive_tex {
            if let Some(et) = self.sample_tex(tb, prim, bary, true) {
                for k in 0..3 {
                    em[k] *= et[k];
                }
            }
        }
        let em_mult = if self.emission_scale > 0.0 {
            mat.emissive_strength / self.emission_scale
        } else {
            1.0
        };
        for c in &mut em {
            *c = (*c * em_mult).clamp(0.0, 1.0);
        }

        HighShadingSample {
            world_normal,
            geom_normal,
            base_color_lin: bc,
            metallic,
            roughness,
            emission_lin: em,
            mat_id,
        }
    }
}

#[cfg(test)]
mod mtl_finite_tests {
    use super::*;

    #[test]
    fn mtl_non_finite_tokens_are_dropped() {
        assert_eq!(parse_mtl_finite_nums("0.5 nan 0.25 inf 1"), vec![0.5, 0.25, 1.0]);
        assert_eq!(parse_mtl_finite_nums("nan nan nan").len(), 0);
        assert_eq!(parse_mtl_finite_one("nan"), None);
        assert_eq!(parse_mtl_finite_one("-inf"), None);
        assert_eq!(parse_mtl_finite_one("0.75"), Some(0.75));
    }
}
