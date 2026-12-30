//! Native high-to-low surface baker (`fymesher bake` and router module `bake.maps`, FYM-BK3).
//!
//! Architecture:
//! 1. [`material::HighScene`]: moves high geometry directly into [`crate::bvh::Bvh::from_parts`] (`~80 B/tri`, `0`
//!    extra per-corner tables on untextured highs) and decodes glTF / OBJ PBR textures once for linear-light sampling.
//! 2. [`cage::LowScene`]: normalises low UVs to `V-up`, computes exact MikkTSpace tangents on the shipped triangulation,
//!    builds angle-weighted watertight welded cage directions, and surveys per-vertex cage offsets via BVH signed
//!    distance (`CageMode::Survey`, opt-in; the default `CageMode::Auto` extrudes 2 % of the high diagonal along the
//!    shading normal, FYM-BK3v).
//! 3. [`raster`]: bins UV triangles into tiles and emits deterministic supersampled (`1x1`, `2x2` RGSS, `4x4`) +
//!    exact 2D SAT conservative-edge subsamples.
//! 4. [`kernels_cpu`] (and optional vendor-neutral `wgpu` + WGSL GPU stage in S4): traces correspondence rays with
//!    backface / thin-wall rejection + oriented closest-point fallback, plus deterministic cosine-weighted stratified
//!    hemisphere rays (`ao`, `bent_normal`, `thickness`) and tangent-offset BVH surface `curvature`.
//! 5. [`dilate`] & [`output`]: deterministic 8-neighbour mip-safe gutter dilation, 8/16-bit big-endian PNG encoding,
//!    `CONST_LSB = 1` PBR constant-factor collapse, self-contained `low_baked.glb`, and `bake_report.json`.

pub mod cage;
pub mod dilate;
#[cfg(feature = "gpu")]
pub mod gpu;
pub mod kernels_cpu;
pub mod material;
pub mod output;
pub mod parts;
pub mod probe;
pub mod raster;

pub use probe::{probe_residuals, probe_residuals_on_scene, FaceResidual, ProbeParams, ResidualProbeReport};

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::attrs::{load_attrs, WedgeAttrs};
use crate::bake::cage::LowScene;
use crate::bake::dilate::{fill_misses, mean_of_hits};
use crate::bake::kernels_cpu::{
    build_query, shade_and_reduce_tile, trace_correspondence_tile_cpu, ActiveMaps,
};
use crate::bake::material::{srgb_to_linear, HighScene, TextureNeeds};
use crate::bake::output::{
    encode_low_baked_glb, encode_png_vup, hit_u8_range, quantize_u8, write_bake_files, GlbMaterialPack, CONST_LSB,
};
use crate::bake::raster::{rasterize_tile, TileIndex};
use crate::mesh::TriMesh;
use crate::{Error, Result};

/// Supported baked map types (S1 correspondence + PBR maps, S3 hemisphere / surface maps).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BakeMap {
    /// Tangent-space normal map (`normal.png`, OpenGL `+Y` default or DirectX `-Y`).
    Normal,
    /// Scalar signed displacement along the low shading normal (`height.png`, `midlevel = 0.5`).
    Height,
    /// Transferred base colour (`color.png`, sRGB).
    Color,
    /// Alias of [`Self::Color`] writing `basecolor.png` (matches `scripts/bake/bake.py` naming).
    #[serde(rename = "basecolor")]
    BaseColor,
    /// Normalised world-space hit position inside high AABB (`position.png`).
    Position,
    /// Deterministic high-contrast colour per part / material / primitive ID (`id.png`).
    Id,
    /// Cosine-weighted hemisphere ambient occlusion (`ao.png`).
    Ao,
    /// Cosine-weighted unoccluded mean direction in MikkTSpace tangent space (`bent_normal.png`).
    BentNormal,
    /// Mean inward cone distance normalised by `thickness_distance` (`thickness.png`).
    Thickness,
    /// Local mean surface curvature (`curvature.png`, `0.5` = flat, `> 0.5` = convex, `< 0.5` = concave).
    Curvature,
    /// glTF `metallicRoughness.png` (`G = Roughness, B = Metallic`) or `orm.png` (`R = AO`) with `--orm`.
    #[serde(rename = "metalrough")]
    MetalRough,
    /// Emissive colour (`emission.png`, sRGB) + `KHR_materials_emissive_strength`.
    Emission,
}

impl BakeMap {
    pub const ALL_NAMES: &'static [&'static str] = &[
        "normal",
        "height",
        "color",
        "basecolor",
        "position",
        "id",
        "ao",
        "bent_normal",
        "thickness",
        "curvature",
        "metalrough",
        "emission",
    ];

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Normal => "normal",
            Self::Height => "height",
            Self::Color => "color",
            Self::BaseColor => "basecolor",
            Self::Position => "position",
            Self::Id => "id",
            Self::Ao => "ao",
            Self::BentNormal => "bent_normal",
            Self::Thickness => "thickness",
            Self::Curvature => "curvature",
            Self::MetalRough => "metalrough",
            Self::Emission => "emission",
        }
    }

    pub fn parse_one(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "normal" => Ok(Self::Normal),
            "height" | "displacement" => Ok(Self::Height),
            "color" | "colour" => Ok(Self::Color),
            "basecolor" | "base_color" | "albedo" => Ok(Self::BaseColor),
            "position" => Ok(Self::Position),
            "id" => Ok(Self::Id),
            "ao" | "ambient_occlusion" => Ok(Self::Ao),
            "bent_normal" | "bentnormal" => Ok(Self::BentNormal),
            "thickness" => Ok(Self::Thickness),
            "curvature" => Ok(Self::Curvature),
            "metalrough" | "metallic_roughness" | "metallicroughness" => Ok(Self::MetalRough),
            "emission" | "emissive" => Ok(Self::Emission),
            other => Err(Error::Invalid(format!(
                "bake: unknown map '{other}' (expected one of: {})",
                Self::ALL_NAMES.join(", ")
            ))),
        }
    }

    pub fn parse_csv(csv: &str) -> Result<Vec<Self>> {
        let mut out = Vec::new();
        for tok in csv.split(',') {
            let t = tok.trim();
            if t.is_empty() {
                continue;
            }
            let m = Self::parse_one(t)?;
            if !out.contains(&m) {
                out.push(m);
            }
        }
        if out.is_empty() {
            return Err(Error::Invalid("bake: --maps must name at least one map".into()));
        }
        Ok(out)
    }

    pub fn png_name(self, orm: bool) -> &'static str {
        match self {
            Self::Normal => "normal.png",
            Self::Height => "height.png",
            Self::Color => "color.png",
            Self::BaseColor => "basecolor.png",
            Self::Position => "position.png",
            Self::Id => "id.png",
            Self::Ao => "ao.png",
            Self::BentNormal => "bent_normal.png",
            Self::Thickness => "thickness.png",
            Self::Curvature => "curvature.png",
            Self::MetalRough => if orm { "orm.png" } else { "metallicRoughness.png" },
            Self::Emission => "emission.png",
        }
    }

    pub fn default_bit_depth(self, req: BitDepth) -> u8 {
        match req {
            BitDepth::Bits8 => 8,
            BitDepth::Bits16 => 16,
            BitDepth::Auto => match self {
                Self::Height | Self::Position => 16,
                _ => 8,
            },
        }
    }

    pub fn color_space(self) -> &'static str {
        match self {
            Self::Color | Self::BaseColor | Self::Emission => "sRGB",
            _ => "Non-Color",
        }
    }
}

/// Green-channel convention for tangent-space normal and bent-normal maps (H4).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum NormalY {
    /// OpenGL / glTF / Blender convention (`+Y` up, default).
    #[default]
    OpenGl,
    /// DirectX / Unreal convention (`-Y` down).
    DirectX,
}

/// Output PNG bit depth.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum BitDepth {
    /// 16-bit for `height` and `position`, 8-bit for all other maps (default).
    #[default]
    Auto,
    /// 8-bit per channel for all maps.
    #[serde(rename = "8")]
    Bits8,
    /// 16-bit big-endian per channel for all maps.
    #[serde(rename = "16")]
    Bits16,
}

/// Cage offset policy (H4 / S2).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum CageMode {
    /// Per-vertex offset surveyed from the high mesh via BVH signed distance + 1-ring smoothing (opt-in since FYM-BK3v:
    /// loses to `Auto` by > 1 dB lit PSNR on 2 public models, wins by up to +7.9 dB on others).
    Survey,
    /// Uniform `2%` of high bounding-box diagonal (matches `scripts/bake/bake.py --cage auto`; default since FYM-BK3v).
    #[default]
    Auto,
    /// Uniform explicit extrusion distance in mesh units (`>= 0`).
    Fixed(f64),
}

impl CageMode {
    pub fn parse_str(s: &str) -> Result<Self> {
        let t = s.trim();
        if t.eq_ignore_ascii_case("survey") {
            return Ok(Self::Survey);
        }
        if t.eq_ignore_ascii_case("auto") {
            return Ok(Self::Auto);
        }
        match t.parse::<f64>() {
            Ok(x) if x.is_finite() && x >= 0.0 => Ok(Self::Fixed(x)),
            _ => Err(Error::Invalid(format!(
                "bake: invalid cage '{s}' (expected 'survey', 'auto', or a finite number >= 0)"
            ))),
        }
    }
}

impl Serialize for CageMode {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        match *self {
            Self::Survey => serializer.serialize_str("survey"),
            Self::Auto => serializer.serialize_str("auto"),
            Self::Fixed(x) => serializer.serialize_f64(x),
        }
    }
}

impl<'de> Deserialize<'de> for CageMode {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        let v = Value::deserialize(deserializer)?;
        match v {
            Value::String(s) => Self::parse_str(&s).map_err(serde::de::Error::custom),
            Value::Number(n) => {
                let x = n.as_f64().ok_or_else(|| serde::de::Error::custom("cage number must be finite f64"))?;
                if !(x.is_finite() && x >= 0.0) {
                    return Err(serde::de::Error::custom("cage distance must be finite and >= 0"));
                }
                Ok(Self::Fixed(x))
            }
            other => Err(serde::de::Error::custom(format!("invalid cage value {other}"))),
        }
    }
}

/// FYM-BK3v: `--backend auto` with the `gpu` feature: an adapter whose storage limits cannot hold the high mesh's BVH
/// (an integrated GPU at WebGPU-core limits with a 17 M+ triangle high) is a reason to bake on the CPU (one stderr
/// line), not to fail the bake. A refused device request is not an `Err` here: `try_init` returns `Ok(None)` for it
/// (`gpu.rs` ~239-246), which also falls back to the CPU without this note.
#[cfg(feature = "gpu")]
fn gpu_init_or_fallback(high: &HighScene) -> Option<gpu::GpuBakeContext> {
    match gpu::GpuBakeContext::try_init(high, None) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("note: GPU stage unavailable ({e}); falling back to CPU");
            None
        }
    }
}

/// How `--udim` bakes normalise `height` (FYM-BK5, GLM-LF1-3). Single-atlas bakes have one tile: both are the same.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum HeightRange {
    /// One `scale` for the whole asset (the largest `|h|` over every tile): one displacement material works on every
    /// tile (default).
    #[default]
    Global,
    /// Each tile uses its own `|h|` range (finer 16-bit steps on flat tiles); the engine needs the per-tile `scale`
    /// from `maps.height.tiles`.
    Tile,
}

/// Execution backend selection (`cpu` authoritative; `gpu` vendor-neutral `wgpu` compute).
///
/// Fallback is limited and not a universal guarantee:
/// - Init only: `GpuBakeContext::try_init` may return `Ok(None)` (no adapter, or the device request is refused,
///   `gpu.rs` ~239-246); under `Auto` that goes to the CPU path, and it may be silent (no notice is guaranteed
///   from that branch). An init `Err` (e.g. storage limits too small for the high mesh) under `Auto` falls back to
///   the CPU with one stderr note (`gpu_init_or_fallback`); the exact note wording is not a contract.
/// - After a successful init the GPU stage may still hand work to the CPU: MASK work may be traced on the CPU, and
///   other parts may also be traced on the CPU (part filtering, failed refinement, closest-enabled misses,
///   ambiguous statuses; `gpu.rs` ~531-537, ~591-612). Such per-ray / per-part CPU work is not announced.
/// - Errors raised while tracing after init propagate as bake errors; they do not trigger a CPU retry.
/// - There is no guarantee of exactly one notice per bake, and none that every GPU problem ends on the CPU.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum BakeBackend {
    #[default]
    Auto,
    Cpu,
    Gpu,
}

fn default_maps() -> Vec<BakeMap> {
    vec![BakeMap::Normal, BakeMap::Height, BakeMap::Color]
}
fn default_size() -> u32 {
    1024
}
fn default_tile_size() -> u32 {
    512
}
/// FYM-BK5: the default gutter follows the map size: `16` px at `size >= 1024` (mip-4 safe: a 16 x 16 box block that
/// holds a UV-interior texel never reaches the miss fill), `8` px below (mip-3 safe, the FYM-BK3 default).
pub fn default_margin_px_for_size(size: u32) -> u32 {
    if size >= 1024 { 16 } else { 8 }
}
fn default_supersample() -> u32 {
    2
}
fn default_rays() -> u32 {
    64
}
fn default_seed() -> u64 {
    42
}
fn default_backface_cos() -> f64 {
    -0.25
}
fn default_true() -> bool {
    true
}

/// `--double-sided` (FYM-FIX347, the rule of `scripts/bake/bake.py`): `auto` writes a single-sided baked material only
/// when every high material is single-sided; a face without a material, an OBJ or a PLY high counts as double-sided.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum DoubleSided {
    #[default]
    Auto,
    On,
    Off,
}

/// Complete configuration for [`bake_files`] and [`bake_in_memory`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct BakeParams {
    #[serde(default = "default_maps")]
    pub maps: Vec<BakeMap>,
    #[serde(default = "default_size")]
    pub size: u32,
    #[serde(default = "default_tile_size")]
    pub tile_size: u32,
    /// Gutter dilation width in texels; `None` = [`default_margin_px_for_size`] (FYM-BK5).
    #[serde(default)]
    pub margin_px: Option<u32>,
    /// `1` (`1x1`), `2` (`2x2` = 4 RGSS subsamples, default), or `4` (`4x4` = 16 subsamples).
    #[serde(default = "default_supersample")]
    pub supersample: u32,
    /// Hemisphere rays per subsample for `ao`, `bent_normal`, and `thickness` (`1..=1024`, default `64`).
    #[serde(default = "default_rays")]
    pub rays: u32,
    #[serde(default = "default_seed")]
    pub seed: u64,
    pub normal_y: NormalY,
    pub bit_depth: BitDepth,
    pub cage: CageMode,
    pub max_distance: Option<f64>,
    pub ao_distance: Option<f64>,
    pub thickness_distance: Option<f64>,
    #[serde(default = "default_backface_cos")]
    pub backface_cos: f64,
    #[serde(default = "default_true")]
    pub closest_fallback: bool,
    #[serde(default = "default_true")]
    pub conservative_edges: bool,
    /// `doubleSided` of the baked material (FYM-FIX347).
    #[serde(default)]
    pub double_sided: DoubleSided,
    pub auto_unwrap: bool,
    pub orm: bool,
    pub force_textures: bool,
    #[serde(default = "default_true")]
    pub write_glb: bool,
    pub backend: BakeBackend,
    #[serde(default)]
    pub match_by_name: bool,
    #[serde(default)]
    pub udim: bool,
    /// `--udim` height normalisation: `global` (one scale for the asset, default) or `tile` (FYM-BK5).
    #[serde(default)]
    pub height_range: HeightRange,
}

impl Default for BakeParams {
    fn default() -> Self {
        Self {
            maps: default_maps(),
            size: default_size(),
            tile_size: default_tile_size(),
            margin_px: None,
            supersample: default_supersample(),
            rays: default_rays(),
            seed: default_seed(),
            normal_y: NormalY::OpenGl,
            bit_depth: BitDepth::Auto,
            cage: CageMode::Auto,
            max_distance: None,
            ao_distance: None,
            thickness_distance: None,
            backface_cos: default_backface_cos(),
            closest_fallback: true,
            conservative_edges: true,
            double_sided: DoubleSided::Auto,
            auto_unwrap: false,
            orm: false,
            force_textures: false,
            write_glb: true,
            backend: BakeBackend::Auto,
            match_by_name: false,
            udim: false,
            height_range: HeightRange::Global,
        }
    }
}

impl BakeParams {
    /// The gutter width this bake uses: `margin_px`, else [`default_margin_px_for_size`]`(size)`.
    pub fn effective_margin_px(&self) -> u32 {
        self.margin_px.unwrap_or_else(|| default_margin_px_for_size(self.size))
    }

    pub fn validate(&self) -> Result<()> {
        let bad = |m: String| Err(Error::Invalid(format!("bake: {m}")));
        if self.maps.is_empty() {
            return bad("maps must contain at least one map".into());
        }
        if !(16..=16384).contains(&self.size) {
            return bad(format!("size {} outside 16..=16384", self.size));
        }
        if !(32..=4096).contains(&self.tile_size) {
            return bad(format!("tile_size {} outside 32..=4096", self.tile_size));
        }
        if let Some(m) = self.margin_px.filter(|&m| m > 256) {
            return bad(format!("margin_px {m} outside 0..=256"));
        }
        if !matches!(self.supersample, 1 | 2 | 4) {
            return bad(format!("supersample {} must be 1, 2, or 4", self.supersample));
        }
        if !(1..=1024).contains(&self.rays) {
            return bad(format!("rays {} outside 1..=1024", self.rays));
        }
        if !(self.backface_cos.is_finite() && (-1.0..=1.0).contains(&self.backface_cos)) {
            return bad(format!("backface_cos {} must be finite and in -1..=1", self.backface_cos));
        }
        if let CageMode::Fixed(x) = self.cage {
            if !(x.is_finite() && x >= 0.0) {
                return bad(format!("cage distance {x} must be finite and >= 0"));
            }
        }
        for (name, opt) in [
            ("max_distance", self.max_distance),
            ("ao_distance", self.ao_distance),
            ("thickness_distance", self.thickness_distance),
        ] {
            if let Some(d) = opt {
                if !(d.is_finite() && d > 0.0) {
                    return bad(format!("{name} {d} must be finite and > 0"));
                }
            }
        }
        if self.orm && (!self.maps.contains(&BakeMap::Ao) || !self.maps.contains(&BakeMap::MetalRough)) {
            return bad("orm requires both 'ao' and 'metalrough' in maps".into());
        }
        Ok(())
    }
}

/// Cage statistics recorded in `bake_report.json`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CageReport {
    pub mode: String,
    pub offset_min: f64,
    pub offset_p95: f64,
    pub offset_max: f64,
    pub max_distance: f64,
    pub high_bbox_diagonal: f64,
    pub low_bbox_diagonal: f64,
}

/// Per-map report entry in `bake_report.json`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BakeMapReport {
    pub png: Option<String>,
    pub bit_depth: u8,
    pub channels: u8,
    pub color_space: String,
    pub hit_share: f64,
    /// Share of UV texels a cage ray reached (`100 - ray_miss_pct`).
    pub coverage_pct: f64,
    /// Share of UV texels no cage ray reached, filled by the fallback or not (as `scripts/bake/bake.py`).
    pub ray_miss_pct: f64,
    /// Share of UV texels the fallback (outward ray, closest point) filled; part of `ray_miss_pct`.
    pub fallback_pct: f64,
    pub uv_texels: usize,
    pub hit_texels: usize,
    pub missed_texels: usize,
    pub fallback_texels: usize,
    pub gutter_texels_added: usize,
    pub range: [f64; 2],
    #[serde(skip_serializing_if = "Option::is_none")]
    pub observed_range: Option<[f64; 2]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub midlevel: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub scale: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bbox_min: Option<[f64; 3]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bbox_max: Option<[f64; 3]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub constant: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub factor: Option<Value>,
    /// `--udim` `height` only (FYM-BK5): `"global"` or `"tile"` ([`HeightRange`]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub range_mode: Option<String>,
    /// `--udim` `height` only (FYM-BK5): per-tile normalisation keyed by tile number (`"1001"`, ...); decode a texel
    /// `v` of `height.<tile>.png` (in `[0, 1]`) as `h = (v - midlevel) * scale`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tiles: Option<BTreeMap<String, HeightTileReport>>,
    pub seconds: f64,
}

/// Per-UDIM-tile `height` normalisation (FYM-BK5).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct HeightTileReport {
    pub range: [f64; 2],
    pub observed_range: [f64; 2],
    pub midlevel: f64,
    pub scale: f64,
}

/// A `--udim` tile's height before normalisation: raw signed displacement (misses 0, gutter dilated), encoded once the
/// scale of every tile is known (FYM-BK5).
pub(crate) struct DeferredHeight {
    fname: String,
    bit_depth: u8,
    raw: Vec<f32>,
    h_min: f64,
    h_max: f64,
}

/// `(midlevel + h / scale)` clamped to `[0, 1]` (the FYM-BK3 height encoding).
fn normalise_height(h: f32, midlevel: f64, scale: f64) -> f32 {
    (midlevel + (h as f64) / scale).clamp(0.0, 1.0) as f32
}

/// Summary of the exported glTF material in `low_baked.glb`.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct BakedMaterialSummary {
    pub metallic_factor: Option<f32>,
    pub roughness_factor: Option<f32>,
    pub metallic_roughness_texture: Option<String>,
    pub occlusion_texture: Option<String>,
    pub emissive_factor: Option<[f32; 3]>,
    pub emissive_strength: Option<f32>,
    pub emissive_texture: Option<String>,
    pub alpha_mode: String,
    pub alpha_cutoff: Option<f32>,
    pub double_sided: bool,
    pub double_sided_mode: DoubleSided,
}

/// Full structured report returned by `fymesher bake` and written to `<out>/bake_report.json`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BakeReport {
    pub schema: String,
    pub high: Option<String>,
    pub low: Option<String>,
    pub out_dir: Option<String>,
    pub high_faces: usize,
    pub low_faces: usize,
    pub size: u32,
    pub tile_size: u32,
    pub margin_px: u32,
    pub supersample: u32,
    pub rays: u32,
    pub normal_y: NormalY,
    pub backend_requested: BakeBackend,
    pub backend_used: String,
    pub adapter_name: Option<String>,
    pub high_heap_bytes: usize,
    pub bvh_heap_bytes: usize,
    pub high_bytes_per_tri: f64,
    pub bvh_bytes_per_tri: f64,
    pub auto_unwrapped_low: bool,
    pub uv_overlap_texels: usize,
    pub uv_overlap_pct: f64,
    /// Covered texels with no usable correspondence, even after enabled fallbacks, before fill.
    #[serde(default)]
    pub unmatched_texels: usize,
    pub cage: CageReport,
    pub maps: BTreeMap<String, BakeMapReport>,
    pub material: BakedMaterialSummary,
    pub glb: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub udim_tiles: Vec<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub part_match: Option<parts::PartMatchSummary>,
    pub warnings: Vec<String>,
    /// FYM-FIX329: what `low_baked.glb` does not carry of the low mesh (left out while empty).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub notes: Vec<String>,
    pub stage_seconds: BTreeMap<String, f64>,
    pub seconds: f64,
}

/// Complete in-memory bake artefacts (PNG byte buffers + optional `low_baked.glb` + `BakeReport`).
pub struct BakeOutput {
    /// `(filename, png_bytes)` in requested map order.
    pub png_files: Vec<(String, Vec<u8>)>,
    pub low_baked_glb: Option<Vec<u8>>,
    pub report: BakeReport,
}

/// FYM-BK5: the high texture slots the requested maps sample. The normal map feeds the shading normal, which `normal`,
/// `ao` / `bent_normal` (hemisphere orientation) and `curvature` read; `thickness` uses the geometric normal.
pub fn texture_needs(maps: &[BakeMap]) -> TextureNeeds {
    let has = |m: BakeMap| maps.contains(&m);
    TextureNeeds {
        base_color: has(BakeMap::Color) || has(BakeMap::BaseColor),
        metal_rough: has(BakeMap::MetalRough),
        normal: has(BakeMap::Normal) || has(BakeMap::Ao) || has(BakeMap::BentNormal) || has(BakeMap::Curvature),
        emissive: has(BakeMap::Emission),
    }
}

fn is_obj_path(p: &Path) -> bool {
    p.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("obj"))
}

type PartAssignment = (Vec<u32>, Vec<u32>, parts::PartMatchSummary, Vec<String>);

/// Bake in memory from owned `high` and `low` meshes + optional [`WedgeAttrs`].
#[allow(clippy::too_many_arguments)]
pub fn bake_in_memory(
    high_mesh: TriMesh,
    high_attrs: Option<WedgeAttrs>,
    high_uv_v_up: bool,
    low_mesh: TriMesh,
    low_attrs: Option<&WedgeAttrs>,
    low_uv_v_up: bool,
    params: &BakeParams,
) -> Result<BakeOutput> {
    bake_in_memory_with_parts(
        high_mesh,
        high_attrs,
        high_uv_v_up,
        low_mesh,
        low_attrs,
        low_uv_v_up,
        params,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
fn bake_in_memory_with_parts(
    high_mesh: TriMesh,
    high_attrs: Option<WedgeAttrs>,
    high_uv_v_up: bool,
    low_mesh: TriMesh,
    low_attrs: Option<&WedgeAttrs>,
    low_uv_v_up: bool,
    params: &BakeParams,
    part_data: Option<PartAssignment>,
) -> Result<BakeOutput> {
    params.validate()?;
    let t_total = Instant::now();
    let mut stage_sec = BTreeMap::new();

    // 1. Build HighScene (`Bvh::from_parts`: moves geometry, ~80 B/tri)
    crate::progress::stage("bake.bvh");
    crate::progress::tick(0, 2);
    let t_bvh = Instant::now();
    let high_faces = high_mesh.n_faces();
    let mut high = HighScene::build_with_needs(high_mesh, high_attrs, high_uv_v_up, texture_needs(&params.maps))?;
    // FYM-BK7f: the parent table is built only for the `FYMESHER_BAKE_AO_WALK=hint` AO walk, and before the heap is
    // measured, so `high_heap_bytes` / `bvh_heap_bytes` count it exactly when it is retained
    if !high.has_mask
        && kernels_cpu::ao_walk() == kernels_cpu::AoWalk::Hint
        && (params.maps.contains(&BakeMap::Ao) || params.maps.contains(&BakeMap::BentNormal))
    {
        let _ = high.bvh.parents_cached();
    }
    let bvh_bytes = high.bvh.heap_bytes();
    let high_bytes = high.heap_bytes();
    stage_sec.insert("bvh".into(), t_bvh.elapsed().as_secs_f64());
    crate::progress::tick(2, 2);

    // 2. Build LowScene (`V-up` UVs, MikkTSpace tangents, welded cage survey)
    let t_cage = Instant::now();
    let low_faces = low_mesh.n_faces();
    let (mut low, mut warnings) = LowScene::build(
        low_mesh,
        low_attrs,
        low_uv_v_up,
        params.auto_unwrap,
        params.udim,
        params.size,
        // FYM-BK5: `--auto-unwrap` keeps the FYM-BK3 packing margin (8 px) unless `margin_px` is given, so the
        // size-dependent gutter default changes gutter texels only, never a UV layout
        params.margin_px.unwrap_or(8),
        params.cage,
        params.max_distance,
        params.backface_cos,
        &high,
    )?;
    stage_sec.insert("cage".into(), t_cage.elapsed().as_secs_f64());
    warnings.extend(high.missing_textures.iter().cloned());

    let mut part_match = None;
    if let Some((high_ids, low_ids, pm_summary, pm_warns)) = part_data {
        high.face_part = high_ids;
        low.face_part = low_ids;
        warnings.extend(pm_warns);
        part_match = Some(pm_summary);
    }

    if params.udim {
        let tiles = parts::discover_udim_tiles(&low.corner_uvs)?;
        let udim_ids: Vec<u32> = tiles.iter().map(|t| t.0).collect();
        let mut combined_pngs = Vec::new();
        let mut first_out: Option<BakeOutput> = None;
        let mut deferred: Vec<(u32, DeferredHeight)> = Vec::new();
        // FYM-BK7f: the six sub-stage timers summed over every atlas (+ the deferred height encode, once)
        let mut substage_sum: BTreeMap<String, f64> = BTreeMap::new();
        for (udim_id, u_off, v_off) in tiles {
            let mut tile_warns = Vec::new();
            let mut tile_height: Option<DeferredHeight> = None;
            let mut tile_out = bake_prepared_single_atlas(
                &high,
                &low,
                high_faces,
                low_faces,
                high_bytes,
                bvh_bytes,
                params,
                u_off,
                v_off,
                Some(udim_id),
                &mut tile_warns,
                &mut stage_sec,
                t_total,
                Some(&mut tile_height),
            )?;
            for w in tile_warns {
                if !warnings.contains(&w) {
                    warnings.push(w);
                }
            }
            if let Some(dh) = tile_height {
                deferred.push((udim_id, dh));
            }
            combined_pngs.append(&mut tile_out.png_files);
            add_substage_seconds(&mut substage_sum, &tile_out.report.stage_seconds);
            if let Some(base) = &mut first_out {
                base.report.unmatched_texels += tile_out.report.unmatched_texels;
                for (mk, mr) in tile_out.report.maps {
                    if let Some(bm) = base.report.maps.get_mut(&mk) {
                        bm.uv_texels += mr.uv_texels;
                        bm.hit_texels += mr.hit_texels;
                        bm.missed_texels += mr.missed_texels;
                        bm.gutter_texels_added += mr.gutter_texels_added;
                        bm.fallback_texels += mr.fallback_texels;
                        bm.hit_share = if bm.uv_texels > 0 {
                            (bm.hit_texels as f64) / (bm.uv_texels as f64)
                        } else {
                            0.0
                        };
                        (bm.coverage_pct, bm.ray_miss_pct, bm.fallback_pct) =
                            share_pcts(bm.uv_texels, bm.hit_texels, bm.fallback_texels);
                    }
                }
            } else {
                first_out = Some(tile_out);
            }
        }
        let mut out = first_out.ok_or_else(|| Error::Invalid("bake --udim: no occupied UDIM tiles".into()))?;
        if !deferred.is_empty() {
            let encode_sec = finish_udim_height(&mut out, &mut combined_pngs, deferred, params)?;
            *substage_sum.entry("write.encode".into()).or_insert(0.0) += encode_sec;
        }
        out.report.stage_seconds.extend(substage_sum);
        out.png_files = combined_pngs;
        out.report.udim_tiles = udim_ids;
        out.report.part_match = part_match;
        out.report.warnings = warnings;
        out.report.seconds = t_total.elapsed().as_secs_f64();
        return Ok(out);
    }

    let mut out = bake_prepared_single_atlas(
        &high,
        &low,
        high_faces,
        low_faces,
        high_bytes,
        bvh_bytes,
        params,
        0.0,
        0.0,
        None,
        &mut warnings,
        &mut stage_sec,
        t_total,
        None,
    )?;
    out.report.part_match = part_match;
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn bake_prepared_single_atlas(
    high: &HighScene,
    low: &LowScene,
    high_faces: usize,
    low_faces: usize,
    high_bytes: usize,
    bvh_bytes: usize,
    params: &BakeParams,
    u_offset: f64,
    v_offset: f64,
    udim_suffix: Option<u32>,
    warnings: &mut Vec<String>,
    stage_sec: &mut BTreeMap<String, f64>,
    t_total: Instant,
    mut defer_height: Option<&mut Option<DeferredHeight>>,
) -> Result<BakeOutput> {
    // Resolve backend (S4 hooks `gpu` here when `--features gpu` is enabled)
    #[cfg(feature = "gpu")]
    let (gpu_ctx, backend_used, adapter_name) = match params.backend {
        BakeBackend::Cpu => (None, "cpu".to_string(), None),
        BakeBackend::Auto => {
            let t_gi = Instant::now();
            match gpu_init_or_fallback(high) {
                Some(ctx) => {
                    stage_sec.insert("gpu_upload".into(), t_gi.elapsed().as_secs_f64());
                    let name = ctx.info.name.clone();
                    (Some(ctx), "gpu".to_string(), Some(name))
                }
                None => (None, "cpu".to_string(), None),
            }
        }
        BakeBackend::Gpu => {
            let t_gi = Instant::now();
            let mut init_err_noted = false;
            match gpu::GpuBakeContext::try_init(high, None).unwrap_or_else(|e| {
                eprintln!("note: GPU stage unavailable ({e}); falling back to CPU");
                init_err_noted = true;
                None
            }) {
                Some(ctx) => {
                    stage_sec.insert("gpu_upload".into(), t_gi.elapsed().as_secs_f64());
                    let name = ctx.info.name.clone();
                    (Some(ctx), "gpu".to_string(), Some(name))
                }
                None => {
                    if !init_err_noted {
                        eprintln!("note: no usable WebGPU/Vulkan GPU (no adapter available, or the device request was refused); falling back to CPU");
                    }
                    (None, "cpu".to_string(), None)
                }
            }
        }
    };
    #[cfg(not(feature = "gpu"))]
    let (backend_used, adapter_name) = match params.backend {
        BakeBackend::Cpu => ("cpu".to_string(), None),
        BakeBackend::Auto => ("cpu".to_string(), None),
        BakeBackend::Gpu => {
            eprintln!("note: GPU bake stage not compiled in (build with --features gpu); falling back to CPU");
            ("cpu".to_string(), None)
        }
    };

    let want_color = params.maps.contains(&BakeMap::Color) || params.maps.contains(&BakeMap::BaseColor);
    let color_alpha = want_color && high.any_alpha.is_some();
    let act = ActiveMaps {
        normal: params.maps.contains(&BakeMap::Normal),
        height: params.maps.contains(&BakeMap::Height),
        color: want_color,
        color_alpha,
        position: params.maps.contains(&BakeMap::Position),
        id: params.maps.contains(&BakeMap::Id),
        ao: params.maps.contains(&BakeMap::Ao),
        bent_normal: params.maps.contains(&BakeMap::BentNormal),
        thickness: params.maps.contains(&BakeMap::Thickness),
        curvature: params.maps.contains(&BakeMap::Curvature),
        metal_rough: params.maps.contains(&BakeMap::MetalRough),
        emission: params.maps.contains(&BakeMap::Emission),
    };

    let size = params.size;
    let margin = params.effective_margin_px();
    let total_px = (size as usize) * (size as usize);
    let color_ch = if color_alpha { 4 } else { 3 };

    let mut hit_mask = vec![false; total_px];
    let mut ray_mask = vec![false; total_px];
    let mut uv_mask = vec![false; total_px];
    let mut normal_img = if act.normal { vec![0.0f32; total_px * 3] } else { Vec::new() };
    let mut height_raw = if act.height { vec![0.0f32; total_px] } else { Vec::new() };
    let mut color_img = if act.color { vec![0.0f32; total_px * color_ch] } else { Vec::new() };
    let mut pos_img = if act.position { vec![0.0f32; total_px * 3] } else { Vec::new() };
    let mut id_img = if act.id { vec![0.0f32; total_px * 3] } else { Vec::new() };
    let mut ao_img = if act.ao { vec![1.0f32; total_px * 3] } else { Vec::new() };
    let mut bent_img = if act.bent_normal { vec![0.0f32; total_px * 3] } else { Vec::new() };
    let mut thick_img = if act.thickness { vec![0.0f32; total_px] } else { Vec::new() };
    let mut curv_img = if act.curvature { vec![0.5f32; total_px] } else { Vec::new() };
    let mut mr_img = if act.metal_rough { vec![0.0f32; total_px * 3] } else { Vec::new() };
    let mut em_img = if act.emission { vec![0.0f32; total_px * 3] } else { Vec::new() };

    // 3. Tile loop (`bake.tiles`): rasterise -> correspondence rays -> shade & hemisphere -> blit into `V-up` buffers
    crate::progress::stage("bake.tiles");
    let t_tiles = Instant::now();
    let tindex = TileIndex::build(low, size, params.tile_size, u_offset, v_offset);
    let n_tiles = tindex.tiles.len();
    let mut uv_overlap_texels = 0usize;
    // FYM-BK7: sub-stage seconds of the tile loop (`tiles.raster` / `.trace` / `.shade` / `.blit`; report only)
    let (mut sec_raster, mut sec_trace, mut sec_shade, mut sec_blit) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);

    for tid in 0..n_tiles {
        crate::progress::tick(tid, n_tiles);
        if tindex.tile_tris[tid].is_empty() {
            continue;
        }
        let t_sub = Instant::now();
        let tr = rasterize_tile(low, &tindex, tid, params.supersample, params.conservative_edges);
        sec_raster += t_sub.elapsed().as_secs_f64();
        uv_overlap_texels += tr.overlap_texels;
        let rect = tr.rect;
        let w = size as usize;
        for ly in 0..rect.h {
            let gy = (rect.y0 + ly) as usize;
            let lrow = (ly * rect.w) as usize;
            let grow = gy * w + (rect.x0 as usize);
            uv_mask[grow..grow + (rect.w as usize)]
                .copy_from_slice(&tr.uv_covered[lrow..lrow + (rect.w as usize)]);
        }
        if tr.samples.is_empty() {
            continue;
        }
        let t_sub = Instant::now();
        // FYM-BK7: per-sample and pure, so a parallel map collected in sample order gives the same queries
        let queries: Vec<_> = {
            use rayon::prelude::*;
            tr.samples.par_iter().map(|s| build_query(low, s, params.cage)).collect()
        };
        sec_raster += t_sub.elapsed().as_secs_f64();
        #[cfg(feature = "gpu")]
        let shaded = if let Some(ref gctx) = gpu_ctx {
            let t_sub = Instant::now();
            let mut hits = gctx.trace_correspondence_tile(
                high,
                &queries,
                params.backface_cos,
                params.closest_fallback,
                low.max_fallback_dist,
            )?;
            // FYM-BK3v: the GPU kernel has no textures; a hit on a cut-out (alpha-MASK) texel is re-traced on the CPU,
            // which passes through it, so both back ends give the same correspondence.
            if high.any_alpha.is_some() {
                for (q, h) in queries.iter().zip(hits.iter_mut()) {
                    if h.as_ref().is_some_and(|hh| high.is_cutout(hh.prim, hh.bary)) {
                        *h = kernels_cpu::trace_one_correspondence_cpu(
                            high,
                            q,
                            params.backface_cos,
                            params.closest_fallback,
                            low.max_fallback_dist,
                        );
                    }
                }
            }
            // FYM-BK5: the GPU kernel has no textures, so a high with alpha-MASK cut-outs traces its hemisphere rays on
            // the CPU (which lets them pass the cut-outs): both back ends give the same bytes.
            let gpu_hemi = if (act.ao || act.bent_normal || act.thickness) && !high.has_mask {
                let rays_per_sub = params
                    .rays
                    .div_ceil((params.supersample * params.supersample).max(1))
                    .max(1);
                let ao_dist = params.ao_distance.unwrap_or(0.10 * high.bbox_diag).max(1e-8);
                let thick_dist = params.thickness_distance.unwrap_or(0.25 * high.bbox_diag).max(1e-8);
                // Back hits need the flipped CPU hemisphere. Withhold just those
                // hits from GPU dispatch and restore them for shading below.
                let mut backs = Vec::new();
                if params.backface_cos == -1.0 || (params.backface_cos < 0.0 && high.double_sided) {
                    for (i, hit) in hits.iter_mut().enumerate() {
                        if let Some(h) = *hit {
                            if crate::math::dot(high.bvh.tri_unit_normal(h.prim), queries[i].n_shade) < 0.0 {
                                backs.push((i, h));
                                *hit = None;
                            }
                        }
                    }
                }
                let hemi = gctx.trace_hemisphere_tile(
                    high,
                    &tr.samples,
                    &hits,
                    params.seed,
                    rays_per_sub,
                    act.ao || act.bent_normal,
                    act.thickness,
                    ao_dist,
                    thick_dist,
                )?;
                for (i, h) in backs {
                    hits[i] = Some(h);
                }
                Some(hemi)
            } else {
                None
            };
            sec_trace += t_sub.elapsed().as_secs_f64();
            let t_sub = Instant::now();
            let sh = shade_and_reduce_tile(high, low, &tr, &queries, &hits, gpu_hemi.as_deref(), params, act);
            sec_shade += t_sub.elapsed().as_secs_f64();
            sh
        } else {
            let t_sub = Instant::now();
            let hits = trace_correspondence_tile_cpu(
                high,
                &queries,
                params.backface_cos,
                params.closest_fallback,
                low.max_fallback_dist,
            );
            sec_trace += t_sub.elapsed().as_secs_f64();
            let t_sub = Instant::now();
            let sh = shade_and_reduce_tile(high, low, &tr, &queries, &hits, None, params, act);
            sec_shade += t_sub.elapsed().as_secs_f64();
            sh
        };
        #[cfg(not(feature = "gpu"))]
        let shaded = {
            let t_sub = Instant::now();
            let hits = trace_correspondence_tile_cpu(
                high,
                &queries,
                params.backface_cos,
                params.closest_fallback,
                low.max_fallback_dist,
            );
            sec_trace += t_sub.elapsed().as_secs_f64();
            let t_sub = Instant::now();
            let sh = shade_and_reduce_tile(high, low, &tr, &queries, &hits, None, params, act);
            sec_shade += t_sub.elapsed().as_secs_f64();
            sh
        };

        // Copy tile rows into full `V-up` arrays
        let t_sub = Instant::now();
        for ly in 0..rect.h {
            let gy = (rect.y0 + ly) as usize;
            let tw = rect.w as usize;
            let l0 = (ly as usize) * tw;
            let g0 = gy * w + (rect.x0 as usize);
            hit_mask[g0..g0 + tw].copy_from_slice(&shaded.hit_mask[l0..l0 + tw]);
            ray_mask[g0..g0 + tw].copy_from_slice(&shaded.ray_mask[l0..l0 + tw]);
            if act.normal {
                for x in 0..tw {
                    let src = shaded.normal[l0 + x];
                    normal_img[(g0 + x) * 3..(g0 + x) * 3 + 3].copy_from_slice(&src);
                }
            }
            if act.height {
                height_raw[g0..g0 + tw].copy_from_slice(&shaded.height_raw[l0..l0 + tw]);
            }
            if act.color {
                color_img[g0 * color_ch..(g0 + tw) * color_ch]
                    .copy_from_slice(&shaded.color[l0 * color_ch..(l0 + tw) * color_ch]);
            }
            if act.position {
                for x in 0..tw {
                    let src = shaded.position[l0 + x];
                    pos_img[(g0 + x) * 3..(g0 + x) * 3 + 3].copy_from_slice(&src);
                }
            }
            if act.id {
                for x in 0..tw {
                    let src = shaded.id_rgb[l0 + x];
                    id_img[(g0 + x) * 3..(g0 + x) * 3 + 3].copy_from_slice(&src);
                }
            }
            if act.ao {
                for x in 0..tw {
                    let v = shaded.ao[l0 + x];
                    ao_img[(g0 + x) * 3..(g0 + x) * 3 + 3].copy_from_slice(&[v, v, v]);
                }
            }
            if act.bent_normal {
                for x in 0..tw {
                    let src = shaded.bent_normal[l0 + x];
                    bent_img[(g0 + x) * 3..(g0 + x) * 3 + 3].copy_from_slice(&src);
                }
            }
            if act.thickness {
                thick_img[g0..g0 + tw].copy_from_slice(&shaded.thickness[l0..l0 + tw]);
            }
            if act.curvature {
                curv_img[g0..g0 + tw].copy_from_slice(&shaded.curvature[l0..l0 + tw]);
            }
            if act.metal_rough {
                for x in 0..tw {
                    let src = shaded.metal_rough[l0 + x];
                    mr_img[(g0 + x) * 3..(g0 + x) * 3 + 3].copy_from_slice(&src);
                }
            }
            if act.emission {
                for x in 0..tw {
                    let src = shaded.emission[l0 + x];
                    em_img[(g0 + x) * 3..(g0 + x) * 3 + 3].copy_from_slice(&src);
                }
            }
        }
        sec_blit += t_sub.elapsed().as_secs_f64();
    }
    crate::progress::tick(n_tiles, n_tiles);
    let tiles_elapsed = t_tiles.elapsed().as_secs_f64();
    stage_sec.insert("tiles".into(), tiles_elapsed);
    stage_sec.insert("tiles.raster".into(), sec_raster);
    stage_sec.insert("tiles.trace".into(), sec_trace);
    stage_sec.insert("tiles.shade".into(), sec_shade);
    stage_sec.insert("tiles.blit".into(), sec_blit);

    let uv_texels = uv_mask.iter().filter(|&&b| b).count();
    let filled_uv_texels = hit_mask.iter().zip(&uv_mask).filter(|&(&h, &u)| h && u).count();
    let hit_uv_texels = ray_mask.iter().zip(&uv_mask).filter(|&(&h, &u)| h && u).count();
    let fallback_texels = filled_uv_texels.saturating_sub(hit_uv_texels);
    let hit_total_texels = hit_mask.iter().filter(|&&h| h).count();
    let missed_uv_texels = uv_texels.saturating_sub(hit_uv_texels);
    let hit_share = if uv_texels > 0 { (hit_uv_texels as f64) / (uv_texels as f64) } else { 0.0 };
    let (cov_pct, miss_pct, fallback_pct) = share_pcts(uv_texels, hit_uv_texels, fallback_texels);
    let uv_overlap_pct = if uv_texels > 0 {
        ((100.0 * (uv_overlap_texels as f64) / (uv_texels as f64)) * 1000.0).round() / 1000.0
    } else {
        0.0
    };
    if uv_overlap_texels > 0 {
        warnings.push(format!(
            "low mesh has overlapping UVs: {uv_overlap_texels} texels ({uv_overlap_pct:.3}%) covered by multiple triangles"
        ));
    }

    // Warn if > 25% of hit normal texels have inverted Z (B < 0.5)
    if act.normal && hit_total_texels > 0 {
        let inv_z = hit_mask
            .iter()
            .enumerate()
            .filter(|&(i, &h)| h && normal_img[i * 3 + 2] < 0.5)
            .count();
        let inv_pct = 100.0 * (inv_z as f64) / (hit_total_texels as f64);
        if inv_pct > 25.0 {
            warnings.push(format!(
                "baked normal map has {inv_pct:.1}% inverted-Z texels (B < 0.5): low mesh normals may be flipped"
            ));
        }
    }

    // 4. Post-process (`bake.write`): height normalisation, miss fill, gutter dilation, PNG encoding, `low_baked.glb`
    crate::progress::stage("bake.write");
    let t_write = Instant::now();
    // FYM-BK7f: `write.dilate` / `write.encode` = elapsed seconds of this atlas's own gutter-dilation and PNG-encode
    // calls, summed in these two local cells (no thread-local state, so neither another bake nor work stolen by a
    // nested rayon job is attributed to this one). The two names shadow the imported functions for this stage only.
    let sec_dilate = std::cell::Cell::new(0.0f64);
    let sec_encode = std::cell::Cell::new(0.0f64);
    let dilate_gutter = |data: &mut [f32], hit: &[bool], w: u32, h: u32, ch: usize, m: u32| -> usize {
        let t = Instant::now();
        let added = dilate::dilate_gutter(data, hit, w, h, ch, m);
        sec_dilate.set(sec_dilate.get() + t.elapsed().as_secs_f64());
        added
    };
    let encode_png_vup = |data: &[f32], w: u32, h: u32, ch: usize, bd: u8| -> Result<Vec<u8>> {
        let t = Instant::now();
        let bytes = output::encode_png_vup(data, w, h, ch, bd);
        sec_encode.set(sec_encode.get() + t.elapsed().as_secs_f64());
        bytes
    };
    let per_map_share = tiles_elapsed / (params.maps.len().max(1) as f64);

    let mut png_files: Vec<(String, Vec<u8>)> = Vec::new();
    let mut map_reports: BTreeMap<String, BakeMapReport> = BTreeMap::new();
    let double_sided = match params.double_sided {
        DoubleSided::Auto => high.double_sided,
        DoubleSided::On => true,
        DoubleSided::Off => false,
    };
    let mut mat_summary = BakedMaterialSummary {
        alpha_mode: high
            .any_alpha
            .map(|(m, _)| m.as_str().to_string())
            .unwrap_or_else(|| "OPAQUE".to_string()),
        alpha_cutoff: high.any_alpha.and_then(|(m, c)| (m == material::AlphaMode::Mask).then_some(c)),
        double_sided,
        double_sided_mode: params.double_sided,
        ..Default::default()
    };

    // Keep 8-bit PNG buffers for `low_baked.glb` embedding
    let mut glb_basecolor_png8: Option<Vec<u8>> = None;
    let mut glb_normal_png8: Option<Vec<u8>> = None;
    let mut glb_ao_png8: Option<Vec<u8>> = None;
    let mut glb_mr_png8: Option<Vec<u8>> = None;
    let mut glb_em_png8: Option<Vec<u8>> = None;

    // Pre-dilate AO if ORM needs AO in the Red channel even before MetalRough runs
    let mut ao_dilated_r: Option<Vec<f32>> = None;
    if act.ao && params.orm {
        let mut ao_copy = ao_img.clone();
        fill_misses(&mut ao_copy, &hit_mask, 3, &[1.0, 1.0, 1.0]);
        let _ = dilate_gutter(&mut ao_copy, &hit_mask, size, size, 3, margin);
        ao_dilated_r = Some((0..total_px).map(|i| ao_copy[i * 3]).collect());
    }

    let make_png_name = |m: BakeMap| -> String {
        let base = m.png_name(params.orm);
        match udim_suffix {
            Some(udim) => {
                let stem = base.strip_suffix(".png").unwrap_or(base);
                format!("{stem}.{udim}.png")
            }
            None => base.to_string(),
        }
    };

    let n_write_maps = params.maps.len().max(1);
    for (mi, &m) in params.maps.iter().enumerate() {
        crate::progress::tick(mi, n_write_maps);
        // A repeated map (JSON / API params) would push a second PNG of the same name; with `--udim` height the second
        // deferred slot replaced the first and left an empty placeholder that overwrote the real file on disk.
        if is_repeat_map(&params.maps, mi) {
            continue;
        }
        let t_m = Instant::now();
        let bd = m.default_bit_depth(params.bit_depth);
        let fname = make_png_name(m);

        match m {
            BakeMap::Normal => {
                let mut buf = normal_img.clone();
                fill_misses(&mut buf, &hit_mask, 3, &[0.5, 0.5, 1.0]);
                let added = dilate_gutter(&mut buf, &hit_mask, size, size, 3, margin);
                let bytes = encode_png_vup(&buf, size, size, 3, bd)?;
                if params.write_glb {
                    // glTF 2.0 always expects OpenGL +Y 8-bit normal maps
                    let glb_buf = if params.normal_y == NormalY::DirectX {
                        let mut ogl = buf.clone();
                        for px in ogl.as_chunks_mut::<3>().0 {
                            px[1] = (1.0 - px[1]).clamp(0.0, 1.0);
                        }
                        encode_png_vup(&ogl, size, size, 3, 8)?
                    } else if bd == 8 {
                        bytes.clone()
                    } else {
                        encode_png_vup(&buf, size, size, 3, 8)?
                    };
                    glb_normal_png8 = Some(glb_buf);
                }
                png_files.push((fname.clone(), bytes));
                map_reports.insert(
                    m.as_str().into(),
                    BakeMapReport {
                        png: Some(fname),
                        bit_depth: bd,
                        channels: 3,
                        color_space: m.color_space().into(),
                        hit_share,
                        coverage_pct: cov_pct,
                        ray_miss_pct: miss_pct,
                        fallback_pct,
                        uv_texels,
                        hit_texels: hit_uv_texels,
                        missed_texels: missed_uv_texels,
                        fallback_texels,
                        gutter_texels_added: added,
                        range: [-1.0, 1.0],
                        observed_range: None,
                        midlevel: None,
                        scale: None,
                        bbox_min: None,
                        bbox_max: None,
                        constant: None,
                        factor: None,
                        range_mode: None,
                        tiles: None,
                        seconds: per_map_share + t_m.elapsed().as_secs_f64(),
                    },
                );
            }
            BakeMap::Height => {
                let (mut h_min, mut h_max) = (f64::INFINITY, f64::NEG_INFINITY);
                for (i, &h) in hit_mask.iter().enumerate() {
                    if h {
                        let v = height_raw[i] as f64;
                        h_min = h_min.min(v);
                        h_max = h_max.max(v);
                    }
                }
                if !h_min.is_finite() {
                    h_min = 0.0;
                    h_max = 0.0;
                }
                let max_abs = h_min.abs().max(h_max.abs()).max(1e-12);
                let scale_val = 2.0 * max_abs;
                let midlevel = 0.5f64;
                if let Some(slot) = defer_height.as_deref_mut() {
                    // FYM-BK5 (`--udim`): fill + dilate the RAW height (misses 0 = midlevel; dilation only copies, so
                    // normalising afterwards gives the same bytes as normalising first) and encode once every tile's
                    // range is known (`finish_udim_height`)
                    let mut raw = height_raw.clone();
                    fill_misses(&mut raw, &hit_mask, 1, &[0.0]);
                    let added = dilate_gutter(&mut raw, &hit_mask, size, size, 1, margin);
                    *slot = Some(DeferredHeight { fname: fname.clone(), bit_depth: bd, raw, h_min, h_max });
                    png_files.push((fname.clone(), Vec::new()));
                    map_reports.insert(
                        m.as_str().into(),
                        BakeMapReport {
                            png: Some(fname),
                            bit_depth: bd,
                            channels: 1,
                            color_space: m.color_space().into(),
                            hit_share,
                            coverage_pct: cov_pct,
                            ray_miss_pct: miss_pct,
                            fallback_pct,
                            uv_texels,
                            hit_texels: hit_uv_texels,
                            missed_texels: missed_uv_texels,
                            fallback_texels,
                            gutter_texels_added: added,
                            range: [-max_abs, max_abs],
                            observed_range: Some([h_min, h_max]),
                            midlevel: Some(midlevel),
                            scale: Some(scale_val),
                            bbox_min: None,
                            bbox_max: None,
                            constant: None,
                            factor: None,
                            range_mode: None,
                            tiles: None,
                            seconds: per_map_share + t_m.elapsed().as_secs_f64(),
                        },
                    );
                    continue;
                }
                let mut norm_h = vec![0.5f32; total_px];
                for (i, &h) in hit_mask.iter().enumerate() {
                    if h {
                        norm_h[i] = (midlevel + (height_raw[i] as f64) / scale_val).clamp(0.0, 1.0) as f32;
                    }
                }
                fill_misses(&mut norm_h, &hit_mask, 1, &[0.5]);
                let added = dilate_gutter(&mut norm_h, &hit_mask, size, size, 1, margin);
                let bytes = encode_png_vup(&norm_h, size, size, 1, bd)?;
                png_files.push((fname.clone(), bytes));
                map_reports.insert(
                    m.as_str().into(),
                    BakeMapReport {
                        png: Some(fname),
                        bit_depth: bd,
                        channels: 1,
                        color_space: m.color_space().into(),
                        hit_share,
                        coverage_pct: cov_pct,
                        ray_miss_pct: miss_pct,
                        fallback_pct,
                        uv_texels,
                        hit_texels: hit_uv_texels,
                        missed_texels: missed_uv_texels,
                        fallback_texels,
                        gutter_texels_added: added,
                        range: [-max_abs, max_abs],
                        observed_range: Some([h_min, h_max]),
                        midlevel: Some(midlevel),
                        scale: Some(scale_val),
                        bbox_min: None,
                        bbox_max: None,
                        constant: None,
                        factor: None,
                        range_mode: None,
                        tiles: None,
                        seconds: per_map_share + t_m.elapsed().as_secs_f64(),
                    },
                );
            }
            BakeMap::Color | BakeMap::BaseColor => {
                let mut buf = color_img.clone();
                let mean = mean_of_hits(&buf, &hit_mask, color_ch).unwrap_or([0.5, 0.5, 0.5, 1.0]);
                fill_misses(&mut buf, &hit_mask, color_ch, &mean[..color_ch]);
                let added = dilate_gutter(&mut buf, &hit_mask, size, size, color_ch, margin);
                let bytes = encode_png_vup(&buf, size, size, color_ch, bd)?;
                if params.write_glb && glb_basecolor_png8.is_none() {
                    glb_basecolor_png8 = Some(if bd == 8 {
                        bytes.clone()
                    } else {
                        encode_png_vup(&buf, size, size, color_ch, 8)?
                    });
                }
                png_files.push((fname.clone(), bytes));
                map_reports.insert(
                    m.as_str().into(),
                    BakeMapReport {
                        png: Some(fname),
                        bit_depth: bd,
                        channels: color_ch as u8,
                        color_space: m.color_space().into(),
                        hit_share,
                        coverage_pct: cov_pct,
                        ray_miss_pct: miss_pct,
                        fallback_pct,
                        uv_texels,
                        hit_texels: hit_uv_texels,
                        missed_texels: missed_uv_texels,
                        fallback_texels,
                        gutter_texels_added: added,
                        range: [0.0, 1.0],
                        observed_range: None,
                        midlevel: None,
                        scale: None,
                        bbox_min: None,
                        bbox_max: None,
                        constant: None,
                        factor: None,
                        range_mode: None,
                        tiles: None,
                        seconds: per_map_share + t_m.elapsed().as_secs_f64(),
                    },
                );
            }
            BakeMap::Position => {
                let mut buf = pos_img.clone();
                fill_misses(&mut buf, &hit_mask, 3, &[0.0, 0.0, 0.0]);
                let added = dilate_gutter(&mut buf, &hit_mask, size, size, 3, margin);
                let bytes = encode_png_vup(&buf, size, size, 3, bd)?;
                png_files.push((fname.clone(), bytes));
                map_reports.insert(
                    m.as_str().into(),
                    BakeMapReport {
                        png: Some(fname),
                        bit_depth: bd,
                        channels: 3,
                        color_space: m.color_space().into(),
                        hit_share,
                        coverage_pct: cov_pct,
                        ray_miss_pct: miss_pct,
                        fallback_pct,
                        uv_texels,
                        hit_texels: hit_uv_texels,
                        missed_texels: missed_uv_texels,
                        fallback_texels,
                        gutter_texels_added: added,
                        range: [0.0, 1.0],
                        observed_range: None,
                        midlevel: None,
                        scale: None,
                        bbox_min: Some(high.bbox_min),
                        bbox_max: Some(high.bbox_max),
                        constant: None,
                        factor: None,
                        range_mode: None,
                        tiles: None,
                        seconds: per_map_share + t_m.elapsed().as_secs_f64(),
                    },
                );
            }
            BakeMap::Id => {
                let mut buf = id_img.clone();
                fill_misses(&mut buf, &hit_mask, 3, &[0.0, 0.0, 0.0]);
                let added = dilate_gutter(&mut buf, &hit_mask, size, size, 3, margin);
                let bytes = encode_png_vup(&buf, size, size, 3, bd)?;
                png_files.push((fname.clone(), bytes));
                map_reports.insert(
                    m.as_str().into(),
                    BakeMapReport {
                        png: Some(fname),
                        bit_depth: bd,
                        channels: 3,
                        color_space: m.color_space().into(),
                        hit_share,
                        coverage_pct: cov_pct,
                        ray_miss_pct: miss_pct,
                        fallback_pct,
                        uv_texels,
                        hit_texels: hit_uv_texels,
                        missed_texels: missed_uv_texels,
                        fallback_texels,
                        gutter_texels_added: added,
                        range: [0.0, 1.0],
                        observed_range: None,
                        midlevel: None,
                        scale: None,
                        bbox_min: None,
                        bbox_max: None,
                        constant: None,
                        factor: None,
                        range_mode: None,
                        tiles: None,
                        seconds: per_map_share + t_m.elapsed().as_secs_f64(),
                    },
                );
            }
            BakeMap::Ao => {
                let mut buf = ao_img.clone();
                fill_misses(&mut buf, &hit_mask, 3, &[1.0, 1.0, 1.0]);
                let added = dilate_gutter(&mut buf, &hit_mask, size, size, 3, margin);
                let bytes = encode_png_vup(&buf, size, size, 3, bd)?;
                if params.write_glb && !params.orm {
                    glb_ao_png8 = Some(if bd == 8 { bytes.clone() } else { encode_png_vup(&buf, size, size, 3, 8)? });
                }
                if !params.orm {
                    mat_summary.occlusion_texture = Some(fname.clone());
                }
                png_files.push((fname.clone(), bytes));
                map_reports.insert(
                    m.as_str().into(),
                    BakeMapReport {
                        png: Some(fname),
                        bit_depth: bd,
                        channels: 3,
                        color_space: m.color_space().into(),
                        hit_share,
                        coverage_pct: cov_pct,
                        ray_miss_pct: miss_pct,
                        fallback_pct,
                        uv_texels,
                        hit_texels: hit_uv_texels,
                        missed_texels: missed_uv_texels,
                        fallback_texels,
                        gutter_texels_added: added,
                        range: [0.0, 1.0],
                        observed_range: None,
                        midlevel: None,
                        scale: None,
                        bbox_min: None,
                        bbox_max: None,
                        constant: None,
                        factor: None,
                        range_mode: None,
                        tiles: None,
                        seconds: per_map_share + t_m.elapsed().as_secs_f64(),
                    },
                );
            }
            BakeMap::BentNormal => {
                let mut buf = bent_img.clone();
                fill_misses(&mut buf, &hit_mask, 3, &[0.5, 0.5, 1.0]);
                let added = dilate_gutter(&mut buf, &hit_mask, size, size, 3, margin);
                let bytes = encode_png_vup(&buf, size, size, 3, bd)?;
                png_files.push((fname.clone(), bytes));
                map_reports.insert(
                    m.as_str().into(),
                    BakeMapReport {
                        png: Some(fname),
                        bit_depth: bd,
                        channels: 3,
                        color_space: m.color_space().into(),
                        hit_share,
                        coverage_pct: cov_pct,
                        ray_miss_pct: miss_pct,
                        fallback_pct,
                        uv_texels,
                        hit_texels: hit_uv_texels,
                        missed_texels: missed_uv_texels,
                        fallback_texels,
                        gutter_texels_added: added,
                        range: [-1.0, 1.0],
                        observed_range: None,
                        midlevel: None,
                        scale: None,
                        bbox_min: None,
                        bbox_max: None,
                        constant: None,
                        factor: None,
                        range_mode: None,
                        tiles: None,
                        seconds: per_map_share + t_m.elapsed().as_secs_f64(),
                    },
                );
            }
            BakeMap::Thickness => {
                let max_t = params.thickness_distance.unwrap_or(0.25 * high.bbox_diag);
                let mut buf = thick_img.clone();
                fill_misses(&mut buf, &hit_mask, 1, &[0.0]);
                let added = dilate_gutter(&mut buf, &hit_mask, size, size, 1, margin);
                let bytes = encode_png_vup(&buf, size, size, 1, bd)?;
                png_files.push((fname.clone(), bytes));
                map_reports.insert(
                    m.as_str().into(),
                    BakeMapReport {
                        png: Some(fname),
                        bit_depth: bd,
                        channels: 1,
                        color_space: m.color_space().into(),
                        hit_share,
                        coverage_pct: cov_pct,
                        ray_miss_pct: miss_pct,
                        fallback_pct,
                        uv_texels,
                        hit_texels: hit_uv_texels,
                        missed_texels: missed_uv_texels,
                        fallback_texels,
                        gutter_texels_added: added,
                        range: [0.0, max_t],
                        observed_range: None,
                        midlevel: None,
                        scale: Some(max_t),
                        bbox_min: None,
                        bbox_max: None,
                        constant: None,
                        factor: None,
                        range_mode: None,
                        tiles: None,
                        seconds: per_map_share + t_m.elapsed().as_secs_f64(),
                    },
                );
            }
            BakeMap::Curvature => {
                let mut buf = curv_img.clone();
                fill_misses(&mut buf, &hit_mask, 1, &[0.5]);
                let added = dilate_gutter(&mut buf, &hit_mask, size, size, 1, margin);
                let bytes = encode_png_vup(&buf, size, size, 1, bd)?;
                png_files.push((fname.clone(), bytes));
                map_reports.insert(
                    m.as_str().into(),
                    BakeMapReport {
                        png: Some(fname),
                        bit_depth: bd,
                        channels: 1,
                        color_space: m.color_space().into(),
                        hit_share,
                        coverage_pct: cov_pct,
                        ray_miss_pct: miss_pct,
                        fallback_pct,
                        uv_texels,
                        hit_texels: hit_uv_texels,
                        missed_texels: missed_uv_texels,
                        fallback_texels,
                        gutter_texels_added: added,
                        range: [-1.0, 1.0],
                        observed_range: None,
                        midlevel: Some(0.5),
                        scale: None,
                        bbox_min: None,
                        bbox_max: None,
                        constant: None,
                        factor: None,
                        range_mode: None,
                        tiles: None,
                        seconds: per_map_share + t_m.elapsed().as_secs_f64(),
                    },
                );
            }
            BakeMap::MetalRough => {
                let rng = hit_u8_range(&mr_img, &hit_mask, 3);
                let is_const = rng
                    .as_ref()
                    .is_some_and(|(lo, hi)| (hi[1] - lo[1]).max(hi[2] - lo[2]) <= CONST_LSB);
                if is_const && !params.force_textures && !params.orm {
                    let mean = mean_of_hits(&mr_img, &hit_mask, 3).unwrap_or([1.0, 1.0, 0.0, 1.0]);
                    let met = (quantize_u8(mean[2]) as f32) / 255.0;
                    let rgh = (quantize_u8(mean[1]) as f32) / 255.0;
                    mat_summary.metallic_factor = Some(met);
                    mat_summary.roughness_factor = Some(rgh);
                    map_reports.insert(
                        m.as_str().into(),
                        BakeMapReport {
                            png: None,
                            bit_depth: bd,
                            channels: 3,
                            color_space: m.color_space().into(),
                            hit_share,
                            coverage_pct: cov_pct,
                            ray_miss_pct: miss_pct,
                            fallback_pct,
                            uv_texels,
                            hit_texels: hit_uv_texels,
                            missed_texels: missed_uv_texels,
                            fallback_texels,
                            gutter_texels_added: 0,
                            range: [0.0, 1.0],
                            observed_range: None,
                            midlevel: None,
                            scale: None,
                            bbox_min: None,
                            bbox_max: None,
                            constant: Some(true),
                            factor: Some(json!({
                                "metallic": ((met as f64) * 10000.0).round() / 10000.0,
                                "roughness": ((rgh as f64) * 10000.0).round() / 10000.0,
                            })),
                            range_mode: None,
                            tiles: None,
                            seconds: per_map_share + t_m.elapsed().as_secs_f64(),
                        },
                    );
                } else {
                    let mut buf = mr_img.clone();
                    let mean = mean_of_hits(&buf, &hit_mask, 3).unwrap_or([1.0, 0.5, 0.0, 1.0]);
                    fill_misses(&mut buf, &hit_mask, 3, &mean[..3]);
                    let added = dilate_gutter(&mut buf, &hit_mask, size, size, 3, margin);
                    if let Some(ao_r) = &ao_dilated_r {
                        for i in 0..total_px {
                            buf[i * 3] = ao_r[i];
                        }
                    }
                    let bytes = encode_png_vup(&buf, size, size, 3, bd)?;
                    if params.write_glb {
                        glb_mr_png8 = Some(if bd == 8 { bytes.clone() } else { encode_png_vup(&buf, size, size, 3, 8)? });
                    }
                    mat_summary.metallic_roughness_texture = Some(fname.clone());
                    if params.orm {
                        mat_summary.occlusion_texture = Some(fname.clone());
                    }
                    png_files.push((fname.clone(), bytes));
                    map_reports.insert(
                        m.as_str().into(),
                        BakeMapReport {
                            png: Some(fname),
                            bit_depth: bd,
                            channels: 3,
                            color_space: m.color_space().into(),
                            hit_share,
                            coverage_pct: cov_pct,
                            ray_miss_pct: miss_pct,
                            fallback_pct,
                            uv_texels,
                            hit_texels: hit_uv_texels,
                            missed_texels: missed_uv_texels,
                            fallback_texels,
                            gutter_texels_added: added,
                            range: [0.0, 1.0],
                            observed_range: None,
                            midlevel: None,
                            scale: None,
                            bbox_min: None,
                            bbox_max: None,
                            constant: Some(is_const),
                            factor: None,
                            range_mode: None,
                            tiles: None,
                            seconds: per_map_share + t_m.elapsed().as_secs_f64(),
                        },
                    );
                }
            }
            BakeMap::Emission => {
                let rng = hit_u8_range(&em_img, &hit_mask, 3);
                let is_const = rng.as_ref().is_some_and(|(lo, hi)| {
                    (hi[0] - lo[0]).max(hi[1] - lo[1]).max(hi[2] - lo[2]) <= CONST_LSB
                });
                let is_black = rng
                    .as_ref()
                    .is_none_or(|(_, hi)| hi[0].max(hi[1]).max(hi[2]) <= CONST_LSB);
                if is_const && !params.force_textures {
                    let mean = mean_of_hits(&em_img, &hit_mask, 3).unwrap_or([0.0; 4]);
                    let lin = [
                        srgb_to_linear(mean[0]),
                        srgb_to_linear(mean[1]),
                        srgb_to_linear(mean[2]),
                    ];
                    if !is_black {
                        mat_summary.emissive_factor = Some(lin);
                        mat_summary.emissive_strength = Some(high.emission_scale);
                    }
                    map_reports.insert(
                        m.as_str().into(),
                        BakeMapReport {
                            png: None,
                            bit_depth: bd,
                            channels: 3,
                            color_space: m.color_space().into(),
                            hit_share,
                            coverage_pct: cov_pct,
                            ray_miss_pct: miss_pct,
                            fallback_pct,
                            uv_texels,
                            hit_texels: hit_uv_texels,
                            missed_texels: missed_uv_texels,
                            fallback_texels,
                            gutter_texels_added: 0,
                            range: [0.0, 1.0],
                            observed_range: None,
                            midlevel: None,
                            scale: Some(high.emission_scale as f64),
                            bbox_min: None,
                            bbox_max: None,
                            constant: Some(true),
                            factor: if is_black {
                                None
                            } else {
                                Some(json!([lin[0], lin[1], lin[2]]))
                            },
                            range_mode: None,
                            tiles: None,
                            seconds: per_map_share + t_m.elapsed().as_secs_f64(),
                        },
                    );
                } else {
                    let mut buf = em_img.clone();
                    let mean = mean_of_hits(&buf, &hit_mask, 3).unwrap_or([0.0, 0.0, 0.0, 1.0]);
                    fill_misses(&mut buf, &hit_mask, 3, &mean[..3]);
                    let added = dilate_gutter(&mut buf, &hit_mask, size, size, 3, margin);
                    let bytes = encode_png_vup(&buf, size, size, 3, bd)?;
                    if params.write_glb {
                        glb_em_png8 = Some(if bd == 8 { bytes.clone() } else { encode_png_vup(&buf, size, size, 3, 8)? });
                    }
                    mat_summary.emissive_texture = Some(fname.clone());
                    mat_summary.emissive_strength = Some(high.emission_scale);
                    png_files.push((fname.clone(), bytes));
                    map_reports.insert(
                        m.as_str().into(),
                        BakeMapReport {
                            png: Some(fname),
                            bit_depth: bd,
                            channels: 3,
                            color_space: m.color_space().into(),
                            hit_share,
                            coverage_pct: cov_pct,
                            ray_miss_pct: miss_pct,
                            fallback_pct,
                            uv_texels,
                            hit_texels: hit_uv_texels,
                            missed_texels: missed_uv_texels,
                            fallback_texels,
                            gutter_texels_added: added,
                            range: [0.0, 1.0],
                            observed_range: None,
                            midlevel: None,
                            scale: Some(high.emission_scale as f64),
                            bbox_min: None,
                            bbox_max: None,
                            constant: Some(is_const),
                            factor: None,
                            range_mode: None,
                            tiles: None,
                            seconds: per_map_share + t_m.elapsed().as_secs_f64(),
                        },
                    );
                }
            }
        }
    }

    crate::progress::tick(n_write_maps, n_write_maps);

    let low_baked_glb = if params.write_glb && udim_suffix.is_none() {
        let pack = GlbMaterialPack {
            basecolor_png8: glb_basecolor_png8.as_deref(),
            normal_png8: glb_normal_png8.as_deref(),
            metalrough_png8: glb_mr_png8.as_deref(),
            ao_png8: glb_ao_png8.as_deref(),
            emission_png8: glb_em_png8.as_deref(),
            orm_shared: params.orm && glb_mr_png8.is_some(),
            metallic_factor: mat_summary.metallic_factor,
            roughness_factor: mat_summary.roughness_factor,
            emissive_factor: mat_summary.emissive_factor,
            emissive_strength: mat_summary.emissive_strength,
            alpha_mode: high.any_alpha,
            double_sided,
        };
        Some(encode_low_baked_glb(low, &pack)?)
    } else {
        None
    };

    stage_sec.insert("write".into(), t_write.elapsed().as_secs_f64());
    stage_sec.insert("write.dilate".into(), sec_dilate.get());
    stage_sec.insert("write.encode".into(), sec_encode.get());

    let report = BakeReport {
        schema: "fymesher.bake.report.v1".into(),
        high: None,
        low: None,
        out_dir: None,
        high_faces,
        low_faces,
        size: params.size,
        tile_size: params.tile_size.min(params.size),
        margin_px: margin,
        supersample: params.supersample,
        rays: params.rays,
        normal_y: params.normal_y,
        backend_requested: params.backend,
        backend_used,
        adapter_name,
        high_heap_bytes: high_bytes,
        bvh_heap_bytes: bvh_bytes,
        high_bytes_per_tri: (high_bytes as f64) / (high_faces.max(1) as f64),
        bvh_bytes_per_tri: (bvh_bytes as f64) / (high_faces.max(1) as f64),
        auto_unwrapped_low: low.auto_unwrapped,
        uv_overlap_texels,
        uv_overlap_pct,
        unmatched_texels: uv_texels - filled_uv_texels,
        cage: low.cage_report.clone(),
        maps: map_reports,
        material: mat_summary,
        glb: low_baked_glb.as_ref().map(|_| "low_baked.glb".to_string()),
        udim_tiles: udim_suffix.into_iter().collect(),
        part_match: None,
        warnings: warnings.clone(),
        notes: Vec::new(),
        stage_seconds: stage_sec.clone(),
        seconds: t_total.elapsed().as_secs_f64(),
    };

    Ok(BakeOutput { png_files, low_baked_glb, report })
}

/// `part` of `whole` in percent, 3 decimals (0 when `whole` is 0).
fn pct_of(part: usize, whole: usize) -> f64 {
    (100_000.0 * part as f64 / whole.max(1) as f64).round() / 1000.0
}

/// `(coverage_pct, ray_miss_pct, fallback_pct)` of a map, 3 decimals. The fallback filled a subset of the missed
/// texels, so `fallback_pct` is capped at `ray_miss_pct` (the two round apart: 1 hit in 200000 gave 100 > 99.999).
fn share_pcts(uv_texels: usize, hit_texels: usize, fallback_texels: usize) -> (f64, f64, f64) {
    let hit_share = if uv_texels > 0 { (hit_texels as f64) / (uv_texels as f64) } else { 0.0 };
    let cov_pct = (100.0 * hit_share * 1000.0).round() / 1000.0;
    let miss_pct = ((100.0 - cov_pct).max(0.0) * 1000.0).round() / 1000.0;
    (cov_pct, miss_pct, pct_of(fallback_texels, uv_texels).min(miss_pct))
}

/// FYM-BK7f: the six `stage_seconds` sub-stage keys of one atlas (FYM-BK7). In a `--udim` bake the report carries
/// their sum over every atlas, plus the deferred height encode in `write.encode` ([`add_substage_seconds`]).
pub const SUBSTAGE_KEYS: [&str; 6] =
    ["tiles.raster", "tiles.trace", "tiles.shade", "tiles.blit", "write.dilate", "write.encode"];

/// FYM-BK7f: add one atlas's [`SUBSTAGE_KEYS`] seconds to `acc` (a key the atlas lacks counts 0, so `acc` always
/// holds all six). Other keys are not touched.
fn add_substage_seconds(acc: &mut BTreeMap<String, f64>, atlas: &BTreeMap<String, f64>) {
    for k in SUBSTAGE_KEYS {
        *acc.entry(k.to_string()).or_insert(0.0) += atlas.get(k).copied().unwrap_or(0.0);
    }
}

/// FYM-BK5 (GLM-LF1-3): normalise and encode the deferred `height` of every `--udim` tile with ONE scale for the
/// asset ([`HeightRange::Global`]) or each tile's own ([`HeightRange::Tile`]), and report every tile's scale.
/// FYM-BK7f: returns the elapsed seconds of its PNG encodes (the deferred part of `write.encode`).
fn finish_udim_height(
    out: &mut BakeOutput,
    pngs: &mut [(String, Vec<u8>)],
    deferred: Vec<(u32, DeferredHeight)>,
    params: &BakeParams,
) -> Result<f64> {
    let mut encode_sec = 0.0f64;
    let midlevel = 0.5f64;
    let tile_abs = |d: &DeferredHeight| d.h_min.abs().max(d.h_max.abs()).max(1e-12);
    let global_abs = deferred.iter().map(|(_, d)| tile_abs(d)).fold(1e-12f64, f64::max);
    let g_min = deferred.iter().map(|(_, d)| d.h_min).fold(f64::INFINITY, f64::min);
    let g_max = deferred.iter().map(|(_, d)| d.h_max).fold(f64::NEG_INFINITY, f64::max);
    let size = params.size;
    let mut tiles = BTreeMap::new();
    for (udim, d) in deferred {
        let max_abs = match params.height_range {
            HeightRange::Global => global_abs,
            HeightRange::Tile => tile_abs(&d),
        };
        let scale_val = 2.0 * max_abs;
        let norm_h: Vec<f32> = d.raw.iter().map(|&h| normalise_height(h, midlevel, scale_val)).collect();
        let t_enc = Instant::now();
        let bytes = encode_png_vup(&norm_h, size, size, 1, d.bit_depth)?;
        encode_sec += t_enc.elapsed().as_secs_f64();
        if let Some(slot) = pngs.iter_mut().find(|(n, _)| *n == d.fname) {
            slot.1 = bytes;
        }
        tiles.insert(
            udim.to_string(),
            HeightTileReport { range: [-max_abs, max_abs], observed_range: [d.h_min, d.h_max], midlevel, scale: scale_val },
        );
    }
    if let Some(hm) = out.report.maps.get_mut(BakeMap::Height.as_str()) {
        hm.range = [-global_abs, global_abs];
        hm.observed_range = Some([g_min, g_max]);
        hm.midlevel = Some(midlevel);
        match params.height_range {
            HeightRange::Global => {
                hm.scale = Some(2.0 * global_abs);
                hm.range_mode = Some("global".into());
            }
            HeightRange::Tile => {
                // no single scale decodes every tile: read `tiles.<udim>.scale`
                hm.scale = None;
                hm.range_mode = Some("tile".into());
            }
        }
        hm.tiles = Some(tiles);
    }
    Ok(encode_sec)
}

/// Check that `out_file` does not alias any input path or input sidecar (`.mtl`, external glTF `.bin` / textures).
fn refuse_input_alias(inputs: &[PathBuf], out_file: &Path) -> Result<()> {
    let Ok(out_canon) = std::fs::canonicalize(out_file) else {
        return Ok(());
    };
    for inp in inputs {
        if let Ok(in_canon) = std::fs::canonicalize(inp) {
            if in_canon == out_canon {
                return Err(Error::Invalid(format!(
                    "refusing to overwrite input file '{}'",
                    inp.display()
                )));
            }
        }
    }
    Ok(())
}

/// FYM-BK6: `--high` and `--low` must be two different files (scripts/bake/bake.py refuses the same). Same device + inode
/// (hard links, symlinks, `./x`) or the same canonical path.
pub fn refuse_same_mesh(high_path: &Path, low_path: &Path) -> Result<()> {
    #[cfg(unix)]
    let same_inode = {
        use std::os::unix::fs::MetadataExt;
        match (std::fs::metadata(high_path), std::fs::metadata(low_path)) {
            (Ok(a), Ok(b)) => (a.dev(), a.ino()) == (b.dev(), b.ino()),
            _ => false,
        }
    };
    #[cfg(not(unix))]
    let same_inode = false;
    let same_canon = matches!(
        (std::fs::canonicalize(high_path), std::fs::canonicalize(low_path)),
        (Ok(a), Ok(b)) if a == b
    );
    if same_inode || same_canon {
        return Err(Error::Invalid("--high and --low are the same file".into()));
    }
    Ok(())
}

/// Write a completed [`BakeOutput`] into `out_dir` (refusing symlinks, directory collisions, and input overwrites).
pub fn write_bake_output_dir(out: &mut BakeOutput, out_dir: &Path, input_guards: &[PathBuf]) -> Result<()> {
    if std::fs::symlink_metadata(out_dir).is_ok_and(|md| md.file_type().is_symlink()) {
        return Err(Error::Invalid(format!(
            "cannot write '{}': refusing to follow symlink output directory",
            out_dir.display()
        )));
    }
    if out_dir.exists() && !out_dir.is_dir() {
        return Err(Error::Invalid(format!(
            "cannot write '{}': output path exists and is not a directory",
            out_dir.display()
        )));
    }
    crate::progress::create_dir_all_tracked(out_dir)
        .map_err(|e| Error::Invalid(format!("cannot create directory '{}': {e}", out_dir.display())))?;

    // Pre-check all planned target paths before writing any file
    let mut planned: Vec<PathBuf> = out.png_files.iter().map(|(n, _)| out_dir.join(n)).collect();
    if out.low_baked_glb.is_some() {
        planned.push(out_dir.join("low_baked.glb"));
    }
    planned.push(out_dir.join("bake_report.json"));
    for p in &planned {
        refuse_input_alias(input_guards, p)?;
        if p.is_dir() {
            return Err(Error::Invalid(format!("cannot write '{}': it is a directory", p.display())));
        }
        crate::io::refuse_symlink_output(p)?;
        crate::io::check_output_file("output file", p)?;
    }

    // FYM-FIX222: a narrower (or `--udim`) re-bake does not delete what an earlier one wrote: name those files
    let stale = stale_bake_outputs(out_dir, &planned);
    if !stale.is_empty() {
        out.report.warnings.push(format!(
            "'{}' still holds files of an earlier bake that this run did not write (they do not match the new bake_report.json): {}",
            out_dir.display(),
            stale.join(", ")
        ));
    }
    out.report.out_dir = Some(out_dir.to_string_lossy().into_owned());
    let mut rep_bytes = serde_json::to_vec_pretty(&out.report)?;
    rep_bytes.push(b'\n');
    let mut files: Vec<(PathBuf, &[u8])> =
        out.png_files.iter().map(|(n, b)| (out_dir.join(n), b.as_slice())).collect();
    if let Some(glb_bytes) = &out.low_baked_glb {
        files.push((out_dir.join("low_baked.glb"), glb_bytes));
    }
    files.push((out_dir.join("bake_report.json"), &rep_bytes));
    write_bake_files(&files)
}

/// Files in `out_dir` with a name `bake` writes (`<map>.png`, `<map>.<udim>.png`, `low_baked.glb`) that are not in
/// `planned`, sorted.
fn stale_bake_outputs(out_dir: &Path, planned: &[PathBuf]) -> Vec<String> {
    let maps: Vec<&str> = BakeMap::ALL_NAMES
        .iter()
        .filter_map(|n| BakeMap::parse_one(n).ok())
        .flat_map(|m| [m.png_name(false), m.png_name(true)])
        .filter_map(|n| n.strip_suffix(".png"))
        .collect();
    let is_output = |name: &str| {
        name == "low_baked.glb"
            || name.strip_suffix(".png").is_some_and(|stem| {
                let stem = match stem.rsplit_once('.') {
                    Some((s, t)) if t.len() == 4 && t.bytes().all(|c| c.is_ascii_digit()) => s,
                    _ => stem,
                };
                maps.contains(&stem)
            })
    };
    let Ok(entries) = std::fs::read_dir(out_dir) else { return Vec::new() };
    let mut v: Vec<String> = entries
        .filter_map(|e| e.ok()?.file_name().into_string().ok())
        .filter(|n| is_output(n) && !planned.contains(&out_dir.join(n)))
        .collect();
    v.sort();
    v
}

/// High-level file-to-directory baker used by `fymesher bake`.
pub fn bake_files(high_path: &Path, low_path: &Path, out_dir: &Path, params: &BakeParams) -> Result<BakeReport> {
    params.validate()?;
    if std::fs::symlink_metadata(out_dir).is_ok_and(|md| md.file_type().is_symlink()) {
        return Err(Error::Invalid(format!(
            "cannot write '{}': refusing to follow symlink output directory",
            out_dir.display()
        )));
    }
    if out_dir.exists() && !out_dir.is_dir() {
        return Err(Error::Invalid(format!(
            "cannot write '{}': output path exists and is not a directory",
            out_dir.display()
        )));
    }
    crate::io::check_regular_file("high mesh", high_path)?;
    crate::io::check_regular_file("low mesh", low_path)?;
    refuse_same_mesh(high_path, low_path)?;

    let mut guards = vec![high_path.to_path_buf(), low_path.to_path_buf()];
    guards.extend(crate::attrs::input_sidecars(high_path));
    guards.extend(crate::attrs::input_sidecars(low_path));
    refuse_input_alias(&guards, out_dir)?;

    let t_load = Instant::now();
    let (high_mesh, high_attrs) = load_attrs(high_path)
        .map_err(|e| Error::Invalid(format!("cannot read high mesh '{}': {e}", high_path.display())))?;
    let (low_mesh, low_attrs) = load_attrs(low_path)
        .map_err(|e| Error::Invalid(format!("cannot read low mesh '{}': {e}", low_path.display())))?;
    let part_data = if params.match_by_name {
        let h_stems = parts::extract_face_part_names(high_path, high_mesh.n_faces(), true)?;
        let l_stems = parts::extract_face_part_names(low_path, low_mesh.n_faces(), false)?;
        Some(parts::match_parts_by_name(&h_stems, &l_stems))
    } else {
        None
    };
    let load_sec = t_load.elapsed().as_secs_f64();

    let high_v_up = is_obj_path(high_path);
    let low_v_up = is_obj_path(low_path);
    // FYM-FIX211: what the loader could not carry (missing .mtl, vertex colours, ...) belongs in the report; taken
    // before `high_opt`, which drops a table set that holds notes only
    let high_notes = high_attrs.notes.clone();
    let high_opt = (!high_attrs.is_empty() || high_attrs.gltf_src.is_some() || high_attrs.obj_src.is_some())
        .then_some(high_attrs);
    let low_opt = (!low_attrs.is_empty()).then_some(&low_attrs);
    let glb_note = low_baked_note(low_path, &low_attrs);

    let mut out = bake_in_memory_with_parts(
        high_mesh,
        high_opt,
        high_v_up,
        low_mesh,
        low_opt,
        low_v_up,
        params,
        part_data,
    )?;
    out.report.warnings.extend(high_notes.into_iter().map(|n| format!("high mesh: {n}")));
    out.report.high = Some(high_path.to_string_lossy().into_owned());
    out.report.low = Some(low_path.to_string_lossy().into_owned());
    if out.low_baked_glb.is_some() {
        out.report.notes.extend(glb_note);
    }
    out.report.stage_seconds.insert("load".into(), load_sec);
    out.report.seconds += load_sec;

    write_bake_output_dir(&mut out, out_dir, &guards)?;
    Ok(out.report)
}

/// FYM-FIX329: `low_baked.glb` is one mesh of positions, normals, UV set 0 and the baked material
/// (`output::encode_low_baked_glb`): what else the low file has, as one line (None: nothing).
pub(crate) fn low_baked_note(low: &Path, w: &WedgeAttrs) -> Option<String> {
    let mut extra_uv = false;
    let mut lost = crate::attrs::scan_attribute_names(low, &mut extra_uv);
    lost.retain(|n| !matches!(*n, "UVs" | "normals"));
    if extra_uv || w.uv_extra.iter().any(|t| !t.is_empty()) {
        lost.push("UV sets above 0");
    }
    (!lost.is_empty()).then(|| {
        format!(
            "bake: low_baked.glb holds positions, normals, UV set 0 and the baked material only; not carried from the low mesh: {}",
            lost.join(", ")
        )
    })
}

#[cfg(test)]
mod bk7f_substage_tests {
    use super::*;

    // FYM-BK7f (GPT-BK7r): a `--udim` report carries the SUM of every atlas's six sub-stage seconds (synthetic
    // numbers: no wall clock involved); other keys are left alone and a missing key counts 0.
    #[test]
    fn bk7f_substage_seconds_are_summed_over_atlases() {
        let atlas = |v: f64| -> BTreeMap<String, f64> {
            let mut m: BTreeMap<String, f64> = SUBSTAGE_KEYS.iter().map(|k| (k.to_string(), v)).collect();
            m.insert("tiles".into(), 100.0 * v);
            m
        };
        let mut acc = BTreeMap::new();
        add_substage_seconds(&mut acc, &atlas(0.25));
        add_substage_seconds(&mut acc, &atlas(0.5));
        let mut partial = atlas(1.0);
        partial.remove("write.encode");
        add_substage_seconds(&mut acc, &partial);
        assert_eq!(acc.len(), 6, "only the six sub-stage keys: {acc:?}");
        for k in SUBSTAGE_KEYS {
            let want = if k == "write.encode" { 0.75 } else { 1.75 };
            assert_eq!(acc[k], want, "{k}");
        }
        let mut empty = BTreeMap::new();
        add_substage_seconds(&mut empty, &BTreeMap::new());
        assert!(SUBSTAGE_KEYS.iter().all(|k| empty[*k] == 0.0));
    }
}

/// `true` when `maps[idx]` repeats an earlier entry (programmatic / JSON params are not de-duplicated like
/// [`BakeMap::parse_csv`]); the write stage bakes each map once.
fn is_repeat_map(maps: &[BakeMap], idx: usize) -> bool {
    maps[..idx].contains(&maps[idx])
}

#[cfg(test)]
mod fix347_share_tests {
    use super::*;

    #[test]
    fn fallback_pct_never_exceeds_ray_miss_pct() {
        // 1 hit in 200000 is 0.0005 %: coverage rounds up, and the fallback share must not round past the miss
        let (cov, miss, fallback) = share_pcts(200_000, 1, 199_999);
        assert_eq!((cov, miss), (0.001, 99.999));
        assert!(fallback <= miss, "fallback_pct {fallback} > ray_miss_pct {miss}");
        assert_eq!(share_pcts(4, 1, 2), (25.0, 75.0, 50.0));
    }
}

#[cfg(test)]
mod bakemod19_tests {
    use super::*;

    #[test]
    fn repeated_maps_are_written_once() {
        let maps = [BakeMap::Height, BakeMap::Normal, BakeMap::Height, BakeMap::Normal];
        let repeats: Vec<bool> = (0..maps.len()).map(|i| is_repeat_map(&maps, i)).collect();
        assert_eq!(repeats, vec![false, false, true, true]);
        // Color and BaseColor are distinct maps (color.png / basecolor.png)
        let cb = [BakeMap::Color, BakeMap::BaseColor];
        assert!(!is_repeat_map(&cb, 1));
    }
}
