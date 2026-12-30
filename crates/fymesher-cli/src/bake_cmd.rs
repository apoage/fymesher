//! `fymesher bake` (FYM-BK3): native high-to-low surface baker (CPU authoritative + vendor-neutral `wgpu` GPU stage).

use std::path::PathBuf;

use fymesher_core::attrs::load_attrs;
use fymesher_core::bake::{
    bake_files, probe_residuals, BakeBackend, BakeMap, BakeParams, BitDepth, CageMode, DoubleSided, HeightRange,
    NormalY, ProbeParams,
};
use serde_json::Value;

use super::{finite, invalid, parse_json, peak_rss_mb, pos_f64, seed_u64};

#[derive(clap::Args)]
pub struct BakeArgs {
    /// High-poly source mesh (.obj, .glb, .gltf, .ply).
    #[arg(long)]
    pub high: PathBuf,
    /// Low-poly target mesh carrying UVs (.obj, .glb, .gltf, .ply).
    #[arg(long)]
    pub low: PathBuf,
    /// Output directory for baked PNG maps, low_baked.glb, and bake_report.json (required unless --probe-only).
    #[arg(short = 'o', long = "out", alias = "output", required_unless_present = "probe_only")]
    pub out: Option<PathBuf>,
    /// Comma-separated maps to bake: normal,height,color,basecolor,position,id,ao,bent_normal,thickness,curvature,metalrough,emission.
    #[arg(long, default_value = "normal,height,color")]
    pub maps: String,
    /// Map resolution in texels (16..=16384).
    #[arg(long, default_value_t = 1024, value_parser = clap::value_parser!(u32).range(16..=16384))]
    pub size: u32,
    /// Tile edge in texels for bounded-memory tiled baking (32..=4096).
    #[arg(long, default_value_t = 512, value_parser = clap::value_parser!(u32).range(32..=4096))]
    pub tile_size: u32,
    /// 8-neighbour gutter dilation width in texels (0..=256; default 16 at --size >= 1024 = mip-4 safe, else 8 = mip-3 safe).
    #[arg(long, alias = "margin", value_parser = clap::value_parser!(u32).range(0..=256))]
    pub margin_px: Option<u32>,
    /// Supersampling grid edge per texel: 1 (1x1), 2 (2x2 RGSS), or 4 (4x4).
    #[arg(long, default_value_t = 2, value_parser = parse_supersample)]
    pub supersample: u32,
    /// Hemisphere rays per subsample for ao, bent_normal, and thickness (1..=1024).
    #[arg(long, default_value_t = 64, value_parser = clap::value_parser!(u32).range(1..=1024))]
    pub rays: u32,
    /// Deterministic PRNG seed for stratified hemisphere rays.
    #[arg(long, default_value_t = 42, value_parser = seed_u64, allow_hyphen_values = true)]
    pub seed: u64,
    /// Tangent-space normal green-channel convention: opengl (+Y) or directx (-Y).
    #[arg(long, default_value = "opengl", value_parser = ["opengl", "directx"])]
    pub normal_y: String,
    /// Output PNG bit depth: auto (16-bit height/position, 8-bit others), 8, or 16.
    #[arg(long, alias = "bits", default_value = "auto", value_parser = ["auto", "8", "16"])]
    pub bit_depth: String,
    /// Cage offset mode: auto (2% of high bbox diagonal, default), survey (per-vertex BVH signed-distance survey), or a distance >= 0.
    #[arg(long, default_value = "auto")]
    pub cage: String,
    /// Maximum cage / correspondence ray / closest-point fallback distance in mesh units (> 0).
    #[arg(long, value_parser = pos_f64, allow_hyphen_values = true)]
    pub max_distance: Option<f64>,
    /// Maximum occlusion ray distance for ao and bent_normal in mesh units (> 0; default 10% of high bbox diagonal).
    #[arg(long, value_parser = pos_f64, allow_hyphen_values = true)]
    pub ao_distance: Option<f64>,
    /// Maximum inward cone distance for thickness in mesh units (> 0; default 25% of high bbox diagonal).
    #[arg(long, value_parser = pos_f64, allow_hyphen_values = true)]
    pub thickness_distance: Option<f64>,
    /// Minimum dot(n_high, n_low) accepted for correspondence hits (-1..=1; rejects opposing thin inner walls).
    #[arg(long, default_value_t = -0.25, value_parser = finite(), allow_hyphen_values = true)]
    pub backface_cos: f64,
    /// Disable oriented closest-point fallback when cage rays miss.
    #[arg(long)]
    pub no_closest_fallback: bool,
    /// Automatically UV-unwrap the low mesh (`fymesher uv`) only when it has no UV layer; to replace existing or tiled UVs outside [0, 1], run `fymesher uv` on the low mesh first.
    #[arg(long)]
    pub auto_unwrap: bool,
    /// Pack R = AO, G = Roughness, B = Metallic into orm.png (requires ao and metalrough in --maps).
    #[arg(long)]
    pub orm: bool,
    /// Write metallicRoughness.png and emission.png even when hit texels are constant (<= 1 8-bit step).
    #[arg(long)]
    pub force_textures: bool,
    /// doubleSided of the low_baked.glb material: auto (default: single-sided only when every high material is single-sided), on (always double-sided) or off (always single-sided).
    #[arg(long, value_parser = ["auto", "on", "off"])]
    pub double_sided: Option<String>,
    /// Skip writing low_baked.glb alongside the baked PNG maps.
    #[arg(long)]
    pub no_glb: bool,
    /// Match `_low` / `_high` (and `-low` / `-high`, `.001`) part names between --low and --high to prevent cross-part bleed.
    #[arg(long)]
    pub match_by_name: bool,
    /// Bake occupied UDIM tiles (1001..1100) into `<map>.<UDIM>.png`.
    #[arg(long)]
    pub udim: bool,
    /// --udim height normalisation: global (one scale for every tile, default) or tile (each tile its own scale; read maps.height.tiles in bake_report.json).
    #[arg(long, value_parser = ["global", "tile"])]
    pub height_range: Option<String>,
    /// Run fast in-process per-face residual probe only (no UVs required on --low, no PNG images written).
    #[arg(long)]
    pub probe_only: bool,
    /// Ray execution backend: auto, cpu (authoritative), or gpu (WebGPU compute with automatic 1-line CPU fallback).
    #[arg(long, default_value = "auto", value_parser = ["auto", "cpu", "gpu"])]
    pub backend: String,
    /// Optional BakeParams JSON object. A flag overrides the matching JSON field only when it differs from its default (maps, size, tile-size, supersample, rays, seed, normal-y, bit-depth, cage, backface-cos, backend) or has no default (margin-px, max-distance, ao-distance, thickness-distance, height-range, double-sided); passing a default value keeps the JSON value. Switch flags (--no-closest-fallback, --auto-unwrap, --orm, --force-textures, --no-glb, ...) only apply when given.
    #[arg(long)]
    pub params: Option<String>,
    /// Accept a low_baked.glb that breaks the WATERTIGHT RULE (closed --low, open output): exit 0 instead of 3 (the
    /// `watertight_check` fields still say so). The baker never changes the mesh; this guards the GLB writer.
    #[arg(long)]
    pub allow_open: bool,
}

fn parse_supersample(s: &str) -> Result<u32, String> {
    match s.trim().parse::<u32>() {
        Ok(n @ (1 | 2 | 4)) => Ok(n),
        _ => Err(format!("'{s}' must be 1, 2, or 4")),
    }
}

pub fn run(a: BakeArgs) -> fymesher_core::Result<Value> {
    let mut p: BakeParams = match &a.params {
        Some(raw) => parse_json("--params", raw)?,
        None => BakeParams::default(),
    };
    let has_params = a.params.is_some();
    if !has_params || a.maps != "normal,height,color" {
        p.maps = BakeMap::parse_csv(&a.maps)?;
    }
    if !has_params || a.size != 1024 {
        p.size = a.size;
    }
    if !has_params || a.tile_size != 512 {
        p.tile_size = a.tile_size;
    }
    if let Some(m) = a.margin_px {
        p.margin_px = Some(m);
    }
    if !has_params || a.supersample != 2 {
        p.supersample = a.supersample;
    }
    if !has_params || a.rays != 64 {
        p.rays = a.rays;
    }
    if !has_params || a.seed != 42 {
        p.seed = a.seed;
    }
    if !has_params || a.normal_y != "opengl" {
        p.normal_y = match a.normal_y.as_str() {
            "directx" => NormalY::DirectX,
            _ => NormalY::OpenGl,
        };
    }
    if !has_params || a.bit_depth != "auto" {
        p.bit_depth = match a.bit_depth.as_str() {
            "8" => BitDepth::Bits8,
            "16" => BitDepth::Bits16,
            _ => BitDepth::Auto,
        };
    }
    if !has_params || a.cage != "auto" {
        p.cage = CageMode::parse_str(&a.cage)?;
    }
    if let Some(d) = a.max_distance {
        p.max_distance = Some(d);
    }
    if let Some(d) = a.ao_distance {
        p.ao_distance = Some(d);
    }
    if let Some(d) = a.thickness_distance {
        p.thickness_distance = Some(d);
    }
    if !(-1.0..=1.0).contains(&a.backface_cos) {
        return Err(invalid(format!(
            "--backface-cos must be in -1..=1, got {}",
            a.backface_cos
        )));
    }
    if !has_params || (a.backface_cos - (-0.25)).abs() > 1e-12 {
        p.backface_cos = a.backface_cos;
    }
    if a.no_closest_fallback {
        p.closest_fallback = false;
    }
    if a.auto_unwrap {
        p.auto_unwrap = true;
    }
    if a.orm {
        p.orm = true;
    }
    if a.force_textures {
        p.force_textures = true;
    }
    if let Some(ds) = &a.double_sided {
        p.double_sided = match ds.as_str() {
            "on" => DoubleSided::On,
            "off" => DoubleSided::Off,
            _ => DoubleSided::Auto,
        };
    }
    if a.no_glb {
        p.write_glb = false;
    }
    if a.match_by_name {
        p.match_by_name = true;
    }
    if a.udim {
        p.udim = true;
    }
    if let Some(hr) = &a.height_range {
        p.height_range = if hr == "tile" { HeightRange::Tile } else { HeightRange::Global };
    }
    if !has_params || a.backend != "auto" {
        p.backend = match a.backend.as_str() {
            "cpu" => BakeBackend::Cpu,
            "gpu" => BakeBackend::Gpu,
            _ => BakeBackend::Auto,
        };
    }
    p.validate()?;

    if a.probe_only {
        fymesher_core::io::check_regular_file("high mesh", &a.high)?;
        fymesher_core::io::check_regular_file("low mesh", &a.low)?;
        fymesher_core::bake::refuse_same_mesh(&a.high, &a.low)?;
        let (high_mesh, high_attrs) = load_attrs(&a.high).map_err(|e| {
            invalid(format!("cannot read high mesh '{}': {e}", a.high.display()))
        })?;
        let low_mesh = fymesher_core::io::load(&a.low).map_err(|e| {
            invalid(format!("cannot read low mesh '{}': {e}", a.low.display()))
        })?;
        let high_v_up = a
            .high
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("obj"));
        let high_opt = (!high_attrs.is_empty()
            || high_attrs.gltf_src.is_some()
            || high_attrs.obj_src.is_some())
        .then_some(high_attrs);
        fymesher_core::progress::stage("bake.probe");
        let rep = probe_residuals(
            high_mesh,
            high_opt,
            high_v_up,
            &low_mesh,
            &ProbeParams {
                backface_cos: p.backface_cos,
                max_distance: p.max_distance,
                ..ProbeParams::default()
            },
        )?;
        let mut val = serde_json::to_value(&rep)?;
        if let Some(obj) = val.as_object_mut() {
            obj.insert("schema".into(), serde_json::json!("fymesher.bake.probe.v1"));
            obj.insert("peak_rss_mb".into(), serde_json::json!(peak_rss_mb()));
        }
        return Ok(val);
    }

    let out_dir = a
        .out
        .as_ref()
        .ok_or_else(|| invalid("bake: -o/--out is required unless --probe-only is set".into()))?;
    let rep = bake_files(&a.high, &a.low, out_dir, &p)?;
    if rep.unmatched_texels > 0 {
        eprintln!("fymesher bake: {} covered UV texels had no usable hit; filled as misses", rep.unmatched_texels);
    }
    for w in &rep.warnings {
        eprintln!("fymesher bake: warning: {w}");
    }
    for n in &rep.notes {
        eprintln!("note: {n}");
    }
    let mut val = serde_json::to_value(&rep)?;
    if let Some(obj) = val.as_object_mut() {
        obj.insert("peak_rss_mb".into(), serde_json::json!(peak_rss_mb()));
    }
    // FYM-BK3v (FYM-F1 writer table): low_baked.glb is a mesh output, so it gets the WATERTIGHT RULE post-condition
    // (input = the --low mesh as loaded, output = the GLB as written, both position-welded by topo_summary).
    // FYM-FIX36: check the GLB THIS bake emitted (`rep.glb`, set by core only when it wrote one), never a file that
    // merely exists in a reused -o directory: a `--udim` bake writes no GLB, so a stale low_baked.glb from an earlier
    // run must not be read back (false exit 3 or readback error).
    if let Some(glb_name) = rep.glb.as_deref().filter(|_| p.write_glb) {
        let glb = out_dir.join(glb_name);
        let low_in = fymesher_core::io::load(&a.low)
            .map_err(|e| invalid(format!("cannot read low mesh '{}': {e}", a.low.display())))?;
        let out_m = fymesher_core::io::load(&glb)
            .map_err(|e| invalid(format!("cannot read back '{}': {e}", glb.display())))?;
        let wi = fymesher_core::watertight::topo_summary(&low_in);
        crate::watertight_post(&mut val, &fymesher_core::watertight::watertight_check(&wi, &out_m, false), a.allow_open);
    }
    Ok(val)
}
