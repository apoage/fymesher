//! `fymesher uv` (FYM-UV1): automatic UV unwrap into one UV set (FYM-FIX326: never over a set 0 that a material samples,
//! unless asked); positions, triangles, the other UV sets, normals,
//! colours and materials pass through (the attribute loader / writer of `run --attributes`).

use super::{invalid, parse_json, peak_rss_mb, ps, refuse_overwrite};
use fymesher_core::uv::{unwrap, write_set, UvParams, VConvention};
use serde_json::json;
use std::path::PathBuf;

#[derive(clap::Args)]
pub struct UvArgs {
    /// Input mesh (.obj, .glb, .gltf, .ply).
    pub input: PathBuf,
    /// Output mesh (.obj / .glb); one UV set of it holds the new UVs (see --set).
    #[arg(short, long)]
    pub output: PathBuf,
    /// Target UV set: 0 = TEXCOORD_0 / OBJ vt (replaced), 1 = TEXCOORD_1 (set 0 kept untouched; .glb only). Default: 0,
    /// except when a material samples a texture through set 0 and the output is .glb: then the first set that does not
    /// exist yet, so set 0 and the textures stay valid. An OBJ file holds one UV set: there set 0 is replaced.
    #[arg(long, value_parser = clap::value_parser!(u32).range(0..=1))]
    pub set: Option<u32>,
    /// Atlas side in texels (16..=16384).
    #[arg(long, default_value_t = 1024, value_parser = clap::value_parser!(u32).range(16..=16384))]
    pub texture_size: u32,
    /// Gap between charts in texels (0..=64).
    #[arg(long, default_value_t = 4, value_parser = clap::value_parser!(u32).range(0..=64))]
    pub margin_px: u32,
    /// Split a chart whose Sander L2 stretch exceeds this (>= 1).
    #[arg(long, default_value_t = 1.10, value_parser = stretch, allow_hyphen_values = true)]
    pub max_stretch: f64,
    /// Split a chart whose worst-triangle stretch (Sander Linf) exceeds this, and refuse merges above it (>= 1; 0 =
    /// off; default: the --params value, else the built-in default).
    #[arg(long, value_parser = stretch_or_off, allow_hyphen_values = true)]
    pub max_stretch_linf: Option<f64>,
    /// Soft cap on the chart count: past it, neighbouring charts merge up to --max-stretch (0 = off).
    #[arg(long, default_value_t = 0)]
    pub max_charts: usize,
    /// All unwrapper parameters as JSON (UvParams: merge_stretch, arap_iters, merge_passes, seg{...}); the flags above
    /// override their fields.
    #[arg(long)]
    pub params: Option<String>,
    /// Developable charts first (FYM-UV4): regions bounded by feature edges whose inside is flat in the Gaussian
    /// sense (planes, cylinders, cones) are unrolled exactly (stretch 1; tubes cut along one ruling); the rest as
    /// before. Opt-in.
    #[arg(long)]
    pub developable: bool,
    /// On quad or quad-dominant inputs (FYM-UV4): charts follow the edge loops (motorcycle-graph patches) and every
    /// loop is a straight, axis-aligned line in UV; texel density by 3D edge length. Opt-in.
    #[arg(long)]
    pub quad_loops: bool,
    /// Turn every chart (quarter turns, axes stay snapped to 0 / 90 degrees) so the world up axis points to +V, and
    /// pack without turning charts (FYM-UV4). Opt-in.
    #[arg(long)]
    pub upright: bool,
    /// World up axis for --upright: x, y, z, -x, -y or -z (default: the --params value, else y).
    #[arg(long, value_parser = axis, allow_hyphen_values = true)]
    pub up_axis: Option<[f64; 3]>,
    /// Stack mirror-symmetric halves on the same UV region (FYM-UV4). BREAKS UNIQUE BAKING: a bake writes both halves
    /// into the same texels, and the mirrored copies are wound the other way in UV. Opt-in.
    #[arg(long)]
    pub stack_symmetric: bool,
    /// Proper wrap (FYM-UV6): few large islands; regions bounded by closed crease loops are cut only where the
    /// stretch bound (wrap.max_stretch, wrap.max_stretch_linf in --params) demands it, seams routed through hidden
    /// and creased edges; what cannot be wrapped goes through the default charts. Opt-in.
    #[arg(long)]
    pub wrap: bool,
    /// With a .glb output: keep external image file URIs of the input as relative links instead of embedding them
    /// into the GLB (default: embed; refused when the link would need '..').
    #[arg(long)]
    pub link_images: bool,
    /// Exit 0 even when a closed input would give an open output (`uv` moves no positions, so this does not happen;
    /// the flag exists for the same post-condition every mesh-writing command has).
    #[arg(long)]
    pub allow_open: bool,
}

fn stretch(s: &str) -> Result<f64, String> {
    match s.parse::<f64>() {
        Ok(x) if x.is_finite() && x >= 1.0 => Ok(x),
        Ok(_) => Err(format!("'{s}' must be a finite number >= 1")),
        Err(_) => Err(format!("'{s}' is not a number")),
    }
}

fn axis(s: &str) -> Result<[f64; 3], String> {
    let (sg, a) = match s.strip_prefix('-') {
        Some(r) => (-1.0, r),
        None => (1.0, s.strip_prefix('+').unwrap_or(s)),
    };
    match a.to_ascii_lowercase().as_str() {
        "x" => Ok([sg, 0.0, 0.0]),
        "y" => Ok([0.0, sg, 0.0]),
        "z" => Ok([0.0, 0.0, sg]),
        _ => Err(format!("'{s}' is not an axis (x, y, z, -x, -y, -z)")),
    }
}

fn stretch_or_off(s: &str) -> Result<f64, String> {
    if s.parse::<f64>() == Ok(0.0) {
        return Ok(0.0);
    }
    stretch(s)
}

/// FYM-FIX307: what of the input's scene the one flattened output mesh does not hold, as one line (None: nothing).
/// A carried skin (GLB output) keeps the input's nodes and the animations it could copy; cameras are never carried.
pub(crate) fn dropped_scene(who: &str, input: &std::path::Path, w: &fymesher_core::attrs::WedgeAttrs, ext: &str) -> Option<String> {
    let c = fymesher_core::attrs::input_scene_counts(input);
    let skin = w.skin_src.as_ref().filter(|_| ext == "glb" && !w.skin.is_empty());
    let animations = c.animations.saturating_sub(skin.map_or(0, |s| s.animations.len()));
    let nodes = if skin.is_some() { 0 } else { c.nodes.saturating_sub(1) };
    let parts: Vec<String> = [(animations, "animation"), (c.cameras, "camera"), (nodes, "other node")]
        .iter()
        .filter(|(n, _)| *n > 0)
        .map(|(n, what)| format!("{n} {what}{}", if *n == 1 { "" } else { "s" }))
        .collect();
    (!parts.is_empty()).then(|| format!("{who}: dropped from the input (the output holds one flattened mesh): {}", parts.join(", ")))
}

/// `s` as one shell word.
fn shell_word(s: &str) -> String {
    if !s.is_empty() && s.chars().all(|c| c.is_alphanumeric() || "/._-+=,".contains(c)) {
        s.into()
    } else {
        format!("'{}'", s.replace('\'', "'\\''"))
    }
}

/// FYM-FIX328: the unwrap flags the user set to something else than the default, for the re-bake command (each with a
/// leading space).
fn unwrap_flags(a: &UvArgs) -> String {
    let mut f = String::new();
    if a.texture_size != 1024 {
        f += &format!(" --texture-size {}", a.texture_size);
    }
    if a.margin_px != 4 {
        f += &format!(" --margin-px {}", a.margin_px);
    }
    if a.max_stretch != 1.10 {
        f += &format!(" --max-stretch {}", a.max_stretch);
    }
    if let Some(l) = a.max_stretch_linf {
        f += &format!(" --max-stretch-linf {l}");
    }
    if a.max_charts != 0 {
        f += &format!(" --max-charts {}", a.max_charts);
    }
    if let Some(p) = &a.params {
        f += &format!(" --params {}", shell_word(p));
    }
    let switches = [
        (a.developable, "--developable"),
        (a.quad_loops, "--quad-loops"),
        (a.upright, "--upright"),
        (a.stack_symmetric, "--stack-symmetric"),
        (a.wrap, "--wrap"),
    ];
    for (_, name) in switches.iter().filter(|(on, _)| *on) {
        f += &format!(" {name}");
    }
    if let Some(up) = a.up_axis {
        if let Some((k, v)) = up.iter().enumerate().find(|(_, v)| **v != 0.0) {
            f += &format!(" --up-axis {}{}", if *v < 0.0 { "-" } else { "" }, ["x", "y", "z"][k]);
        }
    }
    f
}

/// FYM-FIX307 / FIX326: what happened to a set 0 that textures depend on (None: nothing to say).
fn set_note(a: &UvArgs, w: &fymesher_core::attrs::WedgeAttrs, ext: &str, set: usize, sampled: bool, diag: f64) -> Option<String> {
    let had_uv0 = !w.uv0.is_empty();
    if set != 0 {
        // chosen by the command, not by --set: say where the UVs went and how to move the textures there
        let input = shell_word(&ps(&a.input));
        // FYM-FIX326: low and high are the same surface; the auto cage (2 % of the diagonal) measured 6 .. 8 dB worse.
        // FYM-FIX328: a mesh of zero diagonal has no such cage: none is printed (never `--cage 0.0`)
        let cage = if diag > 0.0 { format!(" --cage {:.1e}", 1e-4 * diag) } else { String::new() };
        return (a.set.is_none()).then(|| {
            format!(
                "uv: new UVs written to set {set}; set 0 kept because materials use it; to move the textures onto the new UVs \
                 (a re-bake, same unwrap flags): fymesher uv {input} -o relaid.glb --set 0{} && fymesher bake --high {input} \
                 --low relaid.glb -o baked --maps basecolor,normal,metalrough,emission{cage} --size {} (the source textures' size or larger)",
                unwrap_flags(a),
                a.texture_size
            )
        });
    }
    if had_uv0 && fymesher_core::attrs::written_material_samples_uv0(w, ext) {
        let remedy = if ext == "obj" {
            "an OBJ file has one UV layer, so there is no free set: write .glb to keep set 0"
        } else {
            // FYM-FIX328: not `--set 1`, which would replace an existing set 1
            "omit --set to keep set 0 (the new UVs then go to a free set)"
        };
        return Some(format!(
            "uv: UV set 0 replaced, but the written materials still sample their old textures through it: {remedy}, or \
             re-bake the textures onto the new UVs"
        ));
    }
    (sampled && ext == "obj").then(|| {
        "uv: UV set 0 replaced because an OBJ file has one UV layer; the input's textures are not carried into this OBJ: \
         write .glb to keep set 0 and the textures"
            .into()
    })
}

/// FYM-FIX307: below this share of the atlas the result is reported as unusable.
const LOW_UTILISATION: f64 = 0.2;

pub fn run(a: UvArgs) -> fymesher_core::Result<serde_json::Value> {
    let t0 = std::time::Instant::now();
    let mut p: UvParams = match &a.params {
        Some(s) => parse_json("--params", s)?,
        None => UvParams::default(),
    };
    p.texture_size = a.texture_size;
    p.margin_px = a.margin_px;
    p.max_stretch = a.max_stretch;
    p.max_charts = a.max_charts;
    if let Some(l) = a.max_stretch_linf {
        p.max_stretch_linf = l;
    }
    // FYM-UV4 switches: only switch on (the --params value holds when absent)
    p.dev.on |= a.developable;
    p.quad.on |= a.quad_loops;
    p.orient.upright |= a.upright;
    p.stack.symmetric |= a.stack_symmetric;
    p.wrap.on |= a.wrap;
    if let Some(u) = a.up_axis {
        p.orient.up = u;
    }
    p.validate()?;
    let ext = a.output.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
    if !matches!(ext.as_str(), "obj" | "glb") {
        return Err(fymesher_core::Error::Format(format!("{ext} (writers: .obj, .glb)")));
    }
    if a.set == Some(1) && ext == "obj" {
        return Err(invalid("--set 1 needs a .glb output (an OBJ file holds one UV set)".into()));
    }
    if let Some(d) = a.output.parent() {
        if !d.as_os_str().is_empty() && !d.is_dir() {
            return Err(invalid(format!("output directory '{}' does not exist (create it first)", d.display())));
        }
    }
    let sidecars = fymesher_core::attrs::input_sidecars(&a.input);
    let ins: Vec<&std::path::Path> = std::iter::once(a.input.as_path()).chain(sidecars.iter().map(PathBuf::as_path)).collect();
    refuse_overwrite(&ins, &a.output)?;
    if ext == "obj" {
        refuse_overwrite(&ins, &a.output.with_extension("mtl"))?;
    }
    fymesher_core::io::check_output_file("output file", &a.output)?;
    fymesher_core::io::refuse_symlink_output(&a.output)?;
    if ext == "obj" {
        fymesher_core::io::refuse_symlink_output(&a.output.with_extension("mtl"))?;
    }
    fymesher_core::io::check_regular_file("input file", &a.input)?;
    let (m, mut w) = fymesher_core::attrs::load_attrs(&a.input).map_err(|e| invalid(format!("cannot read '{}': {e}", a.input.display())))?;
    fymesher_core::io::validate(&m).map_err(|e| invalid(format!("'{}': {e}", a.input.display())))?;
    let load_notes = super::say_load_notes();
    let t_load = t0.elapsed().as_secs_f64();
    let had_uv0 = !w.uv0.is_empty();
    // FYM-FIX326: a set 0 that a material samples is replaced only when asked (or when the format holds one set)
    let sampled = had_uv0 && fymesher_core::attrs::input_material_samples_uv0(&w, &ext);
    let set = match a.set {
        Some(s) => s as usize,
        None if sampled && ext == "glb" => fymesher_core::attrs::free_uv_set(&w).ok_or_else(|| {
            invalid("uv: materials sample set 0 and there is no free UV set: --set 0 replaces set 0 (the textures then need a re-bake)".into())
        })?,
        None => 0,
    };
    let wt_in = fymesher_core::watertight::topo_summary(&m);
    let t1 = std::time::Instant::now();
    let o = unwrap(&m, &p)?;
    let t_unwrap = t1.elapsed().as_secs_f64();
    write_set(&mut w, &o.uv, set, VConvention::for_path(&a.output))?;
    // FYM-FIX326: a kept set 0 of an OBJ / PLY input is V up; a GLB is V down
    let in_ext = a.input.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
    if set != 0 && sampled && ext == "glb" && matches!(in_ext.as_str(), "obj" | "ply") {
        w.uv0.iter_mut().for_each(|q| q[1] = 1.0 - q[1]);
    }
    let opts = fymesher_core::attrs::SaveOptions { embed_images: !a.link_images };
    let mut notes = load_notes;
    notes.extend(w.notes.clone());
    // FYM-FIX329: every note of the report is on stderr too; the ones printed as they arise are kept apart
    let mut said: Vec<String> = notes.clone();
    for n in &w.notes {
        eprintln!("note: {n}");
    }
    // FYM-FIX307: say what the output will break or lose, before anything is written
    let (lo, hi) = m.bbox();
    let diag = (0..3).map(|i| (hi[i] - lo[i]).powi(2)).sum::<f64>().sqrt();
    if let Some(n) = set_note(&a, &w, &ext, set, sampled, diag) {
        eprintln!("note: {n}");
        said.push(n.clone());
        notes.push(n);
    }
    if let Some(n) = dropped_scene("uv", &a.input, &w, &ext) {
        eprintln!("note: {n}");
        said.push(n.clone());
        notes.push(n);
    }
    let low_utilisation = m.n_faces() > 0 && o.report.utilisation < LOW_UTILISATION;
    if low_utilisation {
        let n = format!(
            "uv: only {:.1} % of the atlas is used ({} charts): raise --texture-size or lower --margin-px",
            100.0 * o.report.utilisation,
            o.report.charts
        );
        eprintln!("warning: {n}");
        said.push(n.clone());
        notes.push(n);
    }
    fymesher_core::progress::stage("write");
    for n in fymesher_core::attrs::save_attrs_with(&a.output, &m, Some(&w), &opts)? {
        if !notes.contains(&n) {
            notes.push(n);
        }
    }
    if ext == "obj" {
        notes.extend(fymesher_core::attrs::obj_material_renames(&w));
        if !w.color0.is_empty() {
            notes.push("obj: color0 dropped on OBJ write (Wavefront OBJ has no standard per-corner colour table)".into());
        }
        if w.uv_extra.iter().any(|t| !t.is_empty()) {
            notes.push("obj: UV sets above 0 dropped on OBJ write (an OBJ file holds one UV set)".into());
        }
    }
    for n in notes.iter().filter(|n| !said.contains(n)) {
        eprintln!("note: {n}");
    }
    let mut j = json!({
        "input": ps(&a.input),
        "output": ps(&a.output),
        "set": set,
        "replaced_uv0": set == 0 && had_uv0,
        "faces": m.n_faces(),
        "verts": m.n_verts(),
        "params": p,
        "report": o.report,
        "low_utilisation": low_utilisation,
        "load_seconds": t_load,
        "unwrap_seconds": t_unwrap,
        "stage_seconds": o.seconds,
        "seconds": t0.elapsed().as_secs_f64(),
        "peak_rss_mb": peak_rss_mb(),
        "notes": notes,
    });
    // FYM-WT1: the post-condition of every mesh-writing command (positions are untouched: closed in -> closed out)
    super::watertight_post(&mut j, &fymesher_core::watertight::watertight_check(&wt_in, &m, false), a.allow_open);
    Ok(j)
}

#[cfg(test)]
mod fix328_tests {
    use super::*;
    use clap::Parser;

    #[derive(Parser)]
    struct Cli {
        #[command(flatten)]
        uv: UvArgs,
    }

    /// A mesh of zero diagonal is refused by the unwrapper, so the note is tested directly: it prints no cage at all,
    /// and never `--cage 0.0`.
    #[test]
    fn fix328_a_zero_diagonal_gets_no_cage() {
        let a = Cli::parse_from(["x", "in.glb", "-o", "o.glb"]).uv;
        let w = fymesher_core::attrs::WedgeAttrs::default();
        let note = |diag: f64| set_note(&a, &w, "glb", 1, true, diag).unwrap();
        assert!(!note(0.0).contains("--cage"), "{}", note(0.0));
        assert!(note(2.0).contains("--maps basecolor,normal,metalrough,emission --cage 2.0e-4 --size 1024"), "{}", note(2.0));
    }
}
