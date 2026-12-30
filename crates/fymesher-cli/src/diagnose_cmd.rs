//! `fymesher diagnose` (FYM-DG1): read-only defect report (docs/API.md "fymesher diagnose"; schema
//! docs/schemas/diagnose.schema.json). The input is only read; `--json` / `--mark` are the only files written.

use super::{check_output_dir_of, finite, invalid, peak_rss_mb, ps, refuse_overwrite, reg, same_path};
use fymesher_core::diagnose::{self, DiagParams};
use serde_json::json;
use std::path::PathBuf;

fn share(s: &str) -> Result<f64, String> {
    match s.trim().parse::<f64>() {
        Ok(x) if x.is_finite() && (0.0..=1.0).contains(&x) => Ok(x),
        Ok(_) => Err(format!("'{s}' must be a finite number in 0..=1")),
        Err(_) => Err(format!("'{s}' is not a number")),
    }
}

fn list_len(s: &str) -> Result<usize, String> {
    match s.trim().parse::<i64>() {
        Ok(n) if (0..=1_000_000).contains(&n) => Ok(n as usize),
        Ok(_) => Err(format!("'{s}' must be an integer in 0..=1000000")),
        Err(_) => Err(format!("'{s}' is not an integer")),
    }
}

fn mark_cap(s: &str) -> Result<usize, String> {
    match s.trim().parse::<i64>() {
        Ok(n) if (1..=50_000_000).contains(&n) => Ok(n as usize),
        Ok(_) => Err(format!("'{s}' must be an integer in 1..=50000000")),
        Err(_) => Err(format!("'{s}' is not an integer")),
    }
}

#[derive(clap::Args)]
pub struct DiagnoseArgs {
    /// Input mesh (.obj, .glb, .gltf, .ply); only read, never written.
    pub input: PathBuf,
    /// Also write the JSON report to this file (stdout always gets it).
    #[arg(long)]
    pub json: Option<PathBuf>,
    /// Write a .glb of only the defect neighbourhoods (the defect faces plus 2 vertex rings), one material and vertex colour per defect class.
    #[arg(long)]
    pub mark: Option<PathBuf>,
    /// Face cap of the --mark file: half for the defect faces (shared between the classes, spread over their clusters), the rest for the rings; `mark.truncated` names shown / total per class.
    #[arg(long, default_value_t = fymesher_core::diagnose::mark::MARK_FACES_MAX, value_parser = mark_cap, allow_hyphen_values = true)]
    pub mark_max_faces: usize,
    /// Worst items listed per section (clusters, loops, T-junctions, zero-area faces); components are always listed in full.
    #[arg(long, default_value_t = 20, value_parser = list_len, allow_hyphen_values = true)]
    pub max_list: usize,
    /// Weld vertices closer than this (mesh units) before analysis, as `info --weld`. <=0: exact duplicates only.
    #[arg(long, default_value_t = 0.0, value_parser = finite(), allow_hyphen_values = true)]
    pub weld: f64,
    /// A closed component with less than this share of the total area is debris.
    #[arg(long, default_value_t = 0.001, value_parser = share, allow_hyphen_values = true)]
    pub debris_area: f64,
    /// Count intersecting face pairs (BVH broad phase + Moller 1997 triangle test); off by default (slower).
    #[arg(long)]
    pub self_intersections: bool,
    /// Run the visibility pass (64 view directions): fully hidden components and the non-manifold edges on hidden layers; off by default (slower).
    #[arg(long)]
    pub visibility: bool,
    /// Check the input's first UV set for overlapping triangles; off by default (mirrored atlases overlap on purpose).
    #[arg(long)]
    pub uv_overlaps: bool,
}

pub fn run(a: DiagnoseArgs) -> fymesher_core::Result<serde_json::Value> {
    let t0 = std::time::Instant::now();
    let input = a.input.as_path();
    // outputs first: nothing is loaded when one of them is wrong
    if let Some(m) = &a.mark {
        let ext = m.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
        if ext != "glb" {
            return Err(invalid(format!("--mark '{}': the defect mesh is written as .glb", m.display())));
        }
    }
    let outs: Vec<(&str, &std::path::Path)> =
        [("--json", a.json.as_deref()), ("--mark", a.mark.as_deref())].into_iter().filter_map(|(f, p)| p.map(|p| (f, p))).collect();
    for (i, (f, p)) in outs.iter().enumerate() {
        check_output_dir_of(p)?;
        fymesher_core::io::refuse_symlink_output(p)?;
        refuse_overwrite(&[input], p).map_err(|e| invalid(format!("{f}: {}", fymesher_core_msg(e))))?;
        if p.is_dir() {
            return Err(invalid(format!("{f} '{}' is a directory, expected a file", p.display())));
        }
        for (g, q) in &outs[..i] {
            if same_path(p, q) {
                return Err(invalid(format!("{g} and {f} name the same file '{}'", p.display())));
            }
        }
    }
    let (mut m, w, notes) = diagnose::load(input, reg())?;
    let t_load = t0.elapsed().as_secs_f64();
    let (raw_faces, raw_verts) = (m.n_faces(), m.n_verts());
    let st = diagnose::attribute_stage(&m, w, a.uv_overlaps, &notes);
    let (keep, deg_file, collapsed) = diagnose::weld_keep(&mut m, a.weld)?;
    let p = DiagParams {
        max_list: a.max_list,
        debris_area_share: a.debris_area,
        self_intersections: a.self_intersections,
        visibility: a.visibility.then(fymesher_core::VisParams::default),
        uv_overlaps: a.uv_overlaps,
        collect_marks: a.mark.is_some(),
        ..Default::default()
    };
    let head = json!({"input": ps(input), "weld": a.weld,
        "loaded": {"faces": raw_faces, "vertices": raw_verts, "seconds": (t_load * 1000.0).round() / 1000.0},
        "weld_result": {"index_degenerate_faces_in_file": deg_file, "faces_collapsed_by_weld": collapsed},
        "options": {"max_list": a.max_list, "debris_area": a.debris_area, "self_intersections": a.self_intersections,
            "visibility": a.visibility, "uv_overlaps": a.uv_overlaps, "mark_max_faces": a.mark_max_faces}});
    let (mut rep, marks, m) = diagnose::diagnose(m, &p, Some((st, keep.as_slice())), head)?;
    drop(keep);
    fymesher_core::progress::stage("write");
    if let Some(mp) = &a.mark {
        let (mm, mw, summary) = diagnose::mark::mark_mesh(&m, &marks, 2, a.mark_max_faces);
        let mut s = summary;
        if mm.n_faces() == 0 {
            s["written"] = json!(false);
            s["path"] = serde_json::Value::Null;
        } else {
            fymesher_core::io::refuse_symlink_output(mp)?;
            fymesher_core::attrs::save_glb_attrs(mp, &mm, Some(&mw))
                .map_err(|e| invalid(format!("cannot write --mark '{}': {e}", mp.display())))?;
            s["written"] = json!(true);
            s["path"] = json!(ps(mp));
        }
        rep["mark"] = s;
    } else {
        rep["mark"] = serde_json::Value::Null;
    }
    rep["seconds_total"] = json!((t0.elapsed().as_secs_f64() * 1000.0).round() / 1000.0);
    rep["peak_rss_mb"] = json!(peak_rss_mb().round());
    if let Some(j) = &a.json {
        fymesher_core::io::refuse_symlink_output(j)?;
        fymesher_core::io::check_output_file("--json file", j)?;
        // FYM-I14: through P1's atomic write (temp + checkpoint + rename): a cancel never leaves a half-written report
        fymesher_core::io::atomic_write_bytes(j, serde_json::to_string_pretty(&rep)?.as_bytes())
            .map_err(|e| invalid(format!("cannot write --json '{}': {e}", j.display())))?;
    }
    Ok(rep)
}

fn fymesher_core_msg(e: fymesher_core::Error) -> String {
    match e {
        fymesher_core::Error::Invalid(m) => m,
        other => other.to_string(),
    }
}
