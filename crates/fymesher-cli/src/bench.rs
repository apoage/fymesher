//! M6 bench runner (`fymesher bench <bench.json>`): runs fymesher's geometry arms
//! (`tri_iso`, `tri_qem`, `quad_a`, `quad_guides`, `route_b_lod0`) on a list of props at their
//! budgets, computes dense two-way distances to each prop's cleaned HIGH, and writes resumable
//! per-arm `_done.json` records plus `<out_dir>/bench_geo_report.json`.
//!
//! External scorers, bake tools and render checks live in `~/game_props/tools/asset_bench/` and are
//! called (never copied) by the external evaluation script `tools/m6_game_props_eval_v01.py`.

use crate::{peak_rss_mb, save_poly_obj};
use fymesher_core::{io, metrics, quad, remesh, Error, Guides, IsotropicParams, Result, TriMesh};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::time::Instant;

pub const ALLOWED_ARMS: &[&str] = &["tri_iso", "tri_qem", "quad_a", "quad_guides", "route_b_lod0"];

fn default_dist_samples() -> usize {
    200_000
}

fn default_arms() -> Vec<String> {
    ALLOWED_ARMS.iter().map(|s| (*s).to_string()).collect()
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BenchSpec {
    pub version: u32,
    pub out_dir: PathBuf,
    #[serde(default = "default_dist_samples")]
    pub dist_samples: usize,
    #[serde(default = "default_arms")]
    pub arms: Vec<String>,
    pub props: Vec<BenchProp>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BenchProp {
    pub id: String,
    pub short: String,
    pub class: String,
    pub clean_high: PathBuf,
    pub budgets: Vec<usize>,
    #[serde(default)]
    pub guides: Option<PathBuf>,
    #[serde(default)]
    pub guide_note: Option<String>,
}

impl BenchSpec {
    pub fn load(path: &Path) -> Result<Self> {
        io::check_regular_file("bench spec", path)?;
        let text = std::fs::read_to_string(path).map_err(at("read", path))?;
        let spec: Self = serde_json::from_str(&text)?;
        spec.validate()?;
        Ok(spec)
    }

    pub fn validate(&self) -> Result<()> {
        if self.version != 1 {
            return Err(Error::Invalid(format!("bench spec version {}: want 1", self.version)));
        }
        if self.props.is_empty() {
            return Err(Error::Invalid("bench spec has no props".into()));
        }
        if self.dist_samples as u64 > crate::bounds::MAX_SAMPLES {
            return Err(Error::Invalid(format!(
                "bench spec dist_samples {} is above the maximum {} (~59 bytes per sample: 5e7 is ~3 GB)",
                self.dist_samples,
                crate::bounds::MAX_SAMPLES
            )));
        }
        if self.arms.len() > crate::bounds::MAX_LIST {
            return Err(Error::Invalid(format!("bench spec arms has {} entries, at most {}", self.arms.len(), crate::bounds::MAX_LIST)));
        }
        for a in &self.arms {
            if !ALLOWED_ARMS.contains(&a.as_str()) {
                return Err(Error::Invalid(format!(
                    "unknown bench arm '{a}' (allowed: {})",
                    ALLOWED_ARMS.join(", ")
                )));
            }
        }
        for p in &self.props {
            if p.id.is_empty() || p.short.is_empty() {
                return Err(Error::Invalid("bench prop id and short must be non-empty".into()));
            }
            if p.budgets.is_empty() || p.budgets.contains(&0) {
                return Err(Error::Invalid(format!("prop {}: budgets must be non-empty positive ints", p.id)));
            }
            if p.budgets.len() > crate::bounds::MAX_LODS {
                return Err(Error::Invalid(format!(
                    "prop {}: {} budgets (LODs), at most {}",
                    p.id,
                    p.budgets.len(),
                    crate::bounds::MAX_LODS
                )));
            }
        }
        Ok(())
    }
}

/// `std::fs::write` for a bench output: an existing symlink or FIFO / socket / device at the path is refused, not
/// followed or blocked on (T34, T38).
fn write_out(p: impl AsRef<Path>, data: impl AsRef<[u8]>) -> Result<()> {
    let p = p.as_ref();
    io::refuse_symlink_output(p)?;
    io::check_output_file("output file", p)?;
    io::atomic_write_bytes(p, data.as_ref()).map_err(at("write", p))
}

/// An IO error that names its path (same wording as the other subcommands: `cannot write 'p': Permission denied`).
fn at<'a>(verb: &'a str, p: &'a Path) -> impl FnOnce(std::io::Error) -> Error + 'a {
    move |e| Error::Invalid(format!("cannot {verb} '{}': {e}", p.display()))
}

/// `create_dir_all` with the path in the error.
fn make_dir(p: &Path) -> Result<()> {
    fymesher_core::progress::create_dir_all_tracked(p).map_err(at("create directory", p))
}

/// `io::save` for a bench mesh output: refuse symlink outputs (FYM-T38v).
fn save_tri_out(p: &Path, m: &TriMesh) -> Result<()> {
    io::refuse_symlink_output(p)?;
    io::save(p, m).map_err(|e| match e {
        Error::Io(e) => at("write", p)(e),
        other => other,
    })
}

/// Every file `run_bench` may write for `prop` (a superset over the arms: the names of all arms' outputs).
fn planned_outputs(spec: &BenchSpec, prop: &BenchProp) -> Vec<PathBuf> {
    let mut v = Vec::new();
    for arm in &spec.arms {
        let adir = spec.out_dir.join(&prop.short).join(arm);
        for name in ["_done.json", "work_v01.glb", "quad_report.json", "route_b_report.json", "dist_raw_lod0.json"] {
            v.push(adir.join(name));
        }
        for name in ["lod0_v01.glb", "lod0_quads_v01.obj", "quad_report.json"] {
            v.push(adir.join("raw").join(name));
        }
        for k in 0..prop.budgets.len() {
            for f in [
                format!("lod{k}_v01.glb"),
                format!("lod{k}_remesh.json"),
                format!("lod{k}_decimate.json"),
                format!("dist_lod{k}.json"),
                format!("lod{k}_quads_v01.obj"),
                format!("lod{k}_guides_check_v01.json"),
                format!("lod{k}_seams_v01.json"),
            ] {
                v.push(adir.join(f));
            }
        }
    }
    v
}

/// Refuse, before any work, a run whose output path is or aliases one of its inputs (same file after canonicalisation,
/// symlink or hard link): the spec's `clean_high` / `guides` / the spec file itself would be overwritten (T34 f-4).
fn refuse_output_aliasing_input(spec: &BenchSpec, selected: &[BenchProp], config: &Path) -> Result<()> {
    let mut outputs: Vec<PathBuf> = vec![spec.out_dir.join("bench_geo_report.json")];
    for p in selected {
        outputs.extend(planned_outputs(spec, p));
    }
    for prop in selected {
        let inputs = [Some(prop.clean_high.as_path()), prop.guides.as_deref(), Some(config)];
        for inp in inputs.into_iter().flatten() {
            if !inp.exists() {
                continue;
            }
            if let Some(o) = outputs.iter().find(|o| crate::same_path(inp, o)) {
                return Err(Error::Invalid(format!(
                    "bench input '{}' is also an output of this run ('{}'): it would be overwritten; point the spec at a copy outside out_dir",
                    inp.display(),
                    o.display()
                )));
            }
        }
    }
    Ok(())
}

pub fn run_bench(config: &Path, dry_run: bool, only: Option<&str>, out_override: Option<&Path>) -> Result<Value> {
    let t_all = Instant::now();
    let mut spec = BenchSpec::load(config)?;
    if let Some(o) = out_override {
        spec.out_dir = o.to_path_buf();
    }
    let selected: Vec<BenchProp> = match only {
        Some(name) => {
            let v: Vec<BenchProp> = spec
                .props
                .iter()
                .filter(|p| p.id == name || p.short == name)
                .cloned()
                .collect();
            if v.is_empty() {
                return Err(Error::Invalid(format!("--only '{name}' matched no prop in {}", config.display())));
            }
            v
        }
        None => spec.props.clone(),
    };

    if dry_run {
        let plan: Vec<Value> = selected
            .iter()
            .map(|p| {
                let arm_plan: Vec<Value> = spec
                    .arms
                    .iter()
                    .map(|a| {
                        let done = spec.out_dir.join(&p.short).join(a).join("_done.json").exists();
                        json!({"arm": a, "already_done": done, "skipped_no_guides": a == "quad_guides" && p.guides.is_none()})
                    })
                    .collect();
                json!({"id": p.id, "short": p.short, "class": p.class, "budgets": p.budgets, "clean_high": p.clean_high, "arms": arm_plan})
            })
            .collect();
        return Ok(json!({"dry_run": true, "config": config, "out_dir": spec.out_dir, "dist_samples": spec.dist_samples, "plan": plan}));
    }

    refuse_output_aliasing_input(&spec, &selected, config)?;
    make_dir(&spec.out_dir)?;
    let mut prop_reports = Vec::new();

    for prop in &selected {
        let pdir = spec.out_dir.join(&prop.short);
        make_dir(&pdir)?;
        let need_load = spec.arms.iter().any(|a| {
            if pdir.join(a).join("_done.json").exists() {
                return false;
            }
            if a == "quad_guides" && prop.guides.is_none() {
                return false;
            }
            #[cfg(not(feature = "route-b"))]
            if a == "route_b_lod0" {
                return false;
            }
            true
        });

        let high: Option<TriMesh> = if need_load {
            let t0 = Instant::now();
            eprintln!("[bench] loading {} ({})", prop.id, prop.clean_high.display());
            io::check_regular_file("input file", &prop.clean_high)?;
            let mut m = io::load(&prop.clean_high)?;
            m.weld(0.0);
            eprintln!("[bench] loaded {}: {} tris in {:.1}s", prop.id, m.n_faces(), t0.elapsed().as_secs_f64());
            Some(m)
        } else {
            None
        };

        let mut arm_reports = Vec::new();
        for arm in &spec.arms {
            let adir = pdir.join(arm);
            let marker = adir.join("_done.json");
            if marker.exists() {
                io::check_regular_file("resume marker", &marker)?;
                let mut prev: Value = serde_json::from_str(&std::fs::read_to_string(&marker)?)?;
                prev["resumed"] = json!(true);
                eprintln!("[bench] {} / {}: resumed from {}", prop.short, arm, marker.display());
                arm_reports.push(prev);
                continue;
            }
            make_dir(&adir)?;
            let mut rec = match arm.as_str() {
                "tri_iso" => run_arm_tri_iso(high.as_ref().unwrap(), prop, &adir, spec.dist_samples)?,
                "tri_qem" => run_arm_tri_qem(high.as_ref().unwrap(), prop, &adir, spec.dist_samples)?,
                "quad_a" => run_arm_quad_a(high.as_ref().unwrap(), prop, &adir, spec.dist_samples, None)?,
                "quad_guides" => match &prop.guides {
                    Some(gp) => run_arm_quad_a(high.as_ref().unwrap(), prop, &adir, spec.dist_samples, Some(gp))?,
                    None => json!({
                        "arm": "quad_guides",
                        "prop": prop.id,
                        "status": "skipped",
                        "reason": prop.guide_note.clone().unwrap_or_else(|| "no guides (M5 VLM painter not built)".into()),
                        "lods": []
                    }),
                },
                "route_b_lod0" => run_arm_route_b_lod0(high.as_ref(), prop, &adir, spec.dist_samples)?,
                other => return Err(Error::Invalid(format!("unknown arm {other}"))),
            };
            rec["resumed"] = json!(false);
            write_out(&marker, serde_json::to_string_pretty(&rec)?)?;
            arm_reports.push(rec);
        }

        prop_reports.push(json!({
            "id": prop.id,
            "short": prop.short,
            "class": prop.class,
            "budgets": prop.budgets,
            "clean_high": prop.clean_high,
            "guides": prop.guides,
            "arms": arm_reports,
        }));
    }

    let summary = json!({
        "version": 1,
        "config": config,
        "out_dir": spec.out_dir,
        "dist_samples": spec.dist_samples,
        "seconds_total": t_all.elapsed().as_secs_f64(),
        "peak_rss_mb": peak_rss_mb(),
        "props": prop_reports,
    });
    if only.is_none() {
        write_out(spec.out_dir.join("bench_geo_report.json"), serde_json::to_string_pretty(&summary)?)?;
    }
    Ok(summary)
}

fn write_dist(high: &TriMesh, cand: &TriMesh, samples: usize, out_json: &Path, cand_path: &Path) -> Result<Value> {
    let d = metrics::dense_distance(high, cand, samples);
    let doc = json!({
        "candidate": cand_path,
        "samples": samples,
        "candidate_faces": cand.n_faces(),
        "distance": d,
        "bbox_diag": high.bbox_diag(),
        "candidate_bbox": cand.bbox(),
    });
    write_out(out_json, serde_json::to_string_pretty(&doc)?)?;
    Ok(doc)
}

fn run_arm_tri_iso(high: &TriMesh, prop: &BenchProp, adir: &Path, dist_samples: usize) -> Result<Value> {
    let t_arm = Instant::now();
    eprintln!("[bench] {} / tri_iso start", prop.short);
    let mut m_in = high.clone();
    let pinch_split = m_in.split_pinch_vertices();
    let rep_in = fymesher_core::topology_report(&m_in);
    if rep_in.nonmanifold_edges > 0 || rep_in.inconsistent_edges > 0 || rep_in.degenerate_faces > 0 {
        return Err(Error::Topology(format!(
            "tri_iso input {} needs cleanup: {} nm, {} inc, {} deg",
            prop.id, rep_in.nonmanifold_edges, rep_in.inconsistent_edges, rep_in.degenerate_faces
        )));
    }
    let mut lods = Vec::new();
    for (k, &budget) in prop.budgets.iter().enumerate() {
        let t0 = Instant::now();
        let pre_n = (40 * budget).max(60_000);
        let (m, pre_stats) = if m_in.n_faces() > pre_n {
            let (d, st) = fymesher_core::decimate::decimate(
                &m_in,
                &fymesher_core::decimate::DecimateParams {
                    target_faces: pre_n,
                    crease_deg: 35.0,
                    ..Default::default()
                },
            );
            (d, Some(st))
        } else {
            (m_in.clone(), None)
        };
        let l = remesh::edge_for_faces(m.area(), budget);
        let params = IsotropicParams {
            target_edge: l,
            iterations: 10,
            feature_angle_deg: 35.0,
            features: remesh::isotropic::FeatureMode::Voting(Default::default()),
            ..Default::default()
        };
        let (mut out, mut stats) = fymesher_core::remesh_isotropic(&m, &params, None)?;
        let mut budget_runs = vec![(params.target_edge, out.n_faces())];
        let mut p2 = params.clone();
        for _ in 0..3 {
            let ratio = out.n_faces() as f64 / budget as f64;
            if (0.9..=1.1).contains(&ratio) {
                break;
            }
            p2.target_edge *= ratio.sqrt();
            let (o2, s2) = fymesher_core::remesh_isotropic(&m, &p2, None)?;
            budget_runs.push((p2.target_edge, o2.n_faces()));
            out = o2;
            stats = s2;
        }
        let glb = adir.join(format!("lod{k}_v01.glb"));
        save_tri_out(&glb, &out)?;
        let topo = fymesher_core::topology_report(&out);
        let qual = metrics::quality(&out);
        let dist = write_dist(high, &out, dist_samples, &adir.join(format!("dist_lod{k}.json")), &glb)?;
        let rec = json!({
            "lod": k,
            "budget": budget,
            "tris": out.n_faces(),
            "at_budget": (out.n_faces() as f64) <= 1.02 * (budget as f64),
            "glb": glb,
            "pinch_vertices_split": pinch_split,
            "target_edge": l,
            "budget_runs": budget_runs,
            "predecimate": pre_stats,
            "stats": stats,
            "topology": topo,
            "quality": qual,
            "hausdorff_mm": dist["distance"]["hausdorff"].as_f64().map(|x| x * 1000.0),
            "seconds": t0.elapsed().as_secs_f64(),
        });
        write_out(adir.join(format!("lod{k}_remesh.json")), serde_json::to_string_pretty(&rec)?)?;
        eprintln!(
            "[bench] {} / tri_iso L{}: {}/{} tris in {:.1}s",
            prop.short,
            k,
            out.n_faces(),
            budget,
            t0.elapsed().as_secs_f64()
        );
        lods.push(rec);
    }
    Ok(json!({
        "arm": "tri_iso",
        "prop": prop.id,
        "status": "ok",
        "seconds": t_arm.elapsed().as_secs_f64(),
        "peak_rss_mb": peak_rss_mb(),
        "lods": lods,
    }))
}

fn run_arm_tri_qem(high: &TriMesh, prop: &BenchProp, adir: &Path, dist_samples: usize) -> Result<Value> {
    let t_arm = Instant::now();
    eprintln!("[bench] {} / tri_qem start", prop.short);
    let mut m_in = high.clone();
    let pinch_split = m_in.split_pinch_vertices();
    let mut lods = Vec::new();
    for (k, &budget) in prop.budgets.iter().enumerate() {
        let t0 = Instant::now();
        let (out, stats) = fymesher_core::decimate::decimate(
            &m_in,
            &fymesher_core::decimate::DecimateParams {
                target_faces: budget,
                crease_deg: 35.0,
                crease_weight: 100.0,
                ..Default::default()
            },
        );
        let glb = adir.join(format!("lod{k}_v01.glb"));
        save_tri_out(&glb, &out)?;
        let topo = fymesher_core::topology_report(&out);
        let qual = metrics::quality(&out);
        let dist = write_dist(high, &out, dist_samples, &adir.join(format!("dist_lod{k}.json")), &glb)?;
        let rec = json!({
            "lod": k,
            "budget": budget,
            "tris": out.n_faces(),
            "at_budget": (out.n_faces() as f64) <= 1.02 * (budget as f64),
            "glb": glb,
            "pinch_vertices_split": pinch_split,
            "stats": stats,
            "topology": topo,
            "quality": qual,
            "hausdorff_mm": dist["distance"]["hausdorff"].as_f64().map(|x| x * 1000.0),
            "seconds": t0.elapsed().as_secs_f64(),
        });
        write_out(adir.join(format!("lod{k}_decimate.json")), serde_json::to_string_pretty(&rec)?)?;
        eprintln!(
            "[bench] {} / tri_qem L{}: {}/{} tris in {:.1}s",
            prop.short,
            k,
            out.n_faces(),
            budget,
            t0.elapsed().as_secs_f64()
        );
        lods.push(rec);
    }
    Ok(json!({
        "arm": "tri_qem",
        "prop": prop.id,
        "status": "ok",
        "seconds": t_arm.elapsed().as_secs_f64(),
        "peak_rss_mb": peak_rss_mb(),
        "lods": lods,
    }))
}

fn run_arm_quad_a(
    high: &TriMesh,
    prop: &BenchProp,
    adir: &Path,
    dist_samples: usize,
    guides_path: Option<&Path>,
) -> Result<Value> {
    let arm_name = if guides_path.is_some() { "quad_guides" } else { "quad_a" };
    let t_arm = Instant::now();
    eprintln!("[bench] {} / {} start", prop.short, arm_name);
    let mut qp = quad::QuadParams {
        mode: quad::QuadMode::QuadDominant,
        ..Default::default()
    };
    if let Some(gp) = guides_path {
        qp.guides = Some(Guides::load(gp)?);
    }
    let (lods, rep, wm) = quad::guided::quad_remesh_guided(high, None, &prop.budgets, &qp, &quad::RouteA)?;
    save_tri_out(&adir.join("work_v01.glb"), &wm)?;
    let mut files = Vec::new();
    let mut lod_recs = Vec::new();
    for (k, pm) in lods.iter().enumerate() {
        let tri = pm.triangulate();
        let glb = adir.join(format!("lod{k}_v01.glb"));
        let obj = adir.join(format!("lod{k}_quads_v01.obj"));
        save_tri_out(&glb, &tri)?;
        save_poly_obj(&obj, pm)?;
        let dist = write_dist(high, &tri, dist_samples, &adir.join(format!("dist_lod{k}.json")), &glb)?;
        files.push(json!({"glb": glb, "quads_obj": obj}));
        let lr = &rep.lods[k];
        lod_recs.push(json!({
            "lod": k,
            "budget": lr.budget,
            "tris": lr.tris,
            "quads": lr.quads,
            "tri_faces": lr.tri_faces,
            "quad_share": lr.quad_share,
            "at_budget": (lr.tris as f64) <= 1.02 * (lr.budget as f64),
            "glb": glb,
            "quads_obj": obj,
            "nonmanifold": lr.check.nonmanifold_edges,
            "boundary": lr.check.boundary_edges,
            "hausdorff_mm": dist["distance"]["hausdorff"].as_f64().map(|x| x * 1000.0),
        }));
    }
    let mut guide_checks = Vec::new();
    if let (Some(g0), Some(gr)) = (qp.guides.as_ref(), rep.guides.as_ref()) {
        let mut g = g0.clone();
        if gr.symmetry_gate.as_ref().map(|s| !s.applied).unwrap_or(false) {
            g.symmetry = None;
        }
        for (k, pm) in lods.iter().enumerate() {
            let rel: Vec<String> = rep.lods[k].guides.as_ref().map(|x| x.released.clone()).unwrap_or_default();
            let c = quad::guided::check_lod(pm, &g, &wm, wm.bbox_diag(), gr.s0, &qp.guide, &rel);
            write_out(adir.join(format!("lod{k}_guides_check_v01.json")), serde_json::to_string_pretty(&c)?)?;
            write_out(
                adir.join(format!("lod{k}_seams_v01.json")),
                serde_json::to_string_pretty(&quad::guided::seams_json(&c))?,
            )?;
            guide_checks.push(json!({
                "lod": k,
                "exact_loops_all_exist": c.exact_loops_all_exist,
                "exact_loops": c.exact_loops.iter().map(|x| json!({"id": x.id, "exists": x.exists, "released": x.released})).collect::<Vec<_>>(),
                "extra_loops": c.extra_loops.iter().map(|x| json!({"id": x.id, "exists": x.exists, "released": x.released})).collect::<Vec<_>>(),
                "flow_mean_deg": c.flow_mean_deg,
                "mirror": c.mirror.as_ref().map(|m| m.identical),
            }));
        }
    }
    let full = json!({
        "input": prop.clean_high,
        "budgets": prop.budgets,
        "params": qp,
        "report": rep,
        "files": files,
        "seconds": t_arm.elapsed().as_secs_f64(),
        "peak_rss_mb": peak_rss_mb(),
    });
    write_out(adir.join("quad_report.json"), serde_json::to_string_pretty(&full)?)?;
    eprintln!("[bench] {} / {} done in {:.1}s", prop.short, arm_name, t_arm.elapsed().as_secs_f64());
    Ok(json!({
        "arm": arm_name,
        "prop": prop.id,
        "status": "ok",
        "guides": guides_path,
        "seconds": t_arm.elapsed().as_secs_f64(),
        "peak_rss_mb": peak_rss_mb(),
        "lods": lod_recs,
        "guide_checks": guide_checks,
    }))
}

#[cfg(feature = "route-b")]
fn run_arm_route_b_lod0(high: Option<&TriMesh>, prop: &BenchProp, adir: &Path, dist_samples: usize) -> Result<Value> {
    let high = high.expect("high loaded");
    let t_arm = Instant::now();
    let b0 = prop.budgets[0];
    eprintln!("[bench] {} / route_b_lod0 (budget {}) start", prop.short, b0);
    let qp = quad::QuadParams {
        mode: quad::QuadMode::QuadDominant,
        ..Default::default()
    };
    let rbp = fymesher_quadwild::RouteBParams::default();
    let (lods, rep, wm, ch, raw) = fymesher_quadwild::driver::remesh_lods_raw(high, &[b0], &qp, &rbp)?;
    save_tri_out(&adir.join("work_v01.glb"), &wm)?;
    write_out(
        adir.join("route_b_report.json"),
        serde_json::to_string_pretty(&json!({"params": rbp, "lods": ch}))?,
    )?;
    let glb = adir.join("lod0_v01.glb");
    let obj = adir.join("lod0_quads_v01.obj");
    let tri0 = lods[0].triangulate();
    save_tri_out(&glb, &tri0)?;
    save_poly_obj(&obj, &lods[0])?;
    let dist_guarded = write_dist(high, &tri0, dist_samples, &adir.join("dist_lod0.json"), &glb)?;

    let rd = adir.join("raw");
    make_dir(&rd)?;
    let (raw_produced, raw_rec) = if let Some((pm, lr)) = &raw[0] {
        let rglb = rd.join("lod0_v01.glb");
        let robj = rd.join("lod0_quads_v01.obj");
        let rtri = pm.triangulate();
        save_tri_out(&rglb, &rtri)?;
        save_poly_obj(&robj, pm)?;
        let rdist = write_dist(high, &rtri, dist_samples, &adir.join("dist_raw_lod0.json"), &rglb)?;
        write_out(rd.join("quad_report.json"), serde_json::to_string_pretty(&json!({"report": {"lods": [lr]}}))?)?;
        (
            true,
            json!({
                "lod": 0,
                "budget": lr.budget,
                "tris": lr.tris,
                "quads": lr.quads,
                "quad_share": lr.quad_share,
                "at_budget": (lr.tris as f64) <= 1.02 * (lr.budget as f64),
                "glb": rglb,
                "quads_obj": robj,
                "hausdorff_mm": rdist["distance"]["hausdorff"].as_f64().map(|x| x * 1000.0),
            }),
        )
    } else {
        write_out(rd.join("quad_report.json"), serde_json::to_string_pretty(&json!({"report": {"lods": [Value::Null]}}))?)?;
        (false, Value::Null)
    };
    let full = json!({
        "input": prop.clean_high,
        "budgets": [b0],
        "params": qp,
        "report": rep,
        "seconds": t_arm.elapsed().as_secs_f64(),
        "peak_rss_mb": peak_rss_mb(),
    });
    write_out(adir.join("quad_report.json"), serde_json::to_string_pretty(&full)?)?;
    eprintln!(
        "[bench] {} / route_b_lod0 done (raw_produced={}) in {:.1}s",
        prop.short,
        raw_produced,
        t_arm.elapsed().as_secs_f64()
    );
    Ok(json!({
        "arm": "route_b_lod0",
        "prop": prop.id,
        "status": "ok",
        "info_only": true,
        "raw_produced": raw_produced,
        "route_b_choice": ch.first(),
        "raw_lod0": raw_rec,
        "guarded_lod0": {
            "lod": 0,
            "budget": b0,
            "tris": rep.lods[0].tris,
            "quad_share": rep.lods[0].quad_share,
            "glb": glb,
            "quads_obj": obj,
            "hausdorff_mm": dist_guarded["distance"]["hausdorff"].as_f64().map(|x| x * 1000.0),
        },
        "seconds": t_arm.elapsed().as_secs_f64(),
        "peak_rss_mb": peak_rss_mb(),
    }))
}

#[cfg(not(feature = "route-b"))]
fn run_arm_route_b_lod0(_high: Option<&TriMesh>, prop: &BenchProp, _adir: &Path, _dist_samples: usize) -> Result<Value> {
    Ok(json!({
        "arm": "route_b_lod0",
        "prop": prop.id,
        "status": "skipped",
        "info_only": true,
        "reason": "built without route-b feature",
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(tag: &str) -> PathBuf {
        let ns = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let p = std::env::temp_dir().join(format!("fymesher_bench_test_{tag}_{}_{ns}", std::process::id()));
        std::fs::create_dir_all(&p).unwrap();
        p
    }

    #[test]
    fn bench_spec_rejects_unknown_fields_and_arms() {
        let d = temp_dir("bad");
        let bad_field = d.join("bad_field.json");
        std::fs::write(&bad_field, r#"{"version":1,"out_dir":"x","unknown_key":true,"props":[]}"#).unwrap();
        assert!(BenchSpec::load(&bad_field).is_err());

        let bad_arm = d.join("bad_arm.json");
        std::fs::write(
            &bad_arm,
            r#"{"version":1,"out_dir":"x","arms":["nope"],"props":[{"id":"c","short":"c","class":"hard","clean_high":"c.glb","budgets":[100]}]}"#,
        )
        .unwrap();
        assert!(BenchSpec::load(&bad_arm).is_err());
    }

    #[test]
    fn bench_sphere_runs_and_resumes() {
        let d = temp_dir("sphere");
        let sphere = fymesher_core::primitives::icosphere(1.0, 3);
        let sphere_path = d.join("sphere.glb");
        io::save(&sphere_path, &sphere).unwrap();
        let out_dir = d.join("out");
        let cfg = d.join("bench.json");
        let spec = json!({
            "version": 1,
            "out_dir": out_dir,
            "dist_samples": 2000,
            "arms": ["tri_iso", "tri_qem", "quad_a", "quad_guides", "route_b_lod0"],
            "props": [{
                "id": "syn_sphere",
                "short": "sphere",
                "class": "moulded",
                "clean_high": sphere_path,
                "budgets": [320, 160]
            }]
        });
        std::fs::write(&cfg, serde_json::to_string_pretty(&spec).unwrap()).unwrap();

        let dry = run_bench(&cfg, true, None, None).unwrap();
        assert_eq!(dry["dry_run"], json!(true));

        let r1 = run_bench(&cfg, false, None, None).unwrap();
        let arms1 = r1["props"][0]["arms"].as_array().unwrap();
        assert_eq!(arms1.len(), 5);
        assert_eq!(arms1[0]["arm"], "tri_iso");
        assert_eq!(arms1[0]["status"], "ok");
        assert_eq!(arms1[0]["resumed"], false);
        assert_eq!(arms1[1]["arm"], "tri_qem");
        assert_eq!(arms1[1]["lods"][0]["tris"], 320);
        assert_eq!(arms1[2]["arm"], "quad_a");
        assert_eq!(arms1[2]["status"], "ok");
        assert_eq!(arms1[3]["arm"], "quad_guides");
        assert_eq!(arms1[3]["status"], "skipped");
        assert!(out_dir.join("bench_geo_report.json").exists());

        // Second run must resume every arm without recomputing
        let r2 = run_bench(&cfg, false, None, None).unwrap();
        for a in r2["props"][0]["arms"].as_array().unwrap() {
            assert_eq!(a["resumed"], json!(true));
        }
    }
}
