//! `fymesher voxel` (L4a): voxel remesh of the outer visible shell, or the voxel-and-collapse ladder `vc_ours`.
//! Input / output rules and helpers are the other commands' (`load`, `check_output`, `out_is_not_a_dir`).

use super::{check_output, invalid, load, out_is_not_a_dir, peak_rss_mb, pos_f64, ps, refuse_overwrite, short_f64};
use crate::bounds;
use fymesher_core::voxel::{fragments_note, thin_shell_note, vc_ladder, voxel_remesh, LadderParams, Resolution, VoxelParams, VoxelReport};
use fymesher_core::{io, topology_report};
use serde_json::json;
use std::path::PathBuf;

/// Face bound of `--faces` and each `--budgets` entry: bounds::MAX_FACES, like the other face-count flags.
const FACES_WHY: &str = "the ladder holds 8 x the largest budget faces; a bigger output needs more than ~4 GB";

/// The core messages print the user's `--cell` in full (`1e-300` is 300 digits) and node counts with `{:.0}` (a 300-digit
/// integer for such a cell): the cell goes to its short form and every run of 17+ digits to `d.dde<n>`.
fn shorten_cell(e: fymesher_core::Error, cell: Option<f64>) -> fymesher_core::Error {
    use fymesher_core::Error as E;
    let fix = |m: String| {
        // only the core's token `cell <c>`, and only where the number ends: a plain replace of "1000" by "1e3" also
        // rewrote the node counts ("needs 10006" -> "needs 1e36")
        let m = match cell {
            Some(c) => {
                let (long, short) = (format!("cell {c}"), format!("cell {}", short_f64(c)));
                let mut out = String::with_capacity(m.len());
                let mut rest = m.as_str();
                while let Some(i) = rest.find(&long) {
                    let after = &rest[i + long.len()..];
                    let whole = !after.starts_with(|ch: char| ch.is_ascii_alphanumeric() || ch == '.');
                    out.push_str(&rest[..i]);
                    out.push_str(if whole { &short } else { &long });
                    rest = after;
                }
                out.push_str(rest);
                out
            }
            None => m,
        };
        // FYM-DG3: a run of 17+ digits is shortened as a whole NUMBER token (digits, and a '.' only when a digit
        // follows): the old digit-run rewrite cut the fraction of a computed cell like 0.0019000000000000002 and
        // printed "0.0.19e17". Integers keep the `d.dde<n>` form; decimals print with 6 significant digits.
        let mut out = String::with_capacity(m.len().min(256));
        let ch: Vec<char> = m.chars().collect();
        let mut i = 0;
        while i < ch.len() {
            if !ch[i].is_ascii_digit() {
                out.push(ch[i]);
                i += 1;
                continue;
            }
            let start = i;
            while i < ch.len() && (ch[i].is_ascii_digit() || (ch[i] == '.' && i + 1 < ch.len() && ch[i + 1].is_ascii_digit())) {
                i += 1;
            }
            let tok: String = ch[start..i].iter().collect();
            let digits = tok.chars().filter(|c| c.is_ascii_digit()).count();
            if digits < 17 {
                out.push_str(&tok);
            } else if !tok.contains('.') {
                out.push_str(&format!("{}.{}e{}", &tok[..1], &tok[1..3], tok.len() - 1));
            } else {
                match tok.parse::<f64>() {
                    Ok(x) => out.push_str(&short_f64(format!("{x:.5e}").parse::<f64>().unwrap_or(x))),
                    Err(_) => out.push_str(&tok),
                }
            }
        }
        out
    };
    match e {
        E::Invalid(m) => E::Invalid(fix(m)),
        E::Topology(m) => E::Topology(fix(m)),
        e => e,
    }
}

#[derive(clap::Args)]
pub struct VoxelArgs {
    /// Input mesh (.obj, .glb, .gltf, .ply).
    pub input: PathBuf,
    /// Output mesh (.obj / .glb); with --budgets a directory (created if missing; lod<i>.glb per budget, given order).
    #[arg(short, long)]
    pub output: PathBuf,
    /// Final face count: voxel remesh at 8 x N faces (cell from the visible area, clamped to 0.25-2 % of the longest
    /// side), then QEM to N (>= 4). Not with --cell / --budgets.
    #[arg(long, value_parser = bounds::count(1, bounds::MAX_FACES as u64, FACES_WHY), allow_hyphen_values = true)]
    pub faces: Option<usize>,
    /// Voxel cell size (mesh units): the raw voxel surface (no QEM); with --budgets it overrides the budget rule.
    #[arg(long, value_parser = pos_f64, allow_hyphen_values = true)]
    pub cell: Option<f64>,
    /// The ladder: comma-separated face budgets; one voxel remesh at 8 x the largest, QEM to each.
    #[arg(long, value_delimiter = ',', value_parser = bounds::count(1, bounds::MAX_FACES as u64, FACES_WHY), allow_hyphen_values = true)]
    pub budgets: Option<Vec<usize>>,
    /// Keep the surface-nets vertices (no projection onto the visible input).
    #[arg(long)]
    pub no_project: bool,
    /// QEF sharp-feature placement (off by default).
    #[arg(long)]
    pub sharp: bool,
    /// The input is a solid body: close the hollow of a shell thinner than a cell (holes, an open side). Off by
    /// default.
    #[arg(long)]
    pub solid: bool,
    /// Weld input vertices closer than this (mesh units) first. <=0: exact duplicates only.
    #[arg(long, default_value_t = 0.0, allow_hyphen_values = true)]
    pub weld: f64,
    /// Accept an output that breaks the WATERTIGHT RULE (closed input, open output): exit 0 instead of 3 (the
    /// `watertight_check` fields still say so).
    #[arg(long)]
    pub allow_open: bool,
    /// Accept a LOD (--faces / --budgets) with more faces than its budget x 1.1: exit 0 instead of 4 (the
    /// `budget_missed` / `budget_check` fields still say so; FYM-BH1).
    #[arg(long)]
    pub allow_over_budget: bool,
    #[command(flatten)]
    pub pre: super::PrepassArgs,
}

/// FYM-FIX329: an output with fewer parts than the input is said (stderr and the summary's `notes`).
fn note_parts(j: &mut serde_json::Value, parts_in: usize, parts_out: usize) {
    if let Some(n) = fymesher_core::router::notes::voxel_parts(parts_in, parts_out) {
        eprintln!("note: {n}");
        j["notes"] = json!([n]);
    }
}

/// FYM-FIX348: one line on stderr and one entry in the summary's `notes`; the exit code is unchanged.
fn note_warning(j: &mut serde_json::Value, text: String) {
    let n = format!("voxel: {text}");
    eprintln!("warning: {n}");
    match j["notes"].as_array_mut() {
        Some(a) => a.push(json!(n)),
        None => j["notes"] = json!([n]),
    }
}

/// A thin shell that breaks (only without `--solid`) and fragments of the written output are never silent.
fn note_shell(j: &mut serde_json::Value, rep: &VoxelReport, nonpositive: usize) {
    if rep.thin_shell_pieces > 0 {
        note_warning(j, thin_shell_note(rep.thin_shell_pieces, rep.thin_shell_pieces_solid));
    }
    if nonpositive > 0 {
        note_warning(j, fragments_note(nonpositive));
    }
}

/// What the pre-pass means for a voxel run (FYM-P5).
const PRE_MEANING: &str = "the voxel remesh (and the projection onto the visible input) used the pre-pass result; faces_in is its face count; watertight_check compares the output with the ORIGINAL input";

pub fn run(mut a: VoxelArgs) -> fymesher_core::Result<serde_json::Value> {
    // FYM-P5v: default `off` (FYM-P5 tried `auto` above --prepass-threshold, which lost thin wire / strut components on
    // multi-part thin-wire inputs; `--prepass on|auto` stays opt-in)
    a.pre.default_auto = false;
    let t0 = std::time::Instant::now();
    if a.faces.is_none() && a.cell.is_none() && a.budgets.is_none() {
        return Err(invalid("voxel: give --faces N, --cell S or --budgets a,b,c".into()));
    }
    if a.faces.is_some() && (a.cell.is_some() || a.budgets.is_some()) {
        return Err(invalid("voxel: --faces cannot be combined with --cell or --budgets (use --budgets N [--cell S])".into()));
    }
    if let Some(b) = &a.budgets {
        if b.len() > bounds::MAX_LODS {
            return Err(invalid(format!("--budgets: {} LODs, at most {} (each is a full LOD run)", b.len(), bounds::MAX_LODS)));
        }
    }
    let ladder = a.budgets.is_some() || a.faces.is_some();
    if a.budgets.is_some() {
        if let Some(what) = out_is_not_a_dir(&a.output) {
            return Err(invalid(format!("voxel --budgets writes a directory: {} {what}", a.output.display())));
        }
        for i in 0..a.budgets.as_ref().map_or(0, Vec::len) {
            refuse_overwrite(&[a.input.as_path()], &a.output.join(format!("lod{i}.glb")))?;
            io::refuse_symlink_output(&a.output.join(format!("lod{i}.glb")))?;
        }
    } else {
        check_output(&a.output)?;
        refuse_overwrite(&[a.input.as_path()], &a.output)?;
        io::refuse_symlink_output(&a.output)?;
    }
    let m = load(&a.input, a.weld)?;
    let parts_in = super::part_count(&m);
    let wt_in = fymesher_core::watertight::topo_summary(&m);
    let floor = a.budgets.as_ref().and_then(|b| b.iter().copied().max()).or(a.faces).unwrap_or(0);
    let (m, pre_rep) = a.pre.apply_for("voxel.prepass", m, floor, wt_in.watertight)?;
    let vp = VoxelParams {
        resolution: match a.cell {
            Some(c) => Resolution::Cell(c),
            None => VoxelParams::default().resolution,
        },
        project: !a.no_project,
        sharp: a.sharp,
        solid: a.solid,
        ..Default::default()
    };
    if !ladder {
        let (out, rep) = voxel_remesh(&m, &vp).map_err(|e| shorten_cell(e, a.cell))?;
        fymesher_core::progress::stage("write");
        io::save(&a.output, &out)?;
        super::warn_dropped_attributes(&a.input);
        let mut j = json!({"input": ps(&a.input), "output": ps(&a.output), "faces_in": m.n_faces(), "voxel": rep,
            "topology": topology_report(&out), "seconds": t0.elapsed().as_secs_f64(), "peak_rss_mb": peak_rss_mb()});
        if a.pre.report(&pre_rep) {
            j["prepass"] = a.pre.json(&pre_rep, PRE_MEANING);
        }
        let wt = fymesher_core::watertight::watertight_check(&wt_in, &out, false);
        super::watertight_post(&mut j, &wt, a.allow_open);
        note_parts(&mut j, parts_in, super::part_count(&out));
        note_shell(&mut j, &rep, wt.nonpositive_volume_components);
        return Ok(j);
    }
    let budgets = a.budgets.clone().or(a.faces.map(|f| vec![f])).unwrap_or_default();
    let lp = LadderParams { budgets, voxel: vp, ..Default::default() };
    let (vrep, lods) = vc_ladder(&m, &lp).map_err(|e| shorten_cell(e, a.cell))?;
    if vrep.cell_clamped {
        eprintln!(
            "note: the voxel cell was clamped to {:.4} % of the longest box side (the budget rule asked for a cell outside 0.25-2 %); see voxel.cell in the JSON",
            100.0 * vrep.cell_rel
        );
    }
    let mut rows = Vec::new();
    let mut wt = fymesher_core::watertight::WatertightCheck::default();
    for (lod, _) in &lods {
        wt.merge(&fymesher_core::watertight::watertight_check(&wt_in, lod, false));
    }
    if a.budgets.is_some() {
        fymesher_core::progress::create_dir_all_tracked(&a.output).map_err(|e| invalid(format!("cannot create '{}': {e}", a.output.display())))?;
        for (i, (lod, r)) in lods.iter().enumerate() {
            let p = a.output.join(format!("lod{i}.glb"));
            fymesher_core::progress::stage("write");
            io::save(&p, lod)?;
            rows.push(json!({"output": ps(&p), "lod": r}));
        }
    } else {
        let (lod, r) = &lods[0];
        fymesher_core::progress::stage("write");
        io::save(&a.output, lod)?;
        rows.push(json!({"output": ps(&a.output), "lod": r}));
    }
    super::warn_dropped_attributes(&a.input);
    let mut j = json!({"input": ps(&a.input), "output": ps(&a.output), "faces_in": m.n_faces(), "voxel": vrep, "lods": rows,
        "seconds": t0.elapsed().as_secs_f64(), "peak_rss_mb": peak_rss_mb()});
    if a.pre.report(&pre_rep) {
        j["prepass"] = a.pre.json(&pre_rep, PRE_MEANING);
    }
    super::watertight_post(&mut j, &wt, a.allow_open);
    // FYM-BH1: a LOD above its budget x 1.1 (the QEM after the voxel surface stalled) exits 4
    let misses: Vec<super::budget::Miss> = lods
        .iter()
        .enumerate()
        .filter_map(|(i, (lod, r))| {
            let r = serde_json::to_value(r).unwrap_or_default();
            let b = r.get("budget").and_then(|x| x.as_u64())? as usize;
            let why = super::budget::stop_reason_of(r.get("decimate"), "the QEM after the voxel surface stalled above the budget");
            let what = if a.budgets.is_some() { format!("lod{i}") } else { "output".to_string() };
            let parts = r.get("components").and_then(|x| x.as_u64()).unwrap_or(0);
            // the pieces are the reason only when their 4 faces each do not fit the budget
            let why = if parts.saturating_mul(4) > b as u64 { format!("{why}; the surface is in {parts} separate pieces, each needs at least 4 faces") } else { why };
            super::budget::check(what, lod.n_faces(), b, super::budget::DEFAULT_TOL, why)
        })
        .collect();
    super::budget::post(&mut j, &misses, a.allow_over_budget);
    note_parts(&mut j, parts_in, lods.iter().map(|(l, _)| super::part_count(l)).min().unwrap_or(parts_in));
    note_shell(&mut j, &vrep, wt.nonpositive_volume_components);
    Ok(j)
}

#[cfg(test)]
mod tests {
    use super::shorten_cell;
    use fymesher_core::Error as E;

    /// REV-FYM-T27r: each guard of the `cell <c>` rewrite has a job. Without the `cell ` prefix "needs 1000" (a whole
    /// number equal to the cell) turns into "needs 1e3"; without the boundary check "cell 1000.5" and "cell 10000"
    /// (another number that starts with the cell's digits) turn into "cell 1e3.5" and "cell 1e30".
    #[test]
    fn t27r_shorten_cell_rewrites_only_the_whole_cell_token() {
        let m = "cell 1000.5 / cell 10000 / cell 1000 needs 1000 x 10006 nodes".to_string();
        match shorten_cell(E::Invalid(m), Some(1000.0)) {
            E::Invalid(s) => assert_eq!(s, "cell 1000.5 / cell 10000 / cell 1e3 needs 1000 x 10006 nodes"),
            e => panic!("variant changed: {e:?}"),
        }
    }

    /// FYM-DG3: a computed cell (no `--cell`) with a long binary fraction printed as "0.0.19e17" (the digit-run rule
    /// cut the fraction); now the whole number is shortened.
    #[test]
    fn dg3_shorten_cell_keeps_a_long_decimal_whole() {
        let m = "voxel remesh: the input encloses no volume at cell 0.0019000000000000002 (an open sheet)".to_string();
        match shorten_cell(E::Invalid(m), None) {
            E::Invalid(s) => assert_eq!(s, "voxel remesh: the input encloses no volume at cell 0.0019 (an open sheet)"),
            e => panic!("variant changed: {e:?}"),
        }
        let m = "needs 1234567890123456789 nodes at cell 12.000000000000000001.".to_string();
        match shorten_cell(E::Invalid(m), None) {
            E::Invalid(s) => assert_eq!(s, "needs 1.23e18 nodes at cell 12."),
            e => panic!("variant changed: {e:?}"),
        }
    }
}
