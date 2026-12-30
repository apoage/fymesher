//! FYM-BH1 budget honesty: a command that writes a mesh with more faces than its face budget x (1 + tolerance) does not
//! exit 0. The output IS written; the stdout report gets `budget_missed: true` and a `budget_check` block (only on a
//! miss: the report of a run that meets its budget is unchanged); one stderr line names the miss; the process exits
//! [`EXIT_BUDGET_MISSED`] unless `--allow-over-budget` was given (then exit 0 and a `warning:` line), the way
//! `--allow-open` accepts a broken WATERTIGHT RULE (exit 3). A broken watertight rule wins over a missed budget (exit 3).

use serde_json::{json, Value};
use std::sync::atomic::{AtomicBool, Ordering};

/// Exit code of a run whose output was written but has more faces than its budget x (1 + tolerance) (docs/API.md,
/// exit codes; next to `EXIT_WATERTIGHT_BROKEN` = 3).
pub(crate) const EXIT_BUDGET_MISSED: u8 = 4;

/// Tolerance of the commands that document none (`decimate`, `voxel --faces / --budgets`, a `run` recipe without a
/// `budget` block): 10 %. `remesh --target-faces` documents 10 % ("within 10 %"), `quad` its `BUDGET_TOL` (0.10), a
/// recipe its `budget.tolerance` (a multiplier: 1.02 = 2 %).
pub(crate) const DEFAULT_TOL: f64 = 0.10;

/// Armed by [`post`] on a miss without `--allow-over-budget`; `main` then exits [`EXIT_BUDGET_MISSED`].
pub(crate) static BUDGET_MISSED: AtomicBool = AtomicBool::new(false);

/// One output above its budget.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Miss {
    /// What missed: `output`, `LOD 1`, `step decimate`, ...
    pub what: String,
    /// Faces (quad: triangles) in the written mesh.
    pub reached: usize,
    pub budget: usize,
    /// Relative tolerance: a miss is `reached > budget x (1 + tolerance)`.
    pub tolerance: f64,
    /// Why the reduction stopped above the budget (the command's own stop reason when it has one).
    pub stop_reason: String,
}

/// Maximum accepted face count `floor(budget x (1 + tolerance))`, with `+1e-9` guarding exact hundredths against
/// IEEE-754 representation loss (e.g. `100.0 * (1.0 + (1.15 - 1.0)) == 114.99999999999999` -> `115`).
pub(crate) fn limit(budget: usize, tolerance: f64) -> usize {
    ((budget as f64) * (1.0 + tolerance) + 1e-9).floor() as usize
}

/// `Some(Miss)` when `reached > limit(budget, tolerance)`.
pub(crate) fn check(what: impl Into<String>, reached: usize, budget: usize, tolerance: f64, stop_reason: impl Into<String>) -> Option<Miss> {
    (reached > limit(budget, tolerance)).then(|| Miss {
        what: what.into(),
        reached,
        budget,
        tolerance,
        stop_reason: stop_reason.into(),
    })
}

/// The one stderr line (without the exit / accepted suffix).
pub(crate) fn message(misses: &[Miss]) -> String {
    let m = &misses[0];
    let more = if misses.len() > 1 { format!(" and {} more", misses.len() - 1) } else { String::new() };
    format!(
        "budget missed: {} faces for a budget of {} (more than {:.0} % over; {}: {}){more}",
        m.reached,
        m.budget,
        m.tolerance * 100.0,
        m.what,
        m.stop_reason
    )
}

/// The post-condition of every command that takes a face budget: nothing when `misses` is empty; else
/// `budget_missed` + `budget_check` into the report, one stderr line, and (without `allow`) exit code 4 armed.
pub(crate) fn post(j: &mut Value, misses: &[Miss], allow: bool) {
    if misses.is_empty() {
        return;
    }
    let rows: Vec<Value> = misses
        .iter()
        .map(|m| {
            json!({"what": m.what, "reached": m.reached, "budget": m.budget, "tolerance": m.tolerance,
                   "limit": limit(m.budget, m.tolerance) as u64, "stop_reason": m.stop_reason})
        })
        .collect();
    j["budget_missed"] = json!(true);
    j["budget_check"] = json!({"missed": rows, "allow_over_budget": allow});
    if allow {
        eprintln!("warning: {} (accepted: --allow-over-budget)", message(misses));
    } else {
        if crate::exit3_armed() {
            // FYM-RM1h: exit 3 (written, not a valid result) wins over exit 4; the flag would clear only this miss
            eprintln!(
                "fymesher: {} (exit {EXIT_BUDGET_MISSED} is overridden by exit 3 above; --allow-over-budget would accept only this miss)",
                message(misses)
            );
        } else {
            eprintln!("fymesher: {} (exit {EXIT_BUDGET_MISSED}; pass --allow-over-budget to accept it)", message(misses));
        }
        BUDGET_MISSED.store(true, Ordering::SeqCst);
    }
}

pub(crate) fn armed() -> bool {
    BUDGET_MISSED.load(Ordering::SeqCst)
}

/// The stop reason a decimation stats JSON carries (`stopped`), else `fallback`.
pub(crate) fn stop_reason_of(stats: Option<&Value>, fallback: &str) -> String {
    stats
        .and_then(|s| s.get("stopped"))
        .and_then(Value::as_str)
        .map(str::to_string)
        .unwrap_or_else(|| fallback.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bh1_a_miss_is_strictly_above_budget_times_one_plus_tolerance() {
        assert!(check("o", 110, 100, 0.10, "x").is_none());
        assert!(check("o", 111, 100, 0.10, "x").is_some());
        assert!(check("o", 102, 100, 0.02, "x").is_none());
        assert!(check("o", 103, 100, 0.02, "x").is_some());
        // IEEE-754 hundredths (`1.15 - 1.0` loses 1 ULP): `115` is still exact `100 x 1.15`
        assert_eq!(limit(100, 1.15 - 1.0), 115);
        assert!(check("o", 115, 100, 1.15 - 1.0, "x").is_none());
        assert!(check("o", 116, 100, 1.15 - 1.0, "x").is_some());
        // under budget is never a miss of this rule (quad's band reports those itself)
        assert!(check("o", 0, 100, 0.10, "x").is_none());
    }

    #[test]
    fn bh1_quad_over_budget_lod_is_a_miss_under_budget_lod_is_not() {
        // the quad wiring: tris vs budget x (1 + quad::BUDGET_TOL)
        let tol = fymesher_core::quad::BUDGET_TOL;
        assert!(check("LOD 0", 1101, 1000, tol, "over_budget").is_some());
        assert!(check("LOD 0", 1100, 1000, tol, "over_budget").is_none());
        assert!(check("LOD 0", 700, 1000, tol, "reduced_below_budget").is_none());
    }

    #[test]
    fn bh1_post_writes_the_report_only_on_a_miss() {
        let mut j = json!({"a": 1});
        post(&mut j, &[], false);
        assert_eq!(j, json!({"a": 1}));
        let m = check("step d", 124, 30, 0.10, "keep_uv_floor").unwrap();
        post(&mut j, std::slice::from_ref(&m), true);
        assert_eq!(j["budget_missed"], true);
        assert_eq!(j["budget_check"]["missed"][0]["reached"], 124);
        assert_eq!(j["budget_check"]["missed"][0]["budget"], 30);
        assert_eq!(j["budget_check"]["missed"][0]["limit"], 33);
        assert_eq!(j["budget_check"]["missed"][0]["stop_reason"], "keep_uv_floor");
        assert_eq!(j["budget_check"]["allow_over_budget"], true);
        assert!(!armed(), "--allow-over-budget never arms exit 4");
        assert!(message(&[m.clone(), m]).contains("and 1 more"));
    }
}
