//! FYM-DG2: the verdict's PLAN: which command of this repository to run first, given the WHOLE picture of the
//! report (not one command per finding). Pure data: [`PLAN_RULES`] maps conditions on measured numbers to one
//! command line; the rules are tried in table order (= what to do first); a rule whose findings are all addressed
//! by an earlier chosen rule is skipped. Findings no chosen rule addresses are listed with the reason from
//! [`UNADDRESSED`] ("no command of this repo ..."). Every command line here exists on main (test
//! `dg2_plan_commands_run` runs each of them on a small input).
//!
//! FYM-DG3: the plan must not destroy and must not name a step that does nothing. (a) FYM-K1: every `clean` form
//! keeps deliberate inner parts by default (`inner_parts: keep`), so the plain command is safe on an input with inner
//! parts (`route_signals.inner_parts >= 1`); the step carries a `caution` ([`CAUTION_INNER_PARTS`]) that says so and
//! names the aggressive form (DG3 named a separate `keep_inner_parts` form here); (b) the consolidation recipe is named only for a double shell
//! of two or more components (`pair_double_shell_area_share`): a one-component double shell (a thin wall, a skin
//! folded back) is returned unchanged by clean, close:outer, the recipe and voxel (measured, FYM-DG3 hand-back), so it
//! is listed in `unaddressed`; (c) a closed one-component input that is not watertight gets `clean` with the closing
//! rounds (`close: outer`) in one step: plain clean left 569 open edges on the Stanford happy buddha, close:outer 0.
//! Test `dg3_plan_steps_change_their_findings` runs every emitted step on fixtures of each class.

use serde_json::{json, Value};
use std::collections::BTreeMap;

/// Comparison of one condition.
#[derive(Clone, Copy, Debug)]
pub enum Op {
    Ge,
    Le,
}

/// `measure op value` (measures: see [`measures`]).
pub struct Cond {
    pub measure: &'static str,
    pub op: Op,
    pub value: f64,
}

/// One plan row.
pub struct PlanRule {
    pub id: &'static str,
    /// All must hold.
    pub when: &'static [Cond],
    /// `<in>` = the input path.
    pub command: &'static str,
    /// Findings (keys of `verdict.findings`) this command addresses.
    pub addresses: &'static [&'static str],
    pub does: &'static str,
    /// Measured seconds per million input faces on this repo's 4-thread box, with its source; None = not measured.
    pub seconds_per_mface: Option<(f64, &'static str)>,
    /// FYM-DG3: the command can drop closed hidden components (deliberate inner parts) of the input.
    pub drops_inner_parts: bool,
    /// FYM-K1: the command is a `clean` form that keeps them by default (`inner_parts: keep`): the step gets
    /// [`CAUTION_INNER_PARTS`] when the input has inner parts.
    pub keeps_inner_parts: bool,
}

/// FYM-K1: the `caution` of a clean step on an input with inner parts (`{n}` = distinct inner-part components).
pub const CAUTION_INNER_PARTS: &str = "this input has {n} deliberate inner part(s) (layers verdict inner_part: closed, nested, positive volume, not an offset shell); clean keeps them by default (inner_parts: keep) and puts them back unchanged; for the aggressive result that drops them as hidden faces add \"inner_parts\": \"drop\" to --params";
/// FYM-K1 / FYM-K1v: the advisory `caution` when the nested parts sit in an input whose layers match a generated shell.
pub const CAUTION_GENERATED_SHELL: &str = "this input has {n} closed nested part(s) and its layers match a generated shell (double_shell_area_share >= 0.5 or 3+ cavities): clean keeps them by default (conservative default, inner_parts: keep); if this is a generated mesh, add \"inner_parts\": \"drop\" to --params to remove them";

#[allow(non_snake_case)]
const fn C(measure: &'static str, op: Op, value: f64) -> Cond {
    Cond { measure, op, value }
}

/// Findings a `clean` run addresses (its default passes: weld, fix_nonmanifold, fix_orientation, strip, visibility
/// drop, seal).
const CLEAN_ADDRESSES: &[&str] = &[
    "nonmanifold_edges",
    "boundary_loops",
    "inverted_components",
    "debris_components",
    "inner_hidden_components",
    "open_sheet_components",
    "flat_shell_components",
    "inconsistent_orientation",
    "duplicate_faces",
    "degenerate_faces",
    "double_walls",
];

const CLOSE_ADDRESSES: &[&str] = &[
    "nonmanifold_edges",
    "boundary_loops",
    "inverted_components",
    "debris_components",
    "inner_hidden_components",
    "open_sheet_components",
    "flat_shell_components",
    "inconsistent_orientation",
    "duplicate_faces",
    "degenerate_faces",
    "double_walls",
    "double_shell_layers",
];

const CLEAN_SPM: Option<(f64, &str)> = Some((73.0, "FYM-C1 hand-back: plain clean of a 17.4 M-face input in 21:13"));
const CLOSE_SPM: Option<(f64, &str)> = Some((115.0, "FYM-C1 hand-back: close:outer of a 17.4 M-face input in 33:28"));

/// The plan table, in the order the steps should be done.
pub const PLAN_RULES: &[PlanRule] = &[
    PlanRule {
        id: "multi_layer_open_shell",
        when: &[
            C("double_wall_area_share", Op::Ge, 0.5),
            C("pair_double_shell_area_share", Op::Ge, 0.5),
            C("open_or_nonmanifold", Op::Ge, 1.0),
        ],
        command: "fymesher clean <in> -o clean.glb --params '{\"close\": \"outer\"}'",
        addresses: CLOSE_ADDRESSES,
        does: "clean + closing rounds (MeshFix-style erosion + re-fill, forced last seal) + skin.outer: the hidden layers go, the outer skin ends closed (FYM-C1)",
        seconds_per_mface: CLOSE_SPM,
        drops_inner_parts: false,
        keeps_inner_parts: true,
    },
    PlanRule {
        id: "multi_layer_open_self_shell",
        when: &[
            C("double_wall_area_share", Op::Ge, 0.5),
            C("double_shell_area_share", Op::Ge, 0.5),
            C("open_or_nonmanifold", Op::Ge, 1.0),
        ],
        command: "fymesher clean <in> -o clean.glb --params '{\"close\": \"outer\"}'",
        addresses: CLEAN_ADDRESSES,
        does: "clean + closing rounds (FYM-C1): the open and non-manifold edges end closed; a one-component double shell (thin wall / folded skin) stays (see unaddressed)",
        seconds_per_mface: CLOSE_SPM,
        drops_inner_parts: false,
        keeps_inner_parts: true,
    },
    PlanRule {
        id: "generated_double_shell",
        when: &[C("pair_double_shell_area_share", Op::Ge, 0.5), C("inner_parts", Op::Le, 0.0)],
        command: "fymesher run recipes/gallery/generated_consolidate.json <in> -o consolidated",
        addresses: CLOSE_ADDRESSES,
        does: "generated-mesh consolidation: zip split patches, one outer skin of the closed parts (buried layers removed), T210 clean keep_closed (FYM-GM1); add --attributes to keep UVs",
        seconds_per_mface: Some((68.0, "FYM-GM1v hand-back: hi3dgen-ornate-harp, 325 k faces in 22.07 s")),
        // skin.outer drops buried parts (the recipe's clean step sets inner_parts: drop): the rule never fires with
        // inner parts (inner_parts <= 0)
        drops_inner_parts: true,
        keeps_inner_parts: false,
    },
    PlanRule {
        id: "keep_uv_nonmanifold",
        when: &[C("uv_sets", Op::Ge, 1.0), C("nonmanifold_edges", Op::Ge, 1.0)],
        command: "fymesher run builtin:clean <in> -o clean_attrs --attributes",
        addresses: CLEAN_ADDRESSES,
        does: "the clean passes with UVs, normals, colours and materials carried (attributes steps 1-3); non-manifold edges are cut (A11)",
        seconds_per_mface: Some((114.0, "FYM-C1 hand-back: run builtin:clean --attributes (+ close:outer) of 17.4 M faces in 33:06 (upper bound)")),
        drops_inner_parts: false,
        keeps_inner_parts: true,
    },
    PlanRule {
        id: "closed_one_body_noisy",
        when: &[C("boundary_edges", Op::Le, 0.0), C("watertight", Op::Le, 0.0), C("components", Op::Le, 1.0)],
        command: "fymesher clean <in> -o clean.glb --params '{\"close\": \"outer\"}'",
        addresses: CLEAN_ADDRESSES,
        does: "clean, then the closing rounds (FYM-C1) in the same run: a closed scan with non-manifold edges ends closed (plain clean left 569 open edges on the happy buddha, this 0; FYM-DG3)",
        seconds_per_mface: Some((53.0, "FYM-DG3 hand-back: close:outer of the happy buddha, 1.09 M faces in 57.5 s (plain clean 54.4 s)")),
        drops_inner_parts: false,
        keeps_inner_parts: true,
    },
    PlanRule {
        id: "closed_but_noisy",
        when: &[C("boundary_edges", Op::Le, 0.0), C("watertight", Op::Le, 0.0)],
        command: "fymesher clean <in> -o clean.glb",
        addresses: CLEAN_ADDRESSES,
        does: "default clean: weld, fix non-manifold edges, orientation, strip debris / inverted shells, drop hidden walls",
        seconds_per_mface: CLEAN_SPM,
        drops_inner_parts: false,
        keeps_inner_parts: true,
    },
    PlanRule {
        id: "many_open_loops",
        when: &[C("boundary_loops", Op::Ge, 10.0)],
        command: "fymesher clean <in> -o clean.glb --params '{\"fill\": \"fair\"}'",
        addresses: CLEAN_ADDRESSES,
        does: "default clean with refined and faired fill patches for the many open loops",
        seconds_per_mface: CLEAN_SPM,
        drops_inner_parts: false,
        keeps_inner_parts: true,
    },
    PlanRule {
        id: "few_open_loops",
        when: &[C("boundary_loops", Op::Ge, 1.0)],
        command: "fymesher clean <in> -o clean.glb",
        addresses: CLEAN_ADDRESSES,
        does: "default clean: seal fills the open loops (Liepa 2003), plus the other default passes",
        seconds_per_mface: CLEAN_SPM,
        drops_inner_parts: false,
        keeps_inner_parts: true,
    },
    PlanRule {
        id: "uv_flips",
        when: &[C("uv_flipped_faces", Op::Ge, 1.0)],
        command: "fymesher uv <in> -o uv.glb",
        addresses: &["uv_flipped_faces", "uv_overlap_faces"],
        does: "new UV unwrap: 0 flipped and 0 overlapping UV triangles, every UV in [0, 1]",
        seconds_per_mface: None,
        drops_inner_parts: false,
        keeps_inner_parts: false,
    },
    PlanRule {
        id: "uv_overlaps",
        when: &[C("uv_overlap_faces", Op::Ge, 1.0)],
        command: "fymesher uv <in> -o uv.glb",
        addresses: &["uv_flipped_faces", "uv_overlap_faces"],
        does: "new UV unwrap: 0 flipped and 0 overlapping UV triangles, every UV in [0, 1]",
        seconds_per_mface: None,
        drops_inner_parts: false,
        keeps_inner_parts: false,
    },
];

/// Findings no command of this repo fixes in place, with the reason (shown when no chosen rule addresses them).
pub const UNADDRESSED: &[(&str, &str)] = &[
    ("t_junctions", "no command of this repo stitches T-junctions in place; `fymesher voxel` rebuilds the whole surface instead"),
    ("self_intersections", "no command of this repo resolves self-intersections in place; `fymesher voxel` rebuilds the whole surface instead"),
    ("double_shell_layers", "no command of this repo removes one side of a double shell that is ONE component (a thin wall, a skin folded back onto itself: layers kind self) or a small share of the area: clean, close:outer, the consolidation recipe and voxel return it unchanged (FYM-DG3, measured on a generated bowl); a deliberately thin wall reads the same, so it may be fine as it is"),
];

fn holds(c: &Cond, m: &BTreeMap<&str, f64>) -> bool {
    let v = m.get(c.measure).copied().unwrap_or(0.0);
    match c.op {
        Op::Ge => v >= c.value,
        Op::Le => v <= c.value,
    }
}

fn time_class(s: f64) -> &'static str {
    if s < 60.0 {
        "under a minute"
    } else if s < 600.0 {
        "minutes"
    } else if s < 3600.0 {
        "tens of minutes"
    } else {
        "hours"
    }
}

/// The ordered plan and the unaddressed findings. `m`: named measures; `findings`: (finding, count > 0).
pub fn plan(m: &BTreeMap<&str, f64>, findings: &[(&str, usize)], faces: usize) -> (Vec<Value>, Vec<Value>) {
    let open: Vec<&str> = findings.iter().filter(|(_, n)| *n > 0).map(|(k, _)| *k).collect();
    let mut addressed: Vec<&str> = Vec::new();
    let mut steps = Vec::new();
    for r in PLAN_RULES {
        if !r.when.iter().all(|c| holds(c, m)) {
            continue;
        }
        let new: Vec<&str> = r.addresses.iter().copied().filter(|a| open.contains(a) && !addressed.contains(a)).collect();
        if new.is_empty() {
            continue;
        }
        addressed.extend(new.iter().copied());
        let mut why: serde_json::Map<String, Value> =
            r.when.iter().map(|c| (c.measure.to_string(), json!(m.get(c.measure).copied().unwrap_or(0.0)))).collect();
        let est = r.seconds_per_mface.map(|(spm, _)| (spm * faces as f64 / 1e6 * 10.0).round() / 10.0);
        // FYM-K1: a clean form keeps deliberate inner parts by default: the plain command, with a caution that says so
        // (or, on a generated shell, that the nested parts are not counted as deliberate)
        let n_inner = m.get("inner_parts").copied().unwrap_or(0.0);
        let command = r.command;
        let caution = if r.keeps_inner_parts && n_inner >= 1.0 {
            why.insert("inner_parts".into(), json!(n_inner));
            // the number of distinct parts when diagnose measured it (route_signals.inner_parts counts pairs)
            let n = m.get("inner_part_components").copied().filter(|&x| x >= 1.0).unwrap_or(n_inner);
            let gen = m.get("double_shell_area_share").copied().unwrap_or(0.0) >= super::layers::GENERATED_SHELL_MIN_DS_SHARE
                || m.get("cavities").copied().unwrap_or(0.0) >= super::layers::GENERATED_SHELL_MIN_CAVITIES as f64;
            json!(if gen { CAUTION_GENERATED_SHELL } else { CAUTION_INNER_PARTS }.replace("{n}", &format!("{n}")))
        } else {
            Value::Null
        };
        steps.push(json!({"step": steps.len() + 1, "rule": r.id, "command": command, "does": r.does, "addresses": new,
            "why": why, "caution": caution, "seconds_estimate": est, "time_class": est.map(time_class),
            "time_source": r.seconds_per_mface.map(|x| x.1)}));
    }
    let left: Vec<Value> = open
        .iter()
        .filter(|k| !addressed.contains(k))
        .map(|k| {
            let reason = UNADDRESSED
                .iter()
                .find(|(f, _)| f == k)
                .map(|x| x.1)
                .unwrap_or("no plan rule of this repo addresses it at these measures; see the finding's commands");
            json!({"finding": k, "reason": reason})
        })
        .collect();
    (steps, left)
}

/// Every distinct command line of the plan table and the per-finding table (for the existence test).
pub fn all_commands() -> Vec<&'static str> {
    let mut v: Vec<&'static str> = PLAN_RULES
        .iter()
        .map(|r| r.command)
        .chain(super::REMEDIES.iter().map(|r| r.command))
        .collect();
    v.sort_unstable();
    v.dedup();
    v
}

#[cfg(test)]
mod tests {
    use super::*;

    /// FYM-DG3 (a) / FYM-K1: a rule whose command drops closed hidden components cannot fire with inner parts
    /// (`inner_parts <= 0`); every clean form keeps them by default (it carries no `inner_parts: drop` and no
    /// `keep_inner_parts`), the consolidation recipe is the only dropping command.
    #[test]
    fn k1_plan_clean_forms_keep_inner_parts_and_droppers_are_guarded() {
        for r in PLAN_RULES {
            let guarded = r.when.iter().any(|c| c.measure == "inner_parts" && matches!(c.op, Op::Le) && c.value < 1.0);
            if r.drops_inner_parts {
                assert!(guarded, "{}: drops inner parts, not guarded", r.id);
            }
            if r.command.starts_with("fymesher clean") || r.command.contains("builtin:clean") {
                assert!(r.keeps_inner_parts && !r.drops_inner_parts, "{}: a clean form keeps inner parts (K1)", r.id);
                assert!(!r.command.contains("inner_parts"), "{}: the plain form is the keeping form: {}", r.id, r.command);
            }
            if r.command.contains("generated_consolidate") {
                assert!(r.drops_inner_parts, "{}: the recipe drops buried parts", r.id);
            }
        }
    }

    #[test]
    fn k1_plan_with_inner_parts_names_plain_clean_and_a_caution() {
        let m: BTreeMap<&str, f64> = [("boundary_loops", 3.0), ("inner_parts", 2.0), ("boundary_edges", 12.0)].into_iter().collect();
        let (steps, _) = plan(&m, &[("boundary_loops", 3)], 1000);
        assert_eq!(steps[0]["rule"], "few_open_loops");
        assert_eq!(steps[0]["command"], "fymesher clean <in> -o clean.glb");
        let c = steps[0]["caution"].as_str().unwrap();
        assert!(c.starts_with("this input has 2 deliberate inner part(s)") && c.contains("inner_parts: keep"), "{c}");
        let m0: BTreeMap<&str, f64> = [("boundary_loops", 3.0), ("boundary_edges", 12.0), ("components", 2.0)].into_iter().collect();
        let (s0, _) = plan(&m0, &[("boundary_loops", 3)], 1000);
        assert_eq!(s0[0]["command"], "fymesher clean <in> -o clean.glb");
        assert!(s0[0]["caution"].is_null());
        // a generated shell: the advisory caution says clean still keeps them by default and names inner_parts: drop
        let mg: BTreeMap<&str, f64> =
            [("boundary_loops", 3.0), ("inner_parts", 1.0), ("boundary_edges", 12.0), ("cavities", 4.0)].into_iter().collect();
        let (sg, _) = plan(&mg, &[("boundary_loops", 3)], 1000);
        let cg = sg[0]["caution"].as_str().unwrap();
        assert!(cg.contains("generated shell") && cg.contains("keeps them by default"), "{sg:?}");
    }

    #[test]
    fn dg3_one_component_double_shell_is_unaddressed_not_the_recipe() {
        let m: BTreeMap<&str, f64> =
            [("double_shell_area_share", 0.9), ("pair_double_shell_area_share", 0.0), ("double_shell_layers", 1.0), ("watertight", 1.0)].into_iter().collect();
        let (steps, left) = plan(&m, &[("double_shell_layers", 1)], 13758);
        assert!(steps.is_empty(), "{steps:?}");
        assert_eq!(left[0]["finding"], "double_shell_layers");
        assert!(left[0]["reason"].as_str().unwrap().contains("ONE component"));
    }
}
