//! FYM-A6 (audit D7 P3-1): the normal-opposition refusal is what keeps the thin-torus fixture clean (mutant switch
//! `check_normals: false` brings the defect back), and the report counts it.

use fymesher_core::attrs::decimate::*;

#[path = "support/a6_normals.rs"]
mod fixture;

fn sweep(check: bool) -> Vec<(usize, usize, usize, usize, usize)> {
    let mut out = Vec::new();
    for (nu, nv, r) in [(16, 64, 0.05), (12, 64, 0.04), (16, 48, 0.08)] {
        let (m, w) = fixture::torus(nu, nv, 1.0, r);
        for frac in [0.10, 0.04] {
            let target = ((m.n_faces() as f64) * frac) as usize;
            let (dp, mut ap) = decimate_params_from_json(&serde_json::json!({ "target_faces": target })).unwrap();
            ap.check_normals = check;
            ap.normal_fix = NormalFix::Refuse; // FYM-A8: the refusal path (the default `repair` never refuses here)
            ap.rederive_normals = false; // FYM-A8: carried normals (the default re-derivation would hide the defect)
            let o = decimate_attrs(&m, &w, &dp, &ap).unwrap();
            let opp = fixture::opposed_corners(&o.mesh, &o.attrs);
            assert_eq!(o.report.normals_opposed_out, opp, "report counter = independent counter");
            assert_eq!(o.report.normals_opposed_in, 0);
            let per_pass: usize = o.report.passes.iter().map(|p| p.refused_normal_flip).sum();
            assert_eq!(per_pass, o.report.refused_normal_flip, "per-pass counts add up");
            out.push((target, o.mesh.n_faces(), opp, o.report.refused_normal_flip, usize::from(o.report.budget_reached)));
        }
    }
    out
}

#[test]
fn mutant_normal_check_off_brings_opposed_corners_back() {
    let on = sweep(true);
    let off = sweep(false);
    assert!(on.iter().all(|x| x.2 == 0), "check on: {on:?}");
    assert!(on.iter().any(|x| x.3 > 0), "the check must actually refuse something on this fixture: {on:?}");
    assert!(off.iter().any(|x| x.2 > 0), "check off must show the defect (else the fixture does not test it): {off:?}");
    assert!(off.iter().all(|x| x.3 == 0), "{off:?}");
    eprintln!("a6 on (target, faces, opposed, refused, budget): {on:?}\na6 off: {off:?}");
}
