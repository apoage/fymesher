//! FYM-STR7: the bench and the router judge the mesh that is in the file: the face count they report is the loaded
//! file's, and the file lies inside the reference's bounds.

mod str7_support;

use str7_support::*;

#[test]
fn str7_bench_score_and_run_report_the_mesh_that_is_in_the_file() {
    let d = dir("bench");
    save(&d.join("ref.obj"), &join(&[ball(1.0, 3, [0.0; 3]), ball(0.3, 2, [3.0, 0.0, 0.0])]));
    let reference = load(&d.join("ref.obj"));
    let r = fym(&d, &["run", "builtin:decimate", "ref.obj", "-o", "r", "--save", "m.obj", "--set", "decimate.target_faces=300"]);
    assert_eq!(r.code, 0, "{}", r.stderr);
    let run_json: serde_json::Value = serde_json::from_slice(&std::fs::read(d.join("r/run.json")).unwrap()).unwrap();
    for f in ["r/m.obj", "r/out.glb"] {
        let out = load(&d.join(f));
        assert_eq!(r.json["faces_out"], out.n_faces(), "stdout vs {f}");
        assert_eq!(run_json["faces_out"], out.n_faces(), "run.json vs {f}");
        assert_inside(f, &reference, &out, 0.005);
    }
    let s = fym(&d, &["bench-score", "ref.obj", "r/m.obj", "--samples", "2000"]);
    assert_eq!(s.code, 0, "{}", s.stderr);
    let out = load(&d.join("r/m.obj"));
    assert_eq!(s.json["status"], "ok", "{}", s.json);
    assert_eq!(s.json["tris_out"], out.n_faces(), "{}", s.json);
    assert_eq!(s.json["metrics"]["components_out"], parts(&out).len(), "{}", s.json);
}
