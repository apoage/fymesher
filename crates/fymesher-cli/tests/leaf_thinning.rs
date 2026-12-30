use std::process::Command;

#[test]
fn only_explicit_whole_leaves_are_thinned() {
    let dir = std::env::temp_dir().join(format!("leaf360-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let input = dir.join("loose.obj");
    let mut obj = String::from(
        "vt 0 0\nvt 0.6 0\nvt 0.7 0\nvt 0.6 1\nv 0 0 0\nv 100 0 0\nv 0 0 -1\nf 1/1 2/1 3/1\n",
    );
    for i in 1..=12 {
        let x = i * 5;
        let a = i * 3 + 1;
        obj += &format!(
            "v {x} 1 0\nv {} 2 0\nv {x} 2 0\nf {a}/2 {}/3 {}/4\n",
            x + 1,
            a + 1,
            a + 2
        );
    }
    std::fs::write(&input, obj).unwrap();
    let run = |n: usize, rect: &str| {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_fymesher"));
        cmd.args(["run", "builtin:decimate"])
            .arg(&input)
            .arg("-o")
            .arg(dir.join(n.to_string()))
            .args([
                "--attributes",
                "--set",
                &format!("decimate.target_faces={n}"),
            ]);
        if !rect.is_empty() {
            cmd.args([
                "--set",
                &format!(r#"decimate.thin_leaves={{"uv":[{rect}],"seed":17}}"#),
            ]);
        }
        cmd.output().unwrap()
    };
    // Loose pieces on an ordinary non-plant do not activate thinning.
    let normal = run(6usize, "");
    assert!(!String::from_utf8_lossy(&normal.stderr).contains("thin_leaves"));
    assert!(
        serde_json::from_slice::<serde_json::Value>(&normal.stdout).unwrap()["decimate"][0]
            .get("thin_leaves")
            .is_none()
    );
    for rect in ["0.65,0,1,1", "0.8,0,1,1", "0,0,1,1"] {
        let bad = run(5, rect);
        assert!(
            !bad.status.success() && String::from_utf8_lossy(&bad.stderr).contains("thin_leaves")
        );
    }
    let mut previous = Vec::new();
    for n in [3, 7, 11] {
        let o = run(n, "0.5,0,1,1");
        let msg = String::from_utf8_lossy(&o.stderr);
        assert!(o.status.success(), "{msg}");
        assert!(msg.contains("thin_leaves"));
        let report: serde_json::Value = serde_json::from_slice(&o.stdout).unwrap();
        let r = &report["decimate"][0]["thin_leaves"];
        assert_eq!(r["removed"], 13 - n);
        let scale = (12.0 / (n - 1) as f64).sqrt().min(2.0);
        assert!((r["scale"].as_f64().unwrap() - scale).abs() < 1e-14);
        let (mesh, wedges) =
            fymesher_core::attrs::load_gltf_attrs(&dir.join(n.to_string()).join("out.glb"))
                .unwrap();
        assert_eq!(mesh.n_faces(), n);
        assert_eq!(wedges.uv0.len(), 3 * n);
        let ids = r["kept_first_faces"].as_array().unwrap();
        assert_eq!(ids.len(), n - 1);
        for (i, id) in ids.iter().enumerate() {
            let (a, b, _) = mesh.tri(i + 1);
            assert_eq!(a, [5. * id.as_f64().unwrap(), 1., 0.]);
            assert!((b[1] - 1. - scale).abs() < 1e-6);
        }
        assert!(ids.starts_with(&previous));
        previous = ids.clone();
    }
    std::fs::remove_dir_all(dir).unwrap();
}
