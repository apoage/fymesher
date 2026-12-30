//! CLI integration tests for `fymesher bake` (FYM-BK3): JSON contract, map files, 1-line CPU fallback, and safe
//! output refusals.

#![allow(clippy::field_reassign_with_default, clippy::needless_range_loop)]

use std::path::PathBuf;
use std::process::Command;

use fymesher_core::primitives::icosphere;
use serde_json::Value;

fn cli_exe() -> &'static str {
    env!("CARGO_BIN_EXE_fymesher")
}

fn make_temp_dir(tag: &str) -> PathBuf {
    let base = std::env::var_os("TMPDIR")
        .map(PathBuf::from)
        .unwrap_or_else(std::env::temp_dir);
    let d = base.join(format!("bk3_cli_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

#[test]
fn bake_cli_writes_s1_maps_report_and_handles_refusals() {
    let tmp = make_temp_dir("s1");
    let high_p = tmp.join("high.glb");
    let low_raw_p = tmp.join("low_no_uv.glb");
    let low_uv_p = tmp.join("low_uv.glb");

    fymesher_core::io::save_glb(&high_p, &icosphere(1.0, 3)).unwrap();
    fymesher_core::io::save_glb(&low_raw_p, &icosphere(1.0, 1)).unwrap();

    // Unwrap low_raw -> low_uv via `fymesher uv`
    let uv_st = Command::new(cli_exe())
        .args([
            "uv",
            low_raw_p.to_str().unwrap(),
            "-o",
            low_uv_p.to_str().unwrap(),
            "--texture-size",
            "64",
        ])
        .output()
        .unwrap();
    assert!(uv_st.status.success(), "uv unwrap failed: {}", String::from_utf8_lossy(&uv_st.stderr));

    // 1. Missing UV without --auto-unwrap -> exit 2
    let no_uv_out = tmp.join("no_uv_out");
    let bad_uv = Command::new(cli_exe())
        .args([
            "bake",
            "--high",
            high_p.to_str().unwrap(),
            "--low",
            low_raw_p.to_str().unwrap(),
            "-o",
            no_uv_out.to_str().unwrap(),
            "--size",
            "64",
        ])
        .output()
        .unwrap();
    assert_eq!(bad_uv.status.code(), Some(2));

    // 2. Full S1 map set: normal,height,color,position,id
    let out_dir = tmp.join("maps_s1");
    let ok = Command::new(cli_exe())
        .args([
            "bake",
            "--high",
            high_p.to_str().unwrap(),
            "--low",
            low_uv_p.to_str().unwrap(),
            "-o",
            out_dir.to_str().unwrap(),
            "--maps",
            "normal,height,color,position,id",
            "--size",
            "64",
            "--tile-size",
            "32",
            "--margin-px",
            "4",
        ])
        .output()
        .unwrap();
    assert!(
        ok.status.success(),
        "bake failed ({:?}): {}",
        ok.status.code(),
        String::from_utf8_lossy(&ok.stderr)
    );
    let rep: Value = serde_json::from_slice(&ok.stdout).expect("valid JSON on stdout");
    assert_eq!(rep["schema"], "fymesher.bake.report.v1");
    assert_eq!(rep["size"], 64);
    for fname in [
        "normal.png",
        "height.png",
        "color.png",
        "position.png",
        "id.png",
        "low_baked.glb",
        "bake_report.json",
    ] {
        assert!(out_dir.join(fname).is_file(), "missing {fname}");
    }
    assert_eq!(rep["maps"]["height"]["midlevel"], 0.5);

    // 3. Symlinked output directory refused (exit 2)
    #[cfg(unix)]
    {
        let real_d = tmp.join("real_d");
        std::fs::create_dir_all(&real_d).unwrap();
        let sym_d = tmp.join("sym_d");
        std::os::unix::fs::symlink(&real_d, &sym_d).unwrap();
        let sym_res = Command::new(cli_exe())
            .args([
                "bake",
                "--high",
                high_p.to_str().unwrap(),
                "--low",
                low_uv_p.to_str().unwrap(),
                "-o",
                sym_d.to_str().unwrap(),
                "--size",
                "32",
            ])
            .output()
            .unwrap();
        assert_eq!(sym_res.status.code(), Some(2), "symlink output dir must exit 2");
        assert_eq!(std::fs::read_dir(&real_d).unwrap().count(), 0);
    }

    // 4. `--probe-only` runs without `-o` and without UVs on `--low`
    let probe_res = Command::new(cli_exe())
        .args([
            "bake",
            "--high",
            high_p.to_str().unwrap(),
            "--low",
            low_raw_p.to_str().unwrap(),
            "--probe-only",
        ])
        .output()
        .unwrap();
    assert!(
        probe_res.status.success(),
        "probe-only failed: {}",
        String::from_utf8_lossy(&probe_res.stderr)
    );
    let pdoc: Value = serde_json::from_slice(&probe_res.stdout).expect("valid probe JSON");
    assert_eq!(pdoc["schema"], "fymesher.bake.probe.v1");
    assert_eq!(pdoc["low_faces"], 80);

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn bk3v_default_cage_is_auto_and_survey_stays_selectable() {
    // FYM-BK3v decision: the surveyed cage loses to Blender's uniform cage on 2 public models (pre-registered
    // si-shuttle-discovery -1.28 dB, the lane's baseball hat -1.72 dB lit PSNR) while `auto` passes all 7 comparable
    // models; `auto` is the default, `--cage survey` stays available.
    let tmp = make_temp_dir("cage_default");
    let high_p = tmp.join("high.glb");
    let low_p = tmp.join("low.glb");
    fymesher_core::io::save_glb(&high_p, &icosphere(1.0, 3)).unwrap();
    fymesher_core::io::save_glb(&low_p, &icosphere(1.0, 1)).unwrap();
    let cases: [(&str, &[&str], &str); 3] =
        [("plain", &[], "auto"), ("params", &["--params", r#"{"size": 32}"#], "auto"), ("survey", &["--cage", "survey"], "survey")];
    for (tag, extra, want) in cases {
        let out = tmp.join(tag);
        let mut args: Vec<String> = [
            "bake", "--high", high_p.to_str().unwrap(), "--low", low_p.to_str().unwrap(), "-o", out.to_str().unwrap(),
            "--size", "32", "--maps", "normal", "--auto-unwrap", "--no-glb", "--backend", "cpu",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        args.extend(extra.iter().map(|s| s.to_string()));
        let o = Command::new(cli_exe()).args(&args).output().unwrap();
        assert!(o.status.success(), "{tag}: {}", String::from_utf8_lossy(&o.stderr));
        let rep: Value = serde_json::from_slice(&std::fs::read(out.join("bake_report.json")).unwrap()).unwrap();
        assert_eq!(rep["cage"]["mode"], want, "{tag}: {}", rep["cage"]);
    }
    let _ = std::fs::remove_dir_all(&tmp);
}

/// FYM-FIX36: the WATERTIGHT post-condition reads back the low_baked.glb THIS bake emitted. A `--udim` bake emits no
/// GLB (core `udim_suffix.is_some()` -> `low_baked_glb = None`, report `glb = null`), so a stale low_baked.glb left in
/// a reused `-o` directory by an earlier run must neither be read back (garbage -> was exit 2 "cannot read back") nor
/// checked (closed --low vs stale open mesh -> was a false exit 3). Stale files stay untouched (no cleanup policy).
/// The single-atlas bake still checks its freshly written GLB (exit 3 when forced open, 0 with --allow-open), and
/// `--no-glb` still runs no check.
#[test]
#[cfg_attr(not(debug_assertions), ignore = "uses FYMESHER_DEBUG_TEST_FORCE_OPEN, compiled only under cfg(debug_assertions)")]
fn fix36_udim_bake_ignores_stale_low_baked_glb_in_reused_out_dir() {
    let tmp = make_temp_dir("fix36_stale_glb");
    let high_p = tmp.join("high.glb");
    let low_raw_p = tmp.join("low_no_uv.glb");
    let low_uv_p = tmp.join("low_uv.glb");
    fymesher_core::io::save_glb(&high_p, &icosphere(1.0, 3)).unwrap();
    fymesher_core::io::save_glb(&low_raw_p, &icosphere(1.0, 1)).unwrap();
    let uv_st = Command::new(cli_exe())
        .args(["uv", low_raw_p.to_str().unwrap(), "-o", low_uv_p.to_str().unwrap(), "--texture-size", "64"])
        .output()
        .unwrap();
    assert!(uv_st.status.success(), "uv unwrap failed: {}", String::from_utf8_lossy(&uv_st.stderr));

    // A valid but OPEN stale mesh (one face of the closed icosphere dropped)
    let mut open_m = icosphere(1.0, 1);
    open_m.triangles.pop();
    let open_p = tmp.join("open.glb");
    fymesher_core::io::save_glb(&open_p, &open_m).unwrap();
    let open_bytes = std::fs::read(&open_p).unwrap();
    let garbage: &[u8] = b"stale bytes from an earlier run, not a GLB";

    let run = |out: &std::path::Path, extra: &[&str], force_open: bool| {
        let mut args: Vec<String> = [
            "bake", "--high", high_p.to_str().unwrap(), "--low", low_uv_p.to_str().unwrap(), "-o", out.to_str().unwrap(),
            "--size", "32", "--maps", "normal", "--backend", "cpu",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        args.extend(extra.iter().map(|s| s.to_string()));
        let mut c = Command::new(cli_exe());
        c.args(&args);
        if force_open {
            c.env("FYMESHER_DEBUG_TEST_FORCE_OPEN", "1");
        } else {
            c.env_remove("FYMESHER_DEBUG_TEST_FORCE_OPEN");
        }
        let o = c.output().unwrap();
        let rep: Value = serde_json::from_slice(&o.stdout).unwrap_or(Value::Null);
        (o.status.code(), rep, String::from_utf8_lossy(&o.stderr).to_string())
    };

    // 1. --udim into a reused dir holding a stale garbage / stale open low_baked.glb (also with the forced-open hook,
    //    which would turn ANY read-back into exit 3): exit 0, no watertight_check, report glb null, stale file intact.
    for (tag, stale, force_open) in [
        ("garbage", garbage, false),
        ("open", open_bytes.as_slice(), false),
        ("open_forced", open_bytes.as_slice(), true),
    ] {
        let out = tmp.join(format!("udim_{tag}"));
        std::fs::create_dir_all(&out).unwrap();
        std::fs::write(out.join("low_baked.glb"), stale).unwrap();
        let (code, rep, err) = run(&out, &["--udim"], force_open);
        assert_eq!(code, Some(0), "{tag}: --udim must not read back a stale low_baked.glb it did not write: {err}");
        assert!(rep.get("watertight_check").is_none(), "{tag}: no mesh emitted -> no check: {}", rep["watertight_check"]);
        assert!(rep["glb"].is_null(), "{tag}: --udim emits no GLB: {}", rep["glb"]);
        assert_eq!(rep["udim_tiles"], serde_json::json!([1001]), "{tag}");
        assert!(out.join("normal.1001.png").is_file(), "{tag}: missing normal.1001.png");
        assert!(out.join("bake_report.json").is_file(), "{tag}: missing bake_report.json");
        assert_eq!(std::fs::read(out.join("low_baked.glb")).unwrap(), stale, "{tag}: stale file must stay untouched");
    }

    // 2. Single atlas into a reused dir holding a stale OPEN low_baked.glb: the fresh GLB overwrites it and IS checked
    //    (watertight, exit 0); forced open -> exit 3 with opened=true; --allow-open -> exit 0, allow_open=true.
    let out = tmp.join("atlas_reused");
    std::fs::create_dir_all(&out).unwrap();
    std::fs::write(out.join("low_baked.glb"), &open_bytes).unwrap();
    let (code, rep, err) = run(&out, &[], false);
    assert_eq!(code, Some(0), "single atlas: {err}");
    assert_eq!(rep["glb"], "low_baked.glb");
    let w = &rep["watertight_check"];
    assert_eq!((w["watertight"].as_bool(), w["opened"].as_bool()), (Some(true), Some(false)), "fresh GLB checked: {w}");
    assert_ne!(std::fs::read(out.join("low_baked.glb")).unwrap(), open_bytes, "fresh GLB must replace the stale one");
    let (code, rep, err) = run(&out, &[], true);
    assert_eq!(code, Some(3), "single atlas forced open must exit 3: {err}");
    let w = &rep["watertight_check"];
    assert_eq!((w["opened"].as_bool(), w["allow_open"].as_bool()), (Some(true), Some(false)), "{w}");
    let (code, rep, err) = run(&out, &["--allow-open"], true);
    assert_eq!(code, Some(0), "single atlas forced open + --allow-open: {err}");
    assert_eq!(rep["watertight_check"]["allow_open"], true);

    // 3. --no-glb into a reused dir holding stale garbage: no GLB emitted, no check, stale file intact.
    let out = tmp.join("noglb_reused");
    std::fs::create_dir_all(&out).unwrap();
    std::fs::write(out.join("low_baked.glb"), garbage).unwrap();
    let (code, rep, err) = run(&out, &["--no-glb"], true);
    assert_eq!(code, Some(0), "--no-glb: {err}");
    assert!(rep.get("watertight_check").is_none(), "--no-glb: {}", rep["watertight_check"]);
    assert!(rep["glb"].is_null());
    assert_eq!(std::fs::read(out.join("low_baked.glb")).unwrap(), garbage);

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn fix282_tiled_uv_error_names_fymesher_uv_and_auto_unwrap_scope() {
    use std::fmt::Write as _;
    let tmp = make_temp_dir("fix282_tiled_uv");
    let high_p = tmp.join("high.glb");
    let high = icosphere(1.0, 2);
    let low = icosphere(1.0, 1);
    fymesher_core::io::save_glb(&high_p, &high).unwrap();

    let write_uv_obj = |name: &str, u_lo: f64, u_hi: f64, v_lo: f64, v_hi: f64| -> PathBuf {
        let p = tmp.join(name);
        let mut s = String::new();
        for v in &low.positions {
            writeln!(s, "v {} {} {}", v[0], v[1], v[2]).unwrap();
        }
        let mut vt = 0usize;
        for f in &low.triangles {
            let a = vt + 1;
            let b = vt + 2;
            let c = vt + 3;
            vt += 3;
            writeln!(s, "vt {u_lo} {v_lo}").unwrap();
            writeln!(s, "vt {u_hi} {v_lo}").unwrap();
            writeln!(s, "vt {} {v_hi}", 0.5 * (u_lo + u_hi)).unwrap();
            writeln!(s, "f {}/{a} {}/{b} {}/{c}", f[0] + 1, f[1] + 1, f[2] + 1).unwrap();
        }
        std::fs::write(&p, s).unwrap();
        p
    };

    let neg_pos = write_uv_obj("neg_pos.obj", -0.5, 1.5, -0.25, 1.25);
    let udim_ok = write_uv_obj("udim_ok.obj", 0.1, 1.9, 0.1, 0.9);
    let too_big = write_uv_obj("too_big.obj", 0.1, 11.0, 0.1, 0.9);

    for (tag, low_p, extra, want_outside, want_udim) in [
        ("neg_pos_plain", &neg_pos, &[][..], "outside [0, 1]", false),
        ("neg_pos_auto", &neg_pos, &["--auto-unwrap"][..], "outside [0, 1]", false),
        ("udim_ok_auto", &udim_ok, &["--auto-unwrap"][..], "outside [0, 1]", true),
        ("too_big_plain", &too_big, &[][..], "outside [0, 1]", false),
        ("neg_pos_udim", &neg_pos, &["--udim"][..], "UDIM range", true),
        ("neg_pos_udim_auto", &neg_pos, &["--udim", "--auto-unwrap"][..], "UDIM range", true),
    ] {
        let out = tmp.join(tag);
        let mut args = vec![
            "bake".to_string(),
            "--high".to_string(),
            high_p.to_str().unwrap().to_string(),
            "--low".to_string(),
            low_p.to_str().unwrap().to_string(),
            "-o".to_string(),
            out.to_str().unwrap().to_string(),
            "--size".to_string(),
            "32".to_string(),
            "--maps".to_string(),
            "normal".to_string(),
            "--no-glb".to_string(),
            "--backend".to_string(),
            "cpu".to_string(),
        ];
        args.extend(extra.iter().map(|s| s.to_string()));
        let o = Command::new(cli_exe()).args(&args).output().unwrap();
        let err = String::from_utf8_lossy(&o.stderr);
        assert_eq!(o.status.code(), Some(2), "{tag}: expected exit 2, got {:?}: {err}", o.status.code());
        assert!(err.contains(want_outside), "{tag}: missing {want_outside:?}: {err}");
        assert!(err.contains("fymesher uv"), "{tag}: must name `fymesher uv`: {err}");
        assert!(
            err.contains("--auto-unwrap only runs when the low mesh has no UVs"),
            "{tag}: must explain --auto-unwrap scope: {err}"
        );
        if tag.starts_with("neg_pos_plain") || tag.starts_with("neg_pos_auto") || tag == "too_big_plain" {
            assert!(!err.contains("--udim"), "{tag}: must not suggest --udim when outside [0, 10]: {err}");
        } else if want_udim && !extra.contains(&"--udim") {
            assert!(err.contains("--udim"), "{tag}: should still mention --udim for UDIM-range UVs: {err}");
        }
    }

    // Running `fymesher uv` first makes baking succeed.
    let low_uv = tmp.join("low_uv.glb");
    let uv_o = Command::new(cli_exe())
        .args(["uv", neg_pos.to_str().unwrap(), "-o", low_uv.to_str().unwrap(), "--texture-size", "64"])
        .output()
        .unwrap();
    assert!(uv_o.status.success(), "uv failed: {}", String::from_utf8_lossy(&uv_o.stderr));
    let bake_o = Command::new(cli_exe())
        .args([
            "bake", "--high", high_p.to_str().unwrap(), "--low", low_uv.to_str().unwrap(),
            "-o", tmp.join("ok").to_str().unwrap(), "--size", "32", "--maps", "normal", "--no-glb", "--backend", "cpu",
        ])
        .output()
        .unwrap();
    assert!(bake_o.status.success(), "bake after uv failed: {}", String::from_utf8_lossy(&bake_o.stderr));

    // `--auto-unwrap` help names `fymesher uv`.
    let help = Command::new(cli_exe()).args(["bake", "--help"]).output().unwrap();
    assert!(help.status.success());
    let h = String::from_utf8_lossy(&help.stdout);
    let idx = h.find("--auto-unwrap").expect("--auto-unwrap in help");
    let snippet = &h[idx..(idx + 280).min(h.len())];
    assert!(snippet.contains("fymesher uv") && snippet.contains("outside [0, 1]"), "--auto-unwrap help: {snippet}");

    let _ = std::fs::remove_dir_all(&tmp);
}
