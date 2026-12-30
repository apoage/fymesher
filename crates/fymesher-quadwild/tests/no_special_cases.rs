// SPDX-License-Identifier: GPL-3.0-or-later
//! Review V-FYMESHER-M3B: route B must be one general pipeline. No shape classifiers, no global axes, no per-shape
//! quad counts, no prop names in the code that decides the layout (`src/`; the not-compiled `attic_v01/` is exempt).

#[test]
fn src_has_no_shape_special_cases() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let forbidden = [
        "barrel", "cooler", "shotgun", "wooden", "cylinder", "cyl_axis", "compute_cyl", "disk_cap", "is_disk", "cap_ring", "box_class",
        "classify_box", "planar_class", "vsa", "quads per cap", "per_cap", "global axis", "global_axis", "hoop",
    ];
    let mut hits = Vec::new();
    for e in std::fs::read_dir(&dir).unwrap() {
        let p = e.unwrap().path();
        if p.extension().map(|x| x != "rs").unwrap_or(true) {
            continue;
        }
        let text = std::fs::read_to_string(&p).unwrap().to_lowercase();
        for (ln, line) in text.lines().enumerate() {
            for f in forbidden {
                if line.contains(f) {
                    hits.push(format!("{}:{}: {}", p.display(), ln + 1, f));
                }
            }
        }
    }
    assert!(hits.is_empty(), "shape-specific code in route B:\n{}", hits.join("\n"));
}

#[test]
fn src_modules_are_the_general_pipeline() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut names: Vec<String> = std::fs::read_dir(&dir).unwrap().map(|e| e.unwrap().file_name().to_string_lossy().into_owned()).collect();
    names.sort();
    assert_eq!(names, ["bimdf.rs", "driver.rs", "dynmesh.rs", "grid.rs", "layout.rs", "lib.rs", "mcf.rs", "quantize.rs", "trace.rs"]);
}
