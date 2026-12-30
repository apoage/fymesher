//! FYM-FIX221: the recipe example in docs/BAKE.md section 3 runs as written.

use std::process::Command;

#[test]
fn bake_md_recipe_example_exits_0() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let doc = std::fs::read_to_string(root.join("docs/BAKE.md")).unwrap();
    let section = &doc[doc.find("## 3. Using `bake.maps`").expect("section 3")..];
    let recipe = section
        .split("```json\n")
        .nth(1)
        .expect("json block")
        .split("```")
        .next()
        .unwrap();
    let dir = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("doc_bake_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("recipe.json"), recipe).unwrap();
    let out = Command::new(env!("CARGO_BIN_EXE_fymesher"))
        .current_dir(&dir)
        .args(["run", "recipe.json"])
        .arg(root.join("examples/quickstart/icosphere.obj"))
        .args(["-o", "out"])
        .output()
        .unwrap();
    std::fs::remove_dir_all(&dir).unwrap();
    assert!(
        out.status.success(),
        "{:?}\n{}",
        out.status.code(),
        String::from_utf8_lossy(&out.stderr)
    );
}
