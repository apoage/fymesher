//! Multi-part `_low` / `_high` name matching and UDIM (`1001..1100`) tile discovery for [`crate::bake`] (Stage S5).

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use crate::{Error, Result};

/// Strip optional Blender numeric duplicate suffix (`.001`, `.002`) and `_low` / `_high` (or `-low` / `-high`,
/// `.low` / `.high`) suffix case-insensitively to obtain the canonical part stem.
pub fn canonical_part_stem(raw: &str, is_high: bool) -> String {
    let mut s = raw.trim();
    // Strip trailing Blender `.NNN` duplicate suffix if present (e.g. `lid_high.001` -> `lid_high`)
    if let Some((before, tail)) = s.rsplit_once('.') {
        if tail.len() == 3 && tail.bytes().all(|b| b.is_ascii_digit()) && !before.is_empty() {
            s = before;
        }
    }
    let low = s.to_ascii_lowercase();
    let suffixes: &[&str] = if is_high {
        &["_high", "-high", ".high", "_hi", "-hi", ".hi"]
    } else {
        &["_low", "-low", ".low", "_lo", "-lo", ".lo"]
    };
    for suf in suffixes {
        if let Some(stem) = low.strip_suffix(suf) {
            if !stem.is_empty() {
                return stem.to_string();
            }
        }
    }
    low
}

/// Extract per-face raw part names (`len == expected_faces`) from an `.obj`, `.glb`, or `.gltf` file in the exact
/// triangle emission order of [`crate::attrs::load_attrs`].
pub fn extract_face_part_names(path: &Path, expected_faces: usize, is_high: bool) -> Result<Vec<String>> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    let stems = match ext.as_str() {
        "obj" => extract_obj_part_stems(path, is_high)?,
        "glb" | "gltf" => extract_gltf_part_stems(path, is_high)?,
        _ => vec!["default".to_string(); expected_faces],
    };
    if stems.len() != expected_faces {
        return Err(Error::Invalid(format!(
            "bake --match-by-name: extracted {} face part labels from '{}', expected {expected_faces}",
            stems.len(),
            path.display()
        )));
    }
    Ok(stems)
}

fn extract_obj_part_stems(path: &Path, is_high: bool) -> Result<Vec<String>> {
    let f = std::fs::File::open(path)?;
    let mut lines = crate::attrs::obj::ContinuedLines::new(std::io::BufReader::new(f));
    let mut buf = String::new();
    let mut tight_unused = String::new();
    let mut cur_obj: Option<String> = None;
    let mut cur_grp: Option<String> = None;
    let mut cur_stem = canonical_part_stem("default", is_high);
    let mut out = Vec::new();

    while lines.next_line(&mut buf, &mut tight_unused)?.is_some() {
        let body = buf.split('#').next().unwrap_or("").trim();
        if body.is_empty() {
            continue;
        }
        let mut words = body.split_whitespace();
        match words.next() {
            Some("o") => {
                let name = words.next().unwrap_or("").trim();
                cur_obj = (!name.is_empty()).then(|| name.to_string());
                cur_grp = None;
                let active = cur_obj.as_deref().unwrap_or("default");
                cur_stem = canonical_part_stem(active, is_high);
            }
            Some("g") => {
                let name = words.next().unwrap_or("").trim();
                if !name.is_empty() && !name.eq_ignore_ascii_case("off") && !name.eq_ignore_ascii_case("default") {
                    cur_grp = Some(name.to_string());
                }
                let active = cur_obj.as_deref().or(cur_grp.as_deref()).unwrap_or("default");
                cur_stem = canonical_part_stem(active, is_high);
            }
            Some("f") => {
                let k = words.count();
                let n_tris = match k {
                    0 => 0,
                    1..=3 => 1,
                    n => n - 2,
                };
                out.extend(std::iter::repeat_n(cur_stem.clone(), n_tris));
            }
            _ => {}
        }
    }
    Ok(out)
}

fn extract_gltf_part_stems(path: &Path, is_high: bool) -> Result<Vec<String>> {
    use gltf::mesh::Mode;
    let gltf = gltf::Gltf::open(path)?;
    let doc = &gltf.document;
    let scenes: Vec<gltf::Scene> = match doc.default_scene() {
        Some(s) => vec![s],
        None => doc.scenes().collect(),
    };
    let mut out = Vec::new();
    for scene in &scenes {
        for root in scene.nodes() {
            let mut stack = vec![root];
            while let Some(node) = stack.pop() {
                if let Some(mesh) = node.mesh() {
                    let raw_name = node
                        .name()
                        .or_else(|| mesh.name())
                        .map(str::to_string)
                        .unwrap_or_else(|| format!("mesh_{}", mesh.index()));
                    let stem = canonical_part_stem(&raw_name, is_high);
                    for prim in mesh.primitives() {
                        if prim.mode() != Mode::Triangles {
                            continue;
                        }
                        let Some(pos) = prim.get(&gltf::Semantic::Positions) else {
                            continue;
                        };
                        if pos.count() == 0 || prim.indices().is_some_and(|a| a.count() == 0) {
                            continue;
                        }
                        let n_idx = prim.indices().map_or(pos.count(), |a| a.count());
                        out.extend(std::iter::repeat_n(stem.clone(), n_idx / 3));
                    }
                }
                let kids: Vec<gltf::Node> = node.children().collect();
                stack.extend(kids.into_iter().rev());
            }
        }
    }
    Ok(out)
}

/// Summary of `--match-by-name` pairing written into `bake_report.json`.
#[derive(Clone, Debug, Default, serde::Serialize, serde::Deserialize)]
pub struct PartMatchSummary {
    pub matched_parts: Vec<String>,
    pub unmatched_low_parts: Vec<String>,
    pub unmatched_high_parts: Vec<String>,
}

/// Assign shared integer `part_id`s to `high` and `low` faces based on canonical `_high` / `_low` stems.
/// Unmatched low faces receive distinct IDs that match no high faces (emitting a clear warning).
pub fn match_parts_by_name(
    high_stems: &[String],
    low_stems: &[String],
) -> (Vec<u32>, Vec<u32>, PartMatchSummary, Vec<String>) {
    let mut stem_to_id: BTreeMap<String, u32> = BTreeMap::new();
    let high_set: BTreeSet<&str> = high_stems.iter().map(String::as_str).collect();
    let low_set: BTreeSet<&str> = low_stems.iter().map(String::as_str).collect();

    let mut matched_parts = Vec::new();
    let mut unmatched_low_parts = Vec::new();
    let mut unmatched_high_parts = Vec::new();

    for &s in &low_set {
        let next = stem_to_id.len() as u32;
        stem_to_id.insert(s.to_string(), next);
        if high_set.contains(s) {
            matched_parts.push(s.to_string());
        } else {
            unmatched_low_parts.push(s.to_string());
        }
    }
    for &s in &high_set {
        if !stem_to_id.contains_key(s) {
            let next = stem_to_id.len() as u32;
            stem_to_id.insert(s.to_string(), next);
            unmatched_high_parts.push(s.to_string());
        }
    }

    let high_ids: Vec<u32> = high_stems.iter().map(|s| stem_to_id[s]).collect();
    let low_ids: Vec<u32> = low_stems.iter().map(|s| stem_to_id[s]).collect();

    let mut warnings = Vec::new();
    if !unmatched_low_parts.is_empty() {
        warnings.push(format!(
            "match-by-name: {} low part(s) had no matching high part: {}",
            unmatched_low_parts.len(),
            unmatched_low_parts.join(", ")
        ));
    }
    (
        high_ids,
        low_ids,
        PartMatchSummary {
            matched_parts,
            unmatched_low_parts,
            unmatched_high_parts,
        },
        warnings,
    )
}

/// Discover occupied UDIM tiles `(udim_id, u_offset, v_offset)` in `[0, 10) x [0, 10)` from `V-up` corner UVs.
pub fn discover_udim_tiles(corner_uvs: &[[f32; 2]]) -> Result<Vec<(u32, f64, f64)>> {
    let mut tiles: BTreeSet<(u32, u32)> = BTreeSet::new();
    for tri_uv in corner_uvs.as_chunks::<3>().0 {
        let cu = ((tri_uv[0][0] + tri_uv[1][0] + tri_uv[2][0]) / 3.0).max(0.0);
        let cv = ((tri_uv[0][1] + tri_uv[1][1] + tri_uv[2][1]) / 3.0).max(0.0);
        let ut = (cu.floor() as i32).clamp(0, 9) as u32;
        let vt = (cv.floor() as i32).clamp(0, 9) as u32;
        tiles.insert((ut, vt));
    }
    if tiles.is_empty() {
        return Err(Error::Invalid("bake --udim: low mesh has no UV triangles".into()));
    }
    Ok(tiles
        .into_iter()
        .map(|(ut, vt)| (1001 + ut + 10 * vt, ut as f64, vt as f64))
        .collect())
}
