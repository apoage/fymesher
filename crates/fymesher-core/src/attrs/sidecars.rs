//! FYM-A4 (GLM-R9 F3) / FYM-A6 / FYM-A6v: the files an attribute-loaded input READS besides the mesh file itself: the
//! `.mtl` libraries an OBJ names with `mtllib` (including line continuations), the textures those libraries reference
//! with `map_*` / `bump` / `disp` / `decal` / `refl` / `norm`, and the external buffers / images of a `.gltf` OR a
//! `.glb` whose buffers carry `uri`s. All OBJ / MTL line-continuation and operand parsing lives in [`super::obj`] (one
//! shared parser so loader and sidecar scan can never diverge). Best effort: the scan never errors and never blocks.

use super::obj::{mtl_line_protected_textures, mtllib_protected_readings, split_obj_mtllib, ContinuedLines};
use std::io::Read;
use std::path::{Path, PathBuf};

/// Largest file read for the scan (the loader has its own, larger caps and reports real errors).
const MAX_SCAN_BYTES: u64 = 256 << 20;
/// Upper bound on the collected paths (a hostile input cannot make the scan allocate without end).
const MAX_PATHS: usize = 100_000;

/// `Some((resolved, exists))` only when `raw` stays inside `dir` (no `..`, not absolute, no UNC / drive / scheme, no
/// symlink hop leaving `dir`), so the sidecar scan never opens a file outside the input directory and never feeds an
/// outside path into `refuse_overwrite`'s error message.
fn stays_inside(raw: &str, dir: &Path) -> Option<(PathBuf, bool)> {
    if raw.starts_with("//") || raw.starts_with("\\\\") {
        return None;
    }
    super::passthrough::resolve_inside("sidecar", "sidecar", "", &raw.replace('\\', "/"), dir, "", true).ok()
}

/// Paths (joined to `base`, NOT canonicalised, not required to exist) referenced by `v`'s `buffers[].uri` /
/// `images[].uri` (no `data:` URIs, only URIs staying inside `base`), percent-decoded like the loader.
fn gltf_uris(v: &serde_json::Value, base: &Path, out: &mut Vec<PathBuf>) {
    for key in ["buffers", "images"] {
        for e in v.get(key).and_then(|a| a.as_array()).into_iter().flatten() {
            if out.len() >= MAX_PATHS {
                return;
            }
            let Some(uri) = e.get("uri").and_then(|u| u.as_str()) else { continue };
            if uri.starts_with("data:") || uri.contains(['\\', ':']) {
                continue;
            }
            if let Some(dec) = crate::io::percent_decode(uri).filter(|d| !d.contains('\\') && stays_inside(d, base).is_some()) {
                out.push(base.join(dec));
            }
        }
    }
}

/// Scan a parsed glTF JSON document (from a `.gltf` file or a `.glb` JSON chunk) for external URIs.
fn scan_gltf_json(bytes: &[u8], base: &Path, out: &mut Vec<PathBuf>) {
    if let Ok(v) = serde_json::from_slice::<serde_json::Value>(bytes) {
        gltf_uris(&v, base, out);
    }
}

/// Scan a `.glb` container for external buffer / image URIs in its JSON chunk (the loader reads those buffers).
fn scan_glb(path: &Path, base: &Path, out: &mut Vec<PathBuf>) {
    let Ok(md) = std::fs::metadata(path) else { return };
    if md.len() > MAX_SCAN_BYTES {
        return;
    }
    let Ok(b) = std::fs::read(path) else { return };
    if let Some(json) = glb_json(&b) {
        scan_gltf_json(json, base, out);
    }
}

/// Collect every texture reference of an MTL library using [`super::obj::mtl_line_protected_textures`] (covering both
/// space-joined and tight-joined readings when a line had a `\` continuation).
fn scan_mtl(path: &Path, base: &Path, out: &mut Vec<PathBuf>) {
    let Ok(md) = std::fs::metadata(path) else { return };
    if !md.is_file() || md.len() > MAX_SCAN_BYTES {
        return;
    }
    let Ok(f) = std::fs::File::open(path) else { return };
    let mut lines = ContinuedLines::new(std::io::BufReader::new(f.take(MAX_SCAN_BYTES)));
    let mut space_line = String::new();
    let mut tight_line = String::new();
    let lib_dir = path.parent().unwrap_or(base);
    while out.len() < MAX_PATHS {
        let Ok(Some(continued)) = lines.next_line(&mut space_line, &mut tight_line) else { break };
        for tex in mtl_line_protected_textures(&space_line) {
            if stays_inside(&tex, lib_dir).is_some() {
                out.push(lib_dir.join(&tex));
            }
            if lib_dir != base && stays_inside(&tex, base).is_some() {
                out.push(base.join(&tex));
            }
        }
        if continued {
            for tex in mtl_line_protected_textures(&tight_line) {
                if stays_inside(&tex, lib_dir).is_some() {
                    out.push(lib_dir.join(&tex));
                }
                if lib_dir != base && stays_inside(&tex, base).is_some() {
                    out.push(base.join(&tex));
                }
            }
        }
    }
}

/// FYM-FIX307: how many animations, cameras and nodes a `.gltf` / `.glb` input declares.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SceneCounts {
    pub animations: usize,
    pub cameras: usize,
    pub nodes: usize,
}

/// [`SceneCounts`] of `path`; only the JSON is read (a `.glb`'s first chunk, not its buffers). Best effort like
/// [`input_sidecars`]: any other format or an unreadable input counts nothing.
pub fn input_scene_counts(path: &Path) -> SceneCounts {
    let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
    if !matches!(ext.as_str(), "gltf" | "glb") || !std::fs::metadata(path).is_ok_and(|m| m.is_file()) {
        return SceneCounts::default();
    }
    let read = || -> Option<serde_json::Value> {
        let mut f = std::fs::File::open(path).ok()?;
        let mut head = [0u8; 20];
        let glb = f.read_exact(&mut head).is_ok() && head.starts_with(b"glTF");
        let len = if glb {
            u64::from(u32::from_le_bytes(head[12..16].try_into().ok()?))
        } else {
            std::io::Seek::rewind(&mut f).ok()?;
            MAX_SCAN_BYTES
        };
        let mut json = Vec::new();
        f.take(len.min(MAX_SCAN_BYTES)).read_to_end(&mut json).ok()?;
        serde_json::from_slice(&json).ok()
    };
    let Some(v) = read() else { return SceneCounts::default() };
    let n = |k: &str| v.get(k).and_then(|a| a.as_array()).map_or(0, Vec::len);
    SceneCounts { animations: n("animations"), cameras: n("cameras"), nodes: n("nodes") }
}

/// A PLY header is a few lines; no more than this is read of it.
const PLY_HEADER_BYTES: u64 = 1 << 16;

/// FYM-FIX222: what `path` (OBJ / glTF / GLB / PLY) carries besides positions and faces, for the commands whose output
/// keeps only those. Best effort, like [`input_sidecars`]: an unreadable input yields nothing.
pub fn input_attribute_names(path: &Path) -> Vec<&'static str> {
    scan_attribute_names(path, &mut false)
}

// The geometry-only recipe loader does not retain the input's extra UV tables.
pub(crate) fn scan_attribute_names(path: &Path, extra_uv: &mut bool) -> Vec<&'static str> {
    const NAMES: [&str; 14] = [
        "UVs", "normals", "vertex colours", "materials", "textures", "skin weights", "morph targets", "animations",
        "cameras", "scene nodes", "lights", "glTF extensions", "extras", "groups",
    ];
    let mut has = [false; 14];
    let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
    let ok = std::fs::metadata(path).is_ok_and(|m| m.is_file() && m.len() <= MAX_SCAN_BYTES);
    match ext.as_str() {
        "obj" if ok => {
            let Ok(f) = std::fs::File::open(path) else { return Vec::new() };
            let mut r = std::io::BufReader::new(f.take(MAX_SCAN_BYTES));
            let mut line = Vec::new();
            while std::io::BufRead::read_until(&mut r, b'\n', &mut line).is_ok_and(|n| n > 0) {
                let mut it = line.split(u8::is_ascii_whitespace).filter(|t| !t.is_empty());
                match it.next() {
                    Some(b"vt") => has[0] = true,
                    Some(b"vn") => has[1] = true,
                    // `v x y z r g b` (four numbers = a weight, not a colour)
                    Some(b"v") => has[2] = has[2] || it.take_while(|t| t[0] != b'#').count() >= 6,
                    Some(b"usemtl") => has[3] = true,
                    // FYM-FIX329: object / group names and smoothing groups (`s off` / `s 0` is none)
                    Some(b"o" | b"g") => has[13] = has[13] || it.next().is_some(),
                    Some(b"s") => has[13] = has[13] || it.next().is_some_and(|t| t != b"off" && t != b"0"),
                    _ => {}
                }
                line.clear();
            }
        }
        "gltf" | "glb" if ok => {
            let Ok(b) = std::fs::read(path) else { return Vec::new() };
            let json = if ext == "gltf" { Some(&b[..]) } else { glb_json(&b) };
            let Some(Ok(v)) = json.map(serde_json::from_slice::<serde_json::Value>) else { return Vec::new() };
            let list = |v: &serde_json::Value, k: &str| v.get(k).and_then(|a| a.as_array()).cloned().unwrap_or_default();
            for mesh in list(&v, "meshes") {
                for prim in list(&mesh, "primitives") {
                    for key in prim.get("attributes").and_then(|a| a.as_object()).into_iter().flat_map(|a| a.keys()) {
                        has[0] |= key.starts_with("TEXCOORD_");
                        *extra_uv |= key.starts_with("TEXCOORD_") && key != "TEXCOORD_0";
                        has[1] |= key == "NORMAL";
                        has[2] |= key.starts_with("COLOR_");
                        has[5] |= key.starts_with("JOINTS_");
                    }
                    has[3] |= prim.get("material").is_some();
                    has[6] |= prim.get("targets").is_some();
                }
            }
            has[4] = !list(&v, "images").is_empty();
            has[7] = !list(&v, "animations").is_empty();
            // FYM-FIX328: the output is one mesh: cameras and the node hierarchy are gone too
            has[8] = !list(&v, "cameras").is_empty();
            has[9] = list(&v, "nodes").len() > 1;
            // FYM-FIX329: lights, the extensions not named above, application data
            has[10] = v.pointer("/extensions/KHR_lights_punctual/lights").and_then(|a| a.as_array()).is_some_and(|a| !a.is_empty());
            has[11] = list(&v, "extensionsUsed").iter().filter_map(|x| x.as_str()).any(|x| !named_extension(x));
            has[12] = has_extras(&v);
        }
        // FYM-FIX328: the property names of the PLY header: the ones `io_ply` reads, on `vertex` and `face` only
        "ply" if ok => {
            let Ok(f) = std::fs::File::open(path) else { return Vec::new() };
            let mut r = std::io::BufReader::new(f.take(PLY_HEADER_BYTES));
            let mut line = Vec::new();
            let mut element = Vec::new();
            while std::io::BufRead::read_until(&mut r, b'\n', &mut line).is_ok_and(|n| n > 0) {
                let it: Vec<&[u8]> = line.split(u8::is_ascii_whitespace).filter(|t| !t.is_empty()).collect();
                match it.first() {
                    Some(&b"end_header") => break,
                    Some(&b"element") => element = it.get(1).map(|n| n.to_vec()).unwrap_or_default(),
                    Some(&b"property") => match (element.as_slice(), it.last().copied()) {
                        (b"vertex", Some(b"nx")) => has[1] = true,
                        (b"vertex", Some(b"red" | b"r" | b"diffuse_red")) => has[2] = true,
                        (b"vertex", Some(b"s" | b"u" | b"texture_u" | b"texture_s")) | (b"face", Some(b"texcoord")) => has[0] = true,
                        _ => {}
                    },
                    _ => {}
                }
                line.clear();
            }
        }
        _ => {}
    }
    NAMES.into_iter().zip(has).filter_map(|(n, h)| h.then_some(n)).collect()
}

/// FYM-FIX329: extensions whose loss another name already says (materials, textures, lights), and the one that is only
/// an encoding.
fn named_extension(x: &str) -> bool {
    ["KHR_materials_", "KHR_texture_", "EXT_texture_"].iter().any(|p| x.starts_with(p))
        || matches!(x, "KHR_lights_punctual" | "KHR_mesh_quantization")
}

/// FYM-FIX329: an `extras` member anywhere in the document (serde_json bounds the nesting depth).
fn has_extras(v: &serde_json::Value) -> bool {
    match v {
        serde_json::Value::Object(o) => o.iter().any(|(k, x)| (k == "extras" && !x.is_null()) || has_extras(x)),
        serde_json::Value::Array(a) => a.iter().any(has_extras),
        _ => false,
    }
}

/// The JSON chunk of a `.glb` container.
fn glb_json(b: &[u8]) -> Option<&[u8]> {
    if b.len() < 20 || &b[0..4] != b"glTF" || &b[16..20] != b"JSON" {
        return None;
    }
    let jlen = u32::from_le_bytes([b[12], b[13], b[14], b[15]]) as usize;
    (jlen <= b.len() - 20).then(|| &b[20..20 + jlen])
}

/// Paths (joined to the input's directory, NOT canonicalised, not required to exist) of the files `path` refers to:
/// OBJ `mtllib` names (joined continuation lines, like the loader), the `map_*` textures those libraries reference,
/// and `.gltf` / `.glb` `buffers[].uri` / `images[].uri` (no `data:` URIs). Best effort: an unreadable or malformed
/// input yields what could be read; the loader reports the real error.
pub fn input_sidecars(path: &Path) -> Vec<PathBuf> {
    let base = path.parent().filter(|d| !d.as_os_str().is_empty()).unwrap_or_else(|| Path::new("."));
    let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
    let mut out = Vec::new();
    // a FIFO / device / directory input is refused by the loader's own check; opening it here could block forever
    if !std::fs::metadata(path).is_ok_and(|m| m.is_file()) {
        return out;
    }
    match ext.as_str() {
        "obj" => {
            let Ok(f) = std::fs::File::open(path) else { return out };
            let mut lines = ContinuedLines::new(std::io::BufReader::new(f.take(MAX_SCAN_BYTES)));
            let mut space_line = String::new();
            let mut tight_line = String::new();
            while out.len() < MAX_PATHS {
                let Ok(Some(continued)) = lines.next_line(&mut space_line, &mut tight_line) else { break };
                if let Some(rest) = split_obj_mtllib(&space_line) {
                    for name in mtllib_protected_readings(rest) {
                        if let Some((_, exists)) = stays_inside(&name, base) {
                            let lib = base.join(&name);
                            if exists {
                                scan_mtl(&lib, base, &mut out);
                            }
                            out.push(lib);
                        }
                    }
                }
                if continued {
                    if let Some(rest) = split_obj_mtllib(&tight_line) {
                        for name in mtllib_protected_readings(rest) {
                            if let Some((_, exists)) = stays_inside(&name, base) {
                                let lib = base.join(&name);
                                if exists {
                                    scan_mtl(&lib, base, &mut out);
                                }
                                out.push(lib);
                            }
                        }
                    }
                }
            }
        }
        "gltf" => {
            let Ok(md) = std::fs::metadata(path) else { return out };
            if md.len() > MAX_SCAN_BYTES {
                return out;
            }
            let Ok(bytes) = std::fs::read(path) else { return out };
            scan_gltf_json(&bytes, base, &mut out);
        }
        "glb" => scan_glb(path, base, &mut out),
        _ => {}
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmp(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("a4v_sidecars_{tag}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        std::fs::canonicalize(&d).unwrap() // FYM-E1: canonical once, so paths built from it compare with the canonical ones the CLI uses
    }

    #[test]
    fn obj_mtllib_continuation_and_mtl_textures_are_collected() {
        let d = tmp("cont");
        std::fs::write(d.join("lib.mtl"), "newmtl red\nKd 1 0 0\nmap_Kd tex.png\nmap_Bump -bm 0.5 sub/nrm.obj\n").unwrap();
        std::fs::write(d.join("in.obj"), "mtllib \\\nlib.mtl\nv 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n").unwrap();
        let got = input_sidecars(&d.join("in.obj"));
        assert!(got.contains(&d.join("lib.mtl")), "{got:?}");
        assert!(got.contains(&d.join("tex.png")), "{got:?}");
        assert!(got.contains(&d.join("sub/nrm.obj")), "{got:?}");
    }

    #[test]
    fn glb_external_buffer_and_image_uris_are_collected() {
        let d = tmp("glb");
        let js = br#"{"asset":{"version":"2.0"},"buffers":[{"uri":"ext.bin","byteLength":36}],"images":[{"uri":"tex.glb"}]}"#;
        let mut b = Vec::new();
        b.extend_from_slice(b"glTF");
        b.extend_from_slice(&2u32.to_le_bytes());
        b.extend_from_slice(&((12 + 8 + js.len()) as u32).to_le_bytes());
        b.extend_from_slice(&(js.len() as u32).to_le_bytes());
        b.extend_from_slice(b"JSON");
        b.extend_from_slice(js);
        std::fs::write(d.join("in.glb"), &b).unwrap();
        let got = input_sidecars(&d.join("in.glb"));
        assert_eq!(got, vec![d.join("ext.bin"), d.join("tex.glb")], "{got:?}");
    }

    #[test]
    fn a6_hostile_texture_and_library_names_are_collected_in_every_reading() {
        let d = tmp("a6");
        let long = "x".repeat(4096);
        std::fs::write(
            d.join("my lib.mtl"),
            format!(
                "newmtl red\nmap_Kd a out.mtl\nmap_Ks o#t.mtl\nmap_Ka  lead.mtl\nmap_d t s.mtl   \nmap_Ns\ttab\tname.mtl\n\
                 map_Bump -bm\nbump w\\in s.mtl\nrefl -type sphere \"q out.mtl\"\nmap_Kd -s 1 1 1 {long}.png\n"
            ),
        )
        .unwrap();
        std::fs::write(d.join("in.obj"), "mtllib my lib.mtl\nmtllib a.mtl b.mtl # c.mtl\nmtllib o#t2.mtl\nv 0 0 0\n").unwrap();
        let got = input_sidecars(&d.join("in.obj"));
        for want in [
            "my lib.mtl", "my", "lib.mtl", "a.mtl", "b.mtl", "c.mtl", "o#t2.mtl", "o", // libraries, every reading
            "a out.mtl", "o#t.mtl", " lead.mtl", "t s.mtl", "tab\tname.mtl", "-bm", "w\\in s.mtl", "w/in s.mtl",
            "\"q out.mtl\"", "q out.mtl",
        ] {
            assert!(got.contains(&d.join(want)), "{want:?} missing from {got:?}");
        }
        assert!(got.contains(&d.join(format!("{long}.png"))));
    }

    #[test]
    fn a10v_sidecar_scan_never_opens_or_collects_paths_outside_input_dir() {
        let d = tmp("a10v_escape");
        let ind = d.join("in");
        let outd = d.join("outside");
        std::fs::create_dir_all(&ind).unwrap();
        std::fs::create_dir_all(&outd).unwrap();
        std::fs::write(outd.join("secret.mtl"), "newmtl s\nmap_Kd SENTINEL_OUTSIDE.png\n").unwrap();
        #[cfg(unix)]
        std::os::unix::fs::symlink(outd.join("secret.mtl"), ind.join("link_out.mtl")).unwrap();
        std::fs::write(ind.join("ok.mtl"), "newmtl r\nKd 1 0 0\nmap_Kd keep.png\nmap_Ke ../outside/escape.png\n").unwrap();
        std::fs::write(
            ind.join("in.obj"),
            "mtllib ok.mtl # ../outside/secret.mtl\nmtllib ../outside/secret.mtl\nmtllib /etc/passwd\nmtllib link_out.mtl\nv 0 0 0\n",
        )
        .unwrap();
        let got = input_sidecars(&ind.join("in.obj"));
        assert!(got.contains(&ind.join("ok.mtl")), "{got:?}");
        assert!(got.contains(&ind.join("keep.png")), "{got:?}");
        for p in &got {
            let s = p.to_string_lossy();
            assert!(p.starts_with(&ind), "path outside ind collected: {p:?}");
            assert!(!p.components().any(|c| c == std::path::Component::ParentDir), "'..' collected: {p:?}");
            assert!(!s.contains("SENTINEL_OUTSIDE"), "outside mtl was opened and scanned: {p:?}");
            assert!(!s.contains("passwd"), "absolute path collected: {p:?}");
            assert!(!s.contains("link_out.mtl"), "outside symlink collected: {p:?}");
        }
    }
}
