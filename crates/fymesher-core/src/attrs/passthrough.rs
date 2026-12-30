//! FYM-W1: material passthrough for `--attributes`. The glTF input's `materials`, `textures`, `images` and `samplers`
//! are kept as JSON and written back VERBATIM (`extensions` / `extras` included, e.g. `KHR_texture_transform` inside a
//! textureInfo or a `KHR_materials_*` block), re-indexed to the materials that survive; `extensionsUsed` /
//! `extensionsRequired` are filtered to what the output still references. Image bytes held in a bufferView are copied
//! byte for byte; an image with a relative file URI keeps pointing at the SAME file, rewritten relative to the output
//! location (or is embedded with [`SaveOptions::embed_images`]). An OBJ input's `.mtl` statements are kept per material
//! and written back verbatim (texture file names rewritten relative to the output `.mtl`); OBJ -> GLB maps `Kd`, `d`,
//! `map_Kd`, `Ke`, `map_Ke`, `Pr`, `Pm`.

use crate::io::inv;
use serde_json::{Map, Value};
use std::collections::{BTreeSet, HashMap};
use std::path::{Component, Path, PathBuf};

/// Largest image file embedded into an output GLB (1 GiB).
pub const MAX_EMBED_IMAGE_BYTES: u64 = 1 << 30;

/// FYM-W1v (OQ2): material / texture extensions that carry no geometry / buffer / accessor semantics and are passed
/// through verbatim as JSON on `--attributes`.
pub const PASSTHROUGH_REQUIRED_EXTENSIONS: &[&str] = &[
    "EXT_texture_webp",
    "KHR_materials_anisotropy",
    "KHR_materials_clearcoat",
    "KHR_materials_diffuse_transmission",
    "KHR_materials_dispersion",
    "KHR_materials_emissive_strength",
    "KHR_materials_ior",
    "KHR_materials_iridescence",
    "KHR_materials_pbrSpecularGlossiness",
    "KHR_materials_sheen",
    "KHR_materials_specular",
    "KHR_materials_transmission",
    "KHR_materials_unlit",
    "KHR_materials_volume",
    "KHR_texture_basisu",
    "KHR_texture_transform",
];

/// Writer options of the attribute writers.
#[derive(Clone, Debug, PartialEq)]
pub struct SaveOptions {
    /// Copy images that the input references by relative file URI into the output GLB (default `true` for `.glb` so
    /// every `.glb` output is self-contained and re-loadable by fymesher and Blender; `false` = `--link-images`, keep
    /// relative URIs and refuse when the rewritten URI would need a `..` component).
    pub embed_images: bool,
}

impl Default for SaveOptions {
    fn default() -> Self {
        Self { embed_images: true }
    }
}

/// The glTF input's material side, verbatim (see the module doc).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct GltfMaterialSource {
    pub materials: Vec<Value>,
    pub textures: Vec<Value>,
    pub images: Vec<Value>,
    pub samplers: Vec<Value>,
    pub extensions_used: Vec<String>,
    pub extensions_required: Vec<String>,
    /// Per image: the bytes of its bufferView (`None` for URI images).
    pub image_bytes: Vec<Option<Vec<u8>>>,
    /// Per image with a relative file URI: the file it names (input directory resolved; may not exist).
    pub image_files: Vec<Option<PathBuf>>,
    /// Per entry of [`super::WedgeAttrs::materials`]: the input material index (`None` = no material).
    pub src_of: Vec<Option<usize>>,
}

/// The `.mtl` statements of one OBJ material (everything after its `newmtl` line, comments and blank lines dropped).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct MtlBlock {
    /// Directory of the `.mtl` library the block came from (texture names are relative to it).
    pub lib_dir: PathBuf,
    pub lines: Vec<String>,
}

/// Per entry of [`super::WedgeAttrs::materials`], its `.mtl` block (`None`: not defined in any library).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ObjMaterialSource {
    pub blocks: Vec<Option<MtlBlock>>,
}

fn as_index(v: &Value) -> Option<usize> {
    v.as_u64().and_then(|x| usize::try_from(x).ok())
}

fn arr(root: &Value, key: &str) -> Vec<Value> {
    root.get(key).and_then(Value::as_array).cloned().unwrap_or_default()
}

/// Every `(index, texCoord)` of the textureInfo objects inside `v` (any key ending in `Texture` outside `"extras"`
/// whose value is an object with an integer `index`; `texCoord` defaults to 0, a `KHR_texture_transform.texCoord`
/// overrides it).
fn tex_infos(v: &Value, out: &mut Vec<(u64, u64)>) {
    match v {
        Value::Object(m) => {
            for (k, x) in m {
                if k == "extras" {
                    continue;
                }
                if k.ends_with("Texture") {
                    if let Some(i) = x.get("index").and_then(Value::as_u64) {
                        let tc = x
                            .pointer("/extensions/KHR_texture_transform/texCoord")
                            .and_then(Value::as_u64)
                            .or_else(|| x.get("texCoord").and_then(Value::as_u64))
                            .unwrap_or(0);
                        out.push((i, tc));
                    }
                }
                tex_infos(x, out);
            }
        }
        Value::Array(a) => a.iter().for_each(|x| tex_infos(x, out)),
        _ => {}
    }
}

/// Does glTF material `m` sample a texture through `TEXCOORD_<set>`?
pub(crate) fn samples_uv(m: &Value, set: usize) -> bool {
    let mut infos = Vec::new();
    tex_infos(m, &mut infos);
    infos.iter().any(|&(_, tc)| tc == set as u64)
}

/// Validate every `*Texture` object inside material `m_idx` (excluding `"extras"`): `index` must be a valid integer
/// `< n_tex` (rejecting `-1`, `2^32`, non-integers in extension slots too) and any `texCoord` must be a non-negative
/// integer.
fn validate_mat_textures(fmt: &str, m_idx: usize, v: &Value, n_tex: usize) -> crate::Result<()> {
    match v {
        Value::Object(m) => {
            for (k, x) in m {
                if k == "extras" {
                    continue;
                }
                if k.ends_with("Texture") {
                    if let Some(o) = x.as_object() {
                        if let Some(idx_val) = o.get("index") {
                            if as_index(idx_val).is_none_or(|i| i >= n_tex) {
                                return Err(inv(fmt, format!("material {m_idx} {k} names texture {idx_val} of {n_tex}")));
                            }
                        }
                        if let Some(tc_val) = o.get("texCoord") {
                            if as_index(tc_val).is_none() {
                                return Err(inv(fmt, format!("material {m_idx} {k} texCoord {tc_val} is not a non-negative integer")));
                            }
                        }
                        if let Some(tc_val) = x.pointer("/extensions/KHR_texture_transform/texCoord") {
                            if as_index(tc_val).is_none() {
                                return Err(inv(
                                    fmt,
                                    format!("material {m_idx} {k} KHR_texture_transform.texCoord {tc_val} is not a non-negative integer"),
                                ));
                            }
                        }
                    }
                }
                validate_mat_textures(fmt, m_idx, x, n_tex)?;
            }
        }
        Value::Array(a) => {
            for x in a {
                validate_mat_textures(fmt, m_idx, x, n_tex)?;
            }
        }
        _ => {}
    }
    Ok(())
}

fn remap_tex_infos(v: &mut Value, f: &mut dyn FnMut(u64) -> u64) {
    match v {
        Value::Object(m) => {
            for (k, x) in m.iter_mut() {
                if k == "extras" {
                    continue;
                }
                if k.ends_with("Texture") {
                    if let Some(o) = x.as_object_mut() {
                        if let Some(i) = o.get("index").and_then(Value::as_u64) {
                            o.insert("index".into(), f(i).into());
                        }
                    }
                }
                remap_tex_infos(x, f);
            }
        }
        Value::Array(a) => a.iter_mut().for_each(|x| remap_tex_infos(x, f)),
        _ => {}
    }
}

/// Names of every extension object (`"extensions": {NAME: ...}`) inside `v`.
fn ext_names(v: &Value, out: &mut BTreeSet<String>) {
    match v {
        Value::Object(m) => {
            if let Some(Value::Object(e)) = m.get("extensions") {
                out.extend(e.keys().cloned());
            }
            m.values().for_each(|x| ext_names(x, out));
        }
        Value::Array(a) => a.iter().for_each(|x| ext_names(x, out)),
        _ => {}
    }
}

/// The image indices a texture names: `source` and every `extensions.<EXT>.source` (KHR_texture_basisu,
/// EXT_texture_webp, ...), as mutable slots.
fn texture_sources(t: &mut Value) -> Vec<&mut Value> {
    let mut out = Vec::new();
    let Some(o) = t.as_object_mut() else { return out };
    let (mut src, mut ext) = (None, None);
    for (k, v) in o.iter_mut() {
        match k.as_str() {
            "source" => src = Some(v),
            "extensions" => ext = Some(v),
            _ => {}
        }
    }
    out.extend(src);
    if let Some(Value::Object(e)) = ext {
        for v in e.values_mut() {
            if let Some(s) = v.as_object_mut().and_then(|o| o.get_mut("source")) {
                out.push(s);
            }
        }
    }
    out
}

fn is_win_drive(s: &str) -> bool {
    s.as_bytes().get(1) == Some(&b':') && s.as_bytes()[0].is_ascii_alphabetic()
}

fn has_uri_scheme(s: &str) -> bool {
    let Some((scheme, _)) = s.split_once(':') else { return false };
    scheme.len() >= 2
        && scheme.as_bytes()[0].is_ascii_alphabetic()
        && scheme.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'+' | b'-' | b'.'))
}

fn inside_root(p: &Path, root: &Path) -> bool {
    p.starts_with(root)
}

/// FYM-E1 / FYM-E1v: the absolute symlink target `target` relative to the canonical `root`, comparing canonical with
/// canonical from `/` downward. Stops at the first prefix of `target` that enters `root` so every component below
/// `root` (including an intermediate symlink that bounces outside and back, or `..`) is still walked hop by hop.
fn canonical_sub(target: &Path, root: &Path) -> Option<PathBuf> {
    if let Ok(sub) = target.strip_prefix(root) {
        return Some(sub.to_path_buf());
    }
    let ancs: Vec<&Path> = target.ancestors().collect();
    for &anc in ancs.iter().rev() {
        if anc.as_os_str().is_empty() {
            continue;
        }
        let real = std::fs::canonicalize(anc).ok()?;
        if let Ok(sub) = real.strip_prefix(root) {
            let rest = target.strip_prefix(anc).ok()?;
            return Some(sub.join(rest));
        }
    }
    None
}

/// Resolve an image's relative file URI against the input directory `base` with the buffer-URI rules (no scheme, no
/// NUL / newline, no UNC / backslash / Windows drive path, not absolute, no `..`, not leaving the directory through a
/// symlink at any hop, regular file when it exists). Returns the file (canonical when it exists) and whether it exists.
fn resolve_image_uri(fmt: &str, i: usize, uri: &str, base: &Path) -> crate::Result<(PathBuf, bool)> {
    let label = format!("image {i} uri");
    let shown = shown_name(uri);
    let rule = "image URIs must stay inside the glTF file's directory";
    let refuse = |why: &str| inv(fmt, format!("{label} '{shown}' refused: {why} ({rule})"));
    if uri.starts_with("//") || uri.starts_with("\\\\") {
        return Err(refuse("UNC / network path"));
    }
    if uri.contains('\\') {
        return Err(refuse("backslash in URI"));
    }
    if uri.contains(':') {
        return Err(refuse("scheme not supported (only data: URIs and relative paths)"));
    }
    let rel = crate::io::percent_decode(uri).ok_or_else(|| inv(fmt, format!("{label} '{shown}' is not valid percent-encoded UTF-8")))?;
    if rel.contains('\\') {
        return Err(refuse("backslash in URI"));
    }
    if rel.contains(':') && !is_win_drive(&rel) {
        return Err(refuse("scheme not supported (only data: URIs and relative paths)"));
    }
    resolve_inside(fmt, &label, &shown, &rel, base, rule, false)
}

/// Resolve a texture operand of an OBJ `.mtl` library (`map_Kd`, `map_Ke`, ... after its options) against the
/// library's directory `base` with the SAME rule as [`resolve_image_uri`] (FYM-A10 / FYM-A10v, GLM-R11 F1): no NUL /
/// newline, no URI scheme, no UNC / Windows drive path, not absolute, no `..`, not leaving the directory through a
/// symlink at any hop. A backslash is a path separator in MTL files (converted to `/` first, as the writers do).
/// Returns the file and whether it exists.
pub(crate) fn resolve_mtl_texture(fmt: &str, name: &str, base: &Path) -> crate::Result<(PathBuf, bool)> {
    let shown = shown_name(name);
    let rule = "texture names must stay inside the OBJ's directory";
    if name.starts_with("//") || name.starts_with("\\\\") {
        return Err(inv(fmt, format!("texture '{shown}' refused: UNC / network path ({rule})")));
    }
    resolve_inside(fmt, "texture", &shown, &name.replace('\\', "/"), base, rule, true)
}

fn shown_name(raw: &str) -> String {
    let escaped: String = raw.escape_debug().collect();
    match escaped.char_indices().nth(200) {
        Some((at, _)) => format!("{}...", &escaped[..at]),
        None => escaped,
    }
}

/// The checks common to image URIs, MTL texture names, and sidecar scans, on the decoded relative path `rel`.
///
/// Walks every component hop-by-hop from canonical `base`, expanding symlinks via `read_link` (at most 40 hops) so no
/// intermediate symlink hop, symlinked directory, dangling symlink, or trailing `/.` (`link.png/.`) can leave `root` or
/// mask an outside symlink behind `NotFound` / `ENOTDIR` / `ENAMETOOLONG`. `lenient` (MTL textures) treats
/// `ENAMETOOLONG` (`errno 36`) on a segment whose resolved prefix is already inside `root` as a missing file.
pub(crate) fn resolve_inside(
    fmt: &str,
    label: &str,
    shown: &str,
    rel: &str,
    base: &Path,
    rule: &str,
    lenient: bool,
) -> crate::Result<(PathBuf, bool)> {
    let refuse = |why: &str| inv(fmt, format!("{label} '{shown}' refused: {why} ({rule})"));
    if rel.contains('\0') {
        return Err(refuse("contains a NUL"));
    }
    if rel.contains(['\n', '\r']) {
        return Err(refuse("contains a newline"));
    }
    if rel.starts_with("//") || rel.starts_with("\\\\") {
        return Err(refuse("UNC / network path"));
    }
    if is_win_drive(rel) {
        return Err(refuse("Windows drive path"));
    }
    if has_uri_scheme(rel) {
        return Err(refuse("scheme not supported (only relative paths)"));
    }
    let relp = Path::new(rel);
    if relp.is_absolute() || relp.components().any(|c| matches!(c, Component::RootDir | Component::Prefix(_))) {
        return Err(refuse("absolute path"));
    }
    if relp.components().any(|c| c == Component::ParentDir) {
        return Err(refuse("'..' component"));
    }
    let dir_suffix = rel.is_empty() || rel == "." || rel.ends_with('/') || rel.ends_with("/.");
    let base = if base.as_os_str().is_empty() { Path::new(".") } else { base };
    let root = std::fs::canonicalize(base).map_err(|e| inv(fmt, format!("{label}: directory '{}': {e}", base.display())))?;
    let mut todo: std::collections::VecDeque<std::ffi::OsString> = std::collections::VecDeque::new();
    for c in relp.components() {
        if let Component::Normal(s) = c {
            todo.push_back(s.to_os_string());
        }
    }
    let mut cur = root.clone();
    let mut exists = true;
    let mut hops = 0usize;
    while let Some(seg) = todo.pop_front() {
        if seg == "." || seg.is_empty() {
            continue;
        }
        if seg == ".." {
            if !exists || !cur.pop() || !inside_root(&cur, &root) {
                return Err(refuse("resolves outside the directory through a symlink"));
            }
            continue;
        }
        if !exists {
            cur.push(seg);
            continue;
        }
        let next = cur.join(&seg);
        match std::fs::symlink_metadata(&next) {
            Ok(smd) if smd.file_type().is_symlink() => {
                hops += 1;
                if hops > 40 {
                    return Err(inv(fmt, format!("{label} '{shown}': too many levels of symbolic links")));
                }
                let target = std::fs::read_link(&next).map_err(|e| inv(fmt, format!("{label} '{shown}': {e}")))?;
                let rem = if target.is_absolute() || target.components().any(|c| matches!(c, Component::RootDir | Component::Prefix(_))) {
                    // FYM-E1 / FYM-E1v: compare canonical with canonical from `/` downward; the tail below `root` is
                    // walked again hop by hop so intermediate symlinks and `..` cannot bounce outside or mask escapes.
                    match canonical_sub(&target, &root) {
                        Some(sub) => {
                            cur.clone_from(&root);
                            sub
                        }
                        None => return Err(refuse("resolves outside the directory through a symlink")),
                    }
                } else {
                    target
                };
                let mut head = Vec::new();
                for c in rem.components() {
                    match c {
                        Component::CurDir => {}
                        Component::ParentDir => head.push(std::ffi::OsString::from("..")),
                        Component::Normal(s) => head.push(s.to_os_string()),
                        Component::RootDir | Component::Prefix(_) => {
                            return Err(refuse("resolves outside the directory through a symlink"));
                        }
                    }
                }
                for item in head.into_iter().rev() {
                    todo.push_front(item);
                }
            }
            Ok(smd) => {
                if (!todo.is_empty() || dir_suffix) && !smd.is_dir() {
                    return Err(inv(fmt, format!("{label} '{shown}' is not a regular file")));
                }
                cur = next;
                if !inside_root(&cur, &root) {
                    return Err(refuse("resolves outside the directory through a symlink"));
                }
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                exists = false;
                cur = next;
            }
            Err(e) if lenient && e.raw_os_error() == Some(36) => {
                exists = false;
                cur = next;
            }
            Err(e) => return Err(inv(fmt, format!("{label} '{shown}': {e}"))),
        }
    }
    if !inside_root(&cur, &root) {
        return Err(refuse("resolves outside the directory through a symlink"));
    }
    if dir_suffix && (exists || !lenient) {
        return Err(inv(fmt, format!("{label} '{shown}' is not a regular file")));
    }
    if exists {
        let md = std::fs::metadata(&cur).map_err(|e| inv(fmt, format!("{label} '{shown}': {e}")))?;
        if !md.is_file() {
            return Err(inv(fmt, format!("{label} '{shown}' is not a regular file")));
        }
    }
    Ok((cur, exists))
}

/// Build the material source of a glTF input from its JSON (`json`), its loaded buffers and its directory. Every
/// index the writer will follow is checked here (images -> bufferViews -> buffers with byte spans, textures ->
/// images / samplers including extension `source`s, materials' textureInfos -> textures): a dangling one is an Err.
pub(crate) fn gltf_source(
    fmt: &str,
    json: &[u8],
    buffers: &[gltf::buffer::Data],
    base: &Path,
    src_of: Vec<Option<usize>>,
    notes: &mut Vec<String>,
) -> crate::Result<GltfMaterialSource> {
    let root: Value = serde_json::from_slice(json).map_err(|e| inv(fmt, format!("invalid JSON: {e}")))?;
    let strings = |key: &str| -> Vec<String> {
        root.get(key).and_then(Value::as_array).into_iter().flatten().filter_map(|s| s.as_str().map(str::to_owned)).collect()
    };
    let mut s = GltfMaterialSource {
        materials: arr(&root, "materials"),
        textures: arr(&root, "textures"),
        images: arr(&root, "images"),
        samplers: arr(&root, "samplers"),
        extensions_used: strings("extensionsUsed"),
        extensions_required: strings("extensionsRequired"),
        src_of,
        ..Default::default()
    };
    let views = arr(&root, "bufferViews");
    let buf_len: Vec<usize> = arr(&root, "buffers").iter().map(|b| b.get("byteLength").and_then(as_index).unwrap_or(0)).collect();
    for (i, im) in s.images.iter().enumerate() {
        if let Some(bv) = im.get("bufferView") {
            let j = as_index(bv).ok_or_else(|| inv(fmt, format!("image {i} bufferView is not an index")))?;
            let v = views.get(j).ok_or_else(|| inv(fmt, format!("image {i} names bufferView {j} of {}", views.len())))?;
            let b = v.get("buffer").and_then(as_index).ok_or_else(|| inv(fmt, format!("bufferView {j} has no buffer")))?;
            let off = v.get("byteOffset").map_or(Some(0), as_index).ok_or_else(|| inv(fmt, format!("bufferView {j} byteOffset is not an index")))?;
            let len = v.get("byteLength").and_then(as_index).ok_or_else(|| inv(fmt, format!("bufferView {j} has no byteLength")))?;
            let data = buffers.get(b).ok_or_else(|| inv(fmt, format!("image {i} bufferView {j} names buffer {b} of {}", buffers.len())))?;
            let have = data.0.len().min(buf_len.get(b).copied().unwrap_or(0));
            let end = off.checked_add(len).filter(|&e| e <= have).ok_or_else(|| {
                inv(fmt, format!("image {i} bufferView {j} reads outside buffer {b} (offset {off} + length {len} > {have} bytes)"))
            })?;
            let mut bytes = Vec::new();
            bytes.try_reserve_exact(len).map_err(|_| inv(fmt, format!("cannot allocate memory for image {i} ({len} bytes)")))?;
            bytes.extend_from_slice(&data.0[off..end]);
            s.image_bytes.push(Some(bytes));
            s.image_files.push(None);
        } else if let Some(uri) = im.get("uri").and_then(Value::as_str).filter(|u| !u.starts_with("data:")) {
            let (file, exists) = resolve_image_uri(fmt, i, uri, base)?;
            if !exists {
                notes.push(format!("gltf: image {i} file '{}' not found: its URI is still rewritten relative to the output", file.display()));
            }
            s.image_bytes.push(None);
            s.image_files.push(Some(file));
        } else {
            s.image_bytes.push(None);
            s.image_files.push(None);
        }
    }
    let (n_img, n_smp, n_tex) = (s.images.len(), s.samplers.len(), s.textures.len());
    for (t, tex) in s.textures.iter_mut().enumerate() {
        if let Some(smp) = tex.get("sampler") {
            if as_index(smp).is_none_or(|k| k >= n_smp) {
                return Err(inv(fmt, format!("texture {t} names sampler {smp} of {n_smp}")));
            }
        }
        for src in texture_sources(tex) {
            if as_index(src).is_none_or(|k| k >= n_img) {
                return Err(inv(fmt, format!("texture {t} names image {src} of {n_img}")));
            }
        }
    }
    for (m, mat) in s.materials.iter().enumerate() {
        validate_mat_textures(fmt, m, mat, n_tex)?;
    }
    Ok(s)
}

/// `(material, set) -> bool`: does input material `material` sample UV set `set` (any textureInfo of it, including
/// extension ones, with that `texCoord` / `KHR_texture_transform.texCoord`)? Without JSON: always true (conservative).
pub(crate) fn uv_set_sampler(json: Option<&[u8]>) -> impl Fn(usize, usize) -> bool {
    let sets: Option<Vec<Vec<u64>>> = json.and_then(|j| serde_json::from_slice::<Value>(j).ok()).map(|root| {
        arr(&root, "materials")
            .iter()
            .map(|m| {
                let mut v = Vec::new();
                tex_infos(m, &mut v);
                v.into_iter().map(|(_, tc)| tc).collect()
            })
            .collect()
    });
    move |m, set| sets.as_ref().is_none_or(|s| s.get(m).is_none_or(|v| v.contains(&(set as u64))))
}

/// Lexically normalised absolute form (`.` dropped, `..` pops).
fn normalise(p: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for c in p.components() {
        match c {
            Component::CurDir => {}
            Component::ParentDir => {
                out.pop();
            }
            c => out.push(c),
        }
    }
    out
}

/// `to` relative to the directory `from` (both absolute), with `/` separators.
fn relative_path(from: &Path, to: &Path) -> String {
    let (a, b) = (normalise(from), normalise(to));
    let a: Vec<_> = a.components().collect();
    let b: Vec<_> = b.components().collect();
    let common = a.iter().zip(&b).take_while(|(x, y)| x == y).count();
    let mut parts: Vec<String> = std::iter::repeat_n("..".to_string(), a.len() - common).collect();
    parts.extend(b[common..].iter().map(|c| c.as_os_str().to_string_lossy().into_owned()));
    parts.join("/")
}

/// Percent-encode a relative path for a glTF URI (RFC 3986 path characters kept, `/` kept).
fn uri_encode(s: &str) -> String {
    let mut o = String::with_capacity(s.len());
    for &b in s.as_bytes() {
        let keep = b.is_ascii_alphanumeric() || b"-._~!$&'()*+,;=@/".contains(&b);
        if keep {
            o.push(b as char);
        } else {
            o.push_str(&format!("%{b:02X}"));
        }
    }
    o
}

/// The directory a writer at `path` writes into, absolute (canonical up to the deepest existing ancestor so pre-create
/// validation also works before `create_dir_all`).
pub(crate) fn out_dir(path: &Path) -> crate::Result<PathBuf> {
    let d = path.parent().filter(|d| !d.as_os_str().is_empty()).unwrap_or_else(|| Path::new("."));
    if let Ok(c) = std::fs::canonicalize(d) {
        return Ok(c);
    }
    let abs = if d.is_absolute() {
        normalise(d)
    } else {
        let cwd = std::env::current_dir().map_err(|e| crate::Error::Invalid(format!("attributes: current directory: {e}")))?;
        normalise(&cwd.join(d))
    };
    let mut cur = abs.as_path();
    let mut tail = Vec::new();
    while !cur.as_os_str().is_empty() {
        if let Ok(c) = std::fs::canonicalize(cur) {
            let mut res = c;
            for seg in tail.into_iter().rev() {
                res.push(seg);
            }
            return Ok(normalise(&res));
        }
        if let Some(name) = cur.file_name() {
            tail.push(name.to_os_string());
        }
        match cur.parent() {
            Some(p) if p != cur => cur = p,
            _ => break,
        }
    }
    Err(crate::Error::Invalid(format!("attributes: output directory '{}' cannot be resolved", d.display())))
}

fn guess_mime(path: &Path, bytes: &[u8]) -> Option<&'static str> {
    if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
        return Some("image/png");
    }
    if bytes.starts_with(&[0xFF, 0xD8, 0xFF]) {
        return Some("image/jpeg");
    }
    if bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WEBP" {
        return Some("image/webp");
    }
    if bytes.starts_with(b"\xABKTX 20\xBB") {
        return Some("image/ktx2");
    }
    match path.extension().and_then(|e| e.to_str()).map(str::to_ascii_lowercase).as_deref() {
        Some("png") => Some("image/png"),
        Some("jpg" | "jpeg") => Some("image/jpeg"),
        Some("webp") => Some("image/webp"),
        Some("ktx2") => Some("image/ktx2"),
        _ => None,
    }
}

/// Read an image file for embedding (regular file, at most [`MAX_EMBED_IMAGE_BYTES`]).
fn read_image_file(file: &Path) -> crate::Result<Vec<u8>> {
    use std::io::Read;
    let e = |m: String| crate::Error::Invalid(format!("attributes: --embed-images: {m}"));
    let md = std::fs::metadata(file).map_err(|x| e(format!("image file '{}': {x}", file.display())))?;
    if !md.is_file() {
        return Err(e(format!("image file '{}' is not a regular file", file.display())));
    }
    if md.len() > MAX_EMBED_IMAGE_BYTES {
        return Err(e(format!("image file '{}' is {} bytes, more than the {MAX_EMBED_IMAGE_BYTES}-byte cap", file.display(), md.len())));
    }
    let f = std::fs::File::open(file).map_err(|x| e(format!("image file '{}': {x}", file.display())))?;
    let mut v = Vec::new();
    f.take(MAX_EMBED_IMAGE_BYTES).read_to_end(&mut v).map_err(|x| e(format!("image file '{}': {x}", file.display())))?;
    Ok(v)
}

/// GLB output side: the JSON arrays to put into the document; image bytes are appended to `bin` as new bufferViews.
#[derive(Default)]
pub(crate) struct GltfMatOut {
    pub materials: Vec<Value>,
    pub textures: Vec<Value>,
    pub images: Vec<Value>,
    pub samplers: Vec<Value>,
    pub extensions_used: Vec<String>,
    pub extensions_required: Vec<String>,
}

fn push_image_bytes(bin: &mut Vec<u8>, views: &mut Vec<Value>, bytes: &[u8]) -> usize {
    while !bin.len().is_multiple_of(4) {
        bin.push(0);
    }
    let from = bin.len();
    bin.extend_from_slice(bytes);
    views.push(serde_json::json!({"buffer": 0, "byteOffset": from, "byteLength": bytes.len()}));
    views.len() - 1
}

/// Emit an image that names a file: embedded (`opts.embed_images`, default for `.glb`) or a URI relative to `out_dir`
/// (`--link-images`, refused when the relative URI would require a `..` component).
fn file_image(o: &mut Map<String, Value>, file: &Path, out_dir: &Path, opts: &SaveOptions, bin: &mut Vec<u8>, views: &mut Vec<Value>) -> crate::Result<()> {
    if opts.embed_images {
        let bytes = read_image_file(file)?;
        let mime = o.get("mimeType").and_then(Value::as_str).map(str::to_owned).or_else(|| guess_mime(file, &bytes).map(str::to_owned));
        let Some(mime) = mime else {
            return Err(crate::Error::Invalid(format!(
                "attributes: --embed-images: image file '{}' has no mimeType and is not PNG / JPEG / WebP / KTX2",
                file.display()
            )));
        };
        o.remove("uri");
        o.insert("mimeType".into(), mime.into());
        o.insert("bufferView".into(), push_image_bytes(bin, views, &bytes).into());
    } else {
        let rel = relative_path(out_dir, file);
        if Path::new(&rel).components().any(|c| c == Component::ParentDir) {
            return Err(crate::Error::Invalid(format!(
                "attributes: --link-images: image '{}' lies outside output directory '{}' (relative URI '{rel}' would need '..', which fymesher refuses to reload; omit --link-images to embed images into the GLB)",
                file.display(),
                out_dir.display()
            )));
        }
        o.insert("uri".into(), uri_encode(&rel).into());
    }
    Ok(())
}

/// The material side of a GLB written from a glTF input: material `k` of the output = input material
/// `src.src_of[used_mids[k]]` verbatim (`{}` for "no material"); textures / images / samplers that a surviving written
/// material references, in first-use order, re-indexed.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_gltf(
    src: &GltfMaterialSource,
    used_mids: &[usize],
    out_dir: &Path,
    opts: &SaveOptions,
    n_uv_sets: usize,
    bin: &mut Vec<u8>,
    views: &mut Vec<Value>,
    notes: &mut Vec<String>,
) -> crate::Result<GltfMatOut> {
    let mut out = GltfMatOut::default();
    let mut tex_map: HashMap<u64, u64> = HashMap::new();
    let mut tex_order: Vec<usize> = Vec::new();
    let mut max_tc = None::<u64>;
    for &mid in used_mids {
        let s = &src.src_of[mid];
        let mut m = match s {
            Some(i) => src.materials[*i].clone(),
            None => Value::Object(Map::new()),
        };
        let mut infos = Vec::new();
        tex_infos(&m, &mut infos);
        for (_, tc) in &infos {
            max_tc = Some(max_tc.map_or(*tc, |x: u64| x.max(*tc)));
        }
        remap_tex_infos(&mut m, &mut |i| {
            let n = tex_map.len() as u64;
            *tex_map.entry(i).or_insert_with(|| {
                tex_order.push(i as usize);
                n
            })
        });
        out.materials.push(m);
    }
    if let Some(tc) = max_tc.filter(|&tc| tc as usize >= n_uv_sets) {
        notes.push(format!(
            "gltf: a material samples TEXCOORD_{tc} but the output carries {n_uv_sets} UV set(s) (the set was not on every face, or beyond TEXCOORD_{})",
            super::MAX_EXTRA_UV_SETS
        ));
    }
    let mut img_map: HashMap<usize, usize> = HashMap::new();
    let mut img_order: Vec<usize> = Vec::new();
    let mut smp_map: HashMap<usize, usize> = HashMap::new();
    let mut smp_order: Vec<usize> = Vec::new();
    for &t in &tex_order {
        let mut tex = src.textures[t].clone();
        for slot in texture_sources(&mut tex) {
            let i = as_index(slot).expect("checked at load");
            let n = img_map.len();
            let k = *img_map.entry(i).or_insert_with(|| {
                img_order.push(i);
                n
            });
            *slot = k.into();
        }
        if let Some(o) = tex.as_object_mut() {
            if let Some(i) = o.get("sampler").and_then(as_index) {
                let n = smp_map.len();
                let k = *smp_map.entry(i).or_insert_with(|| {
                    smp_order.push(i);
                    n
                });
                o.insert("sampler".into(), k.into());
            }
        }
        out.textures.push(tex);
    }
    for &i in &img_order {
        let mut im = src.images[i].clone();
        if let Some(o) = im.as_object_mut() {
            if let Some(bytes) = &src.image_bytes[i] {
                o.insert("bufferView".into(), push_image_bytes(bin, views, bytes).into());
            } else if let Some(file) = &src.image_files[i] {
                file_image(o, file, out_dir, opts, bin, views)?;
            }
        }
        out.images.push(im);
    }
    out.samplers = smp_order.iter().map(|&i| src.samplers[i].clone()).collect();
    let mut used = BTreeSet::new();
    for v in out.materials.iter().chain(&out.textures).chain(&out.images).chain(&out.samplers) {
        ext_names(v, &mut used);
    }
    out.extensions_used = src.extensions_used.iter().filter(|e| used.contains(*e)).cloned().collect();
    // an extension used but not declared in the input stays undeclared there too: declare it (glTF requires it)
    for e in &used {
        if !out.extensions_used.contains(e) {
            out.extensions_used.push(e.clone());
        }
    }
    out.extensions_required = src.extensions_required.iter().filter(|e| used.contains(*e)).cloned().collect();
    let dropped: Vec<&String> = src.extensions_used.iter().filter(|e| !used.contains(*e)).collect();
    if !dropped.is_empty() {
        notes.push(format!(
            "gltf: extensions not referenced by the written materials are not declared: {}",
            dropped.iter().map(|s| s.as_str()).collect::<Vec<_>>().join(", ")
        ));
    }
    Ok(out)
}

// ---------------------------------------------------------------------------------------------------------- OBJ / MTL

/// Split an MTL statement into keyword, the text before the texture file name, and the file name (texture
/// statements only).
pub(crate) fn mtl_texture_parts(line: &str) -> Option<(&str, &str, &str)> {
    let body = line.trim_start();
    let kw_end = body.find(char::is_whitespace)?;
    let (kw, rest) = body.split_at(kw_end);
    if !super::obj::is_mtl_texture_keyword(kw) {
        return None;
    }
    let name = super::obj::mtl_map_operand(rest)?;
    let at = name.as_ptr() as usize - rest.as_ptr() as usize;
    Some((kw, &rest[..at], name))
}

/// An MTL block for the output `.mtl` in `out_dir`: statements verbatim, texture file names that are relative to the
/// input library rewritten relative to `out_dir` (absolute names are kept).
pub(crate) fn mtl_block_lines(b: &MtlBlock, out_dir: &Path) -> Vec<String> {
    b.lines
        .iter()
        .map(|l| match mtl_texture_parts(l) {
            Some((kw, opts, name)) if !Path::new(name).is_absolute() => {
                let file = b.lib_dir.join(name.replace('\\', "/"));
                format!("{kw}{opts}{}", relative_path(out_dir, &file))
            }
            _ => l.clone(),
        })
        .collect()
}

fn mtl_floats(b: &MtlBlock, kw: &str) -> Option<Vec<f64>> {
    b.lines.iter().rev().find_map(|l| {
        let mut it = l.split_whitespace();
        (it.next() == Some(kw)).then(|| it.filter_map(|t| t.parse::<f64>().ok()).filter(|x| x.is_finite()).collect())
    })
}

fn mtl_texture<'a>(b: &'a MtlBlock, kw: &str) -> Option<&'a str> {
    b.lines.iter().rev().find_map(|l| mtl_texture_parts(l).filter(|(k, _, _)| *k == kw).map(|(_, _, n)| n))
}

/// OBJ -> GLB materials: `Kd` (+ `d` / `Tr` alpha) -> baseColorFactor, `map_Kd` -> baseColorTexture, `Ke` ->
/// emissiveFactor, `map_Ke` -> emissiveTexture, `Pr` / `Pm` -> roughnessFactor / metallicFactor (OBJ has no
/// metallic default: 0 when a block exists). Not mapped (noted): `map_Bump` / `bump` / `norm` (an OBJ bump map is a
/// height map, not a tangent-space normal map), `map_Ks`, `map_d`, `map_Pr`, `map_Pm`, `disp`, `refl`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_obj_as_gltf(
    w: &super::WedgeAttrs,
    src: &ObjMaterialSource,
    used_mids: &[usize],
    out_dir: &Path,
    opts: &SaveOptions,
    bin: &mut Vec<u8>,
    views: &mut Vec<Value>,
    notes: &mut Vec<String>,
) -> crate::Result<GltfMatOut> {
    let mut out = GltfMatOut::default();
    let mut unmapped = BTreeSet::new();
    let mut tex_of_file: HashMap<PathBuf, usize> = HashMap::new();
    let mut texture = |name: &str, lib_dir: &Path, out: &mut GltfMatOut, bin: &mut Vec<u8>, views: &mut Vec<Value>| -> crate::Result<usize> {
        let (file, _) = resolve_mtl_texture("obj", name, lib_dir)?;
        if let Some(&t) = tex_of_file.get(&file) {
            return Ok(t);
        }
        let mut o = Map::new();
        file_image(&mut o, &file, out_dir, opts, bin, views)?;
        out.images.push(Value::Object(o));
        out.textures.push(serde_json::json!({"source": out.images.len() - 1}));
        tex_of_file.insert(file, out.textures.len() - 1);
        Ok(out.textures.len() - 1)
    };
    for &i in used_mids {
        let r = &w.materials[i];
        let mut o = Map::new();
        if let Some(n) = &r.name {
            o.insert("name".into(), n.clone().into());
        }
        let mut pbr = Map::new();
        let block = src.blocks.get(i).and_then(Option::as_ref);
        let mut c = r.base_color;
        if let Some(b) = block {
            let alpha = mtl_floats(b, "d").and_then(|v| v.first().copied()).or_else(|| mtl_floats(b, "Tr").and_then(|v| v.first().map(|t| 1.0 - t)));
            if let (Some(a), Some(cc)) = (alpha, c.as_mut()) {
                cc[3] = a.clamp(0.0, 1.0) as f32;
            } else if let Some(a) = alpha {
                c = Some([1.0, 1.0, 1.0, a.clamp(0.0, 1.0) as f32]);
            }
            if c.is_some_and(|c| c[3] < 1.0) {
                o.insert("alphaMode".into(), "BLEND".into());
            }
            if let Some(n) = mtl_texture(b, "map_Kd") {
                let t = texture(n, &b.lib_dir, &mut out, bin, views)?;
                pbr.insert("baseColorTexture".into(), serde_json::json!({"index": t}));
                if r.base_color.is_none() && c.is_none() {
                    c = Some([1.0; 4]);
                }
            }
            pbr.insert("metallicFactor".into(), mtl_floats(b, "Pm").and_then(|v| v.first().copied()).unwrap_or(0.0).into());
            if let Some(r) = mtl_floats(b, "Pr").and_then(|v| v.first().copied()) {
                pbr.insert("roughnessFactor".into(), r.into());
            }
            if let Some(ke) = mtl_floats(b, "Ke").filter(|v| v.len() >= 3) {
                o.insert("emissiveFactor".into(), serde_json::json!([ke[0], ke[1], ke[2]]));
            }
            if let Some(n) = mtl_texture(b, "map_Ke") {
                let t = texture(n, &b.lib_dir, &mut out, bin, views)?;
                o.insert("emissiveTexture".into(), serde_json::json!({"index": t}));
                o.entry("emissiveFactor").or_insert(serde_json::json!([1.0, 1.0, 1.0]));
            }
            for l in &b.lines {
                if let Some((kw, _, _)) = mtl_texture_parts(l) {
                    if kw != "map_Kd" && kw != "map_Ke" {
                        unmapped.insert(kw.to_string());
                    }
                }
            }
        }
        if let Some(c) = c {
            pbr.insert("baseColorFactor".into(), serde_json::json!(c));
        }
        if !pbr.is_empty() {
            o.insert("pbrMetallicRoughness".into(), Value::Object(pbr));
        }
        out.materials.push(Value::Object(o));
    }
    if !unmapped.is_empty() {
        notes.push(format!(
            "obj->glb: MTL statements not mapped to glTF: {} (only Kd, d/Tr, map_Kd, Ke, map_Ke, Pr, Pm are)",
            unmapped.into_iter().collect::<Vec<_>>().join(", ")
        ));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn relative_paths_and_uri_encoding() {
        assert_eq!(relative_path(Path::new("/a/b/out"), Path::new("/a/b/in/t x.png")), "../in/t x.png");
        assert_eq!(relative_path(Path::new("/a/b"), Path::new("/a/b/t.png")), "t.png");
        assert_eq!(uri_encode("../in/t x%:#.png"), "../in/t%20x%25%3A%23.png");
    }

    #[test]
    fn texture_infos_are_found_in_core_and_extension_slots() {
        let m: Value = serde_json::from_str(
            r#"{"pbrMetallicRoughness":{"baseColorTexture":{"index":2,"extensions":{"KHR_texture_transform":{"texCoord":1}}}},
                "normalTexture":{"index":0,"texCoord":0},
                "extensions":{"KHR_materials_sheen":{"sheenColorTexture":{"index":1,"texCoord":1}}}}"#,
        )
        .unwrap();
        let mut v = Vec::new();
        tex_infos(&m, &mut v);
        v.sort();
        assert_eq!(v, vec![(0, 0), (1, 1), (2, 1)]);
        let mut names = BTreeSet::new();
        ext_names(&m, &mut names);
        assert_eq!(names.into_iter().collect::<Vec<_>>(), vec!["KHR_materials_sheen", "KHR_texture_transform"]);
    }

    #[test]
    fn mtl_texture_lines_are_rewritten_relative_to_the_output() {
        let b = MtlBlock {
            lib_dir: PathBuf::from("/in/lib"),
            lines: vec!["Kd 1 0 0".into(), "map_Kd -s 1 1 1 tex/my tex.png".into(), "map_Bump /abs/n.png".into()],
        };
        assert_eq!(
            mtl_block_lines(&b, Path::new("/out")),
            vec!["Kd 1 0 0".to_string(), "map_Kd -s 1 1 1 ../in/lib/tex/my tex.png".into(), "map_Bump /abs/n.png".into()]
        );
    }

    /// FYM-E1 (AUD2 finding E1): a directory reached through a symlinked ANCESTOR (e.g. `CARGO_TARGET_DIR` or TMPDIR on
    /// a symlink) must not turn an absolute symlink target spelled through that ancestor into a refusal: the guard
    /// compares canonical with canonical. The safety property stays: an absolute target spelled through the same alias
    /// that leaves the directory is still refused, and so is one that re-enters through an alias of a sibling.
    #[test]
    fn e1_absolute_symlink_targets_through_a_symlinked_ancestor_compare_canonical_with_canonical() {
        use std::os::unix::fs::symlink;
        let top = std::env::temp_dir().join(format!("fym_e1_resolve_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&top);
        let real = top.join("real");
        std::fs::create_dir_all(real.join("in/tex")).unwrap();
        std::fs::create_dir_all(real.join("outside")).unwrap();
        std::fs::write(real.join("in/tex/a.png"), b"png").unwrap();
        std::fs::write(real.join("outside/secret.png"), b"secret").unwrap();
        symlink(&real, top.join("alias")).unwrap();
        let ind = top.join("alias/in"); // non-canonical spelling of the input directory
        let canon_in = std::fs::canonicalize(&ind).unwrap();
        // absolute targets spelled through the alias (plus FYM-E1v bounce-out-and-back and missing-dir/.. mask attacks)
        symlink(ind.join("tex/a.png"), real.join("in/inner.png")).unwrap();
        symlink(ind.join("tex"), real.join("in/texdir")).unwrap();
        symlink(ind.join("tex/missing.png"), real.join("in/dangling_in.png")).unwrap();
        symlink(top.join("alias/outside/secret.png"), real.join("in/out.png")).unwrap();
        symlink(top.join("alias/outside"), real.join("in/outdir")).unwrap();
        symlink(top.join("alias/in"), real.join("outside/back")).unwrap();
        symlink(top.join("alias/outside/missing.png"), real.join("in/dangling_out.png")).unwrap();
        symlink(top.join("alias/in/../outside/secret.png"), real.join("in/dotdot_out.png")).unwrap();
        symlink(top.join("alias/in/outdir/back/tex/a.png"), real.join("in/bounce_alias.png")).unwrap();
        symlink(Path::new("no_such_dir/../out.png"), real.join("in/mask_rel.png")).unwrap();
        symlink(top.join("alias/in/no_such_dir/../out.png"), real.join("in/mask_alias.png")).unwrap();
        for base in [canon_in.clone(), ind.clone()] {
            let ok = |name: &str| resolve_mtl_texture("obj", name, &base);
            let (f, exists) = ok("inner.png").unwrap_or_else(|e| panic!("{base:?} inner.png: {e}"));
            assert!(exists && f == canon_in.join("tex/a.png"), "{base:?}: {f:?}");
            let (f, exists) = ok("texdir/a.png").unwrap_or_else(|e| panic!("{base:?} texdir/a.png: {e}"));
            assert!(exists && f == canon_in.join("tex/a.png"), "{base:?}: {f:?}");
            let (_, exists) = ok("dangling_in.png").unwrap_or_else(|e| panic!("{base:?} dangling_in.png: {e}"));
            assert!(!exists, "{base:?}");
            // the strict (glTF image / buffer) mode keeps the same verdicts
            let strict = |name: &str| resolve_inside("gltf", "uri", name, name, &base, "r", false);
            assert!(strict("inner.png").is_ok_and(|(_, e)| e), "{base:?}");
            for bad in [
                "out.png",
                "outdir/secret.png",
                "dangling_out.png",
                "dotdot_out.png",
                "bounce_alias.png",
                "mask_rel.png",
                "mask_alias.png",
            ] {
                let e = ok(bad).expect_err(bad).to_string();
                assert!(e.contains("outside the directory"), "{base:?} {bad}: {e}");
                assert!(strict(bad).is_err(), "{base:?} {bad}");
            }
        }
        let _ = std::fs::remove_dir_all(&top);
    }
}
