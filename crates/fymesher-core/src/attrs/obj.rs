//! OBJ side of the attribute loader: streams Wavefront OBJ (`v`, `vt`, `vn`, `f`, `usemtl`, `mtllib`, `o`, `g`),
//! validates every 1-based / negative relative corner index without overflow, preserves `usemtl` names even without an
//! `.mtl` file, reads `.mtl` `Kd` safely without blocking on FIFOs, and reuses `io::triangulate_obj_polygon` with exact
//! polygon-corner tracking.

use super::{MatRef, WedgeAttrs};
use crate::io::{check_regular_file, triangulate_obj_polygon, ObjTriangulateStats};
use crate::mesh::TriMesh;
use std::collections::HashMap;
use std::io::BufRead;
use std::path::{Component, Path};

fn inv(msg: impl std::fmt::Display) -> crate::Error {
    crate::Error::Invalid(format!("obj: {msg}"))
}

fn finite_f32(v: f64, what: &str) -> crate::Result<f32> {
    if !v.is_finite() {
        return Err(inv(format!("{what} is NaN/inf")));
    }
    let f = v as f32;
    if !f.is_finite() {
        return Err(inv(format!("{what} overflows f32")));
    }
    Ok(f)
}

fn parse_f64(tok: &str, what: &str) -> crate::Result<f64> {
    tok.parse::<f64>().map_err(|_| inv(format!("invalid {what} float '{tok}'")))
}

/// Resolve a 1-based (positive) or relative (negative) OBJ index safely without overflow or wrap-around.
fn resolve_idx(raw: &str, len: usize, what: &str) -> crate::Result<usize> {
    let x: i64 = raw.parse().map_err(|_| inv(format!("invalid {what} index '{raw}'")))?;
    if x == 0 {
        return Err(inv(format!("{what} index 0 is out of range (OBJ indices are 1-based)")));
    }
    let idx: i128 = if x > 0 { x as i128 - 1 } else { len as i128 + x as i128 };
    if idx < 0 || idx >= len as i128 {
        return Err(inv(format!("{what} index {x} out of range (have {len})")));
    }
    Ok(idx as usize)
}

/// Shared OBJ / MTL logical-line reader: strips `\r\n` and joins `\`-continued lines (`space_buf` joins with `" "` as
/// in Wavefront OBJ; `tight_buf` joins with `""` when `continued` is true so MTL mid-path continuations are also
/// covered by the sidecar scan).
pub(crate) struct ContinuedLines<R: BufRead> {
    inner: R,
    raw: String,
}

impl<R: BufRead> ContinuedLines<R> {
    pub(crate) fn new(inner: R) -> Self {
        Self { inner, raw: String::new() }
    }

    /// Read the next logical line into `space_buf` (and `tight_buf` when a `\` continuation occurred).
    /// Returns `Ok(Some(continued))`, or `Ok(None)` at EOF.
    pub(crate) fn next_line(&mut self, space_buf: &mut String, tight_buf: &mut String) -> std::io::Result<Option<bool>> {
        space_buf.clear();
        tight_buf.clear();
        let mut any = false;
        let mut continued = false;
        loop {
            self.raw.clear();
            let n = self.inner.read_line(&mut self.raw)?;
            if n == 0 {
                break;
            }
            any = true;
            let trimmed = self.raw.trim_end_matches(['\r', '\n']);
            if let Some(cont) = trimmed.strip_suffix('\\') {
                continued = true;
                space_buf.push_str(cont);
                space_buf.push(' ');
                tight_buf.push_str(cont);
            } else {
                space_buf.push_str(trimmed);
                if continued {
                    tight_buf.push_str(trimmed);
                }
                break;
            }
        }
        Ok(any.then_some(continued))
    }
}

/// Operand syntax of an MTL texture option (`map_Kd`, `bump`, ...).
#[derive(Clone, Copy)]
enum MapOptArg {
    Floats(usize, usize),
    OnOff,
    ImfChan,
    ReflType,
}

/// FYM-A6 / FYM-A6v (audit D7 P3-2): options an MTL texture statement (`map_Kd`, `map_Bump`, `bump`, ...) may carry
/// before the file name, with typed operand validation so an option-looking file name after a real option
/// (`map_Kd -s 1 -bm a out.mtl`) is never partially swallowed.
const MAP_OPTIONS: &[(&str, MapOptArg)] = &[
    ("-blendu", MapOptArg::OnOff),
    ("-blendv", MapOptArg::OnOff),
    ("-bm", MapOptArg::Floats(1, 1)),
    ("-boost", MapOptArg::Floats(1, 1)),
    ("-cc", MapOptArg::OnOff),
    ("-clamp", MapOptArg::OnOff),
    ("-imfchan", MapOptArg::ImfChan),
    ("-mm", MapOptArg::Floats(1, 2)),
    ("-o", MapOptArg::Floats(1, 3)),
    ("-s", MapOptArg::Floats(1, 3)),
    ("-t", MapOptArg::Floats(1, 3)),
    ("-texres", MapOptArg::Floats(1, 1)),
    ("-type", MapOptArg::ReflType),
];

/// Split the first whitespace-delimited token off `s` (which must not start with whitespace): `(token, rest)`.
fn split_token(s: &str) -> (&str, &str) {
    match s.find(char::is_whitespace) {
        Some(i) => (&s[..i], &s[i..]),
        None => (s, ""),
    }
}

/// The keyword of an MTL texture statement: `map_*` plus the prefix-less `bump`, `disp`, `decal`, `refl`, `norm`
/// (matched ASCII case-insensitively so `MAP_KD` / `BUMP` cannot bypass path validation into an output `.mtl`).
pub(crate) fn is_mtl_texture_keyword(kw: &str) -> bool {
    kw.as_bytes().get(..4).is_some_and(|p| p.eq_ignore_ascii_case(b"map_"))
        || ["bump", "disp", "decal", "refl", "norm"].iter().any(|k| kw.eq_ignore_ascii_case(k))
}

fn is_valid_finite_f64(tok: &str) -> bool {
    tok.parse::<f64>().is_ok_and(f64::is_finite)
}

/// FYM-A6 / FYM-A6v (audit D7 P3-2): the texture FILE NAME of an MTL texture statement, given the text after the
/// keyword (`rest` of `map_Kd -s 1 1 1 my tex.png`). Rules (the one parser for every reader of this crate, so the
/// sidecar scan and a loader can never disagree):
/// - leading options from [`MAP_OPTIONS`] with valid operands are skipped;
/// - the REST of the line after the options is the name, inner spaces and `#` included (OBJ / MTL have no quoting;
///   `#` starts a comment only at the start of a line); surrounding whitespace is trimmed;
/// - when an option has no file name following its operand(s) (`map_Kd -bm`, `map_Kd -bm 0.5`, `map_Kd -s 1 -bm`),
///   that option-looking tail is kept whole as the name.
///
/// `None` when nothing is left.
pub(crate) fn mtl_map_operand(rest: &str) -> Option<&str> {
    let whole = rest.trim();
    if whole.is_empty() {
        return None;
    }
    let mut s = whole;
    loop {
        let (tok, after) = split_token(s);
        let Some(&(_, kind)) = MAP_OPTIONS.iter().find(|o| o.0 == tok) else { break };
        let t = after.trim_start();
        if t.is_empty() {
            return Some(s.trim());
        }
        let next_s = match kind {
            MapOptArg::Floats(min, max) => {
                let mut cur = t;
                let mut got = 0usize;
                for _ in 0..max {
                    if cur.is_empty() {
                        break;
                    }
                    let (arg, after_arg) = split_token(cur);
                    if !is_valid_finite_f64(arg) {
                        break;
                    }
                    got += 1;
                    cur = after_arg.trim_start();
                }
                if got < min {
                    break;
                }
                cur
            }
            MapOptArg::OnOff => {
                let (arg, after_arg) = split_token(t);
                if !(arg.eq_ignore_ascii_case("on") || arg.eq_ignore_ascii_case("off")) {
                    break;
                }
                after_arg.trim_start()
            }
            MapOptArg::ImfChan => {
                let (arg, after_arg) = split_token(t);
                if !matches!(arg, "r" | "g" | "b" | "m" | "l" | "z" | "R" | "G" | "B" | "M" | "L" | "Z") {
                    break;
                }
                after_arg.trim_start()
            }
            MapOptArg::ReflType => {
                let (arg, after_arg) = split_token(t);
                let ok = [
                    "sphere",
                    "cube_top",
                    "cube_bottom",
                    "cube_front",
                    "cube_back",
                    "cube_left",
                    "cube_right",
                ]
                .iter()
                .any(|v| arg.eq_ignore_ascii_case(v));
                if !ok {
                    break;
                }
                after_arg.trim_start()
            }
        };
        if next_s.is_empty() {
            return Some(s.trim());
        }
        s = next_s;
    }
    let name = s.trim();
    (!name.is_empty()).then_some(name)
}

/// Every protective texture-file reading of one logical MTL line (`None`/empty when the line is not a texture statement).
/// Lives alongside [`mtl_map_operand`] so no second copy of MTL line/operand splitting exists elsewhere.
pub(crate) fn mtl_line_protected_textures(line: &str) -> Vec<String> {
    let body = line.trim_start();
    let (kw, rest) = split_token(body);
    if !is_mtl_texture_keyword(kw) {
        return Vec::new();
    }
    let mut v: Vec<String> = Vec::new();
    let mut add = |x: &str| {
        if !x.is_empty() && !v.iter().any(|y| y == x) {
            v.push(x.to_owned());
        }
    };
    if let Some(name) = mtl_map_operand(rest) {
        add(name);
        add(&name.replace('\\', "/"));
        add(name.trim_matches(|c| c == '"' || c == '\''));
    }
    add(rest.trim());
    let one = rest.strip_prefix(|c: char| c.is_whitespace()).unwrap_or(rest);
    if !one.trim().is_empty() {
        add(one);
    }
    if let Some(last) = rest.split_whitespace().next_back() {
        add(last);
    }
    v
}

/// Extract the raw operand after `mtllib` on a logical OBJ line (before `#` comment cutting), shared by loader and
/// sidecar scan.
pub(crate) fn split_obj_mtllib(line: &str) -> Option<&str> {
    let raw = line.trim_start();
    let rest = raw.strip_prefix("mtllib")?;
    rest.starts_with(char::is_whitespace).then_some(rest)
}

/// FYM-A6 (audit D7 P3-3): the readings of an OBJ `mtllib` operand (`rest` = the text after the keyword, `#` NOT cut):
/// `whole` = the trimmed rest as ONE file name (a name with spaces or `#`), `tokens` = the whitespace-separated
/// names up to the first token that starts with `#` (several libraries on one line, the OBJ spec; a trailing
/// `# comment` is not a library). The loader tries `whole` first and falls back to `tokens`; the sidecar scan
/// protects every reading via [`mtllib_protected_readings`].
pub(crate) fn mtllib_readings(rest: &str) -> (&str, Vec<&str>) {
    let whole = rest.trim();
    let tokens = whole.split_whitespace().take_while(|t| !t.starts_with('#')).collect();
    (whole, tokens)
}

/// `"my lib.mtl"` -> `my lib.mtl`: the name inside ONE pair of surrounding double quotes.
fn unquoted(name: &str) -> Option<&str> {
    let inner = name.strip_prefix('"')?.strip_suffix('"')?;
    (!inner.is_empty() && !inner.contains('"')).then_some(inner)
}

/// The names of an `mtllib` operand that quotes one (`"a.mtl" "b c.mtl" # c`): a quoted name is one token and keeps
/// its quotes, a token starting with `#` outside quotes ends the list. `None` when no name is quoted.
fn quoted_tokens(whole: &str) -> Option<Vec<&str>> {
    let (mut names, mut quoted, mut rest) = (Vec::new(), false, whole);
    while !rest.is_empty() && !rest.starts_with('#') {
        let close = rest
            .strip_prefix('"')
            .and_then(|r| r.find('"'))
            .map(|i| i + 2)
            .filter(|&end| rest[end..].chars().next().is_none_or(char::is_whitespace));
        quoted |= close.is_some();
        let end = close.unwrap_or_else(|| rest.find(char::is_whitespace).unwrap_or(rest.len()));
        names.push(&rest[..end]);
        rest = rest[end..].trim_start();
    }
    quoted.then_some(names)
}

/// Every protective library-file reading of an OBJ `mtllib` operand (`rest` from [`split_obj_mtllib`]): whole line,
/// tokens before `#`, all whitespace tokens (even after `#`), `#`-cut whole, and `#`-cut tokens.
pub(crate) fn mtllib_protected_readings(rest: &str) -> Vec<String> {
    let mut v: Vec<String> = Vec::new();
    let mut add = |x: &str| {
        if !x.is_empty() && !v.iter().any(|y| y == x) {
            v.push(x.to_owned());
        }
    };
    let (whole, tokens) = mtllib_readings(rest);
    add(whole);
    for t in tokens {
        add(t);
    }
    for t in whole.split_whitespace() {
        add(t);
    }
    let cut = whole.split('#').next().unwrap_or("").trim();
    add(cut);
    for t in cut.split_whitespace() {
        add(t);
    }
    // FYM-FIX222: quoted names (`"my lib.mtl"`, `"a.mtl" "b c.mtl"`): every piece between quotes, and every token
    // without its quotes
    for piece in whole.split('"') {
        add(piece.trim());
    }
    for t in whole.split_whitespace() {
        add(t.trim_matches('"'));
    }
    v
}

/// `true` when `raw_name` passes the `mtllib` path rule (relative, no `..`).
fn mtllib_name_ok(raw_name: &str) -> bool {
    let rel = Path::new(raw_name);
    !(rel.is_absolute() || rel.components().any(|c| matches!(c, Component::ParentDir)))
}

/// FYM-A6 / FYM-A6v (audit D7 P3-3): load the libraries of one `mtllib` line: the whole rest-of-line as one name when
/// that file exists, else every whitespace-separated library in order (missing ones are skipped and returned). Within
/// ONE `mtllib` line the first library defining a material wins (Wavefront OBJ search-list order); across separate
/// `mtllib` lines a later `mtllib` line overrides an earlier one (matching Blender 5.3.0, `tobj` 4.0.5, and pre-A6
/// `main`). Returns `(loaded any, missing names)`.
fn load_mtllib_line(
    obj_path: &Path,
    rest: &str,
    mtl_kd: &mut MtlTables,
) -> crate::Result<(bool, Vec<String>)> {
    let (whole, tokens) = mtllib_readings(rest);
    if whole.is_empty() {
        return Ok((true, Vec::new()));
    }
    let base = obj_path.parent().unwrap_or_else(|| Path::new("."));
    let whole_is_file = !(tokens.len() == 1 && tokens[0] == whole)
        && mtllib_name_ok(whole)
        && std::fs::symlink_metadata(base.join(whole)).is_ok();
    // FYM-FIX222: a quoted name with spaces is ONE library, alone, in a list or before a `# comment`
    let names: Vec<&str> = match quoted_tokens(whole) {
        _ if whole_is_file => vec![whole],
        Some(quoted) => quoted,
        None if tokens.is_empty() => vec![whole],
        None => tokens,
    };
    let (mut any, mut missing) = (false, Vec::new());
    let mut line_kd = MtlTables::default();
    for name in names {
        let mut lib = MtlTables::default();
        let mut found = load_mtl_safe(obj_path, name, &mut lib)?;
        if !found {
            if let Some(inner) = unquoted(name) {
                found = load_mtl_safe(obj_path, inner, &mut lib)?;
            }
        }
        if found {
            any = true;
            for (k, v) in lib.kd {
                line_kd.kd.entry(k).or_insert(v);
            }
            for (k, v) in lib.raw {
                line_kd.raw.entry(k).or_insert(v);
            }
        } else {
            missing.push(name.to_owned());
        }
    }
    mtl_kd.kd.extend(line_kd.kd);
    mtl_kd.raw.extend(line_kd.raw);
    Ok((any, missing))
}

/// FYM-W1: what the MTL libraries define: `Kd` per material (the base colour) and every statement of each material
/// (carried verbatim to an OBJ output).
#[derive(Default)]
pub(crate) struct MtlTables {
    kd: HashMap<String, [f32; 4]>,
    raw: HashMap<String, super::MtlBlock>,
}

fn load_mtl_safe(obj_path: &Path, raw_name: &str, mtl_kd: &mut MtlTables) -> crate::Result<bool> {
    let rel = Path::new(raw_name);
    if rel.is_absolute() || rel.components().any(|c| matches!(c, Component::ParentDir)) {
        return Err(inv(format!("mtllib '{raw_name}' must be a relative path inside the OBJ's directory")));
    }
    let base = obj_path.parent().unwrap_or_else(|| Path::new("."));
    let mtl_path = base.join(rel);
    match std::fs::metadata(&mtl_path) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(false),
        Err(e) => return Err(inv(format!("cannot stat mtllib '{}': {e}", mtl_path.display()))),
        Ok(md) if !md.is_file() => return Err(inv(format!("mtllib '{}' is not a regular file", mtl_path.display()))),
        Ok(_) => {}
    }
    // FYM-A4 (GLM-R9 F2): the string rule above does not see a symlink; compare the real paths like the glTF buffer loader
    let root = std::fs::canonicalize(if base.as_os_str().is_empty() { Path::new(".") } else { base })
        .map_err(|e| inv(format!("cannot resolve the OBJ's directory '{}': {e}", base.display())))?;
    let real = std::fs::canonicalize(&mtl_path).map_err(|e| inv(format!("cannot resolve mtllib '{}': {e}", mtl_path.display())))?;
    if !real.starts_with(&root) {
        return Err(inv(format!(
            "mtllib '{raw_name}' resolves through a symlink to a file outside the OBJ's directory (refused)"
        )));
    }
    let f = std::fs::File::open(&real)?;
    let lib_dir = real.parent().map(Path::to_path_buf).unwrap_or_default();
    let mut lines = ContinuedLines::new(std::io::BufReader::new(f));
    let mut line = String::new();
    let mut tight = String::new();
    let mut cur: Option<String> = None;
    while let Some(continued) = lines.next_line(&mut line, &mut tight)? {
        let s = line.split('#').next().unwrap_or("").trim();
        if s.is_empty() && !continued {
            continue;
        }
        if let Some(name) = &cur {
            if continued {
                if let Some((_, _, tex)) = super::passthrough::mtl_texture_parts(tight.trim()) {
                    super::passthrough::resolve_mtl_texture("obj", tex, &lib_dir)?;
                }
            }
            let kw = s.split_whitespace().next().unwrap_or("");
            if !kw.is_empty() && kw != "newmtl" {
                // a texture statement keeps its whole line (`#` inside a file name is not a comment there)
                let keep = if is_mtl_texture_keyword(kw) { line.trim() } else { s };
                if is_mtl_texture_keyword(kw) {
                    // FYM-A10 / FYM-A10v (GLM-R11 F1): a texture operand is opened later (embed) or rewritten into the
                    // output .mtl (link): refuse a name that leaves the library's directory here
                    if let Some((_, _, tex)) = super::passthrough::mtl_texture_parts(keep) {
                        super::passthrough::resolve_mtl_texture("obj", tex, &lib_dir)?;
                    }
                }
                if let Some(b) = mtl_kd.raw.get_mut(name) {
                    b.lines.push(keep.to_owned());
                }
            }
        }
        if s.is_empty() {
            continue;
        }
        let mut it = s.split_whitespace();
        match it.next() {
            Some("newmtl") => {
                let name = s.split_once(char::is_whitespace).map_or("", |(_, r)| r).trim();
                if name.is_empty() {
                    return Err(inv("mtl: empty newmtl name"));
                }
                cur = Some(name.to_owned());
                mtl_kd.raw.insert(name.to_owned(), super::MtlBlock { lib_dir: lib_dir.clone(), lines: Vec::new() });
            }
            Some("Kd") => {
                let (Some(a), Some(b), Some(c)) = (it.next(), it.next(), it.next()) else {
                    return Err(inv("mtl: Kd requires 3 colour components"));
                };
                if it.next().is_some() {
                    return Err(inv("mtl: Kd has more than 3 colour components"));
                }
                let r = finite_f32(parse_f64(a, "mtl Kd")?, "mtl Kd")?;
                let g = finite_f32(parse_f64(b, "mtl Kd")?, "mtl Kd")?;
                let bl = finite_f32(parse_f64(c, "mtl Kd")?, "mtl Kd")?;
                if let Some(name) = &cur {
                    mtl_kd.kd.insert(name.clone(), [r, g, bl, 1.0]);
                }
            }
            _ => {}
        }
    }
    Ok(true)
}

struct Corner {
    v: usize,
    vt: Option<usize>,
    vn: Option<usize>,
}

struct RunBuilder {
    m: TriMesh,
    stats: ObjTriangulateStats,
    /// FYM-FIX329: faces of more than 3 corners
    polygons: usize,
    uv: Vec<[f32; 2]>,
    normal: Vec<[f32; 3]>,
    material: Vec<u32>,
    materials: Vec<MatRef>,
    mat_map: HashMap<Option<String>, u32>,
    blocks: Vec<Option<super::MtlBlock>>,
    n_uv_faces: usize,
    n_normal_faces: usize,
}

impl RunBuilder {
    fn new() -> Self {
        Self {
            m: TriMesh::default(),
            polygons: 0,
            stats: ObjTriangulateStats::default(),
            uv: Vec::new(),
            normal: Vec::new(),
            material: Vec::new(),
            materials: Vec::new(),
            mat_map: HashMap::new(),
            blocks: Vec::new(),
            n_uv_faces: 0,
            n_normal_faces: 0,
        }
    }

    fn intern(&mut self, mat_name: &Option<String>, mtl_kd: &MtlTables) -> u32 {
        if let Some(&id) = self.mat_map.get(mat_name) {
            return id;
        }
        let r = match mat_name {
            Some(name) => MatRef { name: Some(name.clone()), base_color: mtl_kd.kd.get(name).copied() },
            None => MatRef { name: None, base_color: None },
        };
        let id = self.materials.len() as u32;
        self.materials.push(r);
        self.blocks.push(mat_name.as_ref().and_then(|n| mtl_kd.raw.get(n)).cloned());
        self.mat_map.insert(mat_name.clone(), id);
        id
    }

    fn flush(
        &mut self,
        run_faces: &mut Vec<Vec<Corner>>,
        cur_mat: &Option<String>,
        pos: &[[f64; 3]],
        tex: &[[f32; 2]],
        nrm: &[[f32; 3]],
        mtl_kd: &MtlTables,
    ) -> crate::Result<()> {
        if run_faces.is_empty() {
            return Ok(());
        }
        let off = u32::try_from(self.m.positions.len()).map_err(|_| inv("vertex count exceeds u32::MAX"))?;
        let mut local_map: HashMap<usize, u32> = HashMap::new();
        let mat_id = self.intern(cur_mat, mtl_kd);
        let mut local_v: Vec<u32> = Vec::new();
        let mut poly_verts: Vec<[f64; 3]> = Vec::new();
        let mut poly_idx: Vec<u32> = Vec::new();
        let mut corner_tris: Vec<[u32; 3]> = Vec::new();
        for face in run_faces.drain(..) {
            local_v.clear();
            for c in &face {
                let lv = match local_map.get(&c.v) {
                    Some(&id) => id,
                    None => {
                        let id = u32::try_from(local_map.len()).map_err(|_| inv("vertex count exceeds u32::MAX"))?;
                        self.m.positions.push(pos[c.v]);
                        local_map.insert(c.v, id);
                        id
                    }
                };
                local_v.push(lv);
            }
            let k = face.len();
            self.polygons += usize::from(k > 3);
            corner_tris.clear();
            match k {
                0 => return Err(tobj::LoadError::InvalidPolygon.into()),
                1 => corner_tris.push([0, 0, 0]),
                2 => corner_tris.push([0, 1, 1]),
                3 => corner_tris.push([0, 1, 2]),
                _ => {
                    poly_verts.clear();
                    poly_idx.clear();
                    for (j, &lv) in local_v.iter().enumerate() {
                        poly_verts.push(self.m.positions[(off + lv) as usize]);
                        poly_idx.push(j as u32);
                    }
                    triangulate_obj_polygon(&poly_verts, &poly_idx, 0, &mut corner_tris, &mut self.stats);
                }
            }
            let has_vt = face[0].vt.is_some();
            let has_vn = face[0].vn.is_some();
            for &[a, b, c] in &corner_tris {
                let (a, b, c) = (a as usize, b as usize, c as usize);
                self.m.triangles.push([local_v[a] + off, local_v[b] + off, local_v[c] + off]);
                self.material.push(mat_id);
                if has_vt {
                    self.uv.push(tex[face[a].vt.unwrap()]);
                    self.uv.push(tex[face[b].vt.unwrap()]);
                    self.uv.push(tex[face[c].vt.unwrap()]);
                    self.n_uv_faces += 1;
                }
                if has_vn {
                    self.normal.push(nrm[face[a].vn.unwrap()]);
                    self.normal.push(nrm[face[b].vn.unwrap()]);
                    self.normal.push(nrm[face[c].vn.unwrap()]);
                    self.n_normal_faces += 1;
                }
            }
        }
        Ok(())
    }
}

pub(crate) fn load_obj_attrs(path: &Path) -> crate::Result<(TriMesh, WedgeAttrs)> {
    check_regular_file("input file", path)?;
    let f = std::fs::File::open(path)?;
    let mut lines = ContinuedLines::new(std::io::BufReader::new(f));
    let mut buf = String::new();
    let mut tight_unused = String::new();

    let mut pos: Vec<[f64; 3]> = Vec::new();
    let mut tex: Vec<[f32; 2]> = Vec::new();
    let mut nrm: Vec<[f32; 3]> = Vec::new();
    let mut mtl_kd = MtlTables::default();
    let mut run_faces: Vec<Vec<Corner>> = Vec::new();
    let mut cur_mat: Option<String> = None;
    let mut builder = RunBuilder::new();

    let mut mtl_missing = false;
    let mut mtl_partly_missing: Vec<String> = Vec::new();
    let mut vt_extra_dropped = false;
    let mut v_color_dropped = false;

    while lines.next_line(&mut buf, &mut tight_unused)?.is_some() {
        let body = buf.split('#').next().unwrap_or("").trim();
        if body.is_empty() {
            continue;
        }
        let mut words = body.split_whitespace();
        match words.next() {
            Some("v") => {
                let mut vals = [0.0f64; 7];
                let mut count = 0usize;
                for tok in words {
                    if count == 7 {
                        return Err(inv("too many components on 'v' line"));
                    }
                    vals[count] = parse_f64(tok, "v")?;
                    count += 1;
                }
                match count {
                    3 => pos.push([vals[0], vals[1], vals[2]]),
                    4 => {
                        if vals[3] == 0.0 {
                            return Err(inv("v scaling (w) by zero"));
                        }
                        pos.push([vals[0] / vals[3], vals[1] / vals[3], vals[2] / vals[3]]);
                    }
                    6 => {
                        for &c in &vals[3..6] {
                            let _ = finite_f32(c, "v colour")?;
                        }
                        pos.push([vals[0], vals[1], vals[2]]);
                        v_color_dropped = true;
                    }
                    7 => return Err(inv("4-component vertex colour on 'v' line is not supported")),
                    _ => return Err(inv(format!("'v' line has {count} components, expected 3, 4 or 6"))),
                }
            }
            Some("vt") => {
                let mut vals = [0.0f64; 3];
                let mut count = 0usize;
                for tok in words {
                    if count == 3 {
                        return Err(inv("'vt' line has more than 3 components"));
                    }
                    vals[count] = parse_f64(tok, "vt")?;
                    count += 1;
                }
                if count < 2 {
                    return Err(inv(format!("'vt' line has {count} component(s), expected 2 or 3")));
                }
                let u = finite_f32(vals[0], "vt")?;
                let w = finite_f32(vals[1], "vt")?;
                if count == 3 {
                    let _ = finite_f32(vals[2], "vt")?;
                    vt_extra_dropped = true;
                }
                tex.push([u, w]);
            }
            Some("vn") => {
                let (Some(a), Some(b), Some(c)) = (words.next(), words.next(), words.next()) else {
                    return Err(inv("'vn' line requires 3 components"));
                };
                if words.next().is_some() {
                    return Err(inv("'vn' line has more than 3 components"));
                }
                nrm.push([
                    finite_f32(parse_f64(a, "vn")?, "vn")?,
                    finite_f32(parse_f64(b, "vn")?, "vn")?,
                    finite_f32(parse_f64(c, "vn")?, "vn")?,
                ]);
            }
            Some("mtllib") => {
                builder.flush(&mut run_faces, &cur_mat, &pos, &tex, &nrm, &mtl_kd)?;
                // FYM-A6 / FYM-A6v (audit D7 P3-3): shared `split_obj_mtllib` reads from the raw continued line
                let rest = split_obj_mtllib(&buf).unwrap_or("");
                let (any, missing) = load_mtllib_line(path, rest, &mut mtl_kd)?;
                if !any {
                    mtl_missing = true;
                } else {
                    mtl_partly_missing.extend(missing);
                }
            }
            Some("o") | Some("g") => {
                builder.flush(&mut run_faces, &cur_mat, &pos, &tex, &nrm, &mtl_kd)?;
            }
            Some("usemtl") => {
                let name = body.split_once(char::is_whitespace).map_or("", |(_, r)| r).trim();
                if name.is_empty() {
                    return Err(inv("empty usemtl name"));
                }
                let new_mat = Some(name.to_owned());
                if cur_mat != new_mat {
                    builder.flush(&mut run_faces, &cur_mat, &pos, &tex, &nrm, &mtl_kd)?;
                    cur_mat = new_mat;
                }
            }
            Some("f") => {
                let mut corners: Vec<Corner> = Vec::new();
                let mut shape: Option<(bool, bool)> = None;
                for tok in words {
                    let mut parts = tok.split('/');
                    let p0 = parts.next().unwrap_or("");
                    let p1 = parts.next();
                    let p2 = parts.next();
                    if parts.next().is_some() {
                        return Err(inv(format!("face corner '{tok}' has more than 3 index fields")));
                    }
                    if p0.is_empty() {
                        return Err(inv(format!("face corner '{tok}' is missing its vertex index")));
                    }
                    let v = resolve_idx(p0, pos.len(), "v")?;
                    let vt = match p1 {
                        Some(s) if !s.is_empty() => Some(resolve_idx(s, tex.len(), "vt")?),
                        _ => None,
                    };
                    let vn = match p2 {
                        Some(s) if !s.is_empty() => Some(resolve_idx(s, nrm.len(), "vn")?),
                        _ => None,
                    };
                    let cur_shape = (vt.is_some(), vn.is_some());
                    match shape {
                        None => shape = Some(cur_shape),
                        Some(want) if want != cur_shape => {
                            return Err(inv("mismatched corner index format within a face"));
                        }
                        _ => {}
                    }
                    corners.push(Corner { v, vt, vn });
                }
                if corners.is_empty() {
                    return Err(tobj::LoadError::InvalidPolygon.into());
                }
                run_faces.push(corners);
            }
            _ => {}
        }
    }

    builder.flush(&mut run_faces, &cur_mat, &pos, &tex, &nrm, &mtl_kd)?;

    crate::io::note_polygons(path, builder.polygons);
    let n_faces = builder.m.n_faces();
    let mut w = WedgeAttrs::default();
    let mut notes = Vec::new();
    if builder.n_uv_faces == n_faces && !builder.uv.is_empty() {
        w.uv0 = builder.uv;
    } else if builder.n_uv_faces > 0 {
        notes.push(format!(
            "obj: vt dropped: only {} of {n_faces} faces carry them (a table is never partial)",
            builder.n_uv_faces
        ));
    }
    if builder.n_normal_faces == n_faces && !builder.normal.is_empty() {
        w.normal = builder.normal;
    } else if builder.n_normal_faces > 0 {
        notes.push(format!(
            "obj: vn dropped: only {} of {n_faces} faces carry them (a table is never partial)",
            builder.n_normal_faces
        ));
    }
    if builder.mat_map.keys().any(|k| k.is_some()) {
        w.material = builder.material;
        w.materials = builder.materials;
        if builder.blocks.iter().any(Option::is_some) {
            w.obj_src = Some(std::sync::Arc::new(super::ObjMaterialSource { blocks: builder.blocks }));
        }
    }
    if mtl_missing {
        notes.push("obj: mtllib file not found: Kd base colours unavailable (usemtl names kept)".into());
    }
    if !mtl_partly_missing.is_empty() {
        notes.push(format!(
            "obj: mtllib: {} of the libraries named on an mtllib line not found ({}); the others were loaded",
            mtl_partly_missing.len(),
            mtl_partly_missing.iter().map(|n| format!("'{n}'")).collect::<Vec<_>>().join(", ")
        ));
    }
    if vt_extra_dropped {
        notes.push("obj: vt third component dropped (2D UVs carried)".into());
    }
    if v_color_dropped {
        notes.push("obj: per-vertex colours (v x y z r g b) dropped (only vt/vn/usemtl are carried for OBJ)".into());
    }
    w.notes = notes;
    w.validate(n_faces)?;
    Ok((builder.m, w))
}

#[cfg(test)]
mod a6_tests {
    use super::*;

    #[test]
    fn map_operand_skips_options_and_keeps_the_rest_of_the_line() {
        let cases: &[(&str, Option<&str>)] = &[
            (" tex.png", Some("tex.png")),
            (" a out.mtl", Some("a out.mtl")),
            (" o#t.mtl", Some("o#t.mtl")),
            (" -s 1 1 1 -o 0 0 0 out.mtl", Some("out.mtl")),
            (" -s 2 my tex.png", Some("my tex.png")),
            (" -bm 0.5 -clamp on -imfchan l  sub/n rm.png  ", Some("sub/n rm.png")),
            (" -mm 0 1 x.png", Some("x.png")),
            ("\ttab\tname.png", Some("tab\tname.png")),
            (" w\\in s.png", Some("w\\in s.png")),
            (" \"q out.png\"", Some("\"q out.png\"")),
            // a name that only looks like an option: nothing follows its operand, so the whole text is the name
            (" -bm", Some("-bm")),
            (" -bm 0.5", Some("-bm 0.5")),
            (" -s 1 -bm a out.mtl", Some("-bm a out.mtl")),
            (" -s 1 -bm", Some("-bm")),
            (" -unknown x.png", Some("-unknown x.png")),
            ("   ", None),
            ("", None),
        ];
        for (rest, want) in cases {
            assert_eq!(mtl_map_operand(rest), *want, "{rest:?}");
        }
        let long = format!(" -s 1 {}.png", "x".repeat(4096));
        assert_eq!(mtl_map_operand(&long).map(str::len), Some(4100));
    }

    #[test]
    fn mtllib_readings_whole_line_and_tokens_before_a_comment() {
        assert_eq!(mtllib_readings(" a.mtl b.mtl"), ("a.mtl b.mtl", vec!["a.mtl", "b.mtl"]));
        assert_eq!(mtllib_readings(" my lib.mtl  "), ("my lib.mtl", vec!["my", "lib.mtl"]));
        assert_eq!(mtllib_readings(" o#t.mtl"), ("o#t.mtl", vec!["o#t.mtl"]));
        assert_eq!(mtllib_readings(" lib.mtl # c"), ("lib.mtl # c", vec!["lib.mtl"]));
        assert_eq!(mtllib_readings("  "), ("", vec![]));
    }

    #[test]
    fn texture_keywords() {
        for k in ["map_Kd", "map_Bump", "map_d", "bump", "disp", "decal", "refl", "norm"] {
            assert!(is_mtl_texture_keyword(k), "{k}");
        }
        for k in ["Kd", "newmtl", "illum", "mapKd"] {
            assert!(!is_mtl_texture_keyword(k), "{k}");
        }
    }
}
