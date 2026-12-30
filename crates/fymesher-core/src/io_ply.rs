//! FYM-IO1: Stanford PLY reader (the format of Turk 1994, as written by the Stanford scanning repository, MeshLab,
//! Blender and Open3D): `ascii`, `binary_little_endian` and `binary_big_endian` bodies; a `vertex` element with
//! `x y z` (+ optional `nx ny nz`, `red green blue [alpha]`, `s t` / `u v` / `texture_u texture_v`) and a `face`
//! element with a `vertex_indices` (or `vertex_index`) list (+ optional per-corner `texcoord` list). Every other
//! element and property is read and skipped. Polygons are triangulated exactly like OBJ polygons
//! ([`crate::io::triangulate_obj_polygon`]); attributes land in the same per-corner [`WedgeAttrs`] as OBJ's (UVs
//! verbatim, V-up as in OBJ). Reader only (no PLY writer).
//!
//! Hostile input: every count in the header is checked against [`crate::bounds::PLY_MAX_ELEMENTS`] and against the
//! bytes the body can hold BEFORE anything is allocated; truncated bodies, indices out of range, negative indices and
//! non-finite numbers are one-line errors; a file without faces (a point cloud) is refused with a clear message.

use crate::attrs::WedgeAttrs;
use crate::mesh::TriMesh;
use crate::{Error, Result};
use std::path::Path;

fn inv(msg: impl std::fmt::Display) -> Error {
    Error::Invalid(format!("ply: {msg}"))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Format {
    Ascii,
    Le,
    Be,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Scalar {
    I8,
    U8,
    I16,
    U16,
    I32,
    U32,
    F32,
    F64,
}

impl Scalar {
    fn parse(s: &str) -> Option<Scalar> {
        Some(match s {
            "char" | "int8" => Scalar::I8,
            "uchar" | "uint8" => Scalar::U8,
            "short" | "int16" => Scalar::I16,
            "ushort" | "uint16" => Scalar::U16,
            "int" | "int32" => Scalar::I32,
            "uint" | "uint32" => Scalar::U32,
            "float" | "float32" => Scalar::F32,
            "double" | "float64" => Scalar::F64,
            _ => return None,
        })
    }
    fn size(self) -> usize {
        match self {
            Scalar::I8 | Scalar::U8 => 1,
            Scalar::I16 | Scalar::U16 => 2,
            Scalar::I32 | Scalar::U32 | Scalar::F32 => 4,
            Scalar::F64 => 8,
        }
    }
    fn is_int(self) -> bool {
        !matches!(self, Scalar::F32 | Scalar::F64)
    }
    fn int_bounds(self) -> Option<(i64, i64)> {
        Some(match self {
            Scalar::I8 => (i8::MIN as i64, i8::MAX as i64),
            Scalar::U8 => (0, u8::MAX as i64),
            Scalar::I16 => (i16::MIN as i64, i16::MAX as i64),
            Scalar::U16 => (0, u16::MAX as i64),
            Scalar::I32 => (i32::MIN as i64, i32::MAX as i64),
            Scalar::U32 => (0, u32::MAX as i64),
            Scalar::F32 | Scalar::F64 => return None,
        })
    }
    /// Full-scale value of an unsigned colour channel (`uchar` 255, `ushort` 65535); floats are taken as 0..1.
    fn colour_scale(self) -> f64 {
        match self {
            Scalar::U8 | Scalar::I8 => 255.0,
            Scalar::U16 | Scalar::I16 => 65535.0,
            Scalar::U32 | Scalar::I32 => u32::MAX as f64,
            Scalar::F32 | Scalar::F64 => 1.0,
        }
    }
}

#[derive(Clone, Debug)]
enum Prop {
    One(Scalar, String),
    List(Scalar, Scalar, String),
}

impl Prop {
    fn name(&self) -> &str {
        match self {
            Prop::One(_, n) | Prop::List(_, _, n) => n,
        }
    }
}

#[derive(Clone, Debug)]
struct Element {
    name: String,
    count: usize,
    props: Vec<Prop>,
}

impl Element {
    /// Fewest body bytes one element can take (binary: fixed scalars + list counts; ascii: one digit + one separator
    /// per value).
    fn min_bytes(&self, f: Format) -> usize {
        self.props
            .iter()
            .map(|p| match (f, p) {
                (Format::Ascii, _) => 2,
                (_, Prop::One(t, _)) => t.size(),
                (_, Prop::List(c, _, _)) => c.size(),
            })
            .sum()
    }
}

struct Header {
    format: Format,
    elements: Vec<Element>,
    body: usize,
}

fn parse_header(b: &[u8]) -> Result<Header> {
    if !b.starts_with(b"ply\n") && !b.starts_with(b"ply\r\n") {
        return Err(inv("not a PLY file (the first line is not 'ply')"));
    }
    // the header is ASCII text up to and including the line `end_header`
    const MAX_HEADER: usize = 1 << 20;
    let mut pos = 0usize;
    let mut format = None;
    let mut elements: Vec<Element> = Vec::new();
    let mut lineno = 0usize;
    loop {
        let Some(nl) = b[pos..].iter().position(|&c| c == b'\n') else {
            return Err(inv("the header has no 'end_header' line (truncated file?)"));
        };
        let raw = &b[pos..pos + nl];
        pos += nl + 1;
        lineno += 1;
        if pos > MAX_HEADER {
            return Err(inv(format!("the header is longer than {MAX_HEADER} bytes")));
        }
        let line = std::str::from_utf8(raw).map_err(|_| inv(format!("header line {lineno} is not text")))?;
        let line = line.trim_end_matches('\r');
        let t: Vec<&str> = line.split_whitespace().collect();
        match t.first().copied() {
            None | Some("comment") | Some("obj_info") => {}
            Some("ply") if lineno == 1 && t.len() == 1 => {}
            Some("format") => {
                if format.is_some() {
                    return Err(inv(format!("header line {lineno}: duplicate 'format' line")));
                }
                format = Some(match (t.get(1).copied(), t.get(2).copied(), t.get(3)) {
                    (Some("ascii"), Some("1.0"), None) => Format::Ascii,
                    (Some("binary_little_endian"), Some("1.0"), None) => Format::Le,
                    (Some("binary_big_endian"), Some("1.0"), None) => Format::Be,
                    _ => return Err(inv(format!("header line {lineno}: unsupported format '{line}'"))),
                });
            }
            Some("element") => {
                let (Some(name), Some(n), None) = (t.get(1), t.get(2), t.get(3)) else {
                    return Err(inv(format!("header line {lineno}: expected 'element <name> <count>'")));
                };
                if elements.iter().any(|e| e.name == *name) {
                    return Err(inv(format!("header line {lineno}: duplicate element '{name}'")));
                }
                let count: u64 = n.parse().map_err(|_| inv(format!("header line {lineno}: element count '{n}' is not a count")))?;
                if count > crate::bounds::PLY_MAX_ELEMENTS {
                    return Err(inv(format!(
                        "header line {lineno}: element '{name}' declares {count} entries (limit {})",
                        crate::bounds::PLY_MAX_ELEMENTS
                    )));
                }
                elements.push(Element { name: name.to_string(), count: count as usize, props: Vec::new() });
            }
            Some("property") => {
                let Some(el) = elements.last_mut() else {
                    return Err(inv(format!("header line {lineno}: property before any element")));
                };
                let ty = |s: Option<&&str>| {
                    s.and_then(|s| Scalar::parse(s)).ok_or_else(|| inv(format!("header line {lineno}: unknown property type in '{line}'")))
                };
                let p = if t.get(1) == Some(&"list") {
                    let (c, i) = (ty(t.get(2))?, ty(t.get(3))?);
                    if !c.is_int() {
                        return Err(inv(format!("header line {lineno}: list count type must be an integer type")));
                    }
                    let (Some(name), None) = (t.get(4), t.get(5)) else {
                        return Err(inv(format!("header line {lineno}: expected 'property list <count type> <type> <name>'")));
                    };
                    Prop::List(c, i, name.to_string())
                } else {
                    let (Some(name), None) = (t.get(2), t.get(3)) else {
                        return Err(inv(format!("header line {lineno}: expected 'property <type> <name>'")));
                    };
                    Prop::One(ty(t.get(1))?, name.to_string())
                };
                if el.props.iter().any(|q| q.name() == p.name()) {
                    return Err(inv(format!("header line {lineno}: duplicate property '{}' in element '{}'", p.name(), el.name)));
                }
                el.props.push(p);
            }
            Some("end_header") => {
                if t.len() != 1 {
                    return Err(inv(format!("header line {lineno}: unexpected tokens on 'end_header' line")));
                }
                break;
            }
            Some(other) => return Err(inv(format!("header line {lineno}: unknown keyword '{other}'"))),
        }
    }
    let format = format.ok_or_else(|| inv("the header has no 'format' line"))?;
    if let Some(el) = elements.iter().find(|e| e.count > 0 && e.props.is_empty()) {
        return Err(inv(format!("element '{}' declares {} entries with no properties", el.name, el.count)));
    }
    Ok(Header { format, elements, body: pos })
}

/// A cursor over the body that reads scalars as f64 (every PLY scalar type fits exactly, int32 / uint32 too).
struct Body<'a> {
    b: &'a [u8],
    pos: usize,
    f: Format,
}

impl Body<'_> {
    fn remaining(&self) -> usize {
        self.b.len() - self.pos
    }
    fn truncated(&self, what: &str) -> Error {
        inv(format!("the file ends inside {what} (truncated file?)"))
    }
    fn read(&mut self, t: Scalar, what: &str) -> Result<f64> {
        if self.f == Format::Ascii {
            let s = &self.b[self.pos..];
            let start = s.iter().position(|c| !c.is_ascii_whitespace()).ok_or_else(|| self.truncated(what))?;
            let len = s[start..].iter().position(|c| c.is_ascii_whitespace()).unwrap_or(s.len() - start);
            let tok = std::str::from_utf8(&s[start..start + len]).map_err(|_| inv(format!("{what}: a value is not text")))?;
            self.pos += start + len;
            let v: f64 = if let Some((lo, hi)) = t.int_bounds() {
                let x = tok.parse::<i64>().map_err(|_| inv(format!("{what}: '{tok}' is not an integer")))?;
                if !(lo..=hi).contains(&x) {
                    return Err(inv(format!("{what}: integer {x} is outside {lo}..={hi}")));
                }
                x as f64
            } else {
                tok.parse::<f64>().map_err(|_| inv(format!("{what}: '{tok}' is not a number")))?
            };
            return Ok(v);
        }
        let n = t.size();
        if self.remaining() < n {
            return Err(self.truncated(what));
        }
        let mut a = [0u8; 8];
        a[..n].copy_from_slice(&self.b[self.pos..self.pos + n]);
        self.pos += n;
        if self.f == Format::Be {
            a[..n].reverse();
        }
        Ok(match t {
            Scalar::I8 => a[0] as i8 as f64,
            Scalar::U8 => a[0] as f64,
            Scalar::I16 => i16::from_le_bytes([a[0], a[1]]) as f64,
            Scalar::U16 => u16::from_le_bytes([a[0], a[1]]) as f64,
            Scalar::I32 => i32::from_le_bytes([a[0], a[1], a[2], a[3]]) as f64,
            Scalar::U32 => u32::from_le_bytes([a[0], a[1], a[2], a[3]]) as f64,
            Scalar::F32 => f32::from_le_bytes([a[0], a[1], a[2], a[3]]) as f64,
            Scalar::F64 => f64::from_le_bytes(a),
        })
    }
}

/// Which vertex property feeds which table.
#[derive(Default)]
struct VertexSlots {
    xyz: [Option<usize>; 3],
    n: [Option<usize>; 3],
    rgba: [Option<(usize, f64)>; 4],
    uv: [Option<usize>; 2],
}

fn vertex_slots(el: &Element) -> Result<VertexSlots> {
    let mut s = VertexSlots::default();
    let find = |names: &[&str]| el.props.iter().position(|p| names.contains(&p.name()));
    for (i, n) in ["x", "y", "z"].iter().enumerate() {
        s.xyz[i] = find(&[n]);
    }
    if s.xyz.iter().any(Option::is_none) {
        return Err(inv("the vertex element has no 'x', 'y' and 'z' properties"));
    }
    for (i, n) in ["nx", "ny", "nz"].iter().enumerate() {
        s.n[i] = find(&[n]);
    }
    if s.n.iter().any(Option::is_none) {
        s.n = [None; 3];
    }
    for (i, names) in [&["red", "r", "diffuse_red"][..], &["green", "g", "diffuse_green"], &["blue", "b", "diffuse_blue"], &["alpha", "a"]]
        .iter()
        .enumerate()
    {
        s.rgba[i] = find(names).map(|k| {
            let scale = match &el.props[k] {
                Prop::One(t, _) => t.colour_scale(),
                Prop::List(..) => 1.0,
            };
            (k, scale)
        });
    }
    if s.rgba[..3].iter().any(Option::is_none) {
        s.rgba = [None; 4];
    }
    for pair in [["s", "t"], ["u", "v"], ["texture_u", "texture_v"], ["texture_s", "texture_t"]] {
        let (a, b) = (find(&[pair[0]]), find(&[pair[1]]));
        if a.is_some() && b.is_some() {
            s.uv = [a, b];
            break;
        }
    }
    for k in s.xyz.iter().chain(&s.n).chain(&s.uv).flatten().copied().chain(s.rgba.iter().flatten().map(|x| x.0)) {
        if let Prop::List(..) = el.props[k] {
            return Err(inv(format!("vertex property '{}' is a list; expected a single value", el.props[k].name())));
        }
    }
    Ok(s)
}

#[derive(Default)]
struct Raw {
    pos: Vec<[f64; 3]>,
    normal: Vec<[f32; 3]>,
    colour: Vec<[f32; 4]>,
    uv: Vec<[f32; 2]>,
    /// polygon index lists, flattened, plus the start of each polygon
    idx: Vec<u32>,
    face_start: Vec<usize>,
    /// per-corner texcoords from a face `texcoord` list (same length as `idx`, or empty)
    corner_uv: Vec<[f32; 2]>,
}

/// Bounded `Vec::with_capacity`: the count is already checked against the body size; still fallible.
fn alloc<T>(n: usize, what: &str) -> Result<Vec<T>> {
    let mut v = Vec::new();
    v.try_reserve_exact(n).map_err(|_| inv(format!("cannot allocate memory for {n} {what}")))?;
    Ok(v)
}

fn read_ply(path: &Path, want_attrs: bool) -> Result<Raw> {
    crate::io::check_regular_file("input file", path)?;
    let bytes = std::fs::read(path)?;
    let h = parse_header(&bytes)?;
    let mut body = Body { b: &bytes, pos: h.body, f: h.format };
    // every element must fit in what is left of the file BEFORE anything is reserved for it
    let slack = usize::from(h.format == Format::Ascii);
    let mut need = 0usize;
    for el in &h.elements {
        let m = el.count.checked_mul(el.min_bytes(h.format)).and_then(|x| x.checked_add(need));
        match m {
            Some(x) if x <= body.remaining() + slack => need = x,
            _ => {
                return Err(inv(format!(
                    "the header declares {} '{}' entries but the body holds only {} bytes (truncated file or a hostile count)",
                    el.count,
                    el.name,
                    body.remaining()
                )))
            }
        }
    }
    let n_vert = h.elements.iter().find(|e| e.name == "vertex").map_or(0, |e| e.count);
    let n_face = h.elements.iter().find(|e| e.name == "face").map_or(0, |e| e.count);
    if n_vert == 0 {
        return Err(inv("the file has 0 vertices"));
    }
    if n_face == 0 {
        return Err(inv(format!(
            "point cloud ({n_vert} vertices, no faces): fymesher reads triangle / polygon meshes only; reconstruct a surface first (e.g. screened Poisson)"
        )));
    }
    let mut r = Raw::default();
    let mut seen_vertex = false;
    for el in &h.elements {
        match el.name.as_str() {
            "vertex" if !seen_vertex => {
                seen_vertex = true;
                let s = vertex_slots(el)?;
                r.pos = alloc(el.count, "vertices")?;
                let want_n = want_attrs && s.n[0].is_some();
                let want_c = want_attrs && s.rgba[0].is_some();
                let want_uv = want_attrs && s.uv[0].is_some();
                if want_n {
                    r.normal = alloc(el.count, "normals")?;
                }
                if want_c {
                    r.colour = alloc(el.count, "colours")?;
                }
                if want_uv {
                    r.uv = alloc(el.count, "UVs")?;
                }
                let mut vals = vec![0.0f64; el.props.len()];
                for vi in 0..el.count {
                    if vi & 0xffff == 0 {
                        crate::progress::checkpoint();
                    }
                    for (k, p) in el.props.iter().enumerate() {
                        match p {
                            Prop::One(t, _) => vals[k] = body.read(*t, "the vertex list")?,
                            Prop::List(c, t, _) => skip_list(&mut body, *c, *t, "the vertex list")?,
                        }
                    }
                    let g = |o: Option<usize>| vals[o.unwrap_or(0)];
                    let p = [g(s.xyz[0]), g(s.xyz[1]), g(s.xyz[2])];
                    if p.iter().any(|x| !x.is_finite()) {
                        return Err(inv(format!("vertex {vi} has a NaN/inf coordinate")));
                    }
                    r.pos.push(p);
                    if want_n {
                        r.normal.push([g(s.n[0]) as f32, g(s.n[1]) as f32, g(s.n[2]) as f32]);
                    }
                    if want_c {
                        let ch = |i: usize| s.rgba[i].map_or(1.0, |(k, sc)| (vals[k] / sc) as f32);
                        r.colour.push([ch(0), ch(1), ch(2), ch(3)]);
                    }
                    if want_uv {
                        r.uv.push([g(s.uv[0]) as f32, g(s.uv[1]) as f32]);
                    }
                }
            }
            "face" if r.face_start.is_empty() && seen_vertex => {
                let vi = el
                    .props
                    .iter()
                    .position(|p| matches!(p, Prop::List(..)) && matches!(p.name(), "vertex_indices" | "vertex_index"))
                    .ok_or_else(|| inv("the face element has no 'vertex_indices' list"))?;
                if let Prop::List(_, t, _) = &el.props[vi] {
                    if !t.is_int() {
                        return Err(inv("face 'vertex_indices' must be an integer list"));
                    }
                }
                let tc = el.props.iter().position(|p| matches!(p, Prop::List(..)) && p.name() == "texcoord").filter(|_| want_attrs);
                r.face_start = alloc(el.count + 1, "faces")?;
                r.idx = alloc(el.count.saturating_mul(3), "face indices")?;
                let n = r.pos.len();
                for fi in 0..el.count {
                    if fi & 0xffff == 0 {
                        crate::progress::checkpoint();
                    }
                    let face_idx0 = r.idx.len();
                    r.face_start.push(face_idx0);
                    let mut tc_cnt: Option<usize> = None;
                    for (k, p) in el.props.iter().enumerate() {
                        match p {
                            Prop::List(c, t, _) if k == vi => {
                                let cnt = list_len(&mut body, *c, *t, "the face list")?;
                                r.idx.try_reserve(cnt).map_err(|_| inv(format!("cannot allocate memory for {cnt} face indices")))?;
                                for _ in 0..cnt {
                                    let x = body.read(*t, "the face list")?;
                                    if x < 0.0 || x >= n as f64 {
                                        return Err(inv(format!("face {fi} names vertex {x} of {n}")));
                                    }
                                    r.idx.push(x as u32);
                                }
                            }
                            Prop::List(c, t, _) if Some(k) == tc => {
                                let cnt = list_len(&mut body, *c, *t, "the face list")?;
                                tc_cnt = Some(cnt);
                                let mut uv = Vec::with_capacity(cnt.min(64) / 2);
                                let mut tmp = [0.0f32; 2];
                                for j in 0..cnt {
                                    let v = body.read(*t, "the face list")?;
                                    if !v.is_finite() || !(v as f32).is_finite() {
                                        return Err(inv(format!("face {fi} has a NaN/inf texcoord")));
                                    }
                                    tmp[j % 2] = v as f32;
                                    if j % 2 == 1 {
                                        uv.push(tmp);
                                    }
                                }
                                r.corner_uv.extend(uv);
                            }
                            Prop::List(c, t, _) => skip_list(&mut body, *c, *t, "the face list")?,
                            Prop::One(t, _) => {
                                body.read(*t, "the face list")?;
                            }
                        }
                    }
                    let poly_len = r.idx.len() - face_idx0;
                    if let Some(c) = tc_cnt {
                        if c != 2 * poly_len || r.corner_uv.len() != r.idx.len() {
                            return Err(inv(format!("face {fi}: the texcoord list does not hold 2 values per corner")));
                        }
                    }
                }
                r.face_start.push(r.idx.len());
            }
            _ => {
                for _ in 0..el.count {
                    for p in &el.props {
                        match p {
                            Prop::One(t, _) => {
                                body.read(*t, &format!("element '{}'", el.name))?;
                            }
                            Prop::List(c, t, _) => skip_list(&mut body, *c, *t, &format!("element '{}'", el.name))?,
                        }
                    }
                }
            }
        }
    }
    if !seen_vertex || r.face_start.is_empty() {
        return Err(inv("the face element comes before the vertex element"));
    }
    Ok(r)
}

fn list_len(body: &mut Body, c: Scalar, t: Scalar, what: &str) -> Result<usize> {
    let x = body.read(c, what)?;
    if x < 0.0 || x.fract() != 0.0 {
        return Err(inv(format!("{what}: list length {x} is not a count")));
    }
    let n = x as usize;
    let min_bytes = match body.f {
        Format::Ascii => n.checked_mul(2).map(|b| b.saturating_sub(1)),
        Format::Le | Format::Be => n.checked_mul(t.size()),
    };
    if min_bytes.is_none_or(|need| need > body.remaining()) {
        return Err(body.truncated(what));
    }
    Ok(n)
}

fn skip_list(body: &mut Body, c: Scalar, t: Scalar, what: &str) -> Result<()> {
    let n = list_len(body, c, t, what)?;
    for _ in 0..n {
        body.read(t, what)?;
    }
    Ok(())
}

/// Triangulate the polygons; for each output corner also returns the polygon corner it came from (flat index into
/// `r.idx`).
fn triangulate(r: &Raw) -> Result<(TriMesh, Vec<usize>)> {
    let mut stats = crate::io::ObjTriangulateStats::default();
    let n_poly = r.face_start.len().saturating_sub(1);
    let mut tris: Vec<[u32; 3]> = alloc(n_poly, "triangles")?;
    let mut src: Vec<usize> = Vec::new();
    let mut tmp: Vec<[u32; 3]> = Vec::new();
    for f in 0..n_poly {
        let (a, b) = (r.face_start[f], r.face_start[f + 1]);
        let poly = &r.idx[a..b];
        tmp.clear();
        match poly.len() {
            0..=2 => return Err(inv(format!("face {f} has {} vertices (expected at least 3)", poly.len()))),
            3 => tmp.push([poly[0], poly[1], poly[2]]),
            _ => crate::io::triangulate_obj_polygon(&r.pos, poly, 0, &mut tmp, &mut stats),
        }
        if poly.len() == 3 {
            // a triangle keeps its corner order: a repeated index must not collapse onto its first occurrence
            src.extend([a, a + 1, a + 2]);
            tris.extend_from_slice(&tmp);
            continue;
        }
        for t in &tmp {
            for &v in t {
                // the polygon corner this triangle corner came from (first occurrence of that vertex in the polygon)
                let k = poly.iter().position(|&x| x == v).unwrap_or(0);
                src.push(a + k);
            }
        }
        tris.extend_from_slice(&tmp);
    }
    Ok((TriMesh { positions: r.pos.clone(), triangles: tris }, src))
}

fn note_polygons(path: &Path, r: &Raw) {
    crate::io::note_polygons(path, r.face_start.windows(2).filter(|w| w[1] - w[0] > 3).count());
}

/// A PLY mesh: positions + triangles (polygons triangulated as OBJ's are).
pub fn load_ply(path: &Path) -> Result<TriMesh> {
    let r = read_ply(path, false)?;
    let m = triangulate(&r)?.0;
    note_polygons(path, &r);
    Ok(m)
}

/// A PLY mesh with its per-vertex normals / colours / UVs (or per-corner face `texcoord` lists) as per-corner tables.
pub fn load_ply_attrs(path: &Path) -> Result<(TriMesh, WedgeAttrs)> {
    let r = read_ply(path, true)?;
    let (m, src) = triangulate(&r)?;
    note_polygons(path, &r);
    let mut w = WedgeAttrs::default();
    let vert = |c: usize| r.idx[c] as usize;
    if !r.corner_uv.is_empty() {
        w.uv0 = src.iter().map(|&c| r.corner_uv[c]).collect();
    } else if !r.uv.is_empty() {
        w.uv0 = src.iter().map(|&c| r.uv[vert(c)]).collect();
    }
    if !r.normal.is_empty() {
        w.normal = src.iter().map(|&c| r.normal[vert(c)]).collect();
    }
    if !r.colour.is_empty() {
        w.color0 = src.iter().map(|&c| r.colour[vert(c)]).collect();
    }
    w.validate(m.n_faces())?;
    Ok((m, w))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn polish10_repeated_index_triangle_keeps_per_corner_texcoords() {
        let txt = "ply\nformat ascii 1.0\nelement vertex 3\nproperty float x\nproperty float y\nproperty float z\n\
element face 1\nproperty list uchar int vertex_indices\nproperty list uchar float texcoord\nend_header\n\
0 0 0\n1 0 0\n0 1 0\n3 0 1 1 6 0.1 0.2 0.3 0.4 0.5 0.6\n";
        let dir = std::env::temp_dir().join(format!("fym_polish10_ply_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("rep.ply");
        std::fs::write(&p, txt).unwrap();
        let res = load_ply_attrs(&p);
        let _ = std::fs::remove_dir_all(&dir);
        let (m, w) = res.unwrap();
        assert_eq!(m.triangles, vec![[0, 1, 1]]);
        assert_eq!(w.uv0, vec![[0.1f32, 0.2], [0.3, 0.4], [0.5, 0.6]]);
    }
}
