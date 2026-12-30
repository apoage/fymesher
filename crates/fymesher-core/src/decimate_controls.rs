//! FYM-X2: native collapse controls for the QEM decimator ([`crate::decimate`]): per-vertex locks, per-edge cost
//! multipliers and protected curves, read from one JSON side file / module parameter:
//!
//! ```json
//! {"version": 1,
//!  "locked_vertices": [3, 17],
//!  "edge_cost": [[4, 5, 10.0], [8, 9, "inf"]],
//!  "protected_curves": [{"vertices": [10, 11, 12, 13], "closed": true, "corners": [12]}],
//!  "curve_tol": 0.001}
//! ```
//!
//! **Vertex numbering.** For the CLI (`fymesher decimate --controls` and `--weights`), every vertex id uses the
//! **input file's 0-based vertex order** (OBJ: 0-based `v` line order; glTF / GLB: concatenated `POSITION` accessor
//! order across loaded `TRIANGLES` primitives in scene-graph pre-order DFS), mapped internally to the exact-welded
//! mesh via [`crate::drivers::load::load_exact_with_vertex_map`] (welded exact duplicates map to their surviving
//! vertex; unreferenced file vertices are rejected with a typed error). For direct Rust / router module calls, ids
//! index the `TriMesh` handed to the decimator / step; no pinch-vertex split runs when controls are given. Router
//! steps that were loaded from a file follow the CLI rule (FYM-T38): see [`ControlIds`] and
//! [`DecimateControls::resolve_for_step`].
//!
//! **Semantics.**
//! - `locked_vertices`: never moved, never removed. A collapse touching one keeps the locked vertex's exact position;
//!   an edge between two locked vertices never collapses (the existing `DecimateParams::locked` rule).
//! - `edge_cost`: `[a, b, m]`, `(a, b)` an edge of the mesh, `m` finite and `>= 0` or the string `"inf"` (JSON has no
//!   infinity): the collapse cost of that edge is multiplied by `m` (`"inf"` = the edge never collapses). A QEM cost of
//!   0 (a flat region) stays 0 for any finite `m`; the negative short-edge priority keys (`min_edge > 0`) are not
//!   scaled. When a collapse merges two edges into one (the edges `(a, x)` and `(b, x)` of a collapsed `(a, b)`), the
//!   merged edge carries the larger multiplier (an edge without an entry counts as 1); an edge that only moves keeps
//!   its multiplier.
//! - `protected_curves`: polylines of vertex ids whose consecutive vertices (and last-first when `closed`) are mesh
//!   edges. Curve vertices never move. A curve vertex is removed only by a collapse ALONG its curve (onto a curve
//!   neighbour), and only when every original curve vertex between the two remaining neighbours stays within
//!   `curve_tol * bbox_diag` of the new chord; a closed curve keeps at least 3 vertices. An off-curve vertex may
//!   collapse onto a curve vertex (at the curve vertex's exact position). Open-curve end points, `corners`, and
//!   vertices that appear on more than one curve are locked.
//! - Per-face weights (`DecimateParams::face_weights`) are unchanged.

#![warn(missing_docs)]

use std::collections::HashMap;

use serde::{Deserialize, Deserializer, Serialize, Serializer};

use crate::math::*;
use crate::mesh::TriMesh;
use crate::{Error, Result};

/// Largest number of entries in any one control list (`locked_vertices`, `edge_cost`, `protected_curves`) and largest
/// total number of curve vertices (2^24; the CLI file itself is bounded to 64 MiB).
pub const MAX_CONTROL_ENTRIES: usize = 1 << 24;

/// A per-edge cost multiplier: a finite number `>= 0`, or `+inf` (written `"inf"` in JSON).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EdgeMult(pub f64);

impl Serialize for EdgeMult {
    fn serialize<S: Serializer>(&self, s: S) -> std::result::Result<S::Ok, S::Error> {
        if self.0 == f64::INFINITY {
            s.serialize_str("inf")
        } else {
            s.serialize_f64(self.0)
        }
    }
}

impl<'de> Deserialize<'de> for EdgeMult {
    fn deserialize<D: Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(untagged)]
        enum Raw {
            Num(f64),
            Str(String),
        }
        match Raw::deserialize(d)? {
            Raw::Num(x) => Ok(EdgeMult(x)),
            Raw::Str(s) if s == "inf" => Ok(EdgeMult(f64::INFINITY)),
            Raw::Str(s) => Err(serde::de::Error::custom(format!(
                "edge cost multiplier \"{s}\" is not a number or \"inf\""
            ))),
        }
    }
}

/// One `edge_cost` entry `[a, b, multiplier]`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EdgeCost(pub u32, pub u32, pub EdgeMult);

/// One protected curve.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProtectedCurve {
    /// The polyline's vertex ids in order (no repeats; a closed curve does not repeat its first vertex).
    pub vertices: Vec<u32>,
    /// `true`: the last vertex connects back to the first.
    #[serde(default)]
    pub closed: bool,
    /// Vertex ids of the curve that are locked (marked corners).
    #[serde(default)]
    pub corners: Vec<u32>,
}

/// FYM-T38 (audit D6 P3-1): which vertex numbering a controls document uses. `fymesher decimate --controls` always
/// uses the input FILE order; a router step receives the loader's mesh, whose order differs on OBJ files whose `v`
/// order is not first-use order. `Unspecified` and `File` mean file ids (resolved through the file's vertex map when
/// the step's mesh is the unmodified exact load of the input file, refused otherwise); `Step` means the ids index the
/// mesh handed to the step.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum ControlIds {
    /// no `ids` key
    #[default]
    Unspecified,
    /// `"ids": "file"`
    File,
    /// `"ids": "step"`
    Step,
}

impl ControlIds {
    fn is_unspecified(&self) -> bool {
        *self == ControlIds::Unspecified
    }
}

/// The `--controls` file / `controls` module parameter (schema version 1).
///
/// Deserialisation accepts a JSON **object** only (serde would otherwise also read a positional list
/// `[version, locked_vertices, ...]` and fill the missing tail with defaults) and every serde error names `controls`.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct DecimateControls {
    /// Schema version: must be 1.
    pub version: u32,
    /// Vertex ids never moved and never removed.
    pub locked_vertices: Vec<u32>,
    /// Per-edge collapse-cost multipliers.
    pub edge_cost: Vec<EdgeCost>,
    /// Polylines whose vertices only collapse along the curve.
    pub protected_curves: Vec<ProtectedCurve>,
    /// Curve deviation tolerance relative to the mesh's bounding-box diagonal (finite, `>= 0`); required when
    /// `protected_curves` is not empty.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub curve_tol: Option<f64>,
    /// Vertex numbering (`"ids": "file" | "step"`); absent = file ids. See [`ControlIds`].
    #[serde(skip_serializing_if = "ControlIds::is_unspecified")]
    pub ids: ControlIds,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ControlsDoc {
    version: u32,
    #[serde(default)]
    locked_vertices: Vec<u32>,
    #[serde(default)]
    edge_cost: Vec<EdgeCost>,
    #[serde(default)]
    protected_curves: Vec<ProtectedCurve>,
    #[serde(default)]
    curve_tol: Option<f64>,
    #[serde(default)]
    ids: Option<String>,
}

impl DecimateControls {
    /// Build from a JSON value: an object only; the error text starts with `controls:`.
    fn from_value(v: serde_json::Value) -> std::result::Result<Self, String> {
        if !v.is_object() {
            let what = match &v {
                serde_json::Value::Array(_) => "a list (it must be an object with the keys version, locked_vertices, edge_cost, protected_curves, curve_tol)".to_string(),
                other => format!("{} (it must be an object)", match other {
                    serde_json::Value::Null => "null",
                    serde_json::Value::Bool(_) => "a boolean",
                    serde_json::Value::Number(_) => "a number",
                    _ => "a string",
                }),
            };
            return Err(format!("controls: got {what}"));
        }
        let d: ControlsDoc = serde_json::from_value(v).map_err(|e| format!("controls: {e}"))?;
        let ids = match d.ids.as_deref() {
            None => ControlIds::Unspecified,
            Some("file") => ControlIds::File,
            Some("step") => ControlIds::Step,
            Some(o) => return Err(format!("controls: ids {o:?} is not \"file\" or \"step\"")),
        };
        Ok(DecimateControls {
            ids,
            version: d.version,
            locked_vertices: d.locked_vertices,
            edge_cost: d.edge_cost,
            protected_curves: d.protected_curves,
            curve_tol: d.curve_tol,
        })
    }
}

impl<'de> Deserialize<'de> for DecimateControls {
    fn deserialize<D: Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
        let v = serde_json::Value::deserialize(d)?;
        DecimateControls::from_value(v).map_err(serde::de::Error::custom)
    }
}

fn inv(who: &str, msg: String) -> Error {
    Error::Invalid(format!("{who}: {msg}"))
}

impl DecimateControls {
    /// Parse a controls JSON document (bounded nesting depth); errors name `who`.
    pub fn from_json_slice(who: &str, buf: &[u8]) -> Result<Self> {
        crate::router::check_json_depth(buf, 8).map_err(|_| inv(who, "JSON nesting depth exceeds the maximum 8".into()))?;
        let v: serde_json::Value = serde_json::from_slice(buf).map_err(|e| inv(who, format!("invalid JSON: {e}")))?;
        let c = DecimateControls::from_value(v).map_err(|e| inv(who, format!("invalid JSON: {}", e.trim_start_matches("controls: "))))?;
        c.validate_shape(who)?;
        Ok(c)
    }

    /// Mesh-independent checks: version, list sizes, multipliers, curve shapes, `curve_tol`.
    pub fn validate_shape(&self, who: &str) -> Result<()> {
        if self.version != 1 {
            return Err(inv(who, format!("version {} is not supported (expected 1)", self.version)));
        }
        let total_curve: usize = self.protected_curves.iter().map(|c| c.vertices.len()).sum();
        let total_corners: usize = self.protected_curves.iter().map(|c| c.corners.len()).sum();
        for (name, n) in [
            ("locked_vertices", self.locked_vertices.len()),
            ("edge_cost", self.edge_cost.len()),
            ("protected_curves", self.protected_curves.len()),
            ("protected_curves[].vertices (total)", total_curve),
            ("protected_curves[].corners (total)", total_corners),
        ] {
            if n > MAX_CONTROL_ENTRIES {
                return Err(inv(who, format!("{name} has {n} entries, at most {MAX_CONTROL_ENTRIES}")));
            }
        }
        for (i, EdgeCost(a, b, m)) in self.edge_cost.iter().enumerate() {
            if !(m.0 == f64::INFINITY || (m.0.is_finite() && m.0 >= 0.0)) {
                return Err(inv(who, format!("edge_cost[{i}] = [{a}, {b}, {}]: the multiplier must be finite and >= 0, or \"inf\"", m.0)));
            }
            if a == b {
                return Err(inv(who, format!("edge_cost[{i}] = [{a}, {b}, ..]: an edge needs two different vertices")));
            }
        }
        for (ci, c) in self.protected_curves.iter().enumerate() {
            let min = if c.closed { 3 } else { 2 };
            if c.vertices.len() < min {
                return Err(inv(
                    who,
                    format!("protected_curves[{ci}] has {} vertices, a {} curve needs at least {min}", c.vertices.len(), if c.closed { "closed" } else { "open" }),
                ));
            }
            let mut s = c.vertices.clone();
            s.sort_unstable();
            if let Some(w) = s.windows(2).find(|w| w[0] == w[1]) {
                return Err(inv(who, format!("protected_curves[{ci}] repeats vertex {} (a closed curve sets \"closed\": true instead of repeating its first vertex)", w[0])));
            }
            if let Some(&k) = c.corners.iter().find(|k| s.binary_search(k).is_err()) {
                return Err(inv(who, format!("protected_curves[{ci}].corners has vertex {k}, which is not on the curve")));
            }
        }
        match self.curve_tol {
            Some(t) if !(t.is_finite() && t >= 0.0) => {
                return Err(inv(who, format!("curve_tol {t} must be finite and >= 0")));
            }
            None if !self.protected_curves.is_empty() => {
                return Err(inv(who, "curve_tol is required when protected_curves is not empty (relative to the bounding-box diagonal, e.g. 0.001)".into()));
            }
            _ => {}
        }
        Ok(())
    }

    /// All checks against `m`: [`Self::validate_shape`], ids in range, `edge_cost` edges and curve segments exist,
    /// no edge listed twice in `edge_cost`.
    pub fn validate(&self, who: &str, m: &TriMesh) -> Result<()> {
        self.validate_shape(who)?;
        let nv = m.n_verts();
        let oor = |what: String, v: u32| inv(who, format!("{what} = {v} is out of range for {nv} vertices"));
        for (i, &v) in self.locked_vertices.iter().enumerate() {
            if v as usize >= nv {
                return Err(oor(format!("locked_vertices[{i}]"), v));
            }
        }
        for (i, EdgeCost(a, b, _)) in self.edge_cost.iter().enumerate() {
            for v in [*a, *b] {
                if v as usize >= nv {
                    return Err(oor(format!("edge_cost[{i}] vertex"), v));
                }
            }
        }
        for (ci, c) in self.protected_curves.iter().enumerate() {
            for (k, &v) in c.vertices.iter().enumerate() {
                if v as usize >= nv {
                    return Err(oor(format!("protected_curves[{ci}].vertices[{k}]"), v));
                }
            }
        }
        if self.edge_cost.is_empty() && self.protected_curves.is_empty() {
            return Ok(());
        }
        let et = crate::edges::EdgeTable::build(&m.triangles);
        let mut seen: HashMap<(u32, u32), usize> = HashMap::with_capacity(self.edge_cost.len());
        for (i, EdgeCost(a, b, _)) in self.edge_cost.iter().enumerate() {
            if et.find(*a, *b).is_none() {
                return Err(inv(who, format!("edge_cost[{i}] = [{a}, {b}, ..] is not an edge of the mesh")));
            }
            if let Some(j) = seen.insert(ekey(*a, *b), i) {
                return Err(inv(who, format!("edge_cost[{i}] repeats the edge [{a}, {b}] of edge_cost[{j}]")));
            }
        }
        for (ci, c) in self.protected_curves.iter().enumerate() {
            let n = c.vertices.len();
            let segs = if c.closed { n } else { n - 1 };
            for k in 0..segs {
                let (a, b) = (c.vertices[k], c.vertices[(k + 1) % n]);
                if et.find(a, b).is_none() {
                    return Err(inv(who, format!("protected_curves[{ci}]: segment [{a}, {b}] is not an edge of the mesh")));
                }
            }
        }
        Ok(())
    }

    /// Map file-order vertex ids through `map` into `m`'s loaded welded vertex order and validate every entry against
    /// `m`, keeping all error messages in terms of the user's file vertex ids (GLM-R1 d-1).
    pub fn remap_and_validate(
        &self,
        who: &str,
        map: &crate::drivers::load::FileVertexMap,
        m: &TriMesh,
    ) -> Result<Self> {
        self.validate_shape(who)?;
        let mut locked_vertices = Vec::with_capacity(self.locked_vertices.len());
        for (i, &v) in self.locked_vertices.iter().enumerate() {
            locked_vertices.push(map.resolve(who, &format!("locked_vertices[{i}]"), v)?);
        }
        let mut edge_cost = Vec::with_capacity(self.edge_cost.len());
        for (i, EdgeCost(a, b, mult)) in self.edge_cost.iter().enumerate() {
            let ma = map.resolve(who, &format!("edge_cost[{i}] vertex"), *a)?;
            let mb = map.resolve(who, &format!("edge_cost[{i}] vertex"), *b)?;
            if ma == mb {
                return Err(inv(
                    who,
                    format!("edge_cost[{i}] = [{a}, {b}, ..]: both vertices weld to the same position"),
                ));
            }
            edge_cost.push(EdgeCost(ma, mb, *mult));
        }
        let mut protected_curves = Vec::with_capacity(self.protected_curves.len());
        for (ci, c) in self.protected_curves.iter().enumerate() {
            let mut vertices = Vec::with_capacity(c.vertices.len());
            for (k, &v) in c.vertices.iter().enumerate() {
                vertices.push(map.resolve(who, &format!("protected_curves[{ci}].vertices[{k}]"), v)?);
            }
            let mut s = vertices.clone();
            s.sort_unstable();
            if s.windows(2).any(|w| w[0] == w[1]) {
                return Err(inv(
                    who,
                    format!("protected_curves[{ci}] has distinct file vertices that weld to the same position"),
                ));
            }
            let mut corners = Vec::with_capacity(c.corners.len());
            for (j, &k) in c.corners.iter().enumerate() {
                corners.push(map.resolve(who, &format!("protected_curves[{ci}].corners[{j}]"), k)?);
            }
            protected_curves.push(ProtectedCurve { vertices, closed: c.closed, corners });
        }
        if !edge_cost.is_empty() || !protected_curves.is_empty() {
            let et = crate::edges::EdgeTable::build(&m.triangles);
            let mut seen: HashMap<(u32, u32), (usize, u32, u32)> = HashMap::with_capacity(edge_cost.len());
            for (i, (orig, mapped)) in self.edge_cost.iter().zip(&edge_cost).enumerate() {
                let (oa, ob) = (orig.0, orig.1);
                let (ma, mb) = (mapped.0, mapped.1);
                if et.find(ma, mb).is_none() {
                    return Err(inv(who, format!("edge_cost[{i}] = [{oa}, {ob}, ..] is not an edge of the mesh")));
                }
                if let Some((j, ja, jb)) = seen.insert(ekey(ma, mb), (i, oa, ob)) {
                    let extra = if ekey(oa, ob) != ekey(ja, jb) { " (after exact weld)" } else { "" };
                    return Err(inv(
                        who,
                        format!("edge_cost[{i}] repeats the edge [{oa}, {ob}] of edge_cost[{j}]{extra}"),
                    ));
                }
            }
            for (ci, (orig_c, mapped_c)) in self.protected_curves.iter().zip(&protected_curves).enumerate() {
                let n = mapped_c.vertices.len();
                let segs = if mapped_c.closed { n } else { n - 1 };
                for k in 0..segs {
                    let (ma, mb) = (mapped_c.vertices[k], mapped_c.vertices[(k + 1) % n]);
                    if et.find(ma, mb).is_none() {
                        let (oa, ob) = (orig_c.vertices[k], orig_c.vertices[(k + 1) % n]);
                        return Err(inv(
                            who,
                            format!("protected_curves[{ci}]: segment [{oa}, {ob}] is not an edge of the mesh"),
                        ));
                    }
                }
            }
        }
        Ok(DecimateControls {
            version: self.version,
            locked_vertices,
            edge_cost,
            protected_curves,
            curve_tol: self.curve_tol,
            ids: ControlIds::Unspecified,
        })
    }

    /// FYM-T38 (audit D6 P3-1): the controls of a router module step in the numbering of the mesh the step receives.
    /// `"ids": "step"` (or an asset without an input file, e.g. an in-memory mesh) = the ids already index that mesh.
    /// Otherwise the ids are input-FILE ids, as for `fymesher decimate --controls`: they are mapped through the file's
    /// vertex map when the step's mesh is exactly the exact-welded load of the input file (nothing changed it and the
    /// recipe's `load.weld` is exact); if an earlier step changed the mesh (or the weld is not exact) file ids no longer
    /// exist and the controls are refused, naming `"ids": "step"`.
    pub fn resolve_for_step(
        &self,
        who: &str,
        asset: &crate::asset::Asset,
        reg: &crate::registry::Registry,
    ) -> Result<DecimateControls> {
        let Some(inp) = asset.input.as_ref() else {
            if self.ids == ControlIds::File {
                return Err(inv(who, "\"ids\": \"file\" needs an input file, and this asset has none".into()));
            }
            return Ok(self.clone());
        };
        if self.ids == ControlIds::Step || self.is_empty() {
            return Ok(self.clone());
        }
        let m_now = asset.tri()?;
        const MISMATCH_MSG: &str = "vertex ids are input-file ids (as in `decimate --controls`), but the mesh handed to this step is not the \
             exact-welded load of the input file (an earlier step changed it, or load.weld is not exact), so file ids \
             no longer exist; add \"ids\": \"step\" to the controls to index the mesh this step receives";
        // FYM-T38v (Decision d): prefer the file-vertex map carried from `Asset::load_with_file_vertex_map` (zero
        // second read of the input file). Fall back to `load_exact_with_vertex_map` only when `Asset::load` was used.
        if let Some((vmap, unchanged)) = asset.carried_file_vertex_map() {
            if !unchanged {
                return Err(inv(who, MISMATCH_MSG.into()));
            }
            return self.remap_and_validate(who, vmap, m_now);
        }
        let (m_file, vmap) = crate::drivers::load::load_exact_with_vertex_map(&inp.path, reg)?;
        if m_now.positions != m_file.positions || m_now.triangles != m_file.triangles {
            return Err(inv(who, MISMATCH_MSG.into()));
        }
        self.remap_and_validate(who, &vmap, &m_file)
    }

    /// The set of vertices the controls lock (explicit locks, open-curve end points, corners, vertices on more than
    /// one curve). Ids must be valid for `nv` ([`Self::validate`]).
    pub fn locked_mask(&self, nv: usize) -> Vec<bool> {
        let mut lk = vec![false; nv];
        for &v in &self.locked_vertices {
            lk[v as usize] = true;
        }
        let mut seen = vec![false; if self.protected_curves.is_empty() { 0 } else { nv }];
        for c in &self.protected_curves {
            if !c.closed {
                lk[c.vertices[0] as usize] = true;
                lk[*c.vertices.last().expect("validated: >= 2 vertices") as usize] = true;
            }
            for &k in &c.corners {
                lk[k as usize] = true;
            }
            for &v in &c.vertices {
                if seen[v as usize] {
                    lk[v as usize] = true;
                }
                seen[v as usize] = true;
            }
        }
        lk
    }

    /// The controls restricted to the vertices `v_used` (sorted original ids of one component), renumbered to their
    /// positions in `v_used`. Curves and edges have all their vertices in one component (their segments are edges).
    /// `tol_scale` rescales `curve_tol` (relative to the component's own bounding-box diagonal: whole / component).
    pub fn restrict(&self, v_used: &[u32], tol_scale: f64) -> DecimateControls {
        let map = |v: u32| v_used.binary_search(&v).ok().map(|i| i as u32);
        DecimateControls {
            version: self.version,
            locked_vertices: self.locked_vertices.iter().filter_map(|&v| map(v)).collect(),
            edge_cost: self
                .edge_cost
                .iter()
                .filter_map(|EdgeCost(a, b, m)| Some(EdgeCost(map(*a)?, map(*b)?, *m)))
                .collect(),
            protected_curves: self
                .protected_curves
                .iter()
                .filter_map(|c| {
                    let vertices = c.vertices.iter().map(|&v| map(v)).collect::<Option<Vec<u32>>>()?;
                    let corners = c.corners.iter().map(|&v| map(v)).collect::<Option<Vec<u32>>>()?;
                    Some(ProtectedCurve { vertices, closed: c.closed, corners })
                })
                .collect(),
            curve_tol: self.curve_tol.map(|t| t * tol_scale),
            ids: self.ids,
        }
    }

    /// `true` when the controls lock any vertex or protect any curve (a component holding one must not be dropped).
    pub fn protects_vertices(&self) -> bool {
        !self.locked_vertices.is_empty() || !self.protected_curves.is_empty()
    }

    /// `true` when no locks, edge costs, or protected curves are present.
    pub fn is_empty(&self) -> bool {
        self.locked_vertices.is_empty() && self.edge_cost.is_empty() && self.protected_curves.is_empty()
    }
}

/// What the controls did during one decimation (reported only when controls are given).
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct ControlReport {
    /// Vertices locked by the controls (explicit locks plus curve end points / corners / crossings).
    pub locked_vertices: usize,
    /// `edge_cost` entries.
    pub edge_cost_entries: usize,
    /// Protected curves.
    pub curves: usize,
    /// Vertices on protected curves (with multiplicity across curves).
    pub curve_vertices: usize,
    /// Curve vertices left on their curves in the output (with multiplicity across curves).
    pub curve_vertices_out: usize,
    /// Distinct edges with an `inf` multiplier in the input.
    pub inf_edges_in: usize,
    /// Edges with an `inf` multiplier present in the output (input `inf` edges, followed through collapses). A collapse
    /// that would merge two `inf` edges into one, or remove one from the faces, is refused, so this equals
    /// `inf_edges_in` (the end points of an `inf` edge may still slide; lock them to keep their positions).
    pub inf_edges_out: usize,
    /// Absolute curve tolerance (`curve_tol * bbox_diag`).
    pub curve_tol_abs: f64,
    /// Collapses that removed a curve vertex along its curve.
    pub curve_collapses: usize,
    /// Collapses refused because the edge's multiplier is `inf`.
    pub refused_edge_inf: usize,
    /// Collapses refused because they would merge two `inf` edges into one.
    pub refused_inf_merge: usize,
    /// Collapses refused because they would move a curve vertex off its curve, or join vertices of different curves /
    /// non-consecutive curve vertices.
    pub refused_curve: usize,
    /// Along-curve collapses refused by `curve_tol` (or a closed curve down to 3 vertices).
    pub refused_curve_tol: usize,
    /// Live edges blocked by a locked vertex (controls or `--weights locked`) when strict pass 1 stalled above the
    /// target (the existing `stalled_edges.locked` guard, attributed to the controls when any vertex is locked).
    pub stalled_locked: usize,
    /// Live edges blocked by an `inf` multiplier when strict pass 1 stalled above the target.
    pub stalled_edge_inf: usize,
    /// Live edges blocked by curve rules (incl. tolerance) when strict pass 1 stalled above the target.
    pub stalled_curve: usize,
    /// `faces_out <= target_faces`.
    pub budget_reached: bool,
    /// A lower bound on the output face count implied by the locked vertices (`max(0, 2 L - 2 chi)` on a closed
    /// edge-manifold input, `max(0, L - 2 chi)` with boundaries; `chi` the input's Euler characteristic, `L` the locked
    /// vertices used by faces). `None` when it does not hold: non-edge-manifold input, or topology-changing stall
    /// recovery enabled.
    pub lower_bound_faces: Option<usize>,
    /// Why the budget was not reached (empty when it was).
    pub message: String,
}

impl ControlReport {
    /// Sum the counts of another (per-component) report into `self`; the lower bound is `None` if either is.
    pub fn add_assign(&mut self, o: &ControlReport) {
        self.locked_vertices += o.locked_vertices;
        self.edge_cost_entries += o.edge_cost_entries;
        self.curves += o.curves;
        self.curve_vertices += o.curve_vertices;
        self.curve_vertices_out += o.curve_vertices_out;
        self.inf_edges_in += o.inf_edges_in;
        self.inf_edges_out += o.inf_edges_out;
        self.curve_tol_abs = self.curve_tol_abs.max(o.curve_tol_abs);
        self.curve_collapses += o.curve_collapses;
        self.refused_edge_inf += o.refused_edge_inf;
        self.refused_inf_merge += o.refused_inf_merge;
        self.refused_curve += o.refused_curve;
        self.refused_curve_tol += o.refused_curve_tol;
        self.stalled_locked += o.stalled_locked;
        self.stalled_edge_inf += o.stalled_edge_inf;
        self.stalled_curve += o.stalled_curve;
        self.lower_bound_faces = match (self.lower_bound_faces, o.lower_bound_faces) {
            (Some(a), Some(b)) => Some(a + b),
            _ => None,
        };
    }

    /// Build an accurate report for an untouched mesh `m` (e.g. already `<= target_faces` so no collapses ran).
    pub(crate) fn for_untouched(c: &DecimateControls, m: &TriMesh) -> ControlReport {
        let lk = c.locked_mask(m.n_verts());
        let n_locked = lk.iter().filter(|&&x| x).count();
        let ctl = Ctl::new(c, m, n_locked);
        let falive = vec![true; m.n_faces()];
        let mut rep = ctl.finish(&m.triangles, &falive);
        rep.budget_reached = true;
        rep
    }
}

/// Why a collapse is refused by the controls.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CtlRefusal {
    EdgeInf,
    InfMerge,
    Curve,
    CurveTol,
}

const NIL: u32 = u32::MAX;

struct Curve {
    closed: bool,
    orig: Vec<V3>,
    alive: Vec<bool>,
    prv: Vec<u32>,
    nxt: Vec<u32>,
    n_alive: usize,
}

/// Live control state during one decimation (current vertex ids).
pub(crate) struct Ctl {
    mult: HashMap<(u32, u32), f64>,
    /// Per vertex id: its (curve, index) memberships; empty when there are no curves.
    memb: Vec<Vec<(u32, u32)>>,
    curves: Vec<Curve>,
    tol: f64,
    has_inf: bool,
    inf_deg: Vec<u32>,
    pub(crate) rep: ControlReport,
    /// FYM-A5: seam sliding state (`None` = the X2 rules: curve vertices never move).
    slide: Option<Slide>,
}

/// FYM-A5 seam sliding (attributes `seam_mode = slide`): per curve and curve index the live vertex id, the side UVs
/// (left / right of the curve direction) at the start and now, and whether the index may move.
struct Slide {
    vid: Vec<Vec<u32>>,
    uv0: Vec<Vec<[[f32; 2]; 2]>>,
    uv: Vec<Vec<[[f32; 2]; 2]>>,
    fixed: Vec<Vec<bool>>,
    uv_tol: f64,
    /// Hard caps (absolute 3D, UV): beyond the soft tolerances a slide costs extra, beyond these it is refused.
    cap3: f64,
    capu: f64,
}

/// Distance from the point `p` to the polyline `pts` (2D, f64).
fn dist_polyline2(p: [f64; 2], pts: &[[f64; 2]]) -> f64 {
    let seg = |a: [f64; 2], b: [f64; 2]| {
        let ab = [b[0] - a[0], b[1] - a[1]];
        let l2 = ab[0] * ab[0] + ab[1] * ab[1];
        let t = if l2 <= 0.0 { 0.0 } else { (((p[0] - a[0]) * ab[0] + (p[1] - a[1]) * ab[1]) / l2).clamp(0.0, 1.0) };
        let q = [a[0] + t * ab[0] - p[0], a[1] + t * ab[1] - p[1]];
        (q[0] * q[0] + q[1] * q[1]).sqrt()
    };
    match pts.len() {
        0 => f64::INFINITY,
        1 => seg(pts[0], pts[0]),
        _ => pts.windows(2).map(|w| seg(w[0], w[1])).fold(f64::INFINITY, f64::min),
    }
}

/// Parameter of `np` along `[pa, pb]` (exact 0 / 1 at the end points), clamped to `0..=1`.
pub(crate) fn seg_param(np: V3, pa: V3, pb: V3) -> f64 {
    if np.map(f64::to_bits) == pa.map(f64::to_bits) {
        return 0.0;
    }
    if np.map(f64::to_bits) == pb.map(f64::to_bits) {
        return 1.0;
    }
    let ab = sub(pb, pa);
    let l2 = norm2(ab);
    if l2 <= 0.0 {
        return 0.0;
    }
    (dot(sub(np, pa), ab) / l2).clamp(0.0, 1.0)
}

fn lerp_uv(a: [f32; 2], b: [f32; 2], t: f64) -> [f32; 2] {
    if t == 0.0 {
        return a;
    }
    if t == 1.0 {
        return b;
    }
    [(a[0] as f64 + (b[0] as f64 - a[0] as f64) * t) as f32, (a[1] as f64 + (b[1] as f64 - a[1] as f64) * t) as f32]
}

#[inline]
fn ekey(a: u32, b: u32) -> (u32, u32) {
    if a < b {
        (a, b)
    } else {
        (b, a)
    }
}

/// Distance from `p` to the segment `[a, b]`.
fn dist_seg(p: V3, a: V3, b: V3) -> f64 {
    let ab = sub(b, a);
    let l2 = norm2(ab);
    if l2 <= 0.0 {
        return dist(p, a);
    }
    let t = (dot(sub(p, a), ab) / l2).clamp(0.0, 1.0);
    dist(p, add(a, scale(ab, t)))
}

impl Ctl {
    /// Build the live state for `m` (controls validated against `m`).
    pub(crate) fn new(c: &DecimateControls, m: &TriMesh, n_locked: usize) -> Ctl {
        let nv = m.n_verts();
        let mut mult = HashMap::with_capacity(c.edge_cost.len());
        for EdgeCost(a, b, x) in &c.edge_cost {
            let v = if x.0 == 0.0 { 0.0 } else { x.0 };
            if v != 1.0 {
                mult.insert(ekey(*a, *b), v);
            }
        }
        let mut memb: Vec<Vec<(u32, u32)>> = if c.protected_curves.is_empty() { Vec::new() } else { vec![Vec::new(); nv] };
        let mut curves = Vec::with_capacity(c.protected_curves.len());
        for (ci, pc) in c.protected_curves.iter().enumerate() {
            let n = pc.vertices.len();
            for (k, &v) in pc.vertices.iter().enumerate() {
                memb[v as usize].push((ci as u32, k as u32));
            }
            let prv = (0..n).map(|k| if k > 0 { (k - 1) as u32 } else if pc.closed { (n - 1) as u32 } else { NIL }).collect();
            let nxt = (0..n).map(|k| if k + 1 < n { (k + 1) as u32 } else if pc.closed { 0 } else { NIL }).collect();
            curves.push(Curve {
                closed: pc.closed,
                orig: pc.vertices.iter().map(|&v| m.positions[v as usize]).collect(),
                alive: vec![true; n],
                prv,
                nxt,
                n_alive: n,
            });
        }
        let diag = m.bbox_diag();
        let tol = c.curve_tol.unwrap_or(0.0) * diag;
        let n_inf = mult.values().filter(|&&x| x == f64::INFINITY).count();
        let mut inf_deg = if n_inf > 0 { vec![0u32; nv] } else { Vec::new() };
        if n_inf > 0 {
            for (&(u, v), &val) in &mult {
                if val == f64::INFINITY {
                    inf_deg[u as usize] += 1;
                    inf_deg[v as usize] += 1;
                }
            }
        }
        let rep = ControlReport {
            inf_edges_in: n_inf,
            locked_vertices: n_locked,
            edge_cost_entries: c.edge_cost.len(),
            curves: c.protected_curves.len(),
            curve_vertices: c.protected_curves.iter().map(|x| x.vertices.len()).sum(),
            curve_tol_abs: tol,
            ..Default::default()
        };
        Ctl { mult, memb, curves, tol, has_inf: n_inf > 0, inf_deg, rep, slide: None }
    }

    /// FYM-A5: turn on seam sliding. `c` = the controls this state was built from, `uv0` = per-corner UVs of `m`
    /// (`3 * n_faces`, may be empty), `bnd` = boundary vertices. A curve index whose two sides cannot be read
    /// (edge not shared by exactly two consistently oriented faces, side UVs differ between its two curve edges) or
    /// that lies on the mesh boundary stays fixed.
    #[allow(clippy::needless_range_loop)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn enable_slide(&mut self, c: &DecimateControls, m: &TriMesh, uv0: &[[f32; 2]], uv_eps: f32, uv_tol: f64, cap3_rel: f64, capu: f64, bnd: &[bool]) {
        let mut vf: Vec<Vec<u32>> = vec![Vec::new(); m.n_verts()];
        for (f, t) in m.triangles.iter().enumerate() {
            for &v in t {
                vf[v as usize].push(f as u32);
            }
        }
        let uv_at = |f: u32, v: u32| -> [f32; 2] {
            let t = m.triangles[f as usize];
            match t.iter().position(|&x| x == v) {
                Some(k) if !uv0.is_empty() => uv0[3 * f as usize + k],
                _ => [0.0; 2],
            }
        };
        // (left, right) UVs at `v` of the directed curve edge u -> w (`v` is u or w)
        let sides = |u: u32, w: u32, v: u32| -> Option<[[f32; 2]; 2]> {
            let fs: Vec<u32> = vf[u as usize].iter().copied().filter(|&f| m.triangles[f as usize].contains(&w)).collect();
            if fs.len() != 2 {
                return None;
            }
            let dir = |f: u32| {
                let t = m.triangles[f as usize];
                (0..3).any(|k| t[k] == u && t[(k + 1) % 3] == w)
            };
            let (l, r) = match (dir(fs[0]), dir(fs[1])) {
                (true, false) => (fs[0], fs[1]),
                (false, true) => (fs[1], fs[0]),
                _ => return None,
            };
            Some([uv_at(l, v), uv_at(r, v)])
        };
        let cap3 = (cap3_rel * m.bbox_diag()).max(self.tol);
        let mut sl = Slide { vid: Vec::new(), uv0: Vec::new(), uv: Vec::new(), fixed: Vec::new(), uv_tol, cap3, capu: capu.max(uv_tol) };
        for pc in &c.protected_curves {
            let n = pc.vertices.len();
            let mut uvs = vec![[[0.0f32; 2]; 2]; n];
            let mut fixed = vec![false; n];
            for k in 0..n {
                let v = pc.vertices[k];
                let next = if k + 1 < n { Some(pc.vertices[k + 1]) } else if pc.closed { Some(pc.vertices[0]) } else { None };
                let prev = if k > 0 { Some(pc.vertices[k - 1]) } else if pc.closed { Some(pc.vertices[n - 1]) } else { None };
                let s1 = next.map(|w| sides(v, w, v));
                let s0 = prev.map(|u| sides(u, v, v));
                let got: Vec<Option<[[f32; 2]; 2]>> = [s0, s1].into_iter().flatten().collect();
                if got.is_empty() || got.iter().any(|x| x.is_none()) || bnd.get(v as usize).copied().unwrap_or(true) {
                    fixed[k] = true;
                }
                let vals: Vec<[[f32; 2]; 2]> = got.into_iter().flatten().collect();
                if let Some(&x) = vals.first() {
                    uvs[k] = x;
                    let same_sides = |a: [[f32; 2]; 2], b: [[f32; 2]; 2]| {
                        (0..2).all(|s| (a[s][0] - b[s][0]).abs() <= uv_eps && (a[s][1] - b[s][1]).abs() <= uv_eps)
                    };
                    if vals.iter().any(|&y| !same_sides(y, x)) {
                        fixed[k] = true;
                    }
                }
            }
            sl.vid.push(pc.vertices.clone());
            sl.uv0.push(uvs.clone());
            sl.uv.push(uvs);
            sl.fixed.push(fixed);
        }
        self.slide = Some(sl);
    }

    /// Absolute curve tolerance (`curve_tol * bbox_diag`).
    pub(crate) fn tol_abs(&self) -> f64 {
        self.tol
    }

    /// FYM-A5: `a`-`b` is a slidable seam edge (sliding on, consecutive on one curve): `Some((a_fixed, b_fixed))`.
    pub(crate) fn slide_pair(&self, a: u32, b: u32) -> Option<(bool, bool)> {
        let sl = self.slide.as_ref()?;
        if self.memb.is_empty() || !(self.on_curve(a) && self.on_curve(b)) {
            return None;
        }
        let (c, ka, kb) = self.consecutive(a, b)?;
        let fx = |v: u32, k: u32| self.memb[v as usize].len() != 1 || sl.fixed[c as usize][k as usize] || {
            let cu = &self.curves[c as usize];
            cu.prv[k as usize] == NIL || cu.nxt[k as usize] == NIL
        };
        Some((fx(a, ka), fx(b, kb)))
    }

    /// FYM-A5: the placement-dependent check of a sliding collapse `a`-`b` -> `np` (`keep_a` = `np` is `a`'s
    /// position; else the curve index of `b` survives at `np`): the dropped index is removable (as in
    /// [`Self::post_check`]), every original curve vertex between the new neighbours stays within the 3D tolerance of the
    /// new polyline `prev -> np -> next`, and on each side its original UV stays within `uv_tol` of that side's new
    /// UV polyline (the new UV at `np` is interpolated along the collapsed edge on both sides with the same parameter).
    #[allow(clippy::needless_range_loop)]
    pub(crate) fn post_check_slide(&self, a: u32, b: u32, np: V3, keep_a: bool, pos: &[V3]) -> std::result::Result<(), CtlRefusal> {
        let Some(sl) = self.slide.as_ref() else { return self.post_check(a, b, keep_a) };
        let (d3, du) = self.slide_dev(a, b, np, keep_a, pos)?;
        if d3 > sl.cap3 || du > sl.capu {
            return Err(CtlRefusal::CurveTol);
        }
        Ok(())
    }

    /// FYM-A5: soft-tolerance excess of a sliding collapse as `((d3 - tol) / tol)^2 + ((du - uv_tol) / uv_tol)^2` over
    /// the positive parts (0 within the tolerances, and for any collapse that is no slide; `None` when refused).
    pub(crate) fn slide_excess(&self, a: u32, b: u32, np: V3, keep_a: bool, pos: &[V3]) -> Option<f64> {
        let sl = self.slide.as_ref()?;
        let (d3, du) = self.slide_dev(a, b, np, keep_a, pos).ok()?;
        let r = |d: f64, t: f64| if d > t && t > 0.0 { ((d - t) / t).powi(2) } else { 0.0 };
        Some(r(d3, self.tol) + r(du, sl.uv_tol))
    }

    /// FYM-A5: the largest 3D and per-side UV deviation of the original curve vertices between the new neighbours
    /// from the new polyline `prev -> np -> next` of a collapse `a`-`b` -> `np` (`(0, 0)` when it is no curve
    /// collapse); structural refusals as in [`Self::post_check`].
    #[allow(clippy::needless_range_loop)]
    fn slide_dev(&self, a: u32, b: u32, np: V3, keep_a: bool, pos: &[V3]) -> std::result::Result<(f64, f64), CtlRefusal> {
        let Some(sl) = self.slide.as_ref() else { return Ok((0.0, 0.0)) };
        if self.memb.is_empty() || !(self.on_curve(a) && self.on_curve(b)) {
            return Ok((0.0, 0.0));
        }
        let Some((c, ka, kb)) = self.consecutive(a, b) else { return Err(CtlRefusal::Curve) };
        let (d, kd, ks) = if keep_a { (b, kb, ka) } else { (a, ka, kb) };
        if self.memb[d as usize].len() != 1 || sl.fixed[c as usize][kd as usize] {
            return Err(CtlRefusal::Curve);
        }
        let cu = &self.curves[c as usize];
        if cu.closed && cu.n_alive <= 3 {
            return Err(CtlRefusal::CurveTol);
        }
        if cu.prv[kd as usize] == NIL || cu.nxt[kd as usize] == NIL {
            return Err(CtlRefusal::Curve);
        }
        let (pn, nn) = if cu.nxt[kd as usize] == ks { (cu.prv[kd as usize], cu.nxt[ks as usize]) } else { (cu.prv[ks as usize], cu.nxt[kd as usize]) };
        let t = seg_param(np, pos[a as usize], pos[b as usize]);
        let (ci, kau, kbu) = (c as usize, ka as usize, kb as usize);
        let uvn = [0, 1].map(|s| lerp_uv(sl.uv[ci][kau][s], sl.uv[ci][kbu][s], t));
        let mut p3: Vec<V3> = Vec::with_capacity(3);
        let mut p2: [Vec<[f64; 2]>; 2] = [Vec::with_capacity(3), Vec::with_capacity(3)];
        let f2 = |u: [f32; 2]| [u[0] as f64, u[1] as f64];
        let push = |k: u32, p3: &mut Vec<V3>, p2: &mut [Vec<[f64; 2]>; 2]| {
            p3.push(pos[sl.vid[ci][k as usize] as usize]);
            for s in 0..2 {
                p2[s].push(f2(sl.uv[ci][k as usize][s]));
            }
        };
        if pn != NIL {
            push(pn, &mut p3, &mut p2);
        }
        p3.push(np);
        for s in 0..2 {
            p2[s].push(f2(uvn[s]));
        }
        if nn != NIL {
            push(nn, &mut p3, &mut p2);
        }
        let len = cu.orig.len() as u32;
        let mut k = if pn == NIL { 0 } else { (pn + 1) % len };
        let mut guard = 0u32;
        let (mut d3, mut du) = (0.0f64, 0.0f64);
        while k != nn && guard < len {
            let dmin = p3.windows(2).map(|w| dist_seg(cu.orig[k as usize], w[0], w[1])).fold(
                if p3.len() == 1 { dist(cu.orig[k as usize], p3[0]) } else { f64::INFINITY },
                f64::min,
            );
            d3 = d3.max(dmin);
            for s in 0..2 {
                du = du.max(dist_polyline2(f2(sl.uv0[ci][k as usize][s]), &p2[s]));
            }
            k += 1;
            if k == len {
                if !cu.closed {
                    break;
                }
                k = 0;
            }
            guard += 1;
        }
        Ok((d3, du))
    }

    /// FYM-A5: record the side UVs of the surviving curve index of a sliding collapse (call before [`Self::apply`]).
    pub(crate) fn slide_apply(&mut self, a: u32, b: u32, keep_a: bool, np: V3, pa: V3, pb: V3) {
        if self.slide.is_none() || self.memb.is_empty() || !(self.on_curve(a) && self.on_curve(b)) {
            return;
        }
        let Some((c, ka, kb)) = self.consecutive(a, b) else { return };
        let t = seg_param(np, pa, pb);
        let sl = self.slide.as_mut().expect("checked");
        let (ci, kau, kbu) = (c as usize, ka as usize, kb as usize);
        let uvn = [0, 1].map(|s| lerp_uv(sl.uv[ci][kau][s], sl.uv[ci][kbu][s], t));
        let ks = if keep_a { kau } else { kbu };
        sl.uv[ci][ks] = uvn;
    }

    /// Update the relative curve deviation tolerance for a staged attribute relaxation pass (keeps original curve
    /// positions, locks, and closed-curve minimums intact).
    pub(crate) fn set_curve_tol(&mut self, curve_tol: f64, diag: f64) {
        self.tol = curve_tol * diag;
        self.rep.curve_tol_abs = self.tol;
    }

    #[inline]
    pub(crate) fn mult(&self, a: u32, b: u32) -> f64 {
        if self.mult.is_empty() {
            return 1.0;
        }
        self.mult.get(&ekey(a, b)).copied().unwrap_or(1.0)
    }

    #[inline]
    pub(crate) fn has_mult(&self) -> bool {
        !self.mult.is_empty()
    }

    #[inline]
    pub(crate) fn on_curve(&self, v: u32) -> bool {
        !self.memb.is_empty() && !self.memb[v as usize].is_empty()
    }

    /// Scale a collapse priority key by the edge's multiplier (non-negative keys only; `inf` -> `+inf`).
    #[inline]
    pub(crate) fn scale_cost(&self, a: u32, b: u32, cost: f64) -> f64 {
        let m = self.mult(a, b);
        if m == 1.0 || cost < 0.0 {
            cost
        } else if m == f64::INFINITY {
            f64::INFINITY
        } else if m == 0.0 {
            0.0
        } else {
            cost * m
        }
    }

    /// Restrict the placement options of collapsing `a`-`b` (after the lock rules): `Some(true)` = only `pa`,
    /// `Some(false)` = only `pb`, `None` = no curve restriction. Both on curves: `pa` and `pb` only (`opts_endpoints`).
    #[inline]
    pub(crate) fn forced(&self, a: u32, b: u32) -> (Option<bool>, bool) {
        match (self.on_curve(a), self.on_curve(b)) {
            (true, false) => (Some(true), false),
            (false, true) => (Some(false), false),
            (true, true) => (None, true),
            (false, false) => (None, false),
        }
    }

    /// The curve index `(curve, ka, kb)` on which `a` and `b` are consecutive live vertices, if any.
    fn consecutive(&self, a: u32, b: u32) -> Option<(u32, u32, u32)> {
        for &(c, ka) in &self.memb[a as usize] {
            for &(c2, kb) in &self.memb[b as usize] {
                if c == c2 {
                    let cu = &self.curves[c as usize];
                    if cu.nxt[ka as usize] == kb || cu.prv[ka as usize] == kb {
                        return Some((c, ka, kb));
                    }
                }
            }
        }
        None
    }

    /// Placement-independent checks of collapsing `a`-`b`.
    pub(crate) fn pre_check(&self, a: u32, b: u32, bnd: &[bool], lck: &[bool]) -> std::result::Result<(), CtlRefusal> {
        if self.mult(a, b) == f64::INFINITY {
            return Err(CtlRefusal::EdgeInf);
        }
        if self.memb.is_empty() {
            return Ok(());
        }
        let locked = |v: u32| !lck.is_empty() && lck[v as usize];
        match (self.on_curve(a), self.on_curve(b)) {
            (false, false) => Ok(()),
            (true, false) | (false, true) => {
                let (c, o) = if self.on_curve(a) { (a, b) } else { (b, a) };
                if locked(o) || (bnd[o as usize] && !bnd[c as usize]) {
                    Err(CtlRefusal::Curve)
                } else {
                    Ok(())
                }
            }
            (true, true) => {
                if self.consecutive(a, b).is_some() && self.slide_pair(a, b) != Some((true, true)) {
                    Ok(())
                } else {
                    Err(CtlRefusal::Curve)
                }
            }
        }
    }

    /// Placement-dependent checks: for an along-curve collapse at `np` (`keep_a` = `np` is `a`'s position), the curve
    /// keeps >= 3 vertices when closed and stays within the tolerance of its original polyline.
    pub(crate) fn post_check(&self, a: u32, b: u32, keep_a: bool) -> std::result::Result<(), CtlRefusal> {
        if self.memb.is_empty() || !(self.on_curve(a) && self.on_curve(b)) {
            return Ok(());
        }
        let Some((c, ka, kb)) = self.consecutive(a, b) else { return Err(CtlRefusal::Curve) };
        let (d, kd) = if keep_a { (b, kb) } else { (a, ka) };
        if self.memb[d as usize].len() != 1 {
            return Err(CtlRefusal::Curve); // a crossing vertex is locked; never dropped
        }
        let cu = &self.curves[c as usize];
        if cu.closed && cu.n_alive <= 3 {
            return Err(CtlRefusal::CurveTol);
        }
        let (p, n) = (cu.prv[kd as usize], cu.nxt[kd as usize]);
        if p == NIL || n == NIL {
            return Err(CtlRefusal::Curve); // an open curve's end point is locked
        }
        let (pa, pb) = (cu.orig[p as usize], cu.orig[n as usize]);
        let len = cu.orig.len() as u32;
        let mut k = (p + 1) % len;
        while k != n {
            if dist_seg(cu.orig[k as usize], pa, pb) > self.tol {
                return Err(CtlRefusal::CurveTol);
            }
            k = (k + 1) % len;
        }
        Ok(())
    }

    /// Refuse the collapse `b -> a` when two `inf` edges `(a, x)` and `(b, x)` would become one edge (the set of `inf`
    /// edges must stay as large as it was).
    pub(crate) fn check_inf_merge(&self, a: u32, b: u32, vt: &[Vec<u32>], tris: &[[u32; 3]], falive: &[bool]) -> std::result::Result<(), CtlRefusal> {
        if !self.has_inf || self.inf_deg[a as usize] == 0 || self.inf_deg[b as usize] == 0 {
            return Ok(());
        }
        for &f in &vt[a as usize] {
            if !falive[f as usize] {
                continue;
            }
            for &x in &tris[f as usize] {
                if x == a || x == b || self.mult(a, x) != f64::INFINITY || self.mult(b, x) != f64::INFINITY {
                    continue;
                }
                return Err(CtlRefusal::InfMerge);
            }
        }
        Ok(())
    }

    /// Check whether dropping `shared` and `folded_drop` (for collapse `b -> a`) would orphan any curve vertex or
    /// delete an `inf` edge / curve segment via `folded_drop`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn check_drop(
        &self,
        a: u32,
        b: u32,
        shared: &[u32],
        folded_drop: &[u32],
        vt: &[Vec<u32>],
        tris: &[[u32; 3]],
        falive: &[bool],
    ) -> std::result::Result<(), CtlRefusal> {
        let is_dropped = |g: u32| shared.contains(&g) || folded_drop.binary_search(&g).is_ok();
        if !self.memb.is_empty() {
            let endpoint_on_curve = self.on_curve(a) || self.on_curve(b);
            if endpoint_on_curve
                && !vt[a as usize]
                    .iter()
                    .chain(vt[b as usize].iter())
                    .any(|&g| falive[g as usize] && !is_dropped(g))
            {
                return Err(CtlRefusal::Curve);
            }
            for &f in shared.iter().chain(folded_drop.iter()) {
                for &w in &tris[f as usize] {
                    if w != a
                        && w != b
                        && self.on_curve(w)
                        && !vt[w as usize].iter().any(|&g| falive[g as usize] && !is_dropped(g))
                    {
                        return Err(CtlRefusal::Curve);
                    }
                }
            }
        }
        // Refuse if dropping `shared` or `folded_drop` faces would delete a live `inf` edge (not present in any
        // remaining surviving face), or if `folded_drop` would delete a protected curve segment.
        let check_inf_faces = self.has_inf && (!shared.is_empty() || !folded_drop.is_empty());
        let check_curve_folded = !folded_drop.is_empty() && !self.memb.is_empty();
        if check_inf_faces || check_curve_folded {
            let edge_survives = |u: u32, v: u32| -> bool {
                let ru = if u == b { a } else { u };
                let rv = if v == b { a } else { v };
                if ru == rv {
                    return false;
                }
                let check_v = |vid: u32| {
                    vt[vid as usize].iter().any(|&g| {
                        if !falive[g as usize] || is_dropped(g) {
                            return false;
                        }
                        let t = tris[g as usize].map(|x| if x == b { a } else { x });
                        t.contains(&ru) && t.contains(&rv)
                    })
                };
                if ru == a {
                    check_v(a) || check_v(b)
                } else {
                    check_v(ru)
                }
            };
            if check_inf_faces {
                for &f in shared.iter().chain(folded_drop.iter()) {
                    let t = tris[f as usize];
                    for k in 0..3 {
                        let (u, v) = (t[k], t[(k + 1) % 3]);
                        if ekey(u, v) == ekey(a, b) {
                            continue;
                        }
                        if self.mult(u, v) == f64::INFINITY && !edge_survives(u, v) {
                            return Err(CtlRefusal::EdgeInf);
                        }
                    }
                }
            }
            if check_curve_folded {
                for &f in folded_drop {
                    let t = tris[f as usize];
                    for k in 0..3 {
                        let (u, v) = (t[k], t[(k + 1) % 3]);
                        if ekey(u, v) == ekey(a, b) {
                            continue;
                        }
                        if self.consecutive(u, v).is_some() && !edge_survives(u, v) {
                            return Err(CtlRefusal::Curve);
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// Count a refusal.
    pub(crate) fn count(&mut self, r: CtlRefusal, stalled: bool) {
        match (r, stalled) {
            (CtlRefusal::EdgeInf, false) => self.rep.refused_edge_inf += 1,
            (CtlRefusal::Curve, false) => self.rep.refused_curve += 1,
            (CtlRefusal::CurveTol, false) => self.rep.refused_curve_tol += 1,
            (CtlRefusal::InfMerge, false) => self.rep.refused_inf_merge += 1,
            (CtlRefusal::EdgeInf | CtlRefusal::InfMerge, true) => self.rep.stalled_edge_inf += 1,
            (_, true) => self.rep.stalled_curve += 1,
        }
    }

    /// Update the state for the collapse `b -> a` (kept id `a`; `keep_a` = the new position is `a`'s old one);
    /// `nbr_a` / `nbr_b` = the sorted neighbour ids of `a` / `b` before the collapse.
    pub(crate) fn apply(&mut self, a: u32, b: u32, keep_a: bool, nbr_a: &[u32], nbr_b: &[u32]) {
        if !self.mult.is_empty() {
            self.mult.remove(&ekey(a, b));
            for &x in nbr_b {
                if x == a {
                    continue;
                }
                let mb = self.mult.remove(&ekey(b, x));
                let ma = if nbr_a.binary_search(&x).is_ok() { Some(self.mult.get(&ekey(a, x)).copied().unwrap_or(1.0)) } else { None };
                let merged = match (ma, mb) {
                    (None, None) => continue,
                    (None, Some(m)) => m,
                    (Some(m), None) => m.max(1.0),
                    (Some(x1), Some(x2)) => x1.max(x2),
                };
                if merged == 1.0 {
                    self.mult.remove(&ekey(a, x));
                } else {
                    self.mult.insert(ekey(a, x), merged);
                }
            }
            if self.has_inf {
                self.inf_deg[a as usize] += self.inf_deg[b as usize];
                self.inf_deg[b as usize] = 0;
            }
        }
        if self.memb.is_empty() {
            return;
        }
        let (ca, cb) = (self.on_curve(a), self.on_curve(b));
        if ca && cb {
            let (c, ka, kb) = self.consecutive(a, b).expect("post_check passed: consecutive curve vertices");
            let kd = if keep_a { kb } else { ka };
            let cu = &mut self.curves[c as usize];
            let (p, n) = (cu.prv[kd as usize], cu.nxt[kd as usize]);
            cu.nxt[p as usize] = n;
            cu.prv[n as usize] = p;
            cu.alive[kd as usize] = false;
            cu.n_alive -= 1;
            self.rep.curve_collapses += 1;
            if keep_a {
                self.memb[b as usize].clear();
            } else {
                self.memb[a as usize].clear();
                self.move_memb(b, a);
            }
        } else if cb {
            self.move_memb(b, a);
        }
    }

    fn move_memb(&mut self, from: u32, to: u32) {
        let mv = std::mem::take(&mut self.memb[from as usize]);
        if let Some(sl) = self.slide.as_mut() {
            for &(c, k) in &mv {
                sl.vid[c as usize][k as usize] = to;
            }
        }
        self.memb[to as usize] = mv;
    }

    /// The report with the surviving curve vertices and `inf` edges counted (`tris` / `falive`: the final faces).
    pub(crate) fn finish(mut self, tris: &[[u32; 3]], falive: &[bool]) -> ControlReport {
        if self.mult.values().any(|&x| x == f64::INFINITY) {
            let mut live: std::collections::HashSet<(u32, u32)> = std::collections::HashSet::new();
            for (t, _) in tris.iter().zip(falive).filter(|(_, &a)| a) {
                for k in 0..3 {
                    live.insert(ekey(t[k], t[(k + 1) % 3]));
                }
            }
            self.rep.inf_edges_out = self.mult.iter().filter(|(e, &x)| x == f64::INFINITY && live.contains(e)).count();
        }
        self.rep.curve_vertices_out = self.curves.iter().map(|c| c.alive.iter().filter(|&&x| x).count()).sum();
        debug_assert!(self.curves.iter().all(|c| c.alive.iter().filter(|&&x| x).count() == c.n_alive));
        self.rep
    }
}
