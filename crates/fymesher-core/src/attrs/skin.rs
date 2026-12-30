//! FYM-SK1: glTF skins through `--attributes` (docs/design/ATTRIBUTES_v01.md, section "Skins").
//!
//! What is carried: per corner the joint influences (`JOINTS_0` / `WEIGHTS_0`, and `JOINTS_1` / `WEIGHTS_1` when the
//! input has them: at most 8 influences), the ONE skin of the input (joints, skeleton, inverse bind matrices), the input
//! node array (indices kept, so `skin.joints`, `skin.skeleton` and animation targets stay valid; `mesh`, `skin`,
//! `camera`, `weights` and `extensions` are stripped from the old nodes) and the animations verbatim (their sampler
//! accessors copied byte for byte; channels on morph `weights` are dropped with the morph targets).
//!
//! Method followed: gltfpack (meshoptimizer `gltf/mesh.cpp`, `filterBones` + `simplifyMesh`): skin influences are not a
//! seam and not interpolated; a collapsed corner takes the influences of the KEPT vertex (meshoptimizer collapses onto
//! an endpoint; ours places the vertex freely, so the endpoint nearer the new position is the kept one), and the
//! influences of a vertex are sorted by weight, largest first (`filterBones`), weights below 0 refused, the rest
//! renormalised. The opt-in `attributes.skin_weight` cost is a Hoppe 1996 (Progressive Meshes, E_scalar) style
//! attribute penalty: see [`influence_distance`].
//!
//! The geometry loader bakes the mesh node's world transform `W` into the positions; glTF skinning ignores the mesh
//! node's transform (glTF 2.0, 3.7.3.3), so the carried inverse bind matrices are `IBM * W^-1`, which poses the baked
//! positions exactly like the input poses its own.

use serde_json::{Map, Value};

/// At most this many influences per corner (`JOINTS_0` + `JOINTS_1`).
pub const MAX_INFLUENCES: usize = 8;

/// The joint influences of one corner: `weights[i]` of joint `joints[i]` (index into the skin's `joints`), sorted by
/// weight (largest first), unused slots `(0, 0.0)`, weights summing to 1.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SkinW {
    pub joints: [u16; MAX_INFLUENCES],
    pub weights: [f32; MAX_INFLUENCES],
}

impl SkinW {
    /// Bits of every slot (vertex identity in the GLB writer).
    pub fn bits(&self) -> [u32; 2 * MAX_INFLUENCES] {
        std::array::from_fn(|i| if i < MAX_INFLUENCES { self.joints[i] as u32 } else { self.weights[i - MAX_INFLUENCES].to_bits() })
    }
}

/// Outcome of [`canonical`] besides the value.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Canon {
    /// The weights did not sum to 1 within 1e-6 (or extra influences were dropped) and were renormalised.
    pub renormalised: bool,
    /// More than [`MAX_INFLUENCES`] distinct positive influences were present; the smallest were dropped.
    pub truncated: bool,
    /// A zero-weight slot pointed outside the joint list (reset to joint 0).
    pub zero_slot_out_of_range: bool,
}

/// Canonical form of raw influences (`(joint, weight)` pairs of every set): NaN / inf / negative weight, all-zero
/// weights, or a weighted joint `>= n_joints` are errors (one line); duplicate joints are summed; zero weights are
/// dropped; the rest is sorted by weight (largest first, then by joint), truncated to [`MAX_INFLUENCES`] (`gltfpack`
/// `filterBones`), and renormalised when truncated or when its sum is off by more than 1e-6.
pub fn canonical(raw: &[(u32, f32)], n_joints: usize) -> Result<(SkinW, Canon), String> {
    let mut c = Canon::default();
    let mut acc: Vec<(u32, f64)> = Vec::with_capacity(raw.len());
    for &(j, w) in raw {
        if !w.is_finite() {
            return Err("a skin weight is NaN or infinite".into());
        }
        if w < 0.0 {
            return Err(format!("a skin weight is negative ({w})"));
        }
        if w == 0.0 {
            if j as usize >= n_joints {
                c.zero_slot_out_of_range = true;
            }
            continue;
        }
        if j as usize >= n_joints {
            return Err(format!("joint index {j} >= {n_joints} joints of the skin (with weight {w})"));
        }
        match acc.iter_mut().find(|x| x.0 == j) {
            Some(x) => x.1 += w as f64,
            None => acc.push((j, w as f64)),
        }
    }
    if acc.is_empty() {
        return Err("a vertex has all skin weights 0 (it would not follow any joint)".into());
    }
    acc.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    if acc.len() > MAX_INFLUENCES {
        acc.truncate(MAX_INFLUENCES);
        c.truncated = true;
    }
    let sum: f64 = acc.iter().map(|x| x.1).sum();
    if !(sum.is_finite() && sum > 0.0) {
        return Err("a skin weight sum is not finite or positive".into());
    }
    let mut s = SkinW::default();
    let renorm = c.truncated || (sum - 1.0).abs() > 1e-6;
    c.renormalised = renorm;
    for (i, &(j, w)) in acc.iter().enumerate() {
        s.joints[i] = j as u16;
        s.weights[i] = if renorm { (w / sum) as f32 } else { w as f32 };
    }
    Ok((s, c))
}

/// Total-variation distance `0.5 * sum_j |a_j - b_j|` between two influence sets (`0` = same joints with the same
/// weights, `1` = no joint in common). FYM-SK1 `attributes.skin_weight`: a collapse whose endpoints are at distance
/// `D` pays `(skin_weight * bbox_diag * D)^2 * A` (`A` = area of the live faces around both endpoints), i.e. it costs
/// like a height error of `skin_weight * bbox_diag * D` over that area in the area-weighted geometric quadric (the
/// convention of `attributes.normal_weight`).
pub fn influence_distance(a: &SkinW, b: &SkinW) -> f64 {
    let mut d = 0.0f64;
    for i in 0..MAX_INFLUENCES {
        let (ja, wa) = (a.joints[i], a.weights[i] as f64);
        if wa != 0.0 {
            let wb = (0..MAX_INFLUENCES).find(|&k| b.weights[k] != 0.0 && b.joints[k] == ja).map_or(0.0, |k| b.weights[k] as f64);
            d += (wa - wb).abs();
        }
        let (jb, wb) = (b.joints[i], b.weights[i] as f64);
        if wb != 0.0 && !(0..MAX_INFLUENCES).any(|k| a.weights[k] != 0.0 && a.joints[k] == jb) {
            d += wb;
        }
    }
    (0.5 * d).min(1.0)
}

/// One accessor copied for the animations: its JSON (without `bufferView` / `byteOffset` / `sparse`) and its elements
/// tightly packed.
#[derive(Clone, Debug, PartialEq)]
pub struct CopiedAccessor {
    pub json: Map<String, Value>,
    pub bytes: Vec<u8>,
    /// Component size in bytes (alignment of the copy).
    pub comp: usize,
}

/// The input's skin side, carried verbatim to a glTF writer (see the module doc).
#[derive(Clone, Debug, PartialEq)]
pub struct GltfSkinSource {
    /// 1 = `JOINTS_0` / `WEIGHTS_0`, 2 = also `JOINTS_1` / `WEIGHTS_1`.
    pub sets: usize,
    /// The skin JSON without `inverseBindMatrices` (`joints`, `skeleton`, `name`, `extras`).
    pub skin: Value,
    pub n_joints: usize,
    /// Column-major inverse bind matrices, already multiplied by `W^-1` of the baked mesh node.
    pub ibm: Vec<[f32; 16]>,
    /// The input nodes, stripped (module doc).
    pub nodes: Vec<Value>,
    /// Root nodes of the loaded scene(s).
    pub roots: Vec<usize>,
    /// Animations with sampler `input` / `output` re-indexed into `accessors`.
    pub animations: Vec<Value>,
    pub accessors: Vec<CopiedAccessor>,
}

type M4 = [[f64; 4]; 4];

#[allow(clippy::needless_range_loop)]
/// Inverse of a column-major affine 4x4 (last row `0 0 0 1`); `None` when singular / not affine / non-finite.
pub(crate) fn affine_inverse(w: &M4) -> Option<M4> {
    if w[0][3] != 0.0 || w[1][3] != 0.0 || w[2][3] != 0.0 || w[3][3] != 1.0 {
        return None;
    }
    let a = |r: usize, c: usize| w[c][r];
    let det = a(0, 0) * (a(1, 1) * a(2, 2) - a(1, 2) * a(2, 1)) - a(0, 1) * (a(1, 0) * a(2, 2) - a(1, 2) * a(2, 0))
        + a(0, 2) * (a(1, 0) * a(2, 1) - a(1, 1) * a(2, 0));
    if !det.is_finite() || det == 0.0 {
        return None;
    }
    let mut inv = [[0.0f64; 3]; 3]; // inv[r][c]
    for r in 0..3 {
        for c in 0..3 {
            let (r0, r1) = ((c + 1) % 3, (c + 2) % 3);
            let (c0, c1) = ((r + 1) % 3, (r + 2) % 3);
            inv[r][c] = (a(r0, c0) * a(r1, c1) - a(r0, c1) * a(r1, c0)) / det;
        }
    }
    let t = [a(0, 3), a(1, 3), a(2, 3)];
    let mut o = [[0.0f64; 4]; 4];
    for c in 0..3 {
        for r in 0..3 {
            o[c][r] = inv[r][c];
        }
    }
    for r in 0..3 {
        o[3][r] = -(inv[r][0] * t[0] + inv[r][1] * t[1] + inv[r][2] * t[2]);
    }
    o[3][3] = 1.0;
    if o.iter().flatten().any(|x| !x.is_finite()) {
        return None;
    }
    Some(o)
}

fn is_identity(w: &M4) -> bool {
    (0..4).all(|c| (0..4).all(|r| w[c][r] == if c == r { 1.0 } else { 0.0 }))
}

/// Copy accessor `i` element by element (honouring the view's stride); `None` when it is sparse, has no view, or reads
/// outside its buffer.
fn copy_accessor(doc: &gltf::Document, buffers: &[gltf::buffer::Data], raw: &Value, i: usize) -> Option<CopiedAccessor> {
    let acc = doc.accessors().nth(i)?;
    if acc.sparse().is_some() {
        return None;
    }
    let view = acc.view()?;
    let data = &buffers.get(view.buffer().index())?.0;
    let elem = acc.size();
    let stride = view.stride().unwrap_or(elem);
    let count = acc.count();
    let start = view.offset().checked_add(acc.offset())?;
    let view_end = view.offset().checked_add(view.length())?;
    if count > 0 {
        let last_end = start.checked_add(stride.checked_mul(count - 1)?)?.checked_add(elem)?;
        if last_end > view_end || last_end > data.len() {
            return None;
        }
    }
    let mut bytes = Vec::with_capacity(count * elem);
    for k in 0..count {
        let at = start + k * stride;
        bytes.extend_from_slice(&data[at..at + elem]);
    }
    let src = raw.get("accessors")?.get(i)?.as_object()?;
    let mut json = Map::new();
    for key in ["componentType", "type", "count", "normalized", "min", "max", "name"] {
        if let Some(v) = src.get(key) {
            json.insert(key.into(), v.clone());
        }
    }
    Some(CopiedAccessor { json, bytes, comp: acc.data_type().size() })
}

/// Build the skin side for skin `skin_idx`, whose mesh instances all have the world matrix `world`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_source(
    doc: &gltf::Document,
    buffers: &[gltf::buffer::Data],
    raw_json: &[u8],
    skin_idx: usize,
    world: &M4,
    roots: Vec<usize>,
    sets: usize,
    notes: &mut Vec<String>,
) -> Result<GltfSkinSource, String> {
    let raw: Value = serde_json::from_slice(raw_json).map_err(|e| format!("JSON: {e}"))?;
    let skin = doc.skins().nth(skin_idx).ok_or("skin index out of range")?;
    let n_joints = skin.joints().count();
    if n_joints == 0 || n_joints > u16::MAX as usize + 1 {
        return Err(format!("skin {skin_idx} has {n_joints} joints (1..=65536 supported)"));
    }
    let mut seen_j = std::collections::HashSet::with_capacity(n_joints);
    for jn in skin.joints() {
        if !seen_j.insert(jn.index()) {
            return Err(format!("skin {skin_idx} lists joint node {} more than once", jn.index()));
        }
    }
    if let Some(acc) = skin.inverse_bind_matrices() {
        use gltf::accessor::{DataType as D, Dimensions as M};
        if acc.dimensions() != M::Mat4 || acc.data_type() != D::F32 || acc.normalized() {
            return Err(format!("skin {skin_idx}: inverseBindMatrices accessor {} must be MAT4 FLOAT", acc.index()));
        }
        if acc.count() != n_joints {
            return Err(format!("skin {skin_idx}: {} inverse bind matrices for {n_joints} joints", acc.count()));
        }
        if acc.sparse().is_some() {
            return Err(format!("skin {skin_idx}: inverseBindMatrices accessor {} is sparse (not supported)", acc.index()));
        }
        let Some(view) = acc.view() else {
            return Err(format!("skin {skin_idx}: inverseBindMatrices accessor {} has no bufferView", acc.index()));
        };
        crate::io::check_span_pub("gltf", "inverseBindMatrices", &view, buffers, acc.offset(), acc.count(), acc.size(), acc.data_type().size())
            .map_err(|e| format!("skin {skin_idx}: {e}"))?;
    }
    let reader = skin.reader(|b| buffers.get(b.index()).map(|d| &d.0[..]));
    let ident: [[f32; 4]; 4] = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]];
    let ibm_in: Vec<[[f32; 4]; 4]> = match reader.read_inverse_bind_matrices() {
        Some(it) => it.collect(),
        None => {
            if skin.inverse_bind_matrices().is_some() {
                return Err(format!("skin {skin_idx}: inverseBindMatrices accessor cannot be read"));
            }
            notes.push(format!("gltf: skin {skin_idx} has no inverseBindMatrices: identity matrices used (glTF 2.0 default)"));
            vec![ident; n_joints]
        }
    };
    if ibm_in.len() != n_joints {
        return Err(format!("skin {skin_idx}: {} inverse bind matrices for {n_joints} joints", ibm_in.len()));
    }
    if ibm_in.iter().flatten().flatten().any(|x| !x.is_finite()) {
        return Err(format!("skin {skin_idx}: an inverse bind matrix contains NaN/inf"));
    }
    let winv = if is_identity(world) {
        None
    } else {
        Some(affine_inverse(world).ok_or("the skinned mesh node's world transform is singular or not affine")?)
    };
    let ibm: Vec<[f32; 16]> = ibm_in
        .iter()
        .map(|m| {
            let m64: M4 = m.map(|c| c.map(|x| x as f64));
            let r = match &winv {
                None => return std::array::from_fn(|k| m[k / 4][k % 4]),
                Some(wi) => crate::io::m4_mul_pub(&m64, wi),
            };
            std::array::from_fn(|k| r[k / 4][k % 4] as f32)
        })
        .collect();
    let mut skin_json = raw.get("skins").and_then(|s| s.get(skin_idx)).cloned().ok_or("skin JSON missing")?;
    if let Some(o) = skin_json.as_object_mut() {
        o.remove("inverseBindMatrices");
        o.remove("extensions");
    }
    // nodes: verbatim minus what refers to things that are not carried
    let mut stripped = 0usize;
    let nodes: Vec<Value> = raw
        .get("nodes")
        .and_then(Value::as_array)
        .map(|a| {
            a.iter()
                .map(|n| {
                    let mut n = n.clone();
                    if let Some(o) = n.as_object_mut() {
                        for k in ["mesh", "skin", "camera", "weights", "extensions"] {
                            if o.remove(k).is_some() && k != "mesh" && k != "skin" {
                                stripped += 1;
                            }
                        }
                    }
                    n
                })
                .collect()
        })
        .unwrap_or_default();
    if stripped > 0 {
        notes.push(format!("gltf: {stripped} node camera / morph weights / extensions entries dropped (not carried)"));
    }
    // animations: channels on nodes (not morph weights), samplers they use, accessors copied
    let mut animations = Vec::new();
    let mut accessors: Vec<CopiedAccessor> = Vec::new();
    let mut acc_map: std::collections::HashMap<usize, usize> = Default::default();
    let (mut dropped_weight_ch, mut dropped_anims) = (0usize, 0usize);
    for (ai, a) in raw.get("animations").and_then(Value::as_array).map(|v| v.as_slice()).unwrap_or(&[]).iter().enumerate() {
        let samplers = a.get("samplers").and_then(Value::as_array).cloned().unwrap_or_default();
        let mut s_map: Vec<Option<usize>> = vec![None; samplers.len()];
        let mut new_samplers: Vec<Value> = Vec::new();
        let mut new_channels: Vec<Value> = Vec::new();
        let mut ok = true;
        let mut local_accs: Vec<(usize, CopiedAccessor)> = Vec::new();
        for ch in a.get("channels").and_then(Value::as_array).map(|v| v.as_slice()).unwrap_or(&[]) {
            let tgt = ch.get("target");
            let path = tgt.and_then(|t| t.get("path")).and_then(Value::as_str).unwrap_or("");
            let node_ok = tgt.and_then(|t| t.get("node")).and_then(Value::as_u64).is_some_and(|n| (n as usize) < nodes.len());
            if path == "weights" {
                dropped_weight_ch += 1;
                continue;
            }
            if !node_ok || !matches!(path, "translation" | "rotation" | "scale") {
                ok = false;
                break;
            }
            let Some(si) = ch.get("sampler").and_then(Value::as_u64).map(|x| x as usize).filter(|&x| x < samplers.len()) else {
                ok = false;
                break;
            };
            let ns = match s_map[si] {
                Some(x) => x,
                None => {
                    let mut s = samplers[si].clone();
                    for key in ["input", "output"] {
                        let Some(old) = s.get(key).and_then(Value::as_u64).map(|x| x as usize) else {
                            ok = false;
                            break;
                        };
                        let idx = match acc_map.get(&old).copied().or_else(|| local_accs.iter().position(|x| x.0 == old).map(|p| accessors.len() + p)) {
                            Some(x) => x,
                            None => match copy_accessor(doc, buffers, &raw, old) {
                                Some(c) => {
                                    local_accs.push((old, c));
                                    accessors.len() + local_accs.len() - 1
                                }
                                None => {
                                    ok = false;
                                    break;
                                }
                            },
                        };
                        s[key] = idx.into();
                    }
                    if !ok {
                        break;
                    }
                    if let Some(o) = s.as_object_mut() {
                        o.remove("extensions");
                    }
                    new_samplers.push(s);
                    s_map[si] = Some(new_samplers.len() - 1);
                    new_samplers.len() - 1
                }
            };
            let mut c = ch.clone();
            c["sampler"] = ns.into();
            if let Some(o) = c.as_object_mut() {
                o.remove("extensions");
                if let Some(to) = o.get_mut("target").and_then(Value::as_object_mut) {
                    to.remove("extensions");
                }
            }
            new_channels.push(c);
        }
        if !ok {
            dropped_anims += 1;
            notes.push(format!("gltf: animation {ai} dropped (a channel target, sampler or accessor is not supported: sparse, viewless, out of bounds or a non-node target)"));
            continue;
        }
        if new_channels.is_empty() {
            continue;
        }
        for (old, c) in local_accs {
            acc_map.insert(old, accessors.len());
            accessors.push(c);
        }
        let mut na = a.clone();
        na["samplers"] = Value::Array(new_samplers);
        na["channels"] = Value::Array(new_channels);
        if let Some(o) = na.as_object_mut() {
            o.remove("extensions");
        }
        animations.push(na);
    }
    let _ = dropped_anims;
    if dropped_weight_ch > 0 {
        notes.push(format!("gltf: {dropped_weight_ch} animation channels on morph target weights dropped (morph targets are not carried)"));
    }
    notes.push(format!(
        "gltf: skin {skin_idx} carried ({n_joints} joints, {} influence set{}, {} animation{})",
        sets,
        if sets == 1 { "" } else { "s" },
        animations.len(),
        if animations.len() == 1 { "" } else { "s" }
    ));
    Ok(GltfSkinSource { sets, skin: skin_json, n_joints, ibm, nodes, roots, animations, accessors })
}

/// Write the skin side into a GLB being assembled: appends JOINTS / WEIGHTS are written by the caller; this appends the
/// inverse bind matrices and the animation accessors, and returns `(nodes, scene_roots, skins, animations)` JSON where
/// the output mesh node is `nodes.len() - 1`.
pub(crate) fn emit(
    src: &GltfSkinSource,
    bin: &mut Vec<u8>,
    views: &mut Vec<Value>,
    accessors: &mut Vec<Value>,
) -> (Vec<Value>, Vec<usize>, Value, Vec<Value>) {
    let pad4 = |bin: &mut Vec<u8>| {
        while !bin.len().is_multiple_of(4) {
            bin.push(0);
        }
    };
    pad4(bin);
    let from = bin.len();
    for m in &src.ibm {
        for x in m {
            bin.extend_from_slice(&x.to_le_bytes());
        }
    }
    views.push(serde_json::json!({"buffer": 0, "byteOffset": from, "byteLength": bin.len() - from}));
    accessors.push(serde_json::json!({"bufferView": views.len() - 1, "componentType": 5126, "count": src.ibm.len(), "type": "MAT4"}));
    let ibm_acc = accessors.len() - 1;
    let base = accessors.len();
    for c in &src.accessors {
        pad4(bin);
        let from = bin.len();
        bin.extend_from_slice(&c.bytes);
        views.push(serde_json::json!({"buffer": 0, "byteOffset": from, "byteLength": c.bytes.len()}));
        let mut j = c.json.clone();
        j.insert("bufferView".into(), (views.len() - 1).into());
        accessors.push(Value::Object(j));
    }
    pad4(bin);
    let animations: Vec<Value> = src
        .animations
        .iter()
        .map(|a| {
            let mut a = a.clone();
            if let Some(ss) = a.get_mut("samplers").and_then(Value::as_array_mut) {
                for s in ss {
                    for key in ["input", "output"] {
                        if let Some(i) = s.get(key).and_then(Value::as_u64) {
                            s[key] = (base + i as usize).into();
                        }
                    }
                }
            }
            a
        })
        .collect();
    let mut nodes = src.nodes.clone();
    nodes.push(serde_json::json!({"mesh": 0, "skin": 0, "name": "fymesher"}));
    let mut roots = src.roots.clone();
    roots.push(nodes.len() - 1);
    let mut skin = src.skin.clone();
    skin["inverseBindMatrices"] = ibm_acc.into();
    (nodes, roots, skin, animations)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn canonical_sorts_merges_and_renormalises() {
        let (s, c) = canonical(&[(2, 0.25), (1, 0.5), (2, 0.25), (9, 0.0)], 3).unwrap();
        assert_eq!(&s.joints[..2], &[1, 2]);
        assert_eq!(&s.weights[..3], &[0.5, 0.5, 0.0]);
        assert!(!c.renormalised);
        assert!(c.zero_slot_out_of_range);
        let (s, c) = canonical(&[(0, 2.0), (1, 2.0)], 2).unwrap();
        assert!(c.renormalised);
        assert_eq!(&s.weights[..2], &[0.5, 0.5]);
    }

    #[test]
    fn canonical_refuses_hostile_values() {
        assert!(canonical(&[(0, 0.0), (1, 0.0)], 2).unwrap_err().contains("all skin weights 0"));
        assert!(canonical(&[(5, 1.0)], 2).unwrap_err().contains("joint index 5 >= 2"));
        assert!(canonical(&[(0, -0.5), (1, 1.5)], 2).unwrap_err().contains("negative"));
        assert!(canonical(&[(0, f32::NAN)], 2).unwrap_err().contains("NaN"));
    }

    #[test]
    fn influence_distance_is_total_variation() {
        let a = canonical(&[(0, 1.0)], 4).unwrap().0;
        let b = canonical(&[(1, 1.0)], 4).unwrap().0;
        let c = canonical(&[(0, 0.5), (1, 0.5)], 4).unwrap().0;
        assert_eq!(influence_distance(&a, &a), 0.0);
        assert_eq!(influence_distance(&a, &b), 1.0);
        assert!((influence_distance(&a, &c) - 0.5).abs() < 1e-12);
        assert!((influence_distance(&c, &b) - 0.5).abs() < 1e-12);
    }

    #[test]
    fn canonical_truncates_beyond_eight_and_renormalises() {
        let raw = [
            (0, 0.025),
            (1, 0.12),
            (2, 0.12),
            (3, 0.12),
            (4, 0.12),
            (5, 0.12),
            (6, 0.12),
            (7, 0.12),
            (8, 0.12),
            (9, 0.015),
        ];
        let (s, c) = canonical(&raw, 10).unwrap();
        assert!(c.truncated);
        assert!(c.renormalised);
        assert_eq!(s.joints, [1, 2, 3, 4, 5, 6, 7, 8]);
        for w in s.weights {
            assert!((w - 0.125).abs() < 1e-6, "expected 0.125, got {w}");
        }
    }

    #[test]
    #[allow(clippy::needless_range_loop)]
    fn affine_inverse_round_trips() {
        let w: M4 = [[0.0, 2.0, 0.0, 0.0], [-2.0, 0.0, 0.0, 0.0], [0.0, 0.0, 2.0, 0.0], [1.0, 2.0, 3.0, 1.0]];
        let i = affine_inverse(&w).unwrap();
        let p = crate::io::m4_mul_pub(&w, &i);
        for c in 0..4 {
            for r in 0..4 {
                assert!((p[c][r] - if c == r { 1.0 } else { 0.0 }).abs() < 1e-12);
            }
        }
        assert!(affine_inverse(&[[0.0; 4]; 4]).is_none());
    }
}
