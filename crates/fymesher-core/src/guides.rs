//! Guide files: the human / VLM "topology drawing" layer (strokes, loops, density, symmetry, poles).
//! Schema documented in docs/API.md §guides; `examples/guides/*.json` are examples.
//! M0 consumes `density` (as a sizing field) and `features`; strokes/loops/poles become field constraints in M2-M4.

use crate::math::*;
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Guides {
    pub version: u32,
    #[serde(default)]
    pub strokes: Vec<Stroke>,
    #[serde(default)]
    pub loops: Vec<EdgeLoop>,
    #[serde(default)]
    pub density: Vec<Density>,
    #[serde(default)]
    pub symmetry: Option<Symmetry>,
    #[serde(default)]
    pub poles: Vec<Pole>,
    #[serde(default)]
    pub features: Option<FeatureOpts>,
    /// Free-form provenance (which VLM, which render set, which human edit).
    #[serde(default)]
    pub meta: Option<serde_json::Value>,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum StrokeKind {
    /// Edge flow should run along the stroke (cross-field alignment constraint).
    Flow,
    /// A crease / hard edge the mesh must keep (added to the feature set).
    Feature,
    /// UV seam suggestion (handed to the UV stage).
    Seam,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq, Default)]
#[serde(rename_all = "snake_case")]
pub enum Source {
    #[default]
    Human,
    Vlm,
    Auto,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Stroke {
    pub id: String,
    pub kind: StrokeKind,
    /// Polyline on (or near) the surface, mesh units; projected onto the surface on load.
    pub points: Vec<V3>,
    #[serde(default)]
    pub closed: bool,
    #[serde(default = "one")]
    pub weight: f64,
    #[serde(default)]
    pub source: Source,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct EdgeLoop {
    pub id: String,
    /// Closed polyline: an edge loop that must exist in the output (around an eye, a joint, a barrel hoop).
    pub points: Vec<V3>,
    /// "exact": loop edges snapped onto the polyline; "soft": field alignment only.
    #[serde(default = "soft")]
    pub keep: String,
    /// Deformation zone: add `extra_loops` parallel loops for bending (elbows, knees, hinges).
    #[serde(default)]
    pub extra_loops: u32,
    #[serde(default)]
    pub source: Source,
    /// Exact loops at coarse LODs (FYMESHER-M4 rework-2): the coarsest LOD index (0 = LOD0) at which the loop is kept
    /// exact (imprinted, locked, checked); coarser LODs release it (with its extra loops) so it cannot starve the rims.
    /// None = every LOD, subject to the lock-share release (`GuideParams::lock_share_max`).
    #[serde(default)]
    pub keep_at_lod: Option<u32>,
    /// Release order of the lock-share rule: when the exact lines would take more than `GuideParams::lock_share_max` of
    /// a LOD's vertices, loops are released lowest priority first (extra loops before their parent at equal priority).
    #[serde(default)]
    pub priority: i32,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Density {
    pub id: String,
    /// "sphere" (center, radius) or "box" (min, max).
    pub shape: String,
    #[serde(default)]
    pub center: Option<V3>,
    #[serde(default)]
    pub radius: Option<f64>,
    #[serde(default)]
    pub min: Option<V3>,
    #[serde(default)]
    pub max: Option<V3>,
    /// Edge-length multiplier inside the region: 0.5 = twice as dense, 2.0 = half.
    pub scale: f64,
    /// Smooth falloff width outside the region (mesh units); 0 = hard edge.
    #[serde(default)]
    pub falloff: f64,
    #[serde(default)]
    pub source: Source,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Symmetry {
    /// "x", "y" or "z": mirror plane normal.
    pub axis: String,
    #[serde(default)]
    pub offset: f64,
    #[serde(default = "tol")]
    pub tolerance: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Pole {
    pub position: V3,
    /// 3 or 5 (or 6+ for a star); the field gets a singularity of index (4 - valence)/4 here.
    pub valence: u32,
    #[serde(default)]
    pub source: Source,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct FeatureOpts {
    #[serde(default)]
    pub sharp_angle_deg: Option<f64>,
    /// Stroke ids whose polylines are forced features (in addition to `kind: feature` strokes).
    #[serde(default)]
    pub force: Vec<String>,
}

fn one() -> f64 {
    1.0
}
fn soft() -> String {
    "soft".into()
}
fn tol() -> f64 {
    1e-3
}

impl Guides {
    pub fn from_json(s: &str) -> crate::Result<Self> {
        let g: Guides = serde_json::from_str(s)?;
        g.validate()?;
        Ok(g)
    }
    pub fn load(path: &std::path::Path) -> crate::Result<Self> {
        crate::io::check_regular_file("guides file", path)?;
        Self::from_json(&std::fs::read_to_string(path)?)
    }
    pub fn validate(&self) -> crate::Result<()> {
        let bad = |s: String| Err(crate::Error::Invalid(s));
        let f32_max = f32::MAX as f64;
        let ok_coord = |x: f64| x.is_finite() && x.abs() <= f32_max;
        let ok_pt = |p: V3| p.iter().all(|&x| ok_coord(x));
        if self.version != 1 {
            return bad(format!("guides version {} unsupported (expected 1)", self.version));
        }
        for s in &self.strokes {
            if s.points.len() < 2 {
                return bad(format!("stroke {} has < 2 points", s.id));
            }
            if !s.points.iter().all(|&p| ok_pt(p)) {
                return bad(format!("stroke {} has non-finite or out-of-range coordinates (|x| > 3.4e38)", s.id));
            }
            if !(s.weight.is_finite() && s.weight >= 0.0) {
                return bad(format!("stroke {} weight must be finite and >= 0", s.id));
            }
        }
        for l in &self.loops {
            if l.points.len() < 3 {
                return bad(format!("loop {} has < 3 points", l.id));
            }
            if !l.points.iter().all(|&p| ok_pt(p)) {
                return bad(format!("loop {} has non-finite or out-of-range coordinates (|x| > 3.4e38)", l.id));
            }
            if l.keep != "exact" && l.keep != "soft" {
                return bad(format!("loop {} keep must be exact|soft", l.id));
            }
        }
        for d in &self.density {
            if !(d.scale.is_finite() && d.scale > 0.0) {
                return bad(format!("density {} scale must be finite and > 0", d.id));
            }
            if !(d.falloff.is_finite() && d.falloff >= 0.0 && d.falloff <= f32_max) {
                return bad(format!("density {} falloff must be finite and in 0..=3.4e38", d.id));
            }
            match (d.shape.as_str(), d.center, d.radius, d.min, d.max) {
                ("sphere", Some(c), Some(r), _, _) => {
                    if !ok_pt(c) || !(r.is_finite() && r >= 0.0 && r <= f32_max) {
                        return bad(format!(
                            "density {} sphere center/radius must be finite and within f32 range (radius >= 0)",
                            d.id
                        ));
                    }
                }
                ("box", _, _, Some(lo), Some(hi)) => {
                    if !ok_pt(lo) || !ok_pt(hi) {
                        return bad(format!(
                            "density {} box min/max must be finite and within f32 range (|x| <= 3.4e38)",
                            d.id
                        ));
                    }
                }
                _ => return bad(format!("density {}: sphere needs center+radius, box needs min+max", d.id)),
            }
        }
        if let Some(s) = &self.symmetry {
            if !matches!(s.axis.as_str(), "x" | "y" | "z") {
                return bad("symmetry axis must be x|y|z".into());
            }
            if !ok_coord(s.offset) {
                return bad("symmetry offset must be finite and within f32 range (|offset| <= 3.4e38)".into());
            }
            if !(s.tolerance.is_finite() && s.tolerance >= 0.0 && s.tolerance <= f32_max) {
                return bad("symmetry tolerance must be finite and in 0..=3.4e38".into());
            }
        }
        for p in &self.poles {
            if !ok_pt(p.position) {
                return bad("pole position has non-finite or out-of-range coordinates (|x| > 3.4e38)".into());
            }
            if p.valence < 3 || p.valence == 4 {
                return bad(format!("pole valence {} is not a singularity", p.valence));
            }
        }
        if let Some(f) = &self.features {
            if let Some(a) = f.sharp_angle_deg {
                if !(a.is_finite() && (0.0..=180.0).contains(&a)) {
                    return bad("features.sharp_angle_deg must be finite and in 0..=180".into());
                }
            }
        }
        Ok(())
    }
    /// Edge-length multiplier at `p`. Each region covering `p` (inside, or inside its falloff band) gives the value
    /// `v = 1 + (scale - 1) * w`, `w` = 1 inside and falling linearly to 0 across the falloff. The rule, independent of
    /// the order of regions in the file: **refinement wins**. If any covering region refines (`v < 1`), the result is
    /// the smallest such `v`; otherwise it is the largest coarsening `v` (`v > 1`); with no covering region it is 1.0.
    /// Detail a human or the VLM asked for is never thrown away by an overlapping coarsen region. Clamped to >= 1e-3.
    pub fn sizing(&self, p: V3) -> f64 {
        let (mut refine, mut coarsen) = (f64::INFINITY, 1.0f64);
        for d in &self.density {
            let outside = match d.shape.as_str() {
                "sphere" => (dist(p, d.center.unwrap()) - d.radius.unwrap()).max(0.0),
                _ => {
                    let (lo, hi) = (d.min.unwrap(), d.max.unwrap());
                    let mut o = 0.0f64;
                    for k in 0..3 {
                        let v = (lo[k] - p[k]).max(p[k] - hi[k]).max(0.0);
                        o += v * v;
                    }
                    o.sqrt()
                }
            };
            let w = if outside == 0.0 {
                1.0
            } else if d.falloff > 0.0 && outside < d.falloff {
                1.0 - outside / d.falloff
            } else {
                0.0
            };
            if w > 0.0 {
                let v = 1.0 + (d.scale - 1.0) * w;
                if v < 1.0 {
                    refine = refine.min(v);
                } else {
                    coarsen = coarsen.max(v);
                }
            }
        }
        if refine < 1.0 { refine.max(1e-3) } else { coarsen }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn parse_example_and_sizing() {
        let g = Guides::from_json(include_str!("../../../examples/guides/barrel_v01.json")).unwrap();
        assert_eq!(g.version, 1);
        assert!(!g.strokes.is_empty() && !g.loops.is_empty());
        let d = &g.density[0];
        assert!((g.sizing(d.center.unwrap()) - d.scale).abs() < 1e-12);
        assert_eq!(g.sizing([100.0, 100.0, 100.0]), 1.0);
    }
    #[test]
    fn sizing_is_order_independent() {
        let r = r#"{"id":"r","shape":"sphere","center":[0,0,0],"radius":1,"scale":0.5}"#;
        let c = r#"{"id":"c","shape":"box","min":[-1,-1,-1],"max":[1,1,1],"scale":2.0,"falloff":1}"#;
        let a = Guides::from_json(&format!(r#"{{"version":1,"density":[{r},{c}]}}"#)).unwrap();
        let b = Guides::from_json(&format!(r#"{{"version":1,"density":[{c},{r}]}}"#)).unwrap();
        for p in [[0.0, 0.0, 0.0], [0.9, 0.0, 0.0], [1.5, 0.0, 0.0], [5.0, 0.0, 0.0]] {
            assert_eq!(a.sizing(p), b.sizing(p), "order changed sizing at {p:?}");
        }
        assert_eq!(a.sizing([0.0, 0.0, 0.0]), 0.5); // refine wins inside both
        assert_eq!(a.sizing([1.5, 0.0, 0.0]), 1.5); // only the coarsen falloff covers it
        assert_eq!(a.sizing([5.0, 0.0, 0.0]), 1.0); // nothing covers it
        // two coarsen regions: the larger wins; two refine regions: the smaller wins
        let cc = Guides::from_json(r#"{"version":1,"density":[
            {"id":"a","shape":"sphere","center":[0,0,0],"radius":1,"scale":2.0},
            {"id":"b","shape":"sphere","center":[0,0,0],"radius":1,"scale":3.0}]}"#).unwrap();
        assert_eq!(cc.sizing([0.0, 0.0, 0.0]), 3.0);
        let rr = Guides::from_json(r#"{"version":1,"density":[
            {"id":"a","shape":"sphere","center":[0,0,0],"radius":1,"scale":0.25},
            {"id":"b","shape":"sphere","center":[0,0,0],"radius":1,"scale":0.5}]}"#).unwrap();
        assert_eq!(rr.sizing([0.0, 0.0, 0.0]), 0.25);
    }
    #[test]
    fn rejects_bad_files() {
        assert!(Guides::from_json(r#"{"version":2}"#).is_err());
        assert!(Guides::from_json(r#"{"version":1,"poles":[{"position":[0,0,0],"valence":4}]}"#).is_err());
        assert!(Guides::from_json(r#"{"version":1,"bogus":1}"#).is_err());
    }
}
