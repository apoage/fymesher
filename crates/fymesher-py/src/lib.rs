//! Python bindings: numpy in, numpy out. The same arrays feed JAX (`python/jax_fields`) and Blender
//! (`blender_addon`): vertices float64 (N,3), faces int64 (M,3). Zero-copy into Rust is a later
//! optimisation (docs/API.md §exchange); M0 copies once per call.

use numpy::{PyArray1, PyArray2, PyReadonlyArray2};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;

use fymesher_core::{IsotropicParams, TriMesh};

fn to_mesh(v: PyReadonlyArray2<'_, f64>, f: PyReadonlyArray2<'_, i64>) -> PyResult<TriMesh> {
    let v = v.as_array();
    let f = f.as_array();
    if v.ncols() != 3 || f.ncols() != 3 {
        return Err(PyValueError::new_err("vertices must be (N,3) float64 and faces (M,3) int64"));
    }
    let n = v.nrows() as i64;
    let mut tris = Vec::with_capacity(f.nrows());
    for r in f.rows() {
        if r.iter().any(|&x| x < 0 || x >= n) {
            return Err(PyValueError::new_err("face index out of range"));
        }
        tris.push([r[0] as u32, r[1] as u32, r[2] as u32]);
    }
    Ok(TriMesh::new(v.rows().into_iter().map(|r| [r[0], r[1], r[2]]).collect(), tris))
}

type Arrays<'py> = (Bound<'py, PyArray2<f64>>, Bound<'py, PyArray2<i64>>);

fn from_mesh<'py>(py: Python<'py>, m: &TriMesh) -> PyResult<Arrays<'py>> {
    let v: Vec<Vec<f64>> = m.positions.iter().map(|p| p.to_vec()).collect();
    let f: Vec<Vec<i64>> = m.triangles.iter().map(|t| t.iter().map(|&x| x as i64).collect()).collect();
    // from_vec2 on an empty Vec gives shape (0,0); keep (0,3) for empty outputs
    if v.is_empty() || f.is_empty() {
        let vv = if v.is_empty() { PyArray2::zeros(py, [0, 3], false) } else { PyArray2::from_vec2(py, &v).map_err(|e| PyRuntimeError::new_err(e.to_string()))? };
        let ff = if f.is_empty() { PyArray2::zeros(py, [0, 3], false) } else { PyArray2::from_vec2(py, &f).map_err(|e| PyRuntimeError::new_err(e.to_string()))? };
        return Ok((vv, ff));
    }
    Ok((
        PyArray2::from_vec2(py, &v).map_err(|e| PyRuntimeError::new_err(e.to_string()))?,
        PyArray2::from_vec2(py, &f).map_err(|e| PyRuntimeError::new_err(e.to_string()))?,
    ))
}

fn err(e: fymesher_core::Error) -> PyErr {
    PyRuntimeError::new_err(e.to_string())
}

/// Weld like the CLI (`fymesher --weld`): `weld > 0` merges vertices within that distance, `weld == 0` merges exact
/// duplicates (seam-split vertices from GLB / per-corner exports), `weld < 0` skips welding.
/// A NaN weld is rejected (it used to fall through `weld >= 0.0` and skip welding silently).
fn weld_mesh(m: &mut TriMesh, weld: f64) -> PyResult<()> {
    if weld.is_nan() {
        return Err(PyValueError::new_err(format!("weld {weld} must be a number (NaN)")));
    }
    if weld >= 0.0 {
        m.weld(weld);
    }
    Ok(())
}

/// (vertices, faces, json) returned to Python.
type MeshAndJson<'py> = (Bound<'py, PyArray2<f64>>, Bound<'py, PyArray2<i64>>, String);

/// remesh_isotropic(vertices, faces, target_edge, iterations=10, feature_angle_deg=35.0, guides_json=None, weld=0.0)
/// -> (vertices, faces, stats_json)
#[pyfunction]
#[pyo3(signature = (vertices, faces, target_edge, iterations=10, feature_angle_deg=35.0, guides_json=None, weld=0.0))]
#[allow(clippy::too_many_arguments)] // mirrors the Python signature
fn remesh_isotropic<'py>(
    py: Python<'py>,
    vertices: PyReadonlyArray2<'py, f64>,
    faces: PyReadonlyArray2<'py, i64>,
    target_edge: f64,
    iterations: usize,
    feature_angle_deg: f64,
    guides_json: Option<String>,
    weld: f64,
) -> PyResult<MeshAndJson<'py>> {
    let mut m = to_mesh(vertices, faces)?;
    weld_mesh(&mut m, weld)?;
    let g = guides_json.map(|s| fymesher_core::Guides::from_json(&s)).transpose().map_err(err)?;
    let p = IsotropicParams { target_edge, iterations, feature_angle_deg, ..Default::default() };
    let (out, stats) = py.detach(|| fymesher_core::remesh_isotropic(&m, &p, g.as_ref())).map_err(err)?;
    let (v, f) = from_mesh(py, &out)?;
    Ok((v, f, serde_json::to_string(&stats).unwrap()))
}

/// topology_report(vertices, faces, weld=0.0) -> json str
#[pyfunction]
#[pyo3(signature = (vertices, faces, weld=0.0))]
fn topology_report(vertices: PyReadonlyArray2<'_, f64>, faces: PyReadonlyArray2<'_, i64>, weld: f64) -> PyResult<String> {
    let mut m = to_mesh(vertices, faces)?;
    weld_mesh(&mut m, weld)?;
    Ok(serde_json::to_string(&fymesher_core::topology_report(&m)).unwrap())
}

/// feature_edges(vertices, faces, angle_deg=35.0) -> (E,2) int64 array of sorted vertex pairs
#[pyfunction]
#[pyo3(signature = (vertices, faces, angle_deg=35.0))]
fn feature_edges<'py>(
    py: Python<'py>,
    vertices: PyReadonlyArray2<'py, f64>,
    faces: PyReadonlyArray2<'py, i64>,
    angle_deg: f64,
) -> PyResult<Bound<'py, PyArray2<i64>>> {
    let m = to_mesh(vertices, faces)?;
    let mut e: Vec<Vec<i64>> =
        fymesher_core::detect_features(&m, angle_deg).edges.iter().map(|&(a, b)| vec![a as i64, b as i64]).collect();
    e.sort();
    if e.is_empty() {
        return Ok(PyArray2::zeros(py, [0, 2], false));
    }
    PyArray2::from_vec2(py, &e).map_err(|x| PyRuntimeError::new_err(x.to_string()))
}

fn edges_from(e: PyReadonlyArray2<'_, i64>, nv: usize) -> PyResult<fymesher_core::FeatureSet> {
    let e = e.as_array();
    if e.ncols() != 2 && e.nrows() > 0 {
        return Err(PyValueError::new_err("feature edges must be (E,2)"));
    }
    let mut fs = fymesher_core::FeatureSet::default();
    for r in e.rows() {
        if r[0] < 0 || r[1] < 0 || r[0] as usize >= nv || r[1] as usize >= nv {
            return Err(PyValueError::new_err("feature edge index out of range"));
        }
        fs.edges.insert(fymesher_core::mesh::ekey(r[0] as u32, r[1] as u32));
    }
    Ok(fs)
}

/// feature_edges_voting(vertices, faces, params_json=None) -> (E,2) int64 (the M2 detector; no welding)
#[pyfunction]
#[pyo3(signature = (vertices, faces, params_json=None))]
fn feature_edges_voting<'py>(
    py: Python<'py>,
    vertices: PyReadonlyArray2<'py, f64>,
    faces: PyReadonlyArray2<'py, i64>,
    params_json: Option<String>,
) -> PyResult<Bound<'py, PyArray2<i64>>> {
    let m = to_mesh(vertices, faces)?;
    let p: fymesher_core::features::VotingParams = match params_json {
        Some(s) => serde_json::from_str(&s).map_err(|e| PyValueError::new_err(e.to_string()))?,
        None => Default::default(),
    };
    let fs = py.detach(|| fymesher_core::features::detect_features_voting(&m, &p, None));
    let mut e: Vec<Vec<i64>> = fs.edges.iter().map(|&(a, b)| vec![a as i64, b as i64]).collect();
    e.sort();
    if e.is_empty() {
        return Ok(PyArray2::zeros(py, [0, 2], false));
    }
    PyArray2::from_vec2(py, &e).map_err(|x| PyRuntimeError::new_err(x.to_string()))
}

type FieldOut<'py> = (Bound<'py, PyArray2<f64>>, Bound<'py, PyArray2<f64>>, Bound<'py, PyArray2<f64>>, String);

/// cross_field(vertices, faces, feature_edges, params_json=None, guides_json=None)
/// -> (directions (F,3) world, hard (F,2) [nan = free], soft (F,3) [alpha, re, im], report_json).
/// No welding: the arrays are the mesh. `hard` / `soft` are the constraints the solve used (for the JAX cross-check).
#[pyfunction]
#[pyo3(signature = (vertices, faces, feature_edges, params_json=None, guides_json=None))]
fn cross_field<'py>(
    py: Python<'py>,
    vertices: PyReadonlyArray2<'py, f64>,
    faces: PyReadonlyArray2<'py, i64>,
    feature_edges: PyReadonlyArray2<'py, i64>,
    params_json: Option<String>,
    guides_json: Option<String>,
) -> PyResult<FieldOut<'py>> {
    let m = to_mesh(vertices, faces)?;
    let fs = edges_from(feature_edges, m.n_verts())?;
    let p: fymesher_core::field::FieldParams = match params_json {
        Some(s) => serde_json::from_str(&s).map_err(|e| PyValueError::new_err(e.to_string()))?,
        None => Default::default(),
    };
    let g = guides_json.map(|s| fymesher_core::Guides::from_json(&s)).transpose().map_err(err)?;
    let (cf, rep) = py.detach(|| fymesher_core::field::cross_field(&m, &fs, g.as_ref(), &p)).map_err(err)?;
    let d: Vec<Vec<f64>> = cf.directions().iter().map(|x| x.to_vec()).collect();
    let h: Vec<Vec<f64>> = cf.constraints.hard.iter().map(|c| match c { Some(c) => vec![c.re, c.im], None => vec![f64::NAN, f64::NAN] }).collect();
    let s: Vec<Vec<f64>> = cf.constraints.soft.iter().map(|(a, c)| vec![*a, c.re, c.im]).collect();
    // from_vec2 on an empty Vec gives shape (0,0); keep the column count (only for F = 0; soft is (F,3), with or without guides)
    let conv = |x: &Vec<Vec<f64>>, cols: usize| {
        if x.is_empty() {
            return Ok(PyArray2::zeros(py, [0, cols], false));
        }
        PyArray2::from_vec2(py, x).map_err(|e| PyRuntimeError::new_err(e.to_string()))
    };
    Ok((conv(&d, 3)?, conv(&h, 2)?, conv(&s, 3)?, serde_json::to_string(&rep).unwrap()))
}

/// quality(vertices, faces) -> json str
#[pyfunction]
fn quality(vertices: PyReadonlyArray2<'_, f64>, faces: PyReadonlyArray2<'_, i64>) -> PyResult<String> {
    let m = to_mesh(vertices, faces)?;
    Ok(serde_json::to_string(&fymesher_core::metrics::quality(&m)).unwrap())
}

type VisOut<'py> = (Bound<'py, PyArray1<f32>>, Bound<'py, PyArray1<f32>>, Bound<'py, PyArray1<f32>>, String);

/// face_visibility(vertices, faces, params_json=None, weld=0.0) -> (score (F,), outer (F,), inner (F,) float32, report_json)
/// Per-face visibility (docs/API.md section 2, `fymesher visibility`): `params_json` = VisParams (dirs, seed, eps,
/// views {"kind": "sphere" | "cone" (axis, half_angle_deg) | "views" (dirs)}, ground_z, ground_tol). `weld` as the CLI
/// (>= 0 welds for the component breakdown, < 0 not); faces are never dropped or reordered, so row i is face i.
/// report_json: {"directions", "views_per_side_max", "params" (eps = the value used, eps_relative), "hidden_share"}.
/// Raises ValueError (the core's message) for non-finite vertices, bad or unknown params, a non-finite weld.
#[pyfunction]
#[pyo3(signature = (vertices, faces, params_json=None, weld=0.0))]
fn face_visibility<'py>(
    py: Python<'py>,
    vertices: PyReadonlyArray2<'py, f64>,
    faces: PyReadonlyArray2<'py, i64>,
    params_json: Option<String>,
    weld: f64,
) -> PyResult<VisOut<'py>> {
    let m = to_mesh(vertices, faces)?;
    let p: fymesher_core::VisParams = match params_json {
        Some(s) => serde_json::from_str(&s).map_err(|e| PyValueError::new_err(e.to_string()))?,
        None => Default::default(),
    };
    // non-finite vertices and bad parameters: ValueError with the core's text, before the weld sees them
    fymesher_core::visibility::check_finite(&m).map_err(|e| PyValueError::new_err(e.to_string()))?;
    fymesher_core::visibility::view_directions(&p).map_err(|e| PyValueError::new_err(e.to_string()))?;
    if !weld.is_finite() {
        return Err(PyValueError::new_err(format!("weld {weld} must be a finite number")));
    }
    let m = if weld >= 0.0 { fymesher_core::visibility::weld_keep_faces(&m, weld) } else { m };
    let (v, h) = py.detach(|| -> fymesher_core::Result<_> {
        let v = fymesher_core::face_visibility(&m, &p)?;
        let h = fymesher_core::hidden_share(&m, &v, 20);
        Ok((v, h))
    }).map_err(|e| PyValueError::new_err(e.to_string()))?;
    let rep = serde_json::json!({"directions": v.directions, "views_per_side_max": v.views_per_side_max,
        "params": fymesher_core::visibility::params_json(&p, &v),
        "hidden_share": h});
    Ok((PyArray1::from_vec(py, v.score), PyArray1::from_vec(py, v.outer), PyArray1::from_vec(py, v.inner), rep.to_string()))
}

#[pymodule]
fn fymesher(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add_function(wrap_pyfunction!(remesh_isotropic, m)?)?;
    m.add_function(wrap_pyfunction!(topology_report, m)?)?;
    m.add_function(wrap_pyfunction!(feature_edges, m)?)?;
    m.add_function(wrap_pyfunction!(quality, m)?)?;
    m.add_function(wrap_pyfunction!(feature_edges_voting, m)?)?;
    m.add_function(wrap_pyfunction!(cross_field, m)?)?;
    m.add_function(wrap_pyfunction!(face_visibility, m)?)?;
    Ok(())
}
