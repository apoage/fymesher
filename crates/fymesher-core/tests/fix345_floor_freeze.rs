//! FYM-FIX345, findings 4 and 6 of the FIX333 review: `volume_scale` is validated, and two parts the pre-pass merged
//! into one are bound against the volume of both.

use fymesher_core::decimate::{prepass_volume_scale, try_decimate, DecimateParams};
use fymesher_core::primitives::icosphere;
use fymesher_core::TriMesh;

fn volume(m: &TriMesh) -> f64 {
    m.triangles
        .iter()
        .map(|t| t.map(|v| m.positions[v as usize]))
        .map(|[a, b, c]| (a[0] * (b[1] * c[2] - b[2] * c[1]) + a[1] * (b[2] * c[0] - b[0] * c[2]) + a[2] * (b[0] * c[1] - b[1] * c[0])) / 6.0)
        .sum()
}

#[test]
fn fix345_volume_scale_is_validated() {
    let m = icosphere(1.0, 1);
    let nf = m.triangles.len();
    let run = |s: Vec<f64>| try_decimate(&m, &DecimateParams { target_faces: 20, volume_floor: Some(0.8), volume_scale: Some(s), ..Default::default() });
    for bad in [vec![1.0; nf - 1], vec![1.0; nf + 1], vec![0.0; nf], vec![-1.0; nf], vec![f64::NAN; nf], vec![f64::INFINITY; nf]] {
        let e = run(bad.clone()).err().unwrap_or_else(|| panic!("{:?} of {} was accepted", bad.first(), bad.len()));
        assert!(e.to_string().contains("volume_scale"), "{e}");
    }
    assert!(run(vec![1.0; nf]).is_ok());
    // finite and > 0, but `volume / scale` is infinite
    for tiny in [1e-320, f64::MIN_POSITIVE / 4.0] {
        let e = run(vec![tiny; nf]).err().unwrap_or_else(|| panic!("{tiny} was accepted"));
        assert!(e.to_string().contains("volume_scale"), "{e}");
    }
}

#[test]
fn fix345_merged_parts_are_bound_against_both_volumes() {
    let a = icosphere(1.0, 1);
    let mut b = icosphere(0.8, 1);
    for p in &mut b.positions {
        p[0] += 3.0;
    }
    let off = a.positions.len() as u32;
    let mut input = a.clone();
    input.positions.extend_from_slice(&b.positions);
    input.triangles.extend(b.triangles.iter().map(|t| t.map(|v| v + off)));
    // the merged result: one face of each part removed, the two holes joined by a tube (closed, one component)
    let (fa, fb) = (a.triangles[0], b.triangles[0].map(|v| v + off));
    let mut merged = input.clone();
    merged.triangles.retain(|t| *t != fa && *t != fb);
    let c = [fb[0], fb[2], fb[1]];
    for i in 0..3 {
        let j = (i + 1) % 3;
        merged.triangles.push([fa[i], fa[j], c[i]]);
        merged.triangles.push([fa[j], c[j], c[i]]);
    }
    let (scale, _) = prepass_volume_scale(&input, &merged, 1e-6, 0.8);
    let want = volume(&merged).abs() / (volume(&a) + volume(&b));
    assert_eq!(scale.len(), merged.triangles.len());
    for s in scale {
        assert!((s - want).abs() < 1e-9, "scale {s}, want {want} (against both parts)");
    }
}
