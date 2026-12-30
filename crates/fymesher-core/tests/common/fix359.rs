use fymesher_core::attrs::{GltfMaterialSource, MatRef, WedgeAttrs};
use fymesher_core::bake::{bake_in_memory, BakeBackend, BakeMap, BakeOutput, BakeParams, CageMode};
use fymesher_core::TriMesh;
use serde_json::json;

// A facing card covers the right seven eighths. The reversed card either
// extends under the exposed strip or ends flush with the facing card.
fn cards(backend: BakeBackend, z: f64, back_z: f64, back_x: f64, material: serde_json::Value, cos: f64) -> BakeOutput {
    let quad = |x, z| [[x, 0.0, z], [1.0, 0.0, z], [1.0, 1.0, z], [x, 1.0, z]];
    let mut pos = quad(0.125, z).to_vec();
    pos.extend(quad(back_x, back_z));
    let high = TriMesh::new(pos, vec![[0, 1, 2], [0, 2, 3], [4, 6, 5], [4, 7, 6]]);
    let mut hw = WedgeAttrs::default();
    hw.material = vec![0, 0, 1, 1];
    hw.materials = vec![MatRef { name: None, base_color: None }; 2];
    hw.gltf_src = Some(std::sync::Arc::new(GltfMaterialSource {
        materials: vec![json!({"doubleSided": true}), material],
        src_of: vec![Some(0), Some(1)],
        ..Default::default()
    }));
    let low = TriMesh::new(quad(0.0, z).to_vec(), vec![[0, 1, 2], [0, 2, 3]]);
    let mut lw = WedgeAttrs::default();
    lw.uv0 = vec![[0., 0.], [1., 0.], [1., 1.], [0., 0.], [1., 1.], [0., 1.]];
    let params = BakeParams {
        backend,
        maps: vec![BakeMap::Normal, BakeMap::Ao],
        size: 32,
        supersample: 1,
        cage: CageMode::Fixed(0.05),
        max_distance: Some(0.25),
        backface_cos: cos,
        write_glb: false,
        ..Default::default()
    };
    let out = bake_in_memory(high, Some(hw), true, low, Some(&lw), true, &params).unwrap();
    let m = &out.report.maps["normal"];
    assert_eq!(out.report.unmatched_texels, m.missed_texels - m.fallback_texels);
    if backend == BakeBackend::Gpu {
        assert_eq!(out.report.backend_used, "gpu");
    }
    out
}

pub fn direct(backend: BakeBackend, unrestricted: bool) {
    let (z, cos) = if unrestricted { (-0.01, -1.0) } else { (0.0, -0.25) };
    let out = cards(backend, 0.0, z, 0.0, json!({"doubleSided": !unrestricted}), cos);
    let m = &out.report.maps["normal"];
    assert_eq!(m.ray_miss_pct, 0.0, "direct hits must win over the lateral card");
    let (_, _, ch, pixels) = super::decode_png_u8(&out.png_files[0].1);
    assert!(pixels.chunks_exact(ch).all(|p| p[2] == 255), "shade the accepted back from the low side");
}

pub fn translated(backend: BakeBackend) {
    for z in [10.0_f32, 1000.0] {
        let back = |steps| f32::from_bits(z.to_bits() - steps) as f64;
        let run = |steps| cards(backend, z as f64, back(steps), 0.0, json!({"doubleSided": true}), -0.25);
        assert_eq!(run(1).report.maps["normal"].ray_miss_pct, 0.0, "one ULP at {z}");
        assert!(run(8).report.maps["normal"].missed_texels > 0, "hollow gap at {z}");
    }
}

pub fn rim(backend: BakeBackend) {
    let out = cards(backend, 0.0, -0.005, 0.0, json!({}), -0.25);
    let m = &out.report.maps["normal"];
    // One column within one texel of the rim, three over the opposing wall.
    assert_eq!((m.fallback_texels, m.missed_texels - m.fallback_texels), (32, 96));
    let single = cards(backend, 0.0, 0.0, 0.0, json!({"doubleSided": false}), -0.25);
    let m = &single.report.maps["normal"];
    assert_eq!(m.missed_texels - m.fallback_texels, 96);
}

pub fn thin(backend: BakeBackend) {
    let out = cards(backend, 0.0, -0.005, 0.125, json!({}), -0.25);
    assert_eq!(out.report.maps["normal"].fallback_texels, 128);
}

pub fn cutout(backend: BakeBackend) {
    let mask = json!({"alphaMode":"MASK", "pbrMetallicRoughness":{"baseColorFactor":[1,1,1,0]}});
    let out = cards(backend, 0.0, -0.005, 0.0, mask, -0.25);
    assert_eq!(out.report.maps["normal"].fallback_texels, 128);
}
