//! Remeshing stages. M0: isotropic (Botsch & Kobbelt 2004). M2+: field-aligned quad stages (docs/ROADMAP.md).
pub mod isotropic;
pub(crate) mod part_plan;

/// Edge length that gives about `faces` equilateral triangles over `area`.
pub fn edge_for_faces(area: f64, faces: usize) -> f64 {
    (4.0 * area / (3f64.sqrt() * faces.max(1) as f64)).sqrt()
}
