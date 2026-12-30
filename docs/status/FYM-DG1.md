<!-- status-fragment: id=FYM-DG1; date=2026-12-15; title=FYM-DG1 `fymesher diagnose`: read-only defect report (2026-12-15) -->
## FYM-DG1 `fymesher diagnose`: read-only defect report (2026-12-15)

New command `fymesher diagnose <in> [--json] [--mark out.glb] [--max-list N] [--self-intersections] [--visibility]
[--uv-overlaps]` (`crates/fymesher-core/src/diagnose/`, `crates/fymesher-cli/src/diagnose_cmd.rs`, schema
`docs/schemas/diagnose.schema.json`, docs/API.md section "FYM-DG1 additions"): every component classified (body /
inner hidden / debris / inverted / open sheet / flat shell), non-manifold edges with faces-per-edge histogram and
clusters, boundary loops (planar? pierced?), duplicate / zero-area faces, isolated vertices, T-junctions, orientation,
double walls, self-intersections (opt-in), attributes (UV sets, charts, flips, opt-in overlaps, opposed normals,
materials, texture sizes and formats), and a verdict with the repo's cleanup commands per finding (data table). Taxonomy
after Attene, Campen, Kobbelt 2013. No other command changes. Measurements: see the lane hand-back.
