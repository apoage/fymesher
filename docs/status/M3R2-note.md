<!-- status-fragment: id=M3R2-note; date=2026-12-02; title=§M3R2 note for the m3b (route B) worker: what changed in shared code (2026-12-02, FYMESHER-M3-fix-2) -->
## §M3R2 note for the m3b (route B) worker: what changed in shared code (2026-12-02, FYMESHER-M3-fix-2)
- `quad/caps.rs`: new `CapParams.max_growth` (default 1.0). `layout_caps` refuses a cap whose layout adds more faces than
  `max_growth * region faces`. Applies to every backend (route A and B). A triangle-fan lid doubles in faces (n -> 2n), so
  the old drum test sets `max_growth: 2.1`; the default refuses it. Test `caps_never_add_faces` (red first: n=8 grew 8 -> 12).
- `tools/m3_gate_table_v02.py` (v01 kept): `fy_quad` passes `quads` only at quad_share >= 1.0 and no flagged tri_fallback;
  quad-dominant needs >= 0.9. Test `python/fymesher_py_tests/test_gate_table_quads.py` (`GATE_TABLE=m3_gate_table_v01.py` shows red).
- Gate re-run, barrel + cooler only: `out/m3r2_v01/run/gate_table_v02.md`. Rows all-pass: 0/12 (the v01 "1/24" was the tautology: cooler LOD1 fy_quad 0.846).
  Barrel Hausdorff v01 -> v02: LOD0 31.7 -> 41.4 mm, LOD1 21.3 -> 37.2, LOD2 120.0 -> 41.9 (regression fixed). Quads LOD0/1/2: .896/.88/.80 -> .872/.836/.788. Cooler unchanged.
