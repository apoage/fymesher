<!-- status-fragment: id=FYM-UV7v; date=2026-12-17; title=FYM-UV7v second-model validation of --wrap on scans and CAD: 16 new public models, attacks, fixes -->
## FYM-UV7v second-model validation of `uv --wrap` (FYM-UV7) on 16 new public models (2026-12-17)

- Reproduced FYM-UV7 as a second model on 16 public models the lane had not used (pre-registered before the run:
  docs/design/UV_UNWRAP_UV7v_PREREG.md): 5 scans, 5 CAD parts, 3 game props with duplicated or non-manifold faces,
  3 organic closed meshes. Medians: islands 1050 (default) / 775 (FYM-UV6 wrap) / 304 (FYM-UV7 wrap); wrapped surface
  share 0.88; islands of at most two triangles 54.5 / 49.5 / 6; packing 0.57 / 0.58 / 0.66. 0 flipped and 0 overlapping
  on every output; the 3D mesh is never changed.
- The default output is byte-identical to main on 24 models as .glb and .obj (48 / 48 files); `--wrap` is deterministic
  over 1 / 4 / 16 threads.
- Fix 2 (measured cause of the lane's open question 2): `wrap.merge_min_fill` compares a merged chart with the WORSE
  of its two parts, so a badly filled strip handed its floor to a well-filled chart (bracketinches: atlas fill 0.43 ->
  0.23). New key `wrap.merge_max_bbox_growth` (default 1.1): a merge is refused when the union's bounding rectangle grows
  more than 10 % over its two parts'. bracketinches 0.23 -> 0.32; on the 16 held-out models packing better on 3, worse
  on none.
- Fix 1: `report.wrap.wrapped_area_share` could print 1.0000000000000009 on a fully wrapped model (two float sums in
  different orders); both sums now run in face order and the share is clamped to [0, 1] (test
  `uv7v_wrapped_area_share_is_within_0_1_and_tiny_islands_is_a_recount`).
- Attacks (tests in `crates/fymesher-core/src/uv/tests_uv7v.rs`): singular-edge pairing on edges of 3, 4 and 5
  faces, coincident sheets with irregular face ids never share a chart; a torus and a mug (one large deliberate
  handle) are not scan noise; a genus-50 noise scan stays bounded in time; tiny islands next to tiny islands; the cap
  returns the default itself; `FYMESHER_UV_WRAP_TRACE=1` prints every merge attempt with the atlas fill it predicts.
- Still not the default: the owner's rule fails on this set too (worst-triangle stretch at the wrap bound 3.0 against
  the default's 1.1; 12 of the 14 cells more than 1 dB worse at F = 1.259 are stretch_linf).
- Details: review FYM-UV7v, docs/API.md "FYM-UV7v".
