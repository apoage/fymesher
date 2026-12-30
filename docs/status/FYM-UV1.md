<!-- status-fragment: id=FYM-UV1; date=2026-12-14; title=FYM-UV1 / FYM-UV1m a UV unwrapper in Rust: `fymesher uv`, module `uv.unwrap` (main 98365fd) -->
## FYM-UV1 / FYM-UV1m UV unwrapper in Rust (`fymesher uv`, module `uv.unwrap`, main `98365fd`, 2026-12-14)

Added by FYM-D9 from the lanes' "DOC SENTENCES FOR THE LEAD" (hand-backs FYM-UV1 and FYM-UV1m; numbers are the lane's
own, not re-run). No independent review.

- fymesher has its own UV unwrapper in Rust (`fymesher uv`, router module `uv.unwrap`): charts by region growing, LSCM +
  ARAP, bitmap packing; 0 flipped / 0 overlapping UV triangles on 16/16 X1b meshes and 12/12 generated models, 2.6x
  (X1b) / 5.6x (generated) fewer islands than uvunwrap 0.3.0, but rougher chart borders and higher stretch;
  `docs/design/UV_UNWRAP_v01.md`.
- By the X1b pre-registered ranking rule it does NOT beat uvunwrap yet: 21.06 (uvunwrap) vs 21.62 on X1b 16, 18.67 vs
  19.42 on the generated 12 (lower is better). Peak RSS at most 145 MB; 5-10x slower than uvunwrap (packing dominates).
- `fymesher uv` writes set 0 or a second set (`--set 1`, lightmap) on .glb, keeps positions and triangles, has
  `--allow-open` and the `watertight_check` report field like every mesh-writing command, and keeps a glTF skin.
- Deterministic: 1 / 4 / 16 threads give equal bytes (core test, CLI test, 3 real meshes).
- Known: attribute writers carry UVs raw between formats (glTF V-down vs OBJ V-up), so a format change mirrors carried
  UV sets; the new set is written in the destination's convention.
