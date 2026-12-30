<!-- status-fragment: id=FYM-K1v; date=2026-12-16; title=FYM-K1v second-model validation of `inner_parts: keep` default, advisory generated-shell rule, and per-LOD `make_lods.py --inner-parts` (2026-12-16) -->
## FYM-K1v second-model validation of `inner_parts: keep` default, advisory generated-shell rule, and per-LOD `make_lods.py --inner-parts` (2026-12-16)

Second-model validation of FYM-K1 merged with FYM-C3bm onto main. Decisions and fixes: (1) the generated-shell rule
(`double_shell_area_share >= 0.5 || cavities >= 3`) is now **advisory** under the conservative default (`keep` protects
deliberate inner parts and records `generated_shell` in `clean`, `diagnose` caution, and `route.json`; only `drop`
removes them, eliminating K1's false positives on thin sheet-metal / multi-chamber props); (2) `make_lods.py
--inner-parts` accepts per-LOD comma lists (`keep,keep,drop,drop`) and `drop-from:N` (LOD `N` and higher drop), recorded
per LOD in `lods.json`, with the higher-LOD example shown first in `docs/guide/EVERYDAY.md`; (3) contradicting
`{"inner_parts": "keep", "keep_inner_parts": false}` in `clean` is now rejected with exit 2 (`CleanParams::check_json`);
(4) the 3-item Blender Mesh panel control (By target / Keep / Remove (aggressive)) is kept and verified in headless
Blender (`blender_k1v_inner_parts.py`); (5) `generated_consolidate*.json`'s `metaballs_00__gen` panic (`skin.rs`
`s_boxes` OOB, `len 13 index 13`) is resolved by FYM-C3bm (`fb1af378`) and regression-tested (`4/4` recipes exit 0).
Validation on 30 fresh pre-registered models vs `main` (`f00dab93`, 0 overlap with K1/R7/R7v/DG3, `k1v_eval.py`):
deliberate inner-part props (12): `clean` `>= 0.9` volume kept `0/12 -> 7/12` (`7/7` oriented nested solids), `route`
`>= 0.9` `2/12 -> 4/12` (mean volume share `0.2119 -> 0.4051`, no-candidate `2 -> 1`); `0/30` budget misses or
watertight regressions; `18/18` no-inner `clean` and `15/15` no-inner `route` byte-identical to `main`; `30/30`
`clean`+`drop` == `main`; `8/8` `drop` recipes and `15/15` other CLI invocations byte-identical; 2.00 M-face check
`2.17 s` (`clean`) and `3.85 s` (`route`); lamp LOD chain (`drop-from:3`) keeps bulb in `LOD1..2` and drops it in
`LOD3..4` (`-26.9%` `mean_vis` at `556` faces). See `docs/API.md` ("FYM-K1 additions").
