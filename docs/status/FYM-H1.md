<!-- status-fragment: id=FYM-H1; date=2026-12-15; title=FYM-H1 + FYM-H1v hole fills (Liepa 2003 refine / fair + slit zip): second-model validated, 4 defects fixed, default stays minimal -->
## FYM-H1 + FYM-H1v hole fills that are not slivers: opt-in `clean.t210` `fill` and a slit zip (main `72fdadd`, validated 2026-12-15)

Implementation by FYM-H1 / FYM-H1m (design `docs/design/HOLE_FILL_v01.md`, out dir `out/holefill_v01/`); independent
validation, fixes and held-out default evaluation by FYM-H1v (2026-12-15). Numbers below are tagged `(H1)` or
`(FYM-H1v)`.

- **Opt-in, default stays `minimal` (measured decision by FYM-H1v).** `clean.t210` param `fill` = `minimal` (default, bytes
  unchanged: 16/16 default invocations identical to main `(H1, FYM-H1v)`) | `refine` | `fair`. Refinement and fairing follow
  Liepa 2003 (sections 4 and 5; sigma = mean kept edge length, umbrella `U^2 = 0` solved by sparse Cholesky, fold + local-BVH
  pierce guard); the slit zip follows Borodin, Novotni and Klein 2002. Refine / fair run once after the last clean pass.
  Interpolated attributes (uv, colour) at interior fill vertices (`attrs/clean.rs` module doc and `WedgeAttrs::notes` updated by
  `FYM-H1v` so `"no interpolation"` is emitted only for `minimal`).
- **Second-model reproduction `(FYM-H1v)`:**
  - **(a) Synthetic holes (27 runs, all closed):** exact match to `(H1)`; `fair` puts the fill 3-7x closer to the removed
    surface (`sphere_s7_h1` mean dist `5.25e-2 / 5.26e-2 / 1.22e-2`, `torus_s7_h1` `1.35e-2 / 1.28e-2 / 3.18e-3`, `blob_s7_h1`
    `4.80e-2 / 4.78e-2 / 1.65e-2` for `minimal / refine / fair`; `(H1)` and `(FYM-H1v)` agree to 3 digits).
  - **(c) 4 closed models `clean` opened:** exact match `(H1, FYM-H1v)`: `refine` / `fair` closes `unirig-tripo-carrot` (2 slits
    zipped, `6 -> 0` boundary edges, `rc 3 -> 0`); `crane-chiba-city` `29 -> 10` open edges (4 slits zipped); `gso-squirrel` `6`
    and `obja-abandoned-washed-up-boat` `8` unchanged (`big_pierced`).
  - **(d) 1.31 M-face sphere, 200 holes:** `13.1 / 12.1 / 13.3 s`, `226 / 242 / 253 MB` RSS `(H1)`; `16.3 / 20.3 / 23.8 s`,
    `227 / 240 / 241 MB` RSS `(FYM-H1v)`, `fill_faces` `13,192 / 100,352 / 100,352`, mean dist `4.84e-4 / 4.50e-4 / 4.09e-4`,
    `303` open edges (11 `see_through`, identical across modes).
- **Defects found and fixed `(FYM-H1v)` (red-first unit tests + 8/8 mutants killed):**
  1. **D1 (P1 panic):** `clean` with `{"keep_closed": true, "fill": "fair"}` without `--attributes` panicked (`index out of
     bounds` on `ever_fill`, `rc=101`) whenever `restore_closing_regions` put dropped faces back (`crane-chiba-city`,
     `obja-abandoned-washed-up-boat`). Fixed in `clean.rs` (`ever_fill` resized/remapped whenever `track_src` is on); both models
     now finish closed watertight with `rc=0`.
  2. **D2 (P1 fairing self-intersection / thin-wall pierce):** unguarded `U^2 = 0` fairing pushed caps through thin opposite
     walls (`118` new intersecting pairs) and nested islands (`83` pairs). Added compacted local-BVH pierce/self-intersection
     revert guard (`fill::revert_piercing_patches`); 16-case (48-run) hostile suite now has `0` panics, `0` new
     self-intersections, and `100 %` SHA-256 determinism across `1 / 4 / 16` threads `(FYM-H1v)`.
  3. **D3 (P2 extreme `f32` coordinates `~2e20`):** `weld_grid` saturated `(x / w).round() as i64` to `i64::MAX` (collapsing the
     mesh to 0 faces) and `Bvh::ray_tri32` overflowed `det` in `f32`; fixed with `f64` cell keys + `f64` ray fallback (`1e20`
     cup now closes cleanly with `0` boundary edges).
  4. **D5 (P3 attribute note accuracy):** `attrs::clean::record_fill_notes_mode` and module docs now report harmonic
     interpolation when `fill` is `refine` / `fair` instead of `"no interpolation"`. (Also noted **D4**: H1's unapplied
     `default_fair_UNGATED.patch` left `skip_serializing_if = "is_minimal"` and `modules/clean.rs` `"minimal"`, which would
     break canonical fixed-point round-trip if applied verbatim.)
- **Default decision — NOT APPLIED `(FYM-H1v)`:** On a pre-registered 12-model held-out set disjoint from H1's (4 open scans,
  4 generated, 4 CAD / hard-surface; locked before running with the owner's `1.0 dB` DEFAULT RULE hard guard), `fair` wins
  curved organic scans (`stanford-bunny`: `quad mean_vis` `-21.0 %` / `-2.05 dB`, `quad_share` `+0.014`, `irregular` `-0.024`)
  and generated `arena-unilat3d-tshirt` (`quad mean_vis` `-10.4 %` / `-0.96 dB`, `quad_share` `+0.025`), **but fails the `1.0 dB`
  hard guard on CAD hard-surface and open-base cuts**: `bracketinches_h4` exact ground-truth fill distance `+27.7 %` (`+2.13 dB`),
  `quad_share` `-0.020`, `irregular` `+0.040`, `quad mean_vis` `+10.7 %`; `khr-boombox` `quad mean_vis` `+35.0 %` (`+2.61 dB`);
  `arena-unique3d-cat` `quad mean_vis` `+13.7 %` (`+1.12 dB`); and open-base scan cuts scored against open input
  (`ph-coast-rocks-01` `+6.78 / +7.26 dB`, `si-helen-keller-bust` `+1.97 dB`, `obja-diane-iv-louvre-museum` `+1.71 dB`). Testing
  the planar-boundary rule (`plan_loop <= 0.01 -> refine, else fair`) fixes horizontal scan slices (`si-helen-keller-bust`
  `quad mean_vis` `-10.2 %`) at the cost of reverting `21/21` synthetic sphere holes (`plan_loop = 0.002`, losing the 4.3-7.3x
  curved-surface gain) while still failing on CAD holes spanning 90-degree creases (`bracketinches_h4` `plan_loop = 0.075..0.101`,
  still `+27.7 %`; `khr-boombox` `+35.0 %`). `fill: "minimal"` remains the global `clean.t210` default; `fill: "fair"` remains
  opt-in for curved photogrammetry / organic workflows.
- **Negative result `(H1)`:** the quad regression after consolidation is NOT caused by sliver seal fills (harp edge CV
  `0.72 -> 0.33` with `refine`, quad share `0.74 -> 0.72`); see [`FYM-GM2`](FYM-GM2.md).
- **Doc-vs-code note `(H1, FYM-H1v)`:** `docs/PAPERS.md` row 28 says the code has an ear clip: it does not (every loop goes
  through `liepa_dp`); H1's hand-back counted 7 unit tests in `fill.rs` where 6 existed (`FYM-H1v` adds 2 more -> 8 in
  `fill.rs`).
