# scripts/structure: the function search (FYM-FS1, FYM-FS1b, FYM-FS6)

The function search looks for mathematical descriptions behind a shape: primitives, sweeps, deformed solids, tubes and
CSG programs. It draws each term it finds with its own topology at every level of detail. Whatever is left unexplained
is cooked with `fymesher decimate`, or with `fymesher voxel` when decimate cannot meet the budget. The curves, edges and
rims it finds are written to a guide file for the other arms.

The router runs it as one more arm, the family `structure`, after its leaf picks. It is OPT-IN (lead decision 2026-12-14): `scripts/router/route.py --families +structure` adds it; it is not in the default
pool. Measured with vs without it: v2 held-out cells 0 wins / 10 ties / 0 losses (FS1b), 16 held-out routes 0 / 16 / 0 with
byte-identical winners and +60 to +230 s per route (FS1bv). `--families -structure` is still accepted (a no-op). It obeys `--purpose` (it runs only when the purpose's
family list allows `structure`), and its passing never stops the router's widening.

## The command

```
python3 scripts/structure/run.py --in model.glb|obj --out DIR (--budget N | --min | --levels min,300,3000)
        [--engine terms|spike] [--fymesher BIN] [--decline-exit] [--copy-to cand.glb] [--probe] [--no-csg-hint]
        [--guard-min-silhouette] [--regions whole|partial]
```

**Levels and outputs**

- `--levels` searches ONE program and then draws it at each level. Each level writes `DIR/level_<b>.obj` and
  `DIR/guides_<b>.json`. The guides use guides.json version 1 (docs/API.md section 3), which
  `fymesher validate-guides` accepts.
- `--budget` and `--min` each give a single level.

**`DIR/program.json`** (schema `fymesher.structure_program/2`) records:

- the terms found: family, readable math, parameters and loss;
- the explained share of the visible exterior;
- per level:
  - `budget_reached`;
  - `watertight` (input closed, output boundary edges);
  - triangles per part (term components and residual);
  - the detail dropped (e.g. `bevel r=..: plain box`);
  - how far the terms were coarsened;
  - the components moved to the residual;
  - the residual recipe.

**Exit codes**

| Code | Meaning |
|---|---|
| 0 | ok |
| 2 | bad input or arguments |
| 3 | no mesh |
| 10 | declined (see below) |
| 124 | timeout |

A level is declined (exit 10, no mesh written) when either:

- the budget cannot be met, or
- the input was closed and the output would be open.

`--decline-exit` also declines when the explained visible share is under 5 %.

**Output guard (FYM-FS12, every engine, always on).** Before a run returns `ok`, every emitted level is measured
against the input (`fymesher bench-score` + `scripts/structure/output_guard.py`); the run declines (exit 10, with or
without `--decline-exit`; `status: declined`, the mesh kept as `guard_rejected_<level>.obj`) when a level has a mean
32-view silhouette IoU < 0.5 (not judged at `min` unless `--guard-min-silhouette`), a visible mean distance above
2.5 x the level's length unit, or missing input parts carrying > 5 % of the visible area. `program.json` `guard`
lists the measures and thresholds per level (docs/API.md, "FYM-FS12 additions").

Runs are deterministic: two runs give byte-identical files (tested).

**Engines**

- `--engine terms` (this README) needs numpy and scipy, plus trimesh for `.glb`, and the CLI. With manifold3d installed
  it also unions terms exactly and offers the spike's inverse-CSG program as a candidate.
- `--engine spike` runs the S2 spike pipeline.

## The term library

A term is one family plus its parameters.

**The contract.** Every family implements the contract in `terms/__init__.py`:

- `propose(region)`;
- `fit(candidate, region)`, scored by the ONE common loss;
- `emit(params, level)`, which returns a mesh and guides;
- `describe(params)`;
- `complexity(params)`.

**The common loss** is in units of the input edge length h. It is the sum of:

- the visible two-sided distance;
- 4 × (1 − silhouette IoU) over 3 views;
- 2 × the normal deviation.

It is union-aware: samples of a term that are buried inside another term do not count.

**The search** is a greedy minimum description length: loss + 0.05 × number of parameters. A set of terms is accepted for
a region only when its loss is ≤ 2.5 h; otherwise the region is cooked.

| Family | Module | Parameters | What it emits as the level coarsens |
|---|---|---|---|
| box (+ bevel r) | primitives.py | centre, axes, half extents, r | The bevel is dropped below the resolution, leaving a plain box |
| cylinder, cone | primitives.py | axis, radii, length | Side count from the chord error, a multiple of 4 (min 4) |
| sphere | primitives.py | centre, r | Fewer rings and sectors |
| revolve | sweeps.py | axis + MDL profile (lines + arcs) | Lines stay; arcs get fewer segments; points below the resolution are dropped (Douglas-Peucker); side count is a multiple of 4. At the coarsest level it becomes a cylinder, cone or prism. |
| extrusion | sweeps.py | plane, MDL closed profile, z range | Same profile rule; caps are ear-clipped |
| planar proxy | sweeps.py | plane + outline | For open sheets only: one polygon (min 4 corners) |
| deformed | fs3_families.py → FS3 deformed.py | rounded box or cylinder + taper / twist / bend | Bevel segments, side count and axial count follow the resolution (FS3's level rule) |
| horn | fs3_families.py → FS3 horn.py | B-spline spine + quadratic radius | Rings at the spine stations whose chord error is ≥ the resolution; side count is a multiple of 4 |
| csg_program | csg_program.py | the spike's whole inverse-CSG program | The spike's budget allocation (with manifold3d only) |

**FS3 families.** FS3's deformed and horn modules only fit parameters. Acceptance uses the one loss above, and an
emission that is not closed is refused, as is a bend that folds. FS3's `curves.py` and `repeat.py` are merged but NOT
registered:

- curves recovered 0 of 10 on noisy or voxel input (FS3 hand-back);
- repeat emits only the pattern, not the whole object.

## Levels

A level is a triangle budget b. Its resolution is the mean edge of b uniform triangles on the area. `min` is the
coarsest level, with resolution equal to the diagonal.

A term drops every detail that moves the surface by less than half the resolution.

## Budget and watertightness (hard)

**The budget is a hard guard**, not a target. Each level is drawn as follows:

1. Each component is replaced by its terms only as a whole, with ≤ 3 % of it unexplained. Its terms are joined by an
   exact union (manifold3d), or else as closed shells.
2. Components that are not fully explained are cooked whole, never cut. The cook is `decimate`, then
   `voxel --faces` if decimate stalls or opens the mesh.
3. If the result is over budget:
   - the terms are coarsened (resolution × 2^k, up to 8 steps);
   - then the lowest-value term components move to the residual.
4. If the result is still over budget, or the input was closed and the output is open, the level declines (exit 10).

Tests: `tests/test_run.py`:

- `test_budget_is_hard_never_over_budget_with_exit_0`;
- `..._comes_out_closed`;
- `test_a_term_never_cuts_an_open_ring_into_its_closed_component`.

## Guides

`guides_<b>.json` holds the terms' feature curves. Examples:

- box edges;
- cylinder rims;
- profile corners swept around or along a sweep;
- horn spine rings.

All are in version-1 format (strokes and loops).

## Fused scenes: `--split parts` (FYM-FS6, opt-in)

`run.py --levels 300,1500,6000 --split parts` treats the input as ONE fused scene (`scene_engine.py`,
`scene_split.py`); the default (`--split none`) is the engine above, unchanged.

1. **Split.** Small components (soup crumbs) are grouped by proximity. Every other component is cut into seeds at its
   concave creases (minima rule, Hoffman & Richards 1984), and facet neighbourhoods become proposal subsets.
2. **Search per seed.** `terms.search` with the CSG-aware loss (term surface buried in the input solid is free; the
   inside test is angle-weighted pseudo-normals plus a far-field winding number), cheap families first, FS3's
   expensive ones only when those decline, an exchange step, and FS4's template on seeds that still decline. A box
   whose bevel eats its smallest half extent is a blob and is declined.
3. **Ownership.** VSA assignment and one refit step: every face goes to the nearest accepted term within its noise
   allowance.
4. **Per level.** The terms are drawn at their area share of the budget. The rest (unexplained surface, soup, the
   template's open surface) becomes a closed residual solid (manifold3d level set), cooked by `fymesher voxel --faces`
   at its share. Everything is joined by an exact union (manifold3d) into ONE object, within 2 % of the budget. Term
   quads come back through the union by face id; the remaining triangles are paired.

Without manifold3d the level falls back to `fymesher voxel` of everything (stated in `program.json`).
`owner_scene/fs6_score.py` scores a run on the FS5 owner scene. The heavy scene test is opt-in (`-m scene`), and so is
the manifold3d unit test (`-m m3d`).

## Regions inside one component: `--regions partial` (FYM-FS13, opt-in)

`run.py --levels 500,2000,8000 --regions partial` (terms engine, not with `--split`): a component the search cannot
explain as a whole also gets primitive regions INSIDE it (`region_partial.py`: Efficient-RANSAC-style plane /
cylinder / cone / sphere proposals, accepted one by one at the existing 2.5 h line plus a systematic-error line).
The component is cooked as today; on the cooked mesh every accepted RULED region (plane, cylinder, cone) is redrawn
from its own boundary loops (no new vertex, so no gap and no T-junction); a piece that cannot be stitched is dropped
and the mesh stays as cooked there. The faces it frees go back to the cook (at most 3 cooks, hard budget kept).
`program.json` gets `regions_mode` and `regions_partial` (one row per proposal: term, parameters, shares, residual,
verdict) and per level `residual.partial` (per cook: the pieces redrawn or dropped, with the reason). Default
(`--regions whole`) output is byte-identical to before. Method, citations and limits:
docs/design/FUNCTION_SEARCH_FS13.md; measurements: docs/status/FYM-FS13.md.

## Limits (2026-12-14)

- **Regions:** a region is an edge-connected component (the largest 32, each ≥ 0.3 % of the visible area). A fused
  component is split into terms (box + boss, L, T-pipe), but only up to 3 terms per region.
- **Repetition:** repetition, instancing and symmetry are used by the spike engine only.
- **Speed:** about 30–95 s for 130–175k triangles on one core, depending on how many regions are searched.
- **FS3 families:** deformed and horn are expensive to fit (a least-squares fit on the SDF). They are proposed only for
  regions of 20 to 60k faces.
- **Contact sheets:** `scripts/structure/sheets.py` draws input | program coloured by term | function wire | other wire.
  It needs Pillow.
