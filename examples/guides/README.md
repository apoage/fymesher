# examples/guides/

A guide file is JSON (`version: 1`) that tells the remesher what a human or a VLM would draw on the mesh. The schema is the
`Guides` struct in `crates/fymesher-core/src/guides.rs`, described in `docs/API.md` §3. Unknown keys are rejected, so a typo
fails loudly:

| key | meaning |
|---|---|
| `strokes[]` | polylines (>= 2 points): `kind` `flow` (edge flow follows it), `feature` (crease the mesh keeps), `seam` (UV seam suggestion); `closed`, `weight`, `source` human/vlm/auto |
| `loops[]` | closed polylines (>= 3 points): `keep` `exact` (must exist as an edge loop) or `soft` (field alignment only), `extra_loops` (parallel loops for bending), and since M4 rework-2 `keep_at_lod` and `priority` (which loop is released first when exact lines would starve a coarse LOD) |
| `density[]` | `sphere` (center, radius) or `box` (min, max) region with an edge-length `scale` (0.5 = twice as dense) and a `falloff` |
| `symmetry` | mirror plane `axis` x/y/z, `offset`, `tolerance` |
| `poles[]` | prescribed singularities, `valence` 3, 5 or 6+ (never 4) |
| `features` | `sharp_angle_deg` override and `force` (stroke ids forced to be features) |
| `meta` | free-form provenance |

Coordinates are in the mesh's own units and frame. What consumes what (`docs/API.md` §3): the plain `remesh` path uses
`density`, `features` and feature-kind strokes; `fymesher quad --guides` (route A, M4) also uses strokes, loops, poles and symmetry.

## The files

| file | what | status as recorded in the repo |
|---|---|---|
| `barrel_v01.json` | hand-written schema example (3 strokes, 2 loops, 2 density regions, symmetry, 1 pole), z-up, radius 0.3, height 1 | the example `docs/API.md` §3 and `README.md` point to; not a measured gate file |
| `barrel_hoops_v02.json` | M4 gate guides for the project’s `oil_barrel` (2 exact hoop loops, 5 strokes) with symmetry plane z = 0; y-up, hoops at y -0.152 / +0.145, r 0.350 | first of the v02..v05 lineage |
| `barrel_hoops_nosym_v02.json` | same without the `symmetry` block (its `meta.note` says so) | idem |
| `barrel_hoops_v03.json`, `..._nosym_v03.json` | v03: hoops `keep_at_lod` 1 (released at LOD2), priority hoop_low 1 > hoop_high 0 | measured worse (L2 Hausdorff 82.1 / 44.6 mm nosym / sym) than v05, `docs/STATUS.md` §M4-R2.1 |
| `barrel_hoops_v04.json`, `..._nosym_v04.json` | v04: no `keep_at_lod`, priority hoop_high 1 > hoop_low 0 | measured worse (108.0 / 105.1 mm), same section |
| `barrel_hoops_v05.json`, `..._nosym_v05.json` | v05: priority hoop_low 1 > hoop_high 0, lock-share rule releases hoop_high on a starved LOD | **the gate file** of M4 rework-2 (66.2 / 37.0 mm at L2, same section, §M4-R2.2) and the `guides` entry of the M6 bench spec |
| `shambler_v01.json` | M4 gate guides for the project’s shambler (6 strokes, 6 loops: neck, waist, elbows, knees with 2 extra loops), mirror plane x = 0 | replaced by v02 in gate v03+ (`docs/STATUS.md` §M4-R1.1) |
| `shambler_v02.json` | same lines, flow strokes re-made from ray hits on the cleaned mesh (mean turn 3.1-5.6 deg vs 33-80 deg in v01) | `docs/STATUS.md` §M4-R1.1 MUST-4; the shambler guides of the gate |

Only what STATUS records is stated here: v02 is the base the `_nosym_` files' `meta.note` says they copy, and
v03 -> v05 are the "rework-2 item 1" variants; the repo does not say in one place which of v02..v04 are "retired", only
that v05 is the gate file and v03/v04 measured worse. All guided results for the barrel and shambler **failed** the M4 gate
line on most rows, and the project is parked for game props (`docs/STATUS.md`, top).

The barrel_hoops and shambler files describe the project’s meshes (`meta.asset`), which are not in this repo; their coordinates mean
nothing on another mesh. `barrel_v01.json` happens to match a plain cylinder of radius 0.3 and height 1.

## Commands (run 2026-12-04, exit 0)

Schema and validation, works for every file with no mesh:

```bash
for g in examples/guides/*.json; do target/release/fymesher validate-guides $g || echo FAIL $g; done
```

prints 11 JSON objects, each ending `"valid": true`; e.g. `barrel_hoops_v05.json`: `loops: 2, strokes: 5, poles: 0,
density: 0, symmetry: true`; `shambler_v02.json`: `loops: 6, strokes: 6, symmetry: true`. Bad files exit `2`:

```text
$ echo '{"version":1,"loops":[{"id":"l","points":[[0,0,0],[1,0,0]]}]}' > bad.json; target/release/fymesher validate-guides bad.json
{"error":"guides file 'bad.json': invalid input: loop l has < 3 points"}       (exit 2)
$ echo '{"version":1,"strokess":[]}' > typo.json; target/release/fymesher validate-guides typo.json
{"error":"guides file 'typo.json': json: unknown field `strokess`, expected one of `version`, `strokes`, `loops`, ...}   (exit 2)
```

Running with a guide on a mesh. No barrel mesh is in the repo, so `make_cylinder.py` (stdlib, 39 lines) writes a stand-in
closed cylinder that fits `barrel_v01.json`:

```bash
mkdir -p out
python3 examples/guides/make_cylinder.py out/cyl.obj          # out/cyl.obj: 1202 vertices, 2400 triangles
target/release/fymesher remesh out/cyl.obj -o out/cyl_guided.obj --target-faces 600 --guides examples/guides/barrel_v01.json
```

Exit `0`; `topology.faces` 620, `closed_manifold: true`, `distance_to_input.hausdorff` 0.0332 (the same call without
`--guides` gives 598 faces and Hausdorff 0.0075; the guided run is coarser at the bottom: the `d_bottom` box of
`barrel_v01.json` has `scale` 2.0, which raises the Hausdorff to 0.0332, while the `d_tap` sphere refines elsewhere, hence 620 faces). Plain `remesh` reads only `density`, `features` and feature-kind strokes from the guides, so this shows the
`density` regions at work, not the loops or the other strokes. Loops, strokes, poles and symmetry need the quad
pipeline: `fymesher quad <mesh> -o <dir> --budgets a,b,c --guides g.json` followed by
`fymesher guide-check` (`docs/API.md` §2). Those were not run here (no suitable mesh in the repo; M4 ran them on the project’s cleaned props, `docs/STATUS.md` §M4).
