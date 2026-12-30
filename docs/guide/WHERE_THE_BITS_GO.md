# Where the bits go: mesh, UVs or maps?

One question: you have a fixed size budget for an asset (what it takes in graphics memory). Do you spend it on more
triangles or on bigger textures? The rate-distortion study measured that on six public models. Every output (decimated,
re-baked, quad, height map, function search) was scored by how different it *looks* from the source (FLIP, 12 views x
3 lights, rendered in Blender) against its **total** size: triangles + UVs + all maps, the way a GPU stores them (BC7
and BC5 with the full mip chain). Lower error is better.

**The six models:** three textured props (a water bottle 4.5k faces, a lantern 5.4k, a boombox 6k; CC0), a dense
scan (a bust, 150k faces, with normal and occlusion maps), a CAD part (45k faces, no texture) and a generated mesh
(51k faces). Budgets: 64, 169, 446, 1,176, 3,104 and 8,192 KiB.

## The result in plain words

| your total budget | what wins | what to do |
|---|---|---|
| **446 KiB and up** | **keep the source UVs and maps**: decimate with keep-UV, keep the texture, pick its size to fit. Won on all six models | `fymesher run builtin:decimate ... --attributes`; shrink the textures (256 px at 446 KiB, 512 px at 3 MiB, 1,024 px at 8 MiB), not the mesh |
| ~170 KiB | still keep-UV on the props (4.5k faces + 128 px maps) | at that size the mesh is already 65 to 96 KiB: the textures are about 60 % of the bits |
| 64 KiB | **colours stored on the vertices, no texture** (the only arm that fits on the props, and on the bust) | decimate to about 4,000 faces and bake the colour into vertices |
| deep cuts (a prop cut to 1,000 faces) | **re-bake** (new UVs + a bake) wins, once: the lantern at 169 KiB (error 0.099 against 0.137) | the LOD chain does this automatically when keep-UV cannot reach the budget |
| 64 to 170 KiB on a **scan or generated mesh** | a **height map** on a coarse mesh wins by a little (bust at 169 KiB: 0.108 against 0.110; the generated mesh at 64 KiB) | try it only there. On props an 8-bit height map streaks at sharp steps |
| **CAD, no texture** | **maps never pay**: decimation alone reached error 0.0012 at 67 KiB; the best result with a baked normal map was 0.0123 or worse at any budget | do not bake a normal map for a plain CAD part |
| any size | **quads never won**; the function search declined on 5 of 6 models (it is for simple CAD shapes) | use them for editing, not for "looks the same per byte" |

How the bits split at the winner: on the props, maps take 57 to 65 % of the bits at 169 KiB and 93 to 99 % from
3 MiB. On the scan and generated meshes the map share is 19 to 65 %, and a mesh of 278 to 816 KiB wins. The mesh is
the cheaper part early; textures take over as the budget grows.

Re-baking costs you when keep-UV would have fit: +0.010 to +0.055 error at equal size on every model from 446 KiB up.
So re-bake only when keep-UV hits its floor ([KNOWN_PROBLEMS.md](KNOWN_PROBLEMS.md)).

## The second pass: a fairer reference, 16 models

The first pass compared every arm with the source rendered with the **same** UVs, which favours keep-UV. The second
pass (`docs/research/RATE_DISTORTION_v02.md`) re-scored 16 public models (10
with a map of some kind, 3 CAD, 3 clay or vertex-colour only) against a reference that **no arm shares a layout with**:
the source re-unwrapped once and re-baked at 4096 px.

- **Keep-UV still wins.** From 446 KiB up it wins 37 of 40 cells against the old reference and 33 of 40 against the
  fair one. Four of the lost cells are one model, the bust, and that reference turned out to be wrong for it (its
  floor was set by the baker's double-sided material and a 1024 px atlas, not by lost normal-map detail, which the
  bake keeps; see [WHAT_IS_OPT_IN_AND_WHY.md](WHAT_IS_OPT_IN_AND_WHY.md), `bake.py --double-sided`). Its lead over
  the best other arm shrinks in 35 of 36 valid cells, to as little as 0.001 FLIP.
- **The function search** emitted a mesh on 5 of the 16 models. It bought geometry on 2 (the modular pipes and a cord
  spool) and rendered quality on none.
- **The height map, measured as displaced geometry** (the base mesh is subdivided and moved by the baked map), helps the
  geometry on 10 of the 15 models measured and wins the lowest budget (64 KiB) on one of the three scans.
- **Can you predict the winner from a cheap signal?** Partly. Whether a model gets any map bits follows from whether
  its source has a colour map (5 of 6 budgets). How many map bits a textured model gets is not predictable from
  the cheap signals tried (0 of 6 budgets).

## How far to trust it (the stated bias)

- **Sixteen models, one scene, one metric.** It is descriptive, not a law. Input face count tracked the winner, colour
  energy and curvature did not.
- Missing: ETC1S / ASTC / BC6H (only UASTC KTX2 was measured), a perceptual learned metric, the 256 px texture size
  (dropped from the second pass to keep it under 8 hours), and a 16-bit height map.
- The study found two bugs in other tools. Both are fixed on `main` since ([KNOWN_PROBLEMS.md](KNOWN_PROBLEMS.md)):
  the function search emitting a wrong shape on the lantern, and `quad --budgets` giving one size for every LOD when
  the smallest budget came first. The bake script's alpha and double-sided choices also changed after it.

Where to look: the harness is `scripts/rd/`, the method and related work are in
`docs/research/RATE_DISTORTION_v01.md` and `_v02.md`. The curves and the `.blend` files are in the project's
untracked `out/rd_v01/` and `out/rd_v02/`.
