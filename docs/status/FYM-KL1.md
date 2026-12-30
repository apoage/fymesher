<!-- status-fragment: id=FYM-KL1; date=2026-12-16; title=make_lods --route aggressive for generated props; a missed budget exits 3 (BEFORE REVIEW) -->
## FYM-KL1: `make_lods.py --route aggressive` for generated props; a missed budget exits 3 (BEFORE REVIEW)

**What was built.** `scripts/lod/aggressive.py` and `make_lods.py --route aggressive [--inner-parts drop] [--functions PY]`:
geometry only, the input's UVs dropped on purpose. Once per input `fymesher diagnose` + `fymesher clean --params
'{"close":"outer"}'` (weld by position at load, hidden layers and buried parts dropped, closing rounds, one closed outer
skin; if that clean opens a closed input, the plain clean, else the closed input); per LOD the first watertight attempt
within 2 % of (a) `decimate`, (b) the S1c handle-closed working copy (`fymesher quad --params '{"close":{"mode":
"always"}}'`'s `work_v01.glb`, once per input) + `decimate`, (c) `voxel --faces N`; then `fymesher uv` and
`scripts/bake/bake.py --unwrap none` from the original with a cage measured on double-walled sources. **Every route of
`make_lods.py` now exits 3 when a LOD misses its budget by more than 2 %** (it exited 0; files still written,
`lods.json` `all_reached`). Python only, CLI `fymesher-0e9a1907` (no crate change). Harness
`scripts/lod/study/kl1_study.py` (arms / render with the FYM-RD1 renderer, 12 views x 3 light rigs / score / table).

**Why the two real generated game props missed before** (3.5 M and 2.4 M faces): keep-UV stops at its UV layout floor
(23,238 / 25,456 charts: 50,329-face floor on prop A); the bake candidate's plain decimation ran on the raw double shell
(77 % / 83 % of the area double-walled, 40 % / 47 % of the faces hidden, 190 / 9 inside-out shells) and stalled at
15,697 / 5,243 faces. Welding was not the gap: the CLI loader already welds by position (15 % / 27 % of the glTF
vertices); extra welding at 1e-6 / 1e-5 of the diagonal merges almost nothing. After the clean, the closed skin still
carries hundreds of tunnels (prop B: euler -2,071) that floor a topology-keeping decimation at 5,576 faces; the S1c
closing removes them (euler 0, one component).

**Measured (pre-registered pass line: budget within 2 %, max ray miss < 2 %, watertight, lit PSNR no more than 1 dB
below `--route bake` where bake reaches the budget).**

(a) Two real generated game props (tex 2048; PSNR = lit, 12 views x 3 rigs vs the original):

| prop / LOD | aggressive: faces, comps, watertight, max ray miss %, PSNR dB | `--route bake` today | voxel ladder + uv + bake | others |
|---|---|---|---|---|
| A / 12000 | 12,000, 1, yes, 17.6, **22.51** | (the game's run: 15,697, missed) | 12,000, 30 comps, 0.28, 22.36 | owner's hand mesh 13,256 faces, not watertight: 21.71; today's keep-UV 74,596: 22.09 |
| A / 3200 | 3,200, 2, yes, 6.6, **18.27** | - | 3,814 (missed), 8.3, 15.34 | |
| A / 1600 | 1,600, 1, yes, 18.4, **19.03** | - | 3,814 (missed), 15.34 | |
| A / 500 | 500, 1, yes, 22.3, **15.89** | - | 3,814 (missed), 15.34 | |
| B / 3200 | 3,200, 1, yes, 13.5, **22.42** | 5,243 (missed), 368 comps, open, 17.20 | 3,200, 90 comps, 1.27, 17.51 | today's keep-UV 99,720: 25.57 |
| B / 1600 | 1,600, 1, yes, 12.8, **20.37** | 5,243 (missed), 17.20 | 1,600, 90 comps, 1.77, 16.53 | |
| B / 500 | 500, 1, yes, 11.2, **17.73** | 5,243 (missed), 17.20 | 734 (missed), 3.31, 15.16 | |

Wall / peak RSS of the whole chain: A 1,734 s / 4.7 GB (clean 710 s, closing 508 s), B 751 s / 3.6 GB; today's
`--route bake` on B 2,233 s (router 660-680 s per LOD, then the fallback decimate) and exit 3. **The aggressive route
reaches every budget, is watertight and has the best rendered error of every arm at equal triangles (A at 12,000 beats
the owner's hand result), but FAILS the 2 % missed-texel line on both props (6.6 - 22.3 %).** Cause measured in
Blender (prop B LOD1): bake rays along the low's normals miss on 14.5 % of its area even against the clean skin it was
made from, while the nearest source point is 0.014 away (0.5 % d); the missed faces sit at 60-80 deg to the nearest
source normal: low faces that bridge gaps between parts (the closing and the decimation span them), so the ray passes
through empty space. A larger cage helps slowly (ray miss on the face centres 15.1 / 8.6 / 5.7 / 4.5 % at 1.5 / 3.7 /
7.4 / 15 % d). The voxel ladder keeps the miss low but fragments the props (30 / 90 components), misses the small
budgets and loses about 5 dB on prop B.

(b) 9 public generated textured models (every arena / unirig model of the bench with a base-colour texture; 12 were
asked, 9 exist) x 6000 / 2400 / 900, tex 1024: aggressive 27/27 budget reached, 27/27 watertight, 13/27 pass (fails:
ray miss 10, PSNR vs bake 10); `--route bake` 20/27 pass (watertight 7, budget 2, ray miss 2); voxel 5/27. Aggressive
vs bake: 5 W / 12 T / 10 L (1 dB band), mean -0.71 dB. Aggressive wins clearly on `arena-trellis2-baseball-hat`
(+6.6 / +9.5 / +1.4 dB, ray miss 27-36 %) and `arena-unilat3d-tshirt` 6000 (+2.8 dB); loses on `arena-trellis2-bowl`
(-6.2 / -4.4 / -11.0 dB, ray miss 16.8 %: the clean skin is ONE genus-0 closed component, i.e. the closing most likely capped the bowl's opening; not checked by eye) and at 900 on thin cloth.

(c) 8 deliberate multi-part public props (khr-*) x 2400 / 900: aggressive 16/16 reached and watertight, 5/16 pass,
0 W / 5 T / 11 L vs bake (mean -5.3 dB; bake is never watertight here). What the route destroys: inner and separate
parts are merged or dropped by design (components 14 -> 7, 14 -> 3, 49 -> 1, 72 -> 13); on 3 props it drops VISIBLE
parts: `khr-traffic-cone` (silhouette IoU 0.06, -13.4 dB: the clean keeps a part whose bbox diagonal is 1.82 of the
input's 3.39), `khr-toy-car` (0.15, -3 dB; clean skin bbox diagonal 0.044 of the input's 0.108), `khr-lantern` (0.52, -16 dB). The route is for generated props, not for
authored multi-part assets.

Function search (`--functions`, terms engine + `+brep_patches`) on the real props: **7 of 7 LODs declined** (exit 10,
explained visible share 0.000 < 0.05, no region accepted; 175-584 s each): it emits nothing on these props, so it never
competed. Viewing file + contact sheet: the lane's `out/` view directory (not tracked): on prop A the handle closing
webs the hanging parts together at 1,600 and 500 faces (those bridging faces are the ray-miss faces); the 3,200 LOD
(plain decimation) does not. Tables: the same `out/` directory, `tables/`.
