# FS7: subtractive terms in the function search (the `cut` family), v01

Lane FYM-FS7, 2026-12-14. Code: `scripts/structure/terms/subtractive.py`; tests:
`scripts/structure/tests/test_terms_subtractive.py`; evidence drivers: `scripts/structure/subtractive_bench/`;
evidence data (not tracked): `out/functerms_v02/`.

## What it adds

A term family `cut` on the FS1 term interface: **a host term minus negative primitives**. The host is one of the
families already registered (box, cylinder, extrusion). The negative primitives are:

| Kind | Primitive | Parameters | Level rule |
|---|---|---|---|
| hole (through / blind) | cylinder | axis point, axis, r, t-range | dropped when r < CHORD_FRAC x resolution; side count from the chord error, a multiple of 4 (min 4) |
| counterbore | two coaxial cylinders | r, bore r, bore depth, t-range | the step is dropped when r_bore - r < tolerance (the plain hole that moves the least wall is kept) |
| pocket / slot | box | centre, in-plane frame, half sizes, depth | dropped when min(half size, depth) < tolerance |
| dimple | sphere | centre, r | dropped when its depth < tolerance |
| chamfer cut / V-groove | wedge (1 or 2 half-spaces) | plane normals + offsets | dropped when its depth < tolerance |

No engine change was needed: "this term removes volume from its parent" is expressed inside the term (the parent is
part of the term's parameters, its emission is the host with the cuts applied). Registration: one line,
`scripts/structure/terms/__init__.py` `FAMILY_MODULES` (+ `"terms.subtractive"`).

## Method (published methods; nothing invented)

1. **Host**: the cheap host families fitted to the region. Box extents from the dominant face plane per side (the FS1b
   mode box), cylinder radius from outward-facing side samples (a tube's bore does not pull the radius in).
2. **Concave regions**: input faces farther than 2 h from the host surface, split into connected components; each
   component is one cut candidate.
3. **Primitive detection per component**: the scoring of Schnabel, Wahl & Klein 2007, *Efficient RANSAC for
   point-cloud shape detection* (Computer Graphics Forum 26(2)): least-squares candidate primitives (Kasa circle and
   sphere fits, concentric circles, a rectangle from the 4-fold normal orientation, plane fits), each scored by its
   inlier share (distance <= max(1.5 h, 4 % of the feature size) AND normal deviation < 30 deg); the best share wins
   (ties: fewer parameters); a component needs >= 75 % inliers. Deterministic variant: the candidates come from the
   component itself, not from random minimal sets. The inlier normal test runs on 1-ring filtered face normals.
4. **Boolean sign from the normal orientation**: the input surface of a cut is the INSIDE of the negative primitive,
   so its normals point INTO the primitive's solid (`_sign_ok`, one test for every kind; >= 80 % of the inliers). A
   boss has the same primitive with the opposite normals: refused. Wedges: two planes must form a concave dihedral;
   one plane (a chamfer) must face away from the host's centre. This is the sign rule of the classical
   primitive-to-CSG reconstruction route (the inverse-CSG line of work, e.g. Du et al. 2018 *InverseCSG*, assigns
   the boolean of a detected primitive from its surface orientation in the same way).
5. **Acceptance**: the ONE common loss (`terms.common_loss`) of host-minus-cuts on the visible surface, compared by the
   engine's MDL (loss + 0.05 x parameters) with every other family. Complexity counts identical cuts once when they
   form a regular grid or an evenly spaced ring (a CAD linear / circular pattern feature: 4 parameters for the
   positions of the whole group).
6. **Emission**: exact difference with manifold3d (Apache-2.0, optional) when installed; without it the cut walls and
   rim loops are stitched into the host's planar cap (prism hosts, cuts along the prism axis; box hosts with wedges
   along one box axis): cap polygon with holes by hole bridging + ear clipping (Eberly 2002, *Triangulation by ear
   clipping*), consistent winding, area check. Closed by construction; an unsupported configuration without
   manifold3d draws the host alone and says so in `dropped` (never an open mesh). Rim loops are exact guide loops.

## Results (out/functerms_v02/; numbers from the commands in the FS7 hand-back)

See `out/functerms_v02/table.md` for the per-shape table. Summary:

- 20 GT shapes (plates with 1 / 4 / 9 holes, blind holes, pockets incl. a rotated one, slots, counterbores, dimples,
  L bracket with holes on two axes, flange, tubes, chamfers, V-groove, cross holes) x clean / 0.2 % noise / voxel:
  search without visibility weights: 60 / 60 recovered (family, count, every parameter within 3 %);
  with the engine's visibility weights (`fymesher visibility`, as run.py does): 53 / 60 (plate_blind4 x 3,
  lbracket_h x 3 and counterbore2-noise lose on MDL: e.g. plate_blind4 clean: box 0.352 h + 9 parameters = 0.802 h,
  box minus 4 blind holes 0.134 h + 15 parameters = 0.884 h).
- Level ladder (`run.py --levels min,300,3000 --no-csg-hint`): 60 / 60 runs watertight at every level, triangles and
  error monotone.
- Negatives: 6 organic scans + 4 convex solids: 0 accepted cuts.
- Public CAD models with holes (quadwild300 bracketinches / hub / lowercontrolarm, rocker-arm, f360-49896,
  abc-00000050) at 300 / 1000 / 3000: no cut accepted. Cut terms are proposed on hub, control arm and rocker arm but
  only inside rejected region programs (losses 10-14 h): one host does not fit a real part. The structure output is
  then the decimated residual, equal to `fymesher decimate`; all three (structure, decimate, router) keep the input's
  holes at these budgets.

## Limits

- One host per region: a real part (bracket, hub, control arm) is not one box / cylinder / extrusion, so no cut is
  accepted there. Needs a host that is itself a program of terms (an engine change; see the hand-back).
- The stitch path (no manifold3d) draws prism hosts with cuts along one axis only; holes on two axes need manifold3d.
- MDL price: small or partly hidden cuts (blind holes under visibility weights) do not pay 0.05 h per parameter.
