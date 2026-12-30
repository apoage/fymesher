# FS10: CAD-like shapes as analytic patches bounded by feature curves (v01, 2026-12-14)

Lane FYM-FS10. Decision 2026-12-14: use Fandisk to test function search because its curves and edges are distinct.
FS7 found that a single host primitive minus cuts does not fit real CAD parts (0 of 6). This family reads a
part the way CAD stores it: a boundary representation (B-rep) of surface patches, the curves between them and the
corners where curves meet; the mesh at every level is drawn from that description, so edge loops follow the curves.

Code: `scripts/structure/terms/patches.py` (family `brep_patches`), bench `scripts/structure/patch_bench/`, tests
`scripts/structure/tests/test_patches.py`. Interface: docs/API.md "FYM-FS10 additions".

## 1. Method (published sources; simplifications stated)

| step | what | source |
|---|---|---|
| feature edges | dihedral > 35 deg strong; > 15 deg kept only where it continues a chain (turn < 35 deg) | hysteresis linking: Canny 1986; on meshes Hubeli & Gross 2001 |
| open creases | inside a fitted patch: dihedral above the patch surface's own prediction by > 8 deg (seeds) / > 3 deg (linked), chains >= 4 edges: a crease that fades out ends on the face as an OPEN curve | same hysteresis on the fit residual; Hildebrandt, Polthier & Wardetzky 2005 not implemented |
| regions | faces connected across non-feature edges | - |
| surface per region | simplest that passes (p90 distance <= max(0.25 % diag, 0.25 h), p90 normal <= 12 deg): plane, sphere, cylinder, cone, torus | least squares as in Lukacs, Martin & Marshall 1998 (Faithful least-squares fitting of spheres, cylinders, cones and tori, doi 10.1007/BFb0055697) |
| split a region | primitive extraction, best Schnabel score (area of the connected inlier set, eps + alpha) first, repeated | Schnabel, Wahl & Klein 2007; SIMPLIFIED: candidates from local fits at 24 farthest-point seeds, every type grown, not random minimal sets |
| general extrusion | a profile spline swept along a direction (developable ruled surface), used when a region needs > 3 primitives | profile = Dierckx smoothing spline through the EMST-ordered projection |
| free-form | left-over region; harmonic disc map (Tutte / Floater 1997) for meshing | B-spline / ruled patches NOT built |
| constraints | near-parallel planes / axes (2 deg) share a direction, coaxial cylinders / cones / tori share the axis line, radii within 1 % made equal | the simple constraints of GlobFit, Li et al. 2011 |
| curves | chains of input edges between two patches, split at corners (>= 3 patches, chain ends, sharp turns > 40 deg); line, arc / circle, else cubic B-spline (scipy splprep) | - |
| corners | input vertex; exact intersection where >= 3 planes meet; corners within 0.1 h merged, coincident curves merged | - |

**Emission at a level** (triangle budget b; spacing s from b on the input area; a quad counts 2 triangles):

1. Level rule: a cylinder / cone bounded only by circles of radius < 0.5 s (a small hole or boss) is dropped; the patch
   across each circle fills; a patch left without curves (a hole bottom, a boss top) goes too.
2. Curves are sampled FIRST and shared by both neighbouring patches (one vertex id): line by length, arc / circle with a
   side count that is a multiple of 4 over the full circle (chord error <= s / 2), spline by length and turn.
3. Each patch is meshed in conformal coordinates: plane = the plane; cylinder, cone, sphere, torus = (theta, psi)
   Mercator-type coordinates of the surface of revolution (periodic in theta when the patch wraps); extrusion =
   (profile arc length, height); free-form = the harmonic disc map. Interior points: a square grid of step s (cylinders
   and cones: strips along the axis with the rims' side count); free-form: a Poisson-disc subset of the input vertices.
4. Delaunay (Qhull); a missing curve segment is split at its parameter midpoint ON THE CURVE, so both neighbours get the
   split (conforming Delaunay, Ruppert 1995 style); inside = the side of the oriented curves.
5. Triangles paired to quads by a GREEDY matching (`pair_quads` in scripts/structure/terms/patches.py): candidate pairs
   across non-curve edges inside one patch (corner-angle deviation from 90 deg < 60 deg, normals within ~37 deg),
   taken best first; a triangle whose partners are taken stays a triangle. Never across a curve, so curves stay edge
   loops. This is NOT Blossom-Quad (J.-F. Remacle, J. Lambrechts, B. Seny, E. Marchandise, A. Johnen, C. Geuzaine,
   "Blossom-Quad: a non-uniform quadrilateral mesh generator using a minimum-cost perfect-matching algorithm", Int. J.
   Numer. Meth. Engng 89(9):1102-1119, 2012, doi 10.1002/nme.3279), which pairs ALL triangles by a minimum-cost perfect
   matching (Edmonds' blossom algorithm); the greedy pass only plays the same role, without the perfect-matching
   guarantee or the optimum (FYM-F1 correction of the v01 text, which called it "a simplification of Blossom-Quad").
6. Assembly repair (combinatorial): a sliver both neighbours drew is removed from both, a 3-edge hole neither drew is
   closed, a flat triangle on a nearly straight curve is removed by splitting its neighbour (T-junction removal).
7. The budget is a hard guard: the spacing is searched (<= 10 tries) for the largest mesh with triangles <= b.

## 2. What the family does not do (v01)

- B-spline / ruled free-form patches: free-form regions keep a harmonic-map mesh (no analytic surface).
- Non-manifold inputs: declined (a B-rep needs a 2-manifold).
- Smooth (tangent) boundaries are found from the face labels (staircase), then fitted as curves; the exact intersection
  curve of the two analytic surfaces is not computed.
- The search engine (`terms.search`) prices terms by parameter count; a B-rep of 20-50 patches costs 5-10 h of MDL price
  and is never chosen there. The family is reachable through `patch_bench/run_patches.py` and by opt-in proposal
  (`FYMESHER_PATCHES=1` or `region.hints["patches"]`). The engine change it needs is in the FS10 hand-back.

## 3. Measured (2026-12-15; `patch_bench/run_all.py` + `measure.py` + `summarize.py`; levels 300 / 1500 / 6000)

tri = triangles (quad = 2); iou = `bench-score` `sil_iou_mean`; eoc = length share of the detected feature curves
covered by mesh edges (FYM-G1q counter). quad = `fymesher quad` greedy; flow = `--params {"integer_solver":"flow"}`;
decimate = `fymesher decimate --target-faces` = our triangle count.

| model | description | ours tri / closed / iou / eoc | quad tri / iou / eoc | flow tri / iou / eoc | decimate iou / eoc |
|---|---|---|---|---|---|
| fandisk | 18 patches (8 plane, 4 sphere, 4 cyl, 1 cone, 1 extrusion), 59 curves, 5 open creases | 296/1460/5816, closed all, 0.993/0.996/0.996, 0.99/1/1 | 280/276/280, 0.94/0.94/0.97, 0.39/0.47/0.56 | 298, 0.98, 0.67-0.73 | 0.998-1.0, 0.96/0.98/0.88 |
| f360-49896 | 6 plane + 41 cyl, 94 curves | 284/1396/5998, closed all, 0.992/0.997/0.999, 0.27/0.86/0.99 | 320/406/406, 0.70/0.84/0.86, <= 0.06 | 300, 0.85-0.91, 0.08-0.17 | 0.99-1.0, 0.65-1 |
| f360-50784 | 30 plane + 15 cyl (15 pins), 30 circles | 300/1440/5640, closed all, 0.873/0.970/0.986, 1/1/1 | 180, 0.86, 1 | 300, 0.69-0.73, 0.12-0.18 | 0.96-1.0, 1 |
| t10k-counter-part | 44 plane + 40 sphere + 3 cyl, 246 curves | 300: not reachable; 1432/5618 closed, 0.988/0.989, 1/1 | 128, 0.64-0.78, 0.02 | 300, 0.87-0.88, 0.09-0.10 | input is 1094 tris |
| t10k-coverslip-holder | 437 plane + 13 sphere + 1 cyl | 300, 1500: not reachable; 5746 closed, 0.990, 1 | 344-416, 0.87-0.89, 0.05-0.08 | 228, 0.75-0.83, 0.02-0.03 | 1.0, 0.96 |
| t10k-cord-spool | 66 plane + 3 sphere + 1 cyl | 300: not reachable; 1454/1649 NOT closed, 0.983/0.991 | 246, 0.68-0.75 | 294, 0.86-0.89 | 1.0 |

Declined (the family answers "not mine"): rocker-arm (free-form share 0.83), t10k-violin-bracket (0.73), f360-45907
(53 non-manifold input edges), abc-00000050 (2 non-manifold edges), and all 4 organic negatives: stanford-bunny (0.999),
crane-spot (0.73), crane-blub (0.515), arena-triposg-fox (describe > 600 s cap). The bunny's forced emission scores
iou 0.004-0.014: the decline is needed, not cosmetic.

Findings: on CAD parts that the family accepts, ours keeps the silhouette within 0.2-2.8 % of decimate at the same
triangle count at >= 1500 (8 % behind on the 15-pin f360-50784 at 300: 0.873 vs 0.956), while being 68-99 % quads with edges on 86-100 % of the feature-curve length at >= 1500; `fymesher quad`
stops at about 100-400 triangles whatever the budget on these inputs. The coarse level is the weak point: parts with
many small features cannot reach 300 (v01 only removes holes below 0.5 s, no further B-rep simplification).

Guides (`guides_from`, 59 strokes on fandisk, `validate-guides` valid): `fymesher quad --guides` raises eoc from
0.39/0.47/0.56 to 0.82/0.85/0.85 (but exit 3 at 1500: 1 non-manifold edge); flow + guides 0.85 at all three, closed.
