# Patent check: stroke-to-layout (Takayama et al. 2013), FYMESHER-M4

M4, 2026-12-03. **Not legal advice.** This preliminary search informs the maintainer's decision about external
distribution of fymesher (docs/ROADMAP.md §M4; FYM-Q5 below).

## What was searched, and how
- Web search (2026-12-03): "Takayama Panozzo Sorkine Sketch-based generation and editing of quad meshes patent", and
  "patent quad mesh generation from user sketched strokes patch layout ETH Zurich Sorkine-Hornung".
- The Google Patents record was fetched and read: <https://patents.google.com/patent/US9349216B2/en> (local copy
  outside the repo). Also listed:
  <https://patents.justia.com/patent/9349216>, the USPTO PDF <https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/9349216>.
- **Not done:** an EPO Espacenet / national-register family search, a freedom-to-operate opinion, and a search for other
  patents on stroke-guided or field-guided quad remeshing (e.g. the follow-up works below).

## The patent
- **US 9,349,216 B2**, "Sketch-based generation and editing of quad meshes". Inventors Kenshi Takayama, Daniele Panozzo,
  Alexander Sorkine-Hornung, Olga Sorkine-Hornung. Applicants ETH Zurich and Disney Enterprises; assigned to Disney
  Enterprises, Inc. Application US14/044,114 filed 2013-10-02 (provisional 61/840,572 of 2013-06-28); published as
  US 2015/0002510 A1; granted 2016-05-24.
- **Status on Google Patents (read 2026-12-03): Active, adjusted expiration 2034-07-12.**
- **Territory:** the Google Patents page lists only US members of the family (the US application and grant). The EP / CN /
  WO numbers on the page are citing or cited documents, not family members. No European or Czech counterpart was found
  in this pass (not verified in Espacenet).
- **Independent claim 1 (method), as read:** sample points and segments of a curve on the surface of a 3D model; store
  them as vertices and half-edges of a *curve network*; connect half-edges into *halfchains* between corners / open
  endpoints; when three or more consecutive halfchains form a loop with at least three corners, *generate a patch for the
  enclosed space*, represented as a quad mesh. Dependent claims add: corner flags at curve intersections, the patch
  created from a stroke with a brush width (claim 4), snapping a new patch to an existing patch (claim 5), candidate
  patches offered while the mouse moves (claim 6), corner deletion / insertion, T-junction conversion by drag, moving the
  curve onto a surface feature (claim 10). Claims 11-30 repeat these as program product and system claims.

## How fymesher M4 relates (my reading, not a legal conclusion)
- **What fymesher M4 does:** guide strokes and loops are (a) soft or hard *directions of a cross field* (field.rs), (b)
  edge paths on the working copy that the Instant-Meshes-style lattice snaps to (route A, BSD-3 lineage), and (c)
  *imprinted* afterwards: the existing nearest edge path of the extracted quad mesh is moved onto the guide line and kept
  through the LOD chain (quad/guided.rs). The Blender add-on draws strokes on the surface with snapping and picks existing
  edge loops.
- **What it does not do:** it builds no curve network of user curves with halfchains, does not detect loops of
  halfchains with corners, and does not generate a quad patch per enclosed curve loop. No patch is created from a stroke
  with a brush width, and there is no patch snapping, candidate-patch preview, corner editing or T-junction conversion.
- **Closest risk:** route B (`crates/fymesher-quadwild`, GPL, parked at game budgets) builds a *patch layout* from traced
  field lines and feature curves and fills each patch with a quad grid. If user strokes were ever fed into route B as
  patch boundaries (not built in M4), that pipeline would come much closer to claim 1 (curves on the surface -> loops of
  curve segments with corners -> a quad patch per loop). Route A's field + lattice approach is a different mechanism.
- Prior art the patent cites or that predates it (not analysed here): Bommes et al. 2009 (mixed-integer quadrangulation
  with user strokes as field constraints), Ray et al. 2006, Instant Meshes 2015 (after it, with its own stroke tool).
  Follow-ups to watch: Takayama, Panozzo, Sorkine-Hornung 2014 (pattern-based quadrangulation), Marcias et al. 2015 (data-driven
  quadrangulation from sketched strokes).

## FYM-Q5 (maintainer)
**FYM-Q5:** US 9,349,216 (Disney / ETH Zurich, stroke-sketched quad patches) is active in the US until 2034-07-12. fymesher
M4 uses strokes as field constraints + an imprint into a lattice extraction, not the patented curve-network -> patch
method (my reading, not legal advice). How do we treat it?
- (a) Our own use only for now (the project’s offline asset tool, in the EU, no US distribution): no action; re-check before any
  public release. Cheapest; the patent is US-only as far as this pass found.
- (b) Before publishing fymesher (or the add-on) anywhere: a proper freedom-to-operate check (Espacenet family, claim
  chart against route A and route B) by someone qualified. Costs money or time.
- (c) Rule out stroke-driven patch layouts in route B for good (keep strokes as field constraints only). Free; keeps the
  design away from claim 1.
- **Recommendation:** (a) + (c) now, (b) only if fymesher is ever published or sold outside our own use.

Sources: [Google Patents US9349216B2](https://patents.google.com/patent/US9349216), [Justia 9349216](https://patents.justia.com/patent/9349216),
[USPTO PDF](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/9349216),
[uspto.report US20150002510](https://uspto.report/patent/app/20150002510),
[Disney Research paper page](https://studios.disneyresearch.com/2013/07/21/sketch-based-generation-and-editing-of-quad-meshes/),
[paper PDF](https://la.disneyresearch.com/wp-content/uploads/Sketch-Based-Generation-and-Editing-of-Quad-Meshes-Paper.pdf),
[ETH research collection](https://www.research-collection.ethz.ch/handle/20.500.11850/70743?show=full).
