<!-- status-fragment: id=FYM-RD1; date=2026-12-16; title=FYM-RD1 rate-distortion harness: every output scored as rendered error against total bits (mesh + UVs + maps), first curves on 6 public models -->
## FYM-RD1 rate-distortion harness (2026-12-16)

`scripts/rd/` (measurement lane, no product code): rate measured by real encoders (quantised vertex / index buffers,
BC7 / BC5 / BC4 with full mips for the GPU; Draco and meshopt + zstd, KTX2 UASTC + zstd for download), distortion
after decode in the FYM-A3 / B3 Blender scene (12 views x 3 light rigs; PSNR and FLIP mean / worst, silhouette IoU,
`bench-score`), lower convex hull per arm (`hull.py`). Arms: keep-UV decimate, decimate + bake, quad + bake, function
search + bake, base + height map, vertex colour. Method, verified citations and results:
`docs/research/RATE_DISTORTION_v01.md`. On 6 public models (3 PBR props, a scan, a CAD part, a generated mesh) keep-UV
with the source's own maps is on top from 446 KiB up on all six; a re-bake wins only at a deep cut (khr-lantern,
169 KiB); a height map wins the lowest budgets on the scan and the generated mesh; on the CAD part maps never pay;
quad is never on the hull; the function search declined on 5 of 6 models and emitted a wrong shape on khr-lantern.
