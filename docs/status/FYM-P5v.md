<!-- status-fragment: id=FYM-P5v; date=2026-12-15; title=FYM-P5v pre-pass validated at 5-50 M faces: visibility summary keeps auto default, voxel flips to off (thin-wire preservation), +10k origin-offset recentring, stderr + quad_report reporting, P1 cancel across all 6 commands -->
## FYM-P5v pre-pass validation, default decision, origin-offset fix, and main integration (2026-12-15)

Independent validation of FYM-P5 on 7 pre-registered complex synthetic inputs above 4 M faces (double-walled shells,
multi-garment thin sheets, thin wires/struts, open scans with borders, non-manifold edge grids, nested concentric shells
with debris, and bimodal fine/coarse surfaces), threshold-edge pairs (`3,999,999` vs `4,000,001` and `4,000,000` vs
`4,000,002`), scale/origin-offset transforms (`1 m`, `1000 mm`, `+10,000`), 1/4/16-thread x2 determinism across all 6
commands, and 20 M / 50 M triangle runs under the 18 GB cap (50.65 M faces: `voxel` 169.9 s / 4.35 GiB, `decimate
--prepass on` 233.2 s / 4.35 GiB, `visibility` 279.8 s / 4.35 GiB, all closed/exit 0). Default decision: `visibility`
summary (without `--scores`, `--glb`, `-o`) keeps `--prepass auto` (`|hidden_area_share diff| <= 0.00114` across all 7
cells, `0.21x..0.62x` time); `voxel` flips back to `--prepass off` (thin wire/strut components vanished on multi-part
wire scenes when clustered at 1.5 M faces). Fixes: recentre far-from-origin inputs (`+10,000` m) during the pre-pass's
`f32` weld and quadric solve; print one deterministic `stderr` note whenever the pre-pass runs; record `prepass` in
`quad_report.json`; sharpen `clean --prepass` wording; construct a small symmetric V-ridge unit test that triggers and
kills the `weld_check` mutant (8/8 mutants killed); and wire FYM-I14 / P1 `"prepass"` progress + exit-130 checkpoint
cancel across all 6 commands.
