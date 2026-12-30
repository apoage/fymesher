<!-- status-fragment: id=FYM-DG2; date=2026-12-15; title=FYM-DG2 `fymesher diagnose` second pass: body role + flags, verdict plan, capped mark file, layers (double shell vs inner part) (2026-12-15) -->
## FYM-DG2 `fymesher diagnose` second pass: body role + flags, verdict plan, capped mark file, layers (double shell vs inner part) (2026-12-15)

`fymesher diagnose` (FYM-DG1) gains: (1) component `role` (body / part / sheet / debris) + `flags` (open, inverted,
flat, non_manifold, hidden, small): the component with >= half the area or faces is the BODY whatever its defects;
`open_sheet` only for components whose boundary length / sqrt(area) >= 1 (`class` keeps its DG1 values); (2)
`verdict.plan`: ordered commands chosen from the WHOLE report by the data table `diagnose::plan::PLAN_RULES` (multi-layer
open shell -> `clean close:outer`; generated double shell -> the consolidation recipe; keep-UV + non-manifold -> `run
--attributes`; closed but noisy -> plain clean; many open loops -> fair fill) with a measured time class, and
`verdict.unaddressed` (findings no command of the repo fixes in place); (3) `--mark-max-faces` (default 300 000) with
per-class water-filling, sampling spread over clusters, `mark.truncated` = shown / total per class; (4) `layers`: per
component pair the gap to the next layer (shape-diameter-function central ray, Shapira et al. 2008, both sides), its
spread, coverage, area ratio and nesting -> `offset_shell` | `inner_part` | `cavity` | `unclear`, and `route_signals`
(double_shell_area_share, offset_shells, inner_parts, inner_parts_small, cavities) for the router. Evaluation and
speed: the lane hand-back. docs/API.md section "FYM-DG2 additions".
