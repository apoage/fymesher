<!-- status-fragment: id=FYM-Q5; date=2026-12-16; title=FYM-Q5 quad budgets in any order (the ascending-ladder bug) + budget misses in the report -->
## FYM-Q5 quad budgets in any order; budget misses reported (2026-12-16)

- Bug (found by FYM-RD1): `fymesher quad --budgets 250,1000,4000` gave about 250 triangles for ALL three LODs (khr-water-bottle
  248 / 248 / 246). The route-A LOD chain extracted at the FIRST budget and only ever reduces, so any ascending or
  mixed list collapsed every later LOD onto an earlier, smaller one. Same on every input tried (4.5k to 346k faces),
  1 and 4 threads; route B (per-LOD runs) and `voxel --budgets` were not affected; `make_lods.py` refuses such lists.
- Fix: the chain runs from the largest budget down whatever the given order; LOD k is still for the k-th given budget
  (`report.chain_order` records a reordered chain). A non-increasing list runs exactly as before.
- New report fields: a LOD outside `[0.9 x budget, budget]` gets `lods[k].budget_miss {reason, tris_in, ratio}` and is
  listed in `report.budgets_missed` (reasons `over_budget` | `input_below_budget` | `reduced_below_budget`); the CLI
  names it on stderr; exit code unchanged. docs/API.md "FYM-Q5 additions".
