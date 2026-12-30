<!-- status-fragment: id=FYM-FS11; date=2026-12-15; title=FYM-FS11 function search: the patch family competes inside the search by description length (opt-in --families +brep_patches) -->
## FYM-FS11 the patch family inside the priced search (experiment `FS11`, 2026-12-15)

- Whole programs are priced in one currency, a two-part minimum description length in bits (Rissanen 1978; the
  k/2 log2 n penalty = Schwarz 1978): parameters + the coded residual, uncovered samples sent verbatim; no per-family
  constant. Whole-shape families (`brep_patches`) compete with the finished greedy program (or the cooked null
  program) by it, and again at every level (`terms_engine`): `run.py --levels ... --families +brep_patches`. Method:
  `docs/research/FS11_PRICED_PATCHES_v01.md`; interface: docs/API.md "FYM-FS11 additions".
- Default outputs unchanged: on the owner-scene fixture, the crate and 4 organics the meshes and guides are
  byte-identical to main's code (program.json differs only by FS10's family list line); with the family opted in it
  declines on all 6.
- t10k-cord-spool now emits closed at 1500 / 6000 (five causes fixed: sliver patches, chain distance, touching walls,
  zero-area segments, sphere poles; synthetic tests + 3 mutants).
- Negatives: the description ladder (coarse rungs) does not reach 300 on the small-feature parts (curves do not drop);
  no separable part was found on 6 public models (works on a synthetic plate with a boss).
