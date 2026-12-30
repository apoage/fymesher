<!-- status-fragment: id=FYM-P3; date=2026-12-15; title=FYM-P3 20 M face inputs: measured; opt-in fast first stage `decimate --prepass` (grid clustering, Lindstrom 2000) -->
## FYM-P3 20 M face inputs: measured; opt-in fast first stage `decimate --prepass` (2026-12-15)

Measured every everyday command on synthetic 2 M / 8 M / 20 M face inputs (public base meshes crane-spot, fandisk,
arena-spar3d-fox x 50, split + displacement noise by the new example `bigmesh_gen`). On the 20 M organic input the
direct path finishes everything except `clean` inside 18 GB (peak 4.2 GB, `quad`), but `decimate` takes about 270 s,
`quad` 332 s, `visibility` 483 s and `clean` more than 900 s (killed). New opt-in `fymesher decimate --prepass on|auto`
(`fymesher_core::prepass::cluster_decimate`): uniform-grid vertex clustering with a quadric-optimal representative per
cell (Lindstrom 2000) to about 1.5 M faces, with a manifold repair (cells on a non-manifold / inconsistent / boundary
edge of a closed input are re-clustered at half the cell size; from round 4 on, or past level 7, their vertices stay
unclustered; at most 32 rounds), then
the usual QEM. Default `off`: existing outputs are byte-identical. Numbers, error vs the direct path and the
recommendation on `auto`: the FYM-P3 hand-back and docs/API.md "FYM-P3 additions".
