<!-- status-fragment: id=FYM-P5; date=2026-12-15; title=FYM-P5 pre-pass finished: weld / pinch-aware repair, crease split, open-input rule; --prepass on every long command; auto by default on voxel and the visibility summary -->
> **Superseded in part by [FYM-P5v](FYM-P5v.md):** `voxel` defaults to `--prepass off` (thin wires / struts narrower
> than a pre-pass cell were dropped); `auto` stays the default only for the `visibility` summary. This lane log is kept
> as written (FYM-F1, review LA1-1).

## FYM-P5 pre-pass finished and offered on every long command (2026-12-15)

The FYM-P3 pre-pass (grid vertex clustering with quadric representatives, Lindstrom 2000) is now one option set
(`--prepass off|on|auto`, `--prepass-faces`, `--prepass-threshold`, `--prepass-crease-deg`) on `decimate`, `quad`,
`voxel`, `clean`, `visibility` and `run`; each reports a `prepass` object (ran, faces, error bound, what the answer
refers to). Pre-pass changes: the manifold repair also refines cells with pinch vertices (the source of the non-manifold
edges P3 saw after the QEM) and checks the f32 position-welded output; a crease split keeps one representative per
smooth sheet in a cell (ring-smoothed normals, 30 deg in the CLI) and the representative may sit up to 1.5 cells from its
cell; on open / non-manifold inputs only NEW defects are repaired (an edge of a kind the input has in both cells is
allowed). Attributes: NOT carried; `run --attributes --prepass` is refused. Decision by the owner's default rule on the
held-out 8 M rows: `auto` (above 4 M faces) is the default for `voxel` and for `visibility` without per-face outputs;
`decimate`, `run`, `quad` and `clean` stay opt-in (mean or Hausdorff error above the 1 dB band on at least one kind, or
the clean output opened). Numbers: the FYM-P5 hand-back; docs/API.md "FYM-P5 additions".
