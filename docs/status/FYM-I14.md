<!-- status-fragment: id=FYM-I14; date=2026-12-15; title=Big-mesh set and progress land together -->
# Big-mesh set and progress land together (FYM-I14)

**Integration (FYM-I14):** lanes H1v (hole-fill validation fixes), C1 (`clean` param `close: outer`), P3 (`decimate
--prepass`), DG1 (`fymesher diagnose`) and P1v (progress events + cancel) land in one branch. P1's protocol now also
covers what the other four added: the pre-pass, the closing rounds, the fairing's pierce-revert pass, the diagnose
stages and the parallel quad scale ladder tick and stop at their own checkpoints on SIGINT / SIGTERM (exit 130, no
partial output); `diagnose --json / --mark` follow P1's output rules (atomic write, removed on cancel, symlink and
output-equals-input refusal). Docs: docs/API.md "FYM-I14 additions".
