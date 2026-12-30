<!-- status-fragment: id=FYM-FIX319; date=2026-12-27; title=decimation stops before it destroys a closed shape (exit 4); --allow-volume-loss continues -->
# FYM-FIX319: decimation stops before it destroys a closed shape

Owner decision 2026-12-26. On a closed input `fymesher decimate` (and the recipe module `decimate.qem`) stops before the
first collapse that would take the whole input's signed volume below 0.80 of its start. The mesh is written, the exit code
is 4, one stderr line names faces, budget and volume ratio, and `stats.volume_floor` carries the ratio.
`--allow-volume-loss` (recipe param `allow_volume_loss`) continues to the budget and reports, as before. Open inputs,
`--work`, `decimate.qem_vis`, `decimate.qem_multipart` and `run --attributes` are not bound.
