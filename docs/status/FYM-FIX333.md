<!-- status-fragment: id=FYM-FIX333; date=2026-12-28; title=the decimation volume stop protects every closed part, also beside an open one -->
# FYM-FIX333: the decimation volume stop is per part

`fymesher decimate` and the recipe module `decimate.qem` protect every closed part, whichever way its faces are wound;
open parts are not protected and are counted in the report. Each part is bound against its own input volume (0.80), so a
small part can no longer be crushed inside a total that stays above the bound. Before, one open edge anywhere unbound the
whole run. Not bound, as before: `--work`, `decimate.qem_vis`, `decimate.qem_multipart`, `run --attributes`.
