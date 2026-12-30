<!-- status-fragment: id=FYM-I15; date=2026-12-15; title=FYM-I15 router consolidation arm (R5) and the big-mesh Mesh panel (B5) in one tree: the panel's 'Generated mesh' box now runs route.py --consolidate auto -->
## FYM-I15 router consolidation arm + Mesh panel together (2026-12-15)

Integration of FYM-R5m (`route.py --consolidate auto|off`, default off) and FYM-B5 (Mesh panel for big meshes). The
panel's router box 'Generated mesh' (default off) now maps to `route.py --consolidate auto` instead of refusing. Headless
Blender 5.3 check on the public arena-triposr-baby-penguin (budget 5,000): the consolidation arm wins and imports
(5,000 faces, WATERTIGHT, 12 s, 26 progress events with a `consolidation signal` stage); Cancel from the panel while the
consolidation candidate runs: exit 130, scene unchanged, no temp dir, no process left; box off: routed.glb sha256
identical to main's route.py on 2 models (penguin, kenney-firetruck). The router box needs Blender's hard
address-space limit >= 12 GB (the router's own `prlimit` on its CLI calls).

Test: `blender_addon/tests/blender_i15_router_generated.py` (6 checks; opt-in `-m blender`, test_blender_i15.py).
Not seen in a GUI session.
