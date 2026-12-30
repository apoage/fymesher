"""FYM-X1: Structure-protected decimation spike.

Detects partial geometric structure (planes, cylinders/cones/spheres, extrusions/revolutions,
global symmetry planes, congruent repeated parts, classified sharp curves, rim circles,
and optional landmark rings) and turns it into collapse constraints (face weights, vertex locks,
crease edges, half-mirroring, prototype re-instancing, and primitive post-snapping) driving
the existing `fymesher` CLI decimator.
"""
