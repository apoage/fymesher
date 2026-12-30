"""The ONE allow for the drive guards (FYM GLM-GR1).

Every output guard of the Python tooling refuses paths under a mounted-drive root (/run/media, /media, /mnt) because
external drives are read-only sources. Set FYMESHER_ALLOWED_DRIVES to an os.pathsep-separated list of dedicated
scratch mounts to replace the default (no allowed drives).

A resolved path is refused when it is under a drive root AND not under an allowed root. Callers pass RESOLVED paths:
a symlink that leads from an allowed root to a refused drive resolves to the refused place and stays refused.
Exactly one component name is compared per path part (is_relative_to), so an allowed name plus '-evil' is refused.

An allowed root that is "/" or a drive root or lies above one (/run/media, /media, /mnt, /run) would allow EVERY
mount, OtherDisk included; such an entry is ignored (GLM-GR1v), whatever lists it: the constant or the env. A mount
directory below a drive root is the owner's explicit choice and is honoured.
"""

from __future__ import annotations

import os
from pathlib import Path

ALLOWED_DRIVE_ROOTS: tuple[Path, ...] = ()
ENV_ALLOWED = "FYMESHER_ALLOWED_DRIVES"
# The drive roots every guard refuses (scripts/bench/_safety.py, gallery/_safety.py, bench/fetch_models.py,
# search/cache.py, spikes/template/common.py carry the same tuple): an allow may never cover one of them.
DRIVE_ROOTS = (Path("/run/media"), Path("/media"), Path("/mnt"))


def covers_drive_root(r: Path) -> bool:
    """True when allowing r would open a WHOLE drive root: r is "/" or r is a drive root or lies above one."""
    return r == Path(r.anchor) or any(d.is_relative_to(r) for d in DRIVE_ROOTS)


def allowed_drive_roots() -> tuple[Path, ...]:
    """The allowed roots now (environment read at call time), resolved, relative ones dropped, "/" dropped, and an
    entry that is a drive root or contains one dropped (it would allow every mount)."""
    raw = os.environ.get(ENV_ALLOWED)
    roots = ALLOWED_DRIVE_ROOTS if raw is None else tuple(Path(s) for s in raw.split(os.pathsep) if s)
    out = []
    for r in roots:
        r = Path(r).expanduser()
        if not r.is_absolute():
            continue
        try:
            r = r.resolve()
        except (OSError, RuntimeError):
            pass
        if covers_drive_root(r):
            continue
        out.append(r)
    return tuple(out)


def is_allowed_drive_path(p) -> bool:
    """True when the (resolved) path p is an allowed root or inside one."""
    p = Path(p)
    return any(p == r or p.is_relative_to(r) for r in allowed_drive_roots())


def refused_by_drive_root(p, root) -> bool:
    """True when p is under the drive root `root` and not under an allowed drive root."""
    p = Path(p)
    return p.is_relative_to(Path(root)) and not is_allowed_drive_path(p)
