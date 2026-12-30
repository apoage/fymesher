"""Write-safety for benchmark output directories (FYM-T29), shared by gen/build_set.py and ue/uasset_read.py.

check_output_dir(dest, what) resolves '..' and symlinks first, then refuses (UnsafeDest, ONE line) a directory that is:
the filesystem root or an ancestor of this repository / of the home directory / of a drive root; this repository or
anything inside it; the home directory itself; inside ANY git work tree (a directory holding `.git`, file or
directory) or inside a `.git` directory or a bare repository (HEAD + objects + refs); a drive root
(/run/media/<user>/<vol>, /media/<...>, /mnt/<...>) or anything under /run/media, /media, /mnt, except the allowed
fymesher drive (scripts/fymesher_drives.py, env FYMESHER_ALLOWED_DRIVES; none by default). Nothing is created.
Default destinations (~/.cache/fymesher-bench/...) pass. fetch_models.py keeps its own copy of these rules
(its messages and tests are pinned); this module copies them, it does not import them.
safe_file() / fresh() guard every file written below an accepted dest (a symlink planted INSIDE dest that leaves it is
refused, a symlink or hard link at the output name is replaced, not written through); check_output_file() guards a
single report file named on the command line (scan --csv / --jsonl). Check-then-use: a symlink planted between the
check and the write by a concurrent process is out of scope.
"""

from __future__ import annotations

import os
from pathlib import Path

import sys as _sys
_SCRIPTS = str(Path(__file__).resolve().parents[1])
if _SCRIPTS not in _sys.path:
    _sys.path.insert(0, _SCRIPTS)
from fymesher_drives import is_allowed_drive_path  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
DRIVE_ROOTS = (Path("/run/media"), Path("/media"), Path("/mnt"))  # tests monkeypatch this tuple


class UnsafeDest(ValueError):
    """The message is one line, ready to print."""


def _bare_repo(d: Path) -> bool:
    return (d / "HEAD").is_file() and (d / "objects").is_dir() and (d / "refs").is_dir()


def git_tree_of(p: Path) -> Path | None:
    """Nearest ancestor-or-self that is a git work tree, a .git directory or a bare repository."""
    for d in (p, *p.parents):
        if d.name == ".git" or (d / ".git").exists() or _bare_repo(d):
            return d
    return None


def check_output_dir(dest, what: str = "destination") -> Path:
    """Return the resolved dest, or raise UnsafeDest. Creates nothing."""
    raw = Path(dest).expanduser()
    try:
        d = raw.resolve()
    except (RuntimeError, OSError) as e:  # symlink loop, ENAMETOOLONG
        raise UnsafeDest(f"unsafe {what} {str(dest)[:200]!r}: cannot be resolved ({e})") from None
    if d == Path(d.anchor):
        raise UnsafeDest(f"unsafe {what} {d}: the filesystem root")
    if d == REPO or d.is_relative_to(REPO):
        raise UnsafeDest(f"unsafe {what} {d}: it is inside the repository")
    if REPO.is_relative_to(d):
        raise UnsafeDest(f"unsafe {what} {d}: it contains the repository {REPO}")
    home = Path.home().resolve()
    if d == home:
        raise UnsafeDest(f"unsafe {what} {d}: it is the home directory")
    if home.is_relative_to(d):
        raise UnsafeDest(f"unsafe {what} {d}: it contains the home directory")
    for root in DRIVE_ROOTS:
        root = Path(root)
        if d.is_relative_to(root) and not is_allowed_drive_path(d):
            raise UnsafeDest(f"unsafe {what} {d}: it is under {root} (mounted drives are read-only sources)")
        if root.is_relative_to(d):
            raise UnsafeDest(f"unsafe {what} {d}: it contains the drive root {root}")
    tree = git_tree_of(d)
    if tree is not None:
        raise UnsafeDest(f"unsafe {what} {d}: it is inside the git repository {tree}")
    if raw.is_symlink() and not d.exists():
        raise UnsafeDest(f"unsafe {what} {raw}: dangling symlink, not a directory")
    if d.exists() and not d.is_dir():
        raise UnsafeDest(f"unsafe {what} {d}: path is an existing file, not a directory")
    for parent in d.parents:
        if parent.exists() and not parent.is_dir():
            raise UnsafeDest(f"unsafe {what} {d}: parent {parent} is not a directory")
    return d


def safe_file(dest, *parts) -> Path:
    """A file or sub-directory below an ACCEPTED dest (REV-FYM-T29). Resolved (symlinks of every existing component,
    the last one included) it must lie strictly inside the resolved dest: a symlink planted inside dest that leads
    out of it (meshes -> another git tree, uasset_summary.json -> a tracked file) is refused, not followed. Pure."""
    base = Path(dest).resolve()
    p = base.joinpath(*map(str, parts))
    try:
        real = p.resolve()
    except (RuntimeError, OSError) as e:  # symlink loop, ENAMETOOLONG
        raise UnsafeDest(f"unsafe output {str(p)[:200]!r}: cannot be resolved ({e})") from None
    if real == base or not real.is_relative_to(base):
        raise UnsafeDest(f"unsafe output {p}: resolves to {real}, outside {base}")
    return p


def fresh(p) -> Path:
    """Unlink a symlink or a hard-linked file at p so that the next open(p, 'w') creates a NEW inode."""
    p = Path(p)
    if p.is_symlink() or (p.is_file() and p.stat().st_nlink > 1):
        p.unlink()
    return p


def check_output_file(path, what: str = "output file") -> Path:
    """A single report file named on the command line (uasset_read scan --csv / --jsonl; REV-FYM-T29). Refused: an
    existing target that is a symlink, a hard-linked file or not a regular file (os.devnull excepted); a target whose
    parent directory fails check_output_dir (git work tree, .git, bare repo, this repo, home, drive root, `/`). Pure."""
    p = Path(path).expanduser()
    if str(p) == os.devnull:
        return p
    if p.is_symlink():
        raise UnsafeDest(f"unsafe {what} {p}: it is a symlink (not followed)")
    if p.exists() and (not p.is_file() or p.stat().st_nlink > 1):
        raise UnsafeDest(f"unsafe {what} {p}: not a regular, single-link file")
    check_output_dir(p.parent, what)  # same directory rules as --out-root; the parent of a not-yet-existing file may not exist
    return p
