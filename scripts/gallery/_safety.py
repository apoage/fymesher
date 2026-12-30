"""Write-safety guards for scripts/gallery/ (FYM-G1).

`check_gallery_out_dir(dest, bench_dir)` resolves symlinks and refuses (UnsafeDest, one line):
  - the filesystem root `/`
  - `$HOME` itself, or any ancestor of `$HOME`, this repository, `bench_dir`, or mounted drive roots
  - anything inside `bench_dir` (default `~/.cache/fymesher-bench`)
  - anything under `/run/media`, `/media`, or `/mnt` (except FYMESHER_ALLOWED_DRIVES)
  - inside a `.git` directory or bare git repository
  - inside any git work tree EXCEPT under an ignored `out/` subdirectory of that work tree
    (e.g. `<repo>/out/gallery_v01`, verified via `git check-ignore` / `.gitignore`).

`safe_file(out_root, *parts)` and `fresh(path)` prevent symlink / hard-link escapes below an accepted `--out`.
Nothing is created on refusal.
"""
from __future__ import annotations

import os
import subprocess
from pathlib import Path

import sys as _sys
_SCRIPTS = str(Path(__file__).resolve().parents[1])
if _SCRIPTS not in _sys.path:
    _sys.path.insert(0, _SCRIPTS)
from fymesher_drives import is_allowed_drive_path  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
DEFAULT_BENCH_DIR = Path.home() / ".cache" / "fymesher-bench"
DRIVE_ROOTS = (Path("/run/media"), Path("/media"), Path("/mnt"))


class UnsafeDest(ValueError):
    """One-line error describing why an output path was refused."""


def _bare_repo(d: Path) -> bool:
    return (d / "HEAD").is_file() and (d / "objects").is_dir() and (d / "refs").is_dir()


def git_tree_of(p: Path) -> Path | None:
    """Nearest ancestor-or-self that is a git work tree, `.git` directory, or bare repo."""
    for d in (p, *p.parents):
        if d.name == ".git" or (d / ".git").exists() or _bare_repo(d):
            return d
    return None


def _out_dir_is_gitignored(git_root: Path, out_dir: Path) -> bool:
    """True iff `out_dir` is ignored by git in `git_root`."""
    try:
        r = subprocess.run(
            ["git", "-C", str(git_root), "check-ignore", "-q", str(out_dir)],
            capture_output=True,
            timeout=10,
        )
        if r.returncode == 0:
            return True
        if r.returncode == 1:
            return False
    except (OSError, subprocess.SubprocessError):
        pass
    gi = git_root / ".gitignore"
    if gi.is_file():
        for raw in gi.read_text(encoding="utf-8", errors="replace").splitlines():
            ln = raw.strip()
            if ln in ("/out/", "/out", "out/", "out"):
                return True
    return False


def check_gallery_out_dir(
    dest: str | os.PathLike[str],
    *,
    bench_dir: str | os.PathLike[str] | None = None,
    what: str = "--out",
) -> Path:
    """Validate and return the resolved output directory, or raise UnsafeDest. Creates nothing."""
    try:
        d = Path(dest).expanduser().resolve()
    except (RuntimeError, OSError) as e:
        raise UnsafeDest(f"unsafe {what} {str(dest)[:200]!r}: cannot resolve ({e})") from None

    if d == Path(d.anchor):
        raise UnsafeDest(f"unsafe {what} {d}: filesystem root")

    home = Path.home().resolve()
    if d == home:
        raise UnsafeDest(f"unsafe {what} {d}: home directory")
    if home.is_relative_to(d):
        raise UnsafeDest(f"unsafe {what} {d}: contains home directory {home}")

    for bench_cand in {DEFAULT_BENCH_DIR.expanduser().resolve(), Path(bench_dir or DEFAULT_BENCH_DIR).expanduser().resolve()}:
        if d == bench_cand or d.is_relative_to(bench_cand):
            raise UnsafeDest(f"unsafe {what} {d}: inside read-only bench cache {bench_cand}")
        if bench_cand.is_relative_to(d):
            raise UnsafeDest(f"unsafe {what} {d}: contains bench cache {bench_cand}")

    for root in DRIVE_ROOTS:
        root_p = Path(root)
        if d.is_relative_to(root_p) and not is_allowed_drive_path(d):
            raise UnsafeDest(f"unsafe {what} {d}: under mounted drive root {root_p}")
        if root_p.is_relative_to(d):
            raise UnsafeDest(f"unsafe {what} {d}: contains drive root {root_p}")

    if REPO.is_relative_to(d) and d != REPO:
        raise UnsafeDest(f"unsafe {what} {d}: contains repository {REPO}")

    tree = git_tree_of(d)
    if tree is not None:
        if tree.name == ".git" or _bare_repo(tree):
            raise UnsafeDest(f"unsafe {what} {d}: inside git internals {tree}")
        out_base = (tree / "out").resolve()
        if not (d.is_relative_to(out_base) and out_base.is_relative_to(tree)):
            raise UnsafeDest(
                f"unsafe {what} {d}: inside git tree {tree} outside an ignored out/ directory"
            )
        if not _out_dir_is_gitignored(tree, out_base):
            raise UnsafeDest(
                f"unsafe {what} {d}: {out_base} is not ignored by git in {tree}"
            )
    return d


def safe_file(out_root: Path, *parts: str) -> Path:
    """Resolve a path below an accepted `out_root` and refuse any symlink escaping `out_root`."""
    base = out_root.resolve()
    p = base.joinpath(*map(str, parts))
    try:
        real = p.resolve()
    except (RuntimeError, OSError) as e:
        raise UnsafeDest(f"unsafe output {str(p)[:200]!r}: cannot resolve ({e})") from None
    if real == base or not real.is_relative_to(base):
        raise UnsafeDest(f"unsafe output {p}: resolves to {real}, outside {base}")
    return p


def fresh(path: Path) -> Path:
    """Unlink an existing symlink or hard-linked file before opening for writing."""
    p = Path(path)
    if p.is_symlink() or (p.is_file() and p.stat().st_nlink > 1):
        p.unlink()
    return p
