#!/usr/bin/env python3
"""Fetch the class-labelled benchmark model set described by scripts/bench/models.json (FYM-B0).

Models live OUTSIDE the repo: --dest, else $FYMESHER_BENCH_DIR, else ~/.cache/fymesher-bench. Only this script and
the manifest are tracked. Layout under the destination:

  raw/<id>/<file>            the model as published (an archive member is extracted, nothing else is changed)
  archives/<name>            downloaded archives (kept so a re-run can verify them; shared by several models)
  converted/<id>.obj         a converted COPY when fymesher cannot read the original format (PLY/STL/OFF via
                             ply_to_obj.py; other formats need Blender: see the model's "convert" field)
  private/                   the optional private set (--private merges private/models.local.json): copies from
                             local read-only paths (file:// URLs) under private/<group>/<id>/, conversions under
                             private/converted/

Manifest fields per model: id, classes, source, url (https://; file:// only in the private manifest or with
--allow-file-urls), archive_member (optional: one member of
a .zip / .tar / .tar.gz / .tgz), extra_files (optional: [{url, name}] stored next to the main file, e.g. a glTF
.bin), licence, licence_url, attribution, format, sha256 + bytes (of the stored raw file), archive_sha256 +
archive_bytes (of a downloaded archive), licence_class (open | research-only | unclear), tris, defects, why, convert (null | "ply_to_obj" | "blender": run blender_convert.py separately; load_path then names the converted file relative to the destination).

A null sha256 means "not pinned yet": the file is downloaded and its hash printed; --pin writes the hashes and sizes
into the manifest (the only thing this script ever writes inside the repo). A pinned hash that does not match is an
error and the file is moved aside to <file>.bad.

Write safety (FYM-B0r): id / group / file_name / extra_files[].name must be plain names and load_path /
archive_member relative paths without '..' (checked when the manifest is read, exit 2); every output path comes from
safe_target(), which resolves symlinks and refuses anything outside the destination or in a local source's directory;
the destination may not be inside a git work tree, under /run/media, /media, /mnt (except FYMESHER_ALLOWED_DRIVES) or under a local source's
directory; archives are verified against their pin before extraction and every file is verified as <file>.part
before it is renamed into place. Refusals print "unsafe ...". See docs/BENCH_MODELS.md.

Politeness: one connection at a time, a User-Agent, a short pause between requests, retries with exponential
backoff on network errors / 429 / 5xx, resumable downloads (HTTP Range on a <file>.part). Files over 500 MB are
refused unless --allow-large; --max-gb caps the total size of everything this run would have on disk.

Usage:
  fetch_models.py --list [--class C] [--private]     the manifest as a table (no network)
  fetch_models.py [--class C] [--id ID ...] [--max-gb G] [--dest DIR] [--private] [--pin] [--no-convert]
  fetch_models.py --paths [--private]                 id <TAB> classes <TAB> path fymesher should load
Exit: 0 all requested models present and verified; 1 some failed (listed); 2 usage / manifest errors.
Standard library only (the PLY/STL/OFF conversion uses numpy when it is importable, else pure Python).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import stat
import struct
import sys
import tarfile
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
MANIFEST = HERE / "models.json"
UA = "fymesher-bench-fetch/0.1 (local mesh benchmark; one connection; python-urllib)"
LARGE = 500 * 1024 * 1024
PAUSE = 0.5
RETRIES = 5
LOADABLE = {".obj", ".glb", ".gltf"}
NAME_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._ -]*")
NAME_MAX = 128
RELPATH_MAX = 1024
import sys as _sys
_SCRIPTS = str(Path(__file__).resolve().parents[1])
if _SCRIPTS not in _sys.path:
    _sys.path.insert(0, _SCRIPTS)
from fymesher_drives import is_allowed_drive_path  # noqa: E402
DRIVE_ROOTS = (Path("/run/media"), Path("/media"), Path("/mnt"))
LAYOUT_DIRS = ("raw", "converted", "archives", "private")  # the top-level directories this tooling creates in dest
_PROTECTED: list[Path] = []  # directories of local (file://) sources: never an output (see protect_sources)


class FetchError(Exception):
    pass


def log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


# ------------------------------------------------------------------------------------------------ manifest

def check_name(v, what: str) -> str:
    """A single path component taken from a manifest (id, group, file_name, extra_files[].name): no '/', no '..',
    not empty, starts with a letter or digit, at most NAME_MAX characters."""
    if not isinstance(v, str) or len(v) > NAME_MAX or not NAME_RE.fullmatch(v) or ".." in v:
        raise FetchError(f"unsafe {what} {v!r}: must match {NAME_RE.pattern} (no '/', no '..', "
                         f"at most {NAME_MAX} characters)")
    return v


def check_relpath(v, what: str) -> str:
    """A relative path taken from a manifest (load_path, archive_member): not absolute, no '..' part."""
    if (not isinstance(v, str) or not v.strip() or len(v) > RELPATH_MAX or "\\" in v
            or any(ord(c) < 32 or ord(c) == 127 for c in v)
            or PurePosixPath(v).is_absolute() or ".." in PurePosixPath(v).parts):
        raise FetchError(f"unsafe {what} {v!r}: must be a relative path without '..' parts")
    return v


def check_layout(v) -> str:
    """load_path: a relative path whose first component, when there is more than one, is a directory this tooling
    itself creates in dest (raw, converted, archives, private)."""
    check_relpath(v, "load_path")
    parts = PurePosixPath(v).parts
    if len(parts) > 1 and parts[0] not in LAYOUT_DIRS:
        raise FetchError(f"unsafe load_path {v!r}: a multi-part path must start with one of "
                         f"{'/'.join(LAYOUT_DIRS)}")
    return v


def check_url(v, what: str, allow_file: bool) -> str:
    scheme = urllib.parse.urlparse(v).scheme if isinstance(v, str) else None
    if scheme == "https" or (scheme == "file" and allow_file):
        return v
    allowed = "https:// or file://" if allow_file else "https:// (file:// only in a private manifest)"
    raise FetchError(f"unsafe {what} {v!r}: only {allowed} URLs are accepted")


def load_manifest(path: Path, allow_file: bool = False) -> dict:
    """Read and validate a manifest. Every field that becomes part of an output path is checked here (and again by
    safe_target at the write); allow_file permits file:// URLs (private manifests, --allow-file-urls)."""
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as e:
        raise FetchError(f"cannot read manifest {path}: {e}") from None
    ids = set()
    for m in doc.get("models", []):
        for k in ("id", "classes", "url", "licence", "format"):
            if k not in m:
                raise FetchError(f"{path}: model {m.get('id', '?')} lacks '{k}'")
        try:
            check_name(m["id"], "id")
            if "group" in m:
                check_name(m["group"], "group")
            if m.get("file_name") is not None:
                check_name(m["file_name"], "file_name")
            for k in ("load_path", "archive_member"):
                if m.get(k) is not None:
                    check_relpath(m[k], k)
            if m.get("load_path") is not None:
                check_layout(m["load_path"])
            check_url(m["url"], "url", allow_file)
            for ex in m.get("extra_files", []):
                check_name(ex.get("name"), "extra_files name")
                check_url(ex.get("url"), "extra_files url", allow_file)
            if m.get("convert") is not None:
                if m["convert"] == "gltf_strip_images":
                    raise FetchError("convert 'gltf_strip_images' was removed (FYM-T26): a glTF loads from the raw "
                                     "file, since images are never decoded; delete the field")
                if m["convert"] not in ("ply_to_obj", "blender"):
                    raise FetchError(f"unknown convert {m['convert']!r}")
            check_name(raw_name(m), "raw file name")
        except FetchError as e:
            raise FetchError(f"{path}: model {str(m.get('id'))[:80]!r}: {e}") from None
        if m["id"] in ids:
            raise FetchError(f"{path}: duplicate id {m['id']}")
        ids.add(m["id"])
        unknown = set(m["classes"]) - set(doc.get("classes", {}))
        if unknown and "classes" in doc:
            raise FetchError(f"{path}: model {m['id']} has unknown classes {sorted(unknown)}")
    return doc


# ------------------------------------------------------------------------------------------------ path safety

def safe_target(dest: Path, *parts, allow_git: bool = False) -> Path:
    """THE output-path helper: every file or directory this tooling creates, renames, truncates or unlinks is
    obtained here. Joins relative parts under dest, resolves symlinks (of every existing component, the last one
    included) and returns the resolved path only if it lies strictly inside the resolved dest and is NOT: inside
    a drive root (/run/media, /media, /mnt), inside this repository, in a directory that has a `.git` anywhere
    between the target's parent and dest (a git work tree nested in dest), or inside the directory of a local
    source (protect_sources). allow_git skips the repository / .git rules (the committed census CSV). Raises
    FetchError ("unsafe ...") otherwise. A symlink that stays inside dest (and out of those places) is followed;
    one that leaves dest is refused. (Check-then-use: a symlink planted between the check and the write by a
    concurrent process is out of scope.)"""
    base = Path(dest).resolve()
    if not parts:
        raise FetchError(f"unsafe target: no path below {base}")
    for part in parts:
        check_relpath(str(part), "path part")
    shown = "/".join(map(str, parts))
    try:
        real = base.joinpath(*map(str, parts)).resolve()
    except (RuntimeError, OSError) as e:  # symlink loop, ENAMETOOLONG, ...
        raise FetchError(f"unsafe target {shown!r}: cannot be resolved ({e})") from None
    if real == base or not real.is_relative_to(base):
        raise FetchError(f"unsafe target {shown!r}: resolves to {real}, not inside {base}")
    for root in DRIVE_ROOTS:
        if real.is_relative_to(root) and not is_allowed_drive_path(real):
            raise FetchError(f"unsafe target {real}: it is under {root} (mounted drives are read-only sources)")
    if not allow_git:
        if real == REPO or real.is_relative_to(REPO):
            raise FetchError(f"unsafe target {real}: it is inside the repository")
        d = real.parent
        while d != base and d.is_relative_to(base):
            if is_git_dir(d):
                raise FetchError(f"unsafe target {real}: it is inside the git work tree {d}")
            d = d.parent
    for prot in _PROTECTED:
        if real.is_relative_to(prot):
            raise FetchError(f"unsafe target {real}: inside the directory of a local source ({prot})")
    return real


def fresh_part(tmp: Path) -> Path:
    """Remove an existing <name>.part so that opening it for writing creates a NEW inode: a hard link or symlink
    planted at that name must never be written through (it could point at a file outside dest)."""
    tmp.unlink(missing_ok=True)
    return tmp


def sibling(dest: Path, path: Path, suffix: str) -> Path:
    """<path><suffix> (a .part / .bad next to an output), through safe_target."""
    return safe_target(dest, path.relative_to(Path(dest).resolve()).as_posix() + suffix)


def source_dirs(models: list[dict]) -> list[Path]:
    """Resolved directories of every local (file://) source in the manifests."""
    out = set()
    for m in models:
        for u in [m["url"]] + [ex["url"] for ex in m.get("extra_files", [])]:
            if u.startswith("file://"):
                out.add(local_path(u).resolve().parent)
    return sorted(out)


def protect_sources(dirs: list[Path]) -> None:
    _PROTECTED[:] = list(dirs)


def is_git_dir(d: Path) -> bool:
    """A git work tree (has `.git`) or a bare repository (HEAD + objects/ + refs/), the same rule as scripts/bench/_safety.py."""
    return (d / ".git").exists() or ((d / "HEAD").is_file() and (d / "objects").is_dir() and (d / "refs").is_dir())


def git_tree_of(p: Path) -> Path | None:
    for d in (p, *p.parents):
        if is_git_dir(d):
            return d
    return None


def check_dest(dest: Path, sources: list[Path] = (), what: str = "destination", allow_git: bool = False) -> Path:
    """Refuse an output root inside this repository or any git work tree (allow_git: a committed output such as the
    census CSV), on a mounted drive (/run/media, /media, /mnt) or under the directory of a local source; returns
    the resolved path."""
    d = Path(dest).expanduser().resolve()
    if not allow_git and (d == REPO or d.is_relative_to(REPO)):
        raise FetchError(f"unsafe {what} {d}: it is inside the repository")
    tree = None if allow_git else git_tree_of(d)
    if tree is not None:
        raise FetchError(f"unsafe {what} {d}: it is inside the git work tree {tree}")
    for root in DRIVE_ROOTS:
        if d.is_relative_to(root) and not is_allowed_drive_path(d):
            raise FetchError(f"unsafe {what} {d}: it is under {root} (mounted drives are read-only sources)")
    for s in sources:
        if d.is_relative_to(s):
            raise FetchError(f"unsafe {what} {d}: it is under {s}, the directory of a local source")
    # an ANCESTOR of a forbidden place is as bad as being inside one: a multi-part path or a symlink in dest would
    # reach it
    if d == Path(d.anchor):
        raise FetchError(f"unsafe {what} {d}: the filesystem root")
    if not allow_git and REPO.is_relative_to(d):
        raise FetchError(f"unsafe {what} {d}: it contains the repository {REPO}")
    for root in DRIVE_ROOTS:
        if root.is_relative_to(d):
            raise FetchError(f"unsafe {what} {d}: it contains the drive root {root}")
    if Path.home().resolve().is_relative_to(d):
        raise FetchError(f"unsafe {what} {d}: it is, or contains, the home directory")
    return d


def blender_job_outputs(job: dict) -> tuple[Path, Path]:
    """(OBJ, GLB) output paths of a blender_convert.py job, validated: id is a plain name, out_dir passes
    check_dest (also not under the source's directory) and the outputs pass safe_target."""
    check_name(job.get("id"), "job id")
    src = Path(job["src"]).expanduser().resolve()
    out_dir = check_dest(Path(job["out_dir"]), [src.parent], "job out_dir")
    protect_sources([src.parent])
    return safe_target(out_dir, f"{job['id']}.obj"), safe_target(out_dir, f"{job['id']}_tri.glb")


def default_dest() -> Path:
    env = os.environ.get("FYMESHER_BENCH_DIR")
    return Path(env).expanduser() if env else Path.home() / ".cache" / "fymesher-bench"


def model_rel(m: dict) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """(raw dir, converted dir) of a model as parts relative to the destination."""
    if m.get("private"):
        return ("private", check_name(m.get("group", "scans"), "group"), check_name(m["id"], "id")), \
            ("private", "converted")
    return ("raw", check_name(m["id"], "id")), ("converted",)


def model_dirs(dest: Path, m: dict) -> tuple[Path, Path]:
    """(raw dir, converted dir) of a model."""
    r, c = model_rel(m)
    return safe_target(dest, *r), safe_target(dest, *c)


def raw_name(m: dict) -> str:
    if m.get("file_name"):
        return m["file_name"]
    src = m.get("archive_member") or urllib.parse.unquote(urllib.parse.urlparse(m["url"]).path)
    return PurePosixPath(src).name


def raw_path(dest: Path, m: dict) -> Path:
    return safe_target(dest, *model_rel(m)[0], check_name(raw_name(m), "raw file name"))


def load_path(dest: Path, m: dict) -> Path:
    """The file fymesher should read: the converted copy if the original is not OBJ/glTF."""
    if m.get("load_path"):
        return safe_target(dest, check_layout(m["load_path"]))
    raw = raw_path(dest, m)
    conv = model_rel(m)[1]
    if raw.suffix.lower() in LOADABLE:
        return raw
    return safe_target(dest, *conv, f"{check_name(m['id'], 'id')}.obj")


def archive_path(dest: Path, m: dict) -> Path:
    u = urllib.parse.urlparse(m["url"])
    name = PurePosixPath(urllib.parse.unquote(u.path)).name
    name = name if name and NAME_RE.fullmatch(name) and ".." not in name and len(name) <= NAME_MAX else "archive"
    tag = hashlib.sha256(m["url"].encode()).hexdigest()[:10]
    return safe_target(dest, "archives", f"{tag}_{name}")


# ------------------------------------------------------------------------------------------------ io

class NoDowngradeRedirect(urllib.request.HTTPRedirectHandler):
    """urllib's redirect handling, except that a redirect may never leave https (https -> http or any other
    scheme is refused with an HTTPError, which fetch reports as a failure)."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        old = urllib.parse.urlparse(req.full_url).scheme
        new = urllib.parse.urlparse(newurl).scheme
        if old == "https" and new != "https":
            raise urllib.error.HTTPError(newurl, code, f"unsafe redirect from https to {new}:// ({newurl})",
                                         headers, fp)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


OPENER = urllib.request.build_opener(NoDowngradeRedirect)


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(1 << 22)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def http_get(url: str, out: Path, allow_large: bool, expect_bytes: int | None, dest: Path) -> Path:
    """Resumable download into <out>.part (one connection, retries with backoff); returns the completed .part.
    The caller verifies it and renames it into place (install). A size-cap abort removes the .part."""
    part = sibling(dest, out, ".part")
    part.parent.mkdir(parents=True, exist_ok=True)
    delay = 2.0
    for attempt in range(1, RETRIES + 1):
        have = 0
        if part.exists() or part.is_symlink():
            ps = part.lstat()
            if ps.st_nlink > 1 or not stat.S_ISREG(ps.st_mode):  # planted link: restart, never resume into it
                part.unlink()
            else:
                have = ps.st_size
        req = urllib.request.Request(url, headers={"User-Agent": UA})
        if have:
            req.add_header("Range", f"bytes={have}-")
        try:
            time.sleep(PAUSE)
            with OPENER.open(req, timeout=60) as r:
                status = r.status
                length = r.headers.get("Content-Length")
                total = None
                if status == 206:
                    cr = r.headers.get("Content-Range", "")
                    total = int(cr.rsplit("/", 1)[1]) if "/" in cr and not cr.endswith("*") else None
                    mode = "ab"
                else:
                    have = 0
                    total = int(length) if length else None
                    mode = "wb"
                size = total or expect_bytes
                if size and size > LARGE and not allow_large:
                    raise FetchError(f"{url}: {size / 2**20:.0f} MB is over the 500 MB limit (use --allow-large)")
                if mode == "wb":
                    fresh_part(part)
                with open(part, mode) as f:
                    got = have
                    while True:
                        b = r.read(1 << 20)
                        if not b:
                            break
                        f.write(b)
                        got += len(b)
                        if got > LARGE and not allow_large:
                            raise FetchError(f"{url}: download passed 500 MB (use --allow-large)")
                if total is not None and got != total:
                    raise urllib.error.URLError(f"short read {got} of {total} bytes")
            return part
        except FetchError:
            part.unlink(missing_ok=True)  # a size-cap abort: do not leave up to 500 MB behind
            raise
        except urllib.error.HTTPError as e:
            if e.code == 416 and have:  # range not satisfiable: the .part is complete or stale; start over
                part.unlink()
            elif e.code not in (408, 429, 500, 502, 503, 504):
                raise FetchError(f"{url}: HTTP {e.code} {e.reason}") from None
            err = f"HTTP {e.code}"
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as e:
            err = str(e)
        if attempt == RETRIES:
            raise FetchError(f"{url}: giving up after {RETRIES} attempts ({err})")
        log(f"  retry {attempt}/{RETRIES - 1} in {delay:.0f}s: {err}")
        time.sleep(delay)
        delay *= 2
    raise AssertionError("unreachable")


def local_path(url: str) -> Path:
    return Path(urllib.parse.unquote(urllib.parse.urlparse(url).path))


def _copy_stream(src, tmp: Path) -> None:
    with open(fresh_part(tmp), "wb") as dst:
        shutil.copyfileobj(src, dst, 1 << 22)


def extract_member(dest: Path, archive: Path, member: str, out: Path, allow_large: bool) -> Path:
    """Extract ONE regular-file member of a zip / tar into <out>.part (returned; the caller verifies and renames).
    The member name is only a lookup key: the output name is out. Symlink, hardlink, device and directory members
    are refused, so nothing outside the archive is ever read."""
    check_relpath(member, "archive_member")
    tmp = sibling(dest, out, ".part")
    tmp.parent.mkdir(parents=True, exist_ok=True)
    name = archive.name.lower()
    if name.endswith(".zip") or zipfile.is_zipfile(archive):
        with zipfile.ZipFile(archive) as z:
            info = z.getinfo(member)
            kind = stat.S_IFMT(info.external_attr >> 16)  # 0: no unix type recorded (DOS / bare ZipInfo)
            if info.is_dir() or kind not in (0, stat.S_IFREG):
                raise FetchError(f"unsafe archive member {member!r} in {archive.name}: not a regular file")
            if info.file_size > LARGE and not allow_large:
                raise FetchError(f"{archive.name}:{member}: {info.file_size / 2**20:.0f} MB is over the 500 MB "
                                 "limit (use --allow-large)")
            with z.open(info) as src:
                _copy_stream(src, tmp)
    elif tarfile.is_tarfile(archive):
        with tarfile.open(archive) as t:
            ti = t.getmember(member)
            if not ti.isfile():
                raise FetchError(f"unsafe archive member {member!r} in {archive.name}: not a regular file "
                                 f"(tar type {ti.type!r})")
            if ti.size > LARGE and not allow_large:
                raise FetchError(f"{archive.name}:{member}: {ti.size / 2**20:.0f} MB is over the 500 MB limit "
                                 "(use --allow-large)")
            src = t.extractfile(ti)
            if src is None:
                raise FetchError(f"unsafe archive member {member!r} in {archive.name}: not a regular file")
            with src:
                _copy_stream(src, tmp)
    else:
        raise FetchError(f"{archive.name}: not a zip or tar archive")
    return tmp


def copy_local(dest: Path, src: Path, member: str | None, out: Path, allow_large: bool) -> Path:
    """Copy (or extract one zip member) from a read-only local path into <out>.part (returned). The source is only
    ever opened for reading; out lies inside dest and outside every source directory (safe_target)."""
    if not src.is_file():
        raise FetchError(f"{src}: not found (is the drive mounted?)")
    if member:
        return extract_member(dest, src, member, out, allow_large)
    if src.stat().st_size > LARGE and not allow_large:
        raise FetchError(f"{src}: {src.stat().st_size / 2**20:.0f} MB is over the 500 MB limit (use --allow-large)")
    tmp = sibling(dest, out, ".part")
    tmp.parent.mkdir(parents=True, exist_ok=True)
    with open(src, "rb") as f:
        _copy_stream(f, tmp)
    return tmp


# ------------------------------------------------------------------------------------------------ per model

def verify(dest: Path, path: Path, sha: str | None, size: int | None, what: str, bad_of: Path | None = None) -> str:
    """'ok' / 'unpinned' after checking path against the pinned values; on a mismatch path is moved to
    <bad_of or path>.bad and FetchError is raised."""
    actual_size = path.stat().st_size
    if size is not None and actual_size != size:
        bad = sibling(dest, bad_of or path, ".bad")
        path.replace(bad)
        raise FetchError(f"{what}: {actual_size} bytes, manifest says {size} (moved to {bad.name})")
    if not sha:
        return "unpinned"
    actual = sha256_of(path)
    if actual != sha:
        bad = sibling(dest, bad_of or path, ".bad")
        path.replace(bad)
        raise FetchError(f"{what}: sha256 {actual} != pinned {sha} (moved to {bad.name})")
    return "ok"


def install(dest: Path, tmp: Path, out: Path, sha: str | None, size: int | None, what: str) -> str:
    """Verify a finished <out>.part against its pin, THEN rename it to out (an unverified file never appears)."""
    st = verify(dest, tmp, sha, size, what, bad_of=out)
    tmp.replace(out)
    return st


def fetch_one(dest: Path, m: dict, a, stats: dict) -> dict:
    """Make the model present and verified; returns the values to pin. Every path below comes from safe_target."""
    raw = raw_path(dest, m)
    load_path(dest, m)  # every output path of the model is checked before the first byte is written
    for ex in m.get("extra_files", []):
        safe_target(dest, *model_rel(m)[0], check_name(ex["name"], "extra_files name"))
    pins: dict = {}
    url = m["url"]
    is_local = url.startswith("file://")
    member = m.get("archive_member")
    sha, size = m.get("sha256"), m.get("bytes")
    st = None
    if member and not is_local:
        arc = archive_path(dest, m)
        ast = None
        if not raw.exists() and not arc.exists():
            log(f"  download archive {url}")
            part = http_get(url, arc, a.allow_large, m.get("archive_bytes"), dest)
            stats["downloaded"] += 1
            ast = install(dest, part, arc, m.get("archive_sha256"), m.get("archive_bytes"), f"{m['id']} archive")
        if arc.exists():
            if ast is None:  # S1: the archive is checked against its pin BEFORE anything is extracted from it
                ast = verify(dest, arc, m.get("archive_sha256"), m.get("archive_bytes"), f"{m['id']} archive")
            if ast == "unpinned" or not m.get("archive_bytes"):
                pins["archive_sha256"] = sha256_of(arc)
                pins["archive_bytes"] = arc.stat().st_size
        if not raw.exists():
            st = install(dest, extract_member(dest, arc, member, raw, a.allow_large), raw, sha, size, m["id"])
    elif not raw.exists():
        if is_local:
            tmp = copy_local(dest, local_path(url), member, raw, a.allow_large)
            stats["copied"] += 1
        else:
            log(f"  download {url}")
            tmp = http_get(url, raw, a.allow_large, size, dest)
            stats["downloaded"] += 1
        st = install(dest, tmp, raw, sha, size, m["id"])
    if st is None:
        st = verify(dest, raw, sha, size, m["id"])
    stats["verified" if st == "ok" else "unpinned"] += 1
    if st == "unpinned" or not m.get("bytes"):
        pins["sha256"] = sha256_of(raw)
        pins["bytes"] = raw.stat().st_size
    rdir = model_rel(m)[0]
    for ex in m.get("extra_files", []):
        p = safe_target(dest, *rdir, check_name(ex["name"], "extra_files name"))
        what = f"{m['id']} extra {ex['name']}"
        if not p.exists():
            if ex["url"].startswith("file://"):
                tmp = copy_local(dest, local_path(ex["url"]), None, p, a.allow_large)
                stats["copied"] += 1
            else:
                log(f"  download {ex['url']}")
                tmp = http_get(ex["url"], p, a.allow_large, ex.get("bytes"), dest)
                stats["downloaded"] += 1
            est = install(dest, tmp, p, ex.get("sha256"), ex.get("bytes"), what)
        else:
            est = verify(dest, p, ex.get("sha256"), ex.get("bytes"), what)
        if est == "unpinned":
            pins.setdefault("extra", {})[ex["name"]] = {"sha256": sha256_of(p), "bytes": p.stat().st_size}
    conv = m.get("convert")
    if conv == "ply_to_obj" and not a.no_convert:
        out = load_path(dest, m)
        if out == raw:
            raise FetchError(f"unsafe load_path for {m['id']}: the converted copy would overwrite the raw file")
        if not out.exists():
            tmp = sibling(dest, out, ".part")
            out.parent.mkdir(parents=True, exist_ok=True)
            sys.path.insert(0, str(HERE))
            import ply_to_obj  # noqa: PLC0415 - optional, only when a conversion is needed
            try:
                rep = ply_to_obj.convert(raw, out, tmp=tmp)
            except (ply_to_obj.PlyError, ValueError, struct.error) as e:
                raise FetchError(f"{m['id']}: conversion failed: {e}") from None
            log(f"  converted -> {out} ({rep['vertices']} v, {rep['faces']} f, {rep['seconds']} s)")
            stats["converted"] += 1
    return pins


def stale_gltf_copies(dest: Path) -> list[Path]:
    """converted/*.gltf left by tool versions before FYM-T26 (geometry-only copies). Nothing reads them any more."""
    try:
        d = safe_target(dest, "converted")
    except FetchError:
        return []
    return sorted(d.glob("*.gltf")) if d.is_dir() else []


def planned_bytes(dest: Path, m: dict, seen_archives: set) -> int:
    n = 0
    if m.get("archive_member") and not m["url"].startswith("file://"):
        arc = archive_path(dest, m)
        if arc not in seen_archives:
            seen_archives.add(arc)
            n += m.get("archive_bytes") or 0
    n += m.get("bytes") or 0
    n += sum(ex.get("bytes") or 0 for ex in m.get("extra_files", []))
    return n


def apply_pins(path: Path, all_pins: dict, tmp: Path) -> None:
    """Write the pins into a manifest via tmp (the private manifest's tmp comes from safe_target; the public one is
    the --manifest file, by design the only tracked file this script writes)."""
    doc = json.loads(path.read_text(encoding="utf-8"))
    for m in doc["models"]:
        p = all_pins.get(m["id"])
        if not p:
            continue
        for k in ("sha256", "bytes", "archive_sha256", "archive_bytes"):
            if k in p:
                m[k] = p[k]
        for ex in m.get("extra_files", []):
            if ex["name"] in p.get("extra", {}):
                ex.update(p["extra"][ex["name"]])
    tmp.write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)
    log(f"pinned {len(all_pins)} model(s) in {path}")


# ------------------------------------------------------------------------------------------------ main

def select(models: list[dict], a) -> list[dict]:
    out = models
    if a.cls:
        out = [m for m in out if a.cls in m["classes"]]
    if getattr(a, "open_only", False):
        out = [m for m in out if m.get("licence_class", "open") == "open"]
    if a.ids:
        want = set(a.ids)
        out = [m for m in out if m["id"] in want]
        missing = want - {m["id"] for m in out}
        if missing:
            raise FetchError(f"unknown id(s): {sorted(missing)}")
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", action="store_true", help="print the manifest as a table (no network)")
    ap.add_argument("--paths", action="store_true", help="print id, classes and the path fymesher should load")
    ap.add_argument("--class", dest="cls", help="only models carrying this class label")
    ap.add_argument("--id", dest="ids", nargs="+", help="only these model ids")
    ap.add_argument("--dest", type=Path, default=None, help="default $FYMESHER_BENCH_DIR, else ~/.cache/fymesher-bench")
    ap.add_argument("--max-gb", type=float, default=6.0, help="cap on the total on-disk size of the selection")
    ap.add_argument("--allow-large", action="store_true", help="allow single files over 500 MB")
    ap.add_argument("--private", action="store_true", help="merge <dest>/private/models.local.json")
    ap.add_argument("--manifest", type=Path, default=MANIFEST)
    ap.add_argument("--allow-file-urls", action="store_true",
                    help="accept file:// URLs in --manifest (tests, local mirrors); without it the public manifest "
                         "must be https:// only (the private manifest may always use file://)")
    ap.add_argument("--open-only", action="store_true",
                    help="skip models whose licence_class is research-only (NC / Stanford terms) or unclear")
    ap.add_argument("--pin", action="store_true", help="write sha256/bytes of unpinned files into the manifest(s)")
    ap.add_argument("--no-convert", action="store_true", help="skip the PLY/STL/OFF -> OBJ conversion")
    a = ap.parse_args(argv)
    protect_sources([])
    try:
        dest = check_dest(a.dest or default_dest())
        doc = load_manifest(a.manifest, allow_file=a.allow_file_urls)
        models = [dict(m, _manifest=str(a.manifest)) for m in doc["models"]]
        local = dest / "private" / "models.local.json"
        if a.private:
            if not local.exists():
                log(f"fetch_models: --private given but {local} does not exist")
                return 2
            pdoc = load_manifest(local, allow_file=True)
            clash = {m["id"] for m in models} & {m["id"] for m in pdoc["models"]}
            if clash:
                raise FetchError(f"private ids clash with public ids: {sorted(clash)}")
            models += [dict(m, private=True, _manifest=str(local)) for m in pdoc["models"]]
        # S3 / (d): the destination may not lie under a local source's directory, and no output may land there
        sources = source_dirs(models)
        check_dest(dest, sources)
        protect_sources(sources)
        sel = select(models, a)

        if a.list:
            print(f"{'id':34} {'classes':44} {'MB':>8} {'tris':>10} {'present':7} licence")
            tot = 0
            for m in sel:
                b = m.get("bytes") or 0
                tot += b
                here = "yes" if raw_path(dest, m).exists() else "no"
                tris = m.get("tris")
                print(f"{m['id'][:34]:34} {','.join(m['classes'])[:44]:44} {b / 2**20:8.1f} "
                      f"{tris if tris is not None else '?':>10} {here:7} {m['licence']}")
            print(f"# {len(sel)} models, {tot / 2**30:.2f} GB pinned raw size, dest {dest}")
            return 0
        stale = stale_gltf_copies(dest)
        if stale:
            log(f"fetch_models: {len(stale)} stale converted/*.gltf copy(ies) in {dest} are ignored and left in place "
                f"(glTF models load from raw/<id>/*.gltf since FYM-T26); remove them by hand if unwanted")
        if a.paths:
            for m in sel:
                print(f"{m['id']}\t{','.join(m['classes'])}\t{load_path(dest, m)}")
            return 0

        seen: set = set()
        total = sum(planned_bytes(dest, m, seen) for m in sel)
    except FetchError as e:
        log(f"fetch_models: {e}")
        return 2
    if total > a.max_gb * 2**30:
        log(f"fetch_models: the selection is {total / 2**30:.2f} GB (known sizes), over --max-gb {a.max_gb}")
        return 2
    stats = {"downloaded": 0, "copied": 0, "verified": 0, "unpinned": 0, "converted": 0}
    pins: dict[str, dict] = {}
    failed = []
    for i, m in enumerate(sel, 1):
        log(f"[{i}/{len(sel)}] {m['id']}")
        try:
            p = fetch_one(dest, m, a, stats)
            if p:
                pins.setdefault(m["_manifest"], {})[m["id"]] = p
        except (FetchError, OSError, zipfile.BadZipFile, tarfile.TarError, KeyError) as e:
            failed.append((m["id"], str(e)))
            log(f"  FAILED: {e}")
    if a.pin and pins:
        for man, p in pins.items():
            path = Path(man)
            tmp = (safe_target(dest, "private", "models.local.json.tmp") if path == local
                   else path.with_name(path.name + ".tmp"))
            apply_pins(path, p, tmp)
    elif pins:
        log(f"{sum(len(p) for p in pins.values())} model(s) unpinned: re-run with --pin to record their sha256")
    log(f"done: {stats}; failed {len(failed)}")
    for i, e in failed:
        log(f"  {i}: {e}")
    print(json.dumps({"dest": str(dest), **stats, "failed": [i for i, _ in failed]}))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
