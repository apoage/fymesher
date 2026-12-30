"""GLM-GR1: the drive guards refuse /run/media, /media, /mnt but allow ONE configured mount
(scripts/fymesher_drives.py, env FYMESHER_ALLOWED_DRIVES). Pure path checks: nothing is created under /run/media.
GLM-GR1v: attack cases (whole-drive-root allows, symlinks in both directions and through ancestors, relative paths,
'..' and slash variants, env list shapes).
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(SCRIPTS / "search"))
import fymesher_drives as FD  # noqa: E402


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / rel)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


BENCH = _load("gr1_bench_safety", "bench/_safety.py")
GALLERY = _load("gr1_gallery_safety", "gallery/_safety.py")
FETCH = _load("gr1_fetch_models", "bench/fetch_models.py")
CACHE = _load("gr1_search_cache", "search/cache.py")
SPIKE = _load("gr1_spike_common", "spikes/template/common.py")

MEDIA = "/run/media"
USER = f"{MEDIA}/user"
WORK_DISK = f"{USER}/work_disk"
SCRATCH = f"{USER}/OtherDisk"


def _refused(fn, *exc) -> bool:
    try:
        fn()
    except exc:
        return True
    return False


def _bench(p):
    return _refused(lambda: BENCH.check_output_dir(p), BENCH.UnsafeDest)


def _gallery(p):
    return _refused(lambda: GALLERY.check_gallery_out_dir(p), GALLERY.UnsafeDest)


def _fetch_dest(p):
    return _refused(lambda: FETCH.check_dest(Path(p)), FETCH.FetchError)


def _fetch_target(p):
    return _refused(lambda: FETCH.safe_target(Path(p).parent, Path(p).name), FETCH.FetchError)


def _cache(p):
    return _refused(lambda: CACHE.check_safe_out_dir(Path(p)), ValueError)


def _spike(p):
    return _refused(lambda: SPIKE.assert_safe_output_path(Path(p)), ValueError)


GUARDS = [_bench, _gallery, _fetch_dest, _fetch_target, _cache, _spike]
IDS = [g.__name__ for g in GUARDS]


@pytest.fixture(autouse=True)
def _default_env(monkeypatch):
    monkeypatch.setenv(FD.ENV_ALLOWED, WORK_DISK)


@pytest.mark.parametrize("guard", GUARDS, ids=IDS)
def test_work_disk_is_accepted(guard):
    assert not guard(f"{WORK_DISK}/x")
    assert not guard(f"{WORK_DISK}/fymesher/out/run1")


@pytest.mark.parametrize("guard", GUARDS, ids=IDS)
@pytest.mark.parametrize("bad", [f"{SCRATCH}/x", f"{WORK_DISK}-evil/x",
                                 f"{USER}/work_dis/x", f"{MEDIA}/other/work_disk/x", "/media/x", "/mnt/x"])
def test_other_drives_stay_refused(guard, bad):
    assert guard(bad)


def test_default_and_constants(monkeypatch):
    monkeypatch.delenv(FD.ENV_ALLOWED)
    assert FD.ALLOWED_DRIVE_ROOTS == FD.allowed_drive_roots() == ()
    assert all(_all_guards(f"{WORK_DISK}/x"))
    monkeypatch.setattr(FD, "ALLOWED_DRIVE_ROOTS", (Path(WORK_DISK),))
    assert [str(p) for p in FD.allowed_drive_roots()] == [WORK_DISK]
    assert {str(p) for p in BENCH.DRIVE_ROOTS} == {"/run/media", "/media", "/mnt"}
    assert FD.is_allowed_drive_path(WORK_DISK) and FD.is_allowed_drive_path(WORK_DISK + "/a/b")
    assert not FD.is_allowed_drive_path(USER) and not FD.is_allowed_drive_path(WORK_DISK + "-evil")


@pytest.mark.parametrize("guard", GUARDS, ids=IDS)
def test_env_override_replaces_default(guard, monkeypatch):
    monkeypatch.setattr(FD, "ALLOWED_DRIVE_ROOTS", (Path(WORK_DISK),))
    monkeypatch.setenv(FD.ENV_ALLOWED, "/mnt/fyscratch" + ":" + "/media/fy2")
    assert not guard("/mnt/fyscratch/x") and not guard("/media/fy2/y")
    assert guard(f"{WORK_DISK}/x")  # replaced, not added
    assert guard("/mnt/fyscratch-evil/x") and guard("/mnt/other/x")
    monkeypatch.setenv(FD.ENV_ALLOWED, "")  # empty = nothing allowed
    assert guard(f"{WORK_DISK}/x")
    monkeypatch.setenv(FD.ENV_ALLOWED, "/")  # "/" never allows everything
    assert guard("/mnt/x") and guard(f"{WORK_DISK}/x")
    monkeypatch.setenv(FD.ENV_ALLOWED, "relative/dir")
    assert guard("/mnt/x")


# ------------------------------------------------------------------------------------------------ GR1v attack cases

def _all_guards(p):
    return [g(p) for g in GUARDS]


def _drive_guards(p):
    """The four guards whose ONLY drive rule is 'under a drive root unless allowed' (no own home/~/repo rule that
    could mask the result for a path outside every root)."""
    return [g(p) for g in (_bench, _gallery, _fetch_dest, _cache)]


def _patch_roots(monkeypatch, tmp_path, scratch_name="scratch", work_disk_name="work_disk"):
    """Point every guard at tmp-based drive roots: tmp/<scratch_name> is a refused drive root, tmp/<work_disk_name>
    the allowed root (via the env). Nothing is ever created under /run/media. Both roots exist."""
    scratch = tmp_path / scratch_name
    work_disk = tmp_path / work_disk_name
    scratch.mkdir()
    work_disk.mkdir()
    scratch, work_disk = scratch.resolve(), work_disk.resolve()
    roots = (scratch, work_disk)
    monkeypatch.setenv(FD.ENV_ALLOWED, str(work_disk))
    monkeypatch.setattr(BENCH, "DRIVE_ROOTS", roots)
    monkeypatch.setattr(GALLERY, "DRIVE_ROOTS", roots)
    monkeypatch.setattr(FETCH, "DRIVE_ROOTS", roots)
    monkeypatch.setattr(CACHE, "FORBIDDEN_OUT_PREFIXES", roots)
    monkeypatch.setattr(SPIKE, "_FORBIDDEN_WRITE_ROOTS", roots)
    monkeypatch.setattr(SPIKE, "REPO_ROOT", tmp_path / "norepo")
    return scratch, work_disk


# GR1v hole H1: an allow that names a WHOLE drive root (/run/media, /media, /mnt) or an ancestor of one would let
# every mount through (OtherDisk included). Such an entry is ignored, so the default stays.
@pytest.mark.parametrize("env", [MEDIA, "/media", "/mnt", "/run", "/", "/media/../mnt", f"{MEDIA}/..",
                                 "/mnt/.", "/run/../run/media", f"{MEDIA}/./"])
def test_allow_naming_a_whole_drive_root_is_ignored(env):
    monkey = pytest.MonkeyPatch()
    try:
        monkey.setenv(FD.ENV_ALLOWED, env)
        assert FD.allowed_drive_roots() == (), env  # nothing of it is usable as an allow
        for p in (f"{SCRATCH}/x", f"{WORK_DISK}/x", "/media/x", "/mnt/x"):
            assert all(_all_guards(p)), (env, p)
    finally:
        monkey.undo()


@pytest.mark.parametrize("env", ["/run/media", "/run/../run/media", "/mnt/../mnt/."])
def test_whole_drive_root_allow_keeps_other_disk_refused(env, monkeypatch):
    """The same through the guards, with the real roots (nothing under /run/media is touched)."""
    monkeypatch.setenv(FD.ENV_ALLOWED, env)
    assert all(_all_guards(f"{SCRATCH}/x")), env
    assert all(_all_guards(f"{WORK_DISK}/x")), env  # an ignored entry does not fall back to the default


def test_allow_that_is_an_ancestor_of_a_drive_root_is_ignored():
    """The rule itself, on the canonical roots (pure): the drive root, its parent and "/" are void; a path strictly
    below a drive root is a mount and is the owner's choice."""
    for env in ("/run/media", "/run", "/", "/media", "/mnt"):
        assert FD.covers_drive_root(Path(env)), env
    for ok in (USER, WORK_DISK, "/mnt/disk", "/media/x"):
        assert not FD.covers_drive_root(Path(ok)), ok


def test_allow_below_a_drive_root_is_the_owners_choice(monkeypatch):
    """A mount directory BELOW a drive root (the parent of work_disk and of OtherDisk) is not a
    drive root: naming it is an explicit owner choice with the same effect as naming /mnt would have, so it is
    honoured (the brief forbids only the drive roots and above). Documented, not a hole."""
    monkeypatch.setenv(FD.ENV_ALLOWED, USER)
    assert [str(r) for r in FD.allowed_drive_roots()] == [USER]
    assert not _bench(f"{SCRATCH}/x")
    monkeypatch.setenv(FD.ENV_ALLOWED, f"/run/..{SCRATCH}")  # resolves to the mount: honoured
    assert [str(r) for r in FD.allowed_drive_roots()] == [SCRATCH]
    assert not _bench(f"{SCRATCH}/x") and _bench(f"{WORK_DISK}/x")


def test_symlink_into_allowed_root_from_outside_is_accepted(tmp_path, monkeypatch):
    """The other direction: a symlink OUTSIDE both roots that leads INTO the allowed root resolves into it -> accepted
    by the drive rule (the write lands on the allowed drive), and its target is accepted too."""
    scratch, work_disk = _patch_roots(monkeypatch, tmp_path)
    (work_disk / "ok").mkdir()
    link = tmp_path / "elsewhere" / "lnk"  # not under any root
    link.parent.mkdir()
    link.symlink_to(work_disk / "ok", target_is_directory=True)
    for p in (str(link), str(link / "sub"), str(work_disk / "ok" / "sub")):
        assert not any(_drive_guards(p)), p


def test_symlinked_ancestor_of_allowed_root_is_refused(tmp_path, monkeypatch):
    """An allowed root reached through a symlinked ancestor that leads out of it stays refused; a symlinked
    ancestor INSIDE the allowed root resolves back into it and is accepted."""
    scratch, work_disk = _patch_roots(monkeypatch, tmp_path)
    (scratch / "x").mkdir(parents=True)
    (work_disk / "real").mkdir()
    (work_disk / "escape").symlink_to(scratch / "x", target_is_directory=True)  # dir symlink -> refused place
    (work_disk / "alias").symlink_to(work_disk / "real", target_is_directory=True)  # dir symlink -> allowed place
    assert all(_drive_guards(str(work_disk / "escape" / "deep"))), "escape/... must be refused"
    assert not any(_drive_guards(str(work_disk / "alias" / "deep"))), "alias/... must be accepted"
    # a chain: outside -> escape -> scratch
    out = tmp_path / "chain"
    out.symlink_to(work_disk / "escape", target_is_directory=True)
    assert all(_drive_guards(str(out / "deep"))), "chain to scratch must be refused"


def test_relative_paths_resolved_against_cwd(tmp_path, monkeypatch):
    """A relative out path means cwd-relative for every guard: inside a refused drive root -> refused, inside the
    allowed root -> accepted, never 'allowed' because the string lacks the drive prefix."""
    scratch, work_disk = _patch_roots(monkeypatch, tmp_path)
    (scratch / "x").mkdir(parents=True)
    (work_disk / "ok").mkdir()
    monkeypatch.chdir(scratch)
    assert all(_drive_guards("x/sub")), "relative path under a refused root"
    assert all(_drive_guards("./x/sub")), "relative ./ path under a refused root"
    assert all(_drive_guards("../work_disk/../scratch/x/sub")), "relative path with .. back into the refused root"
    monkeypatch.chdir(work_disk)
    assert not any(_drive_guards("ok/sub")), "relative path under the allowed root"


def _media_topology(monkeypatch, tmp_path, repo_rel):
    """tmp/media stands for /run/media (the refused drive root), tmp/media/user/work_disk for the allowed mount, and
    tmp/<repo_rel> is the repository every guard with a repo rule protects. So the result does not depend on where
    this checkout or the real drives are. (git_tree_of still walks the real ancestors of tmp_path.)"""
    base = tmp_path.resolve()
    media = base / "media"
    work_disk = media / "user" / "work_disk"
    repo = base / repo_rel
    work_disk.mkdir(parents=True)
    (repo / ".git").mkdir(parents=True)
    monkeypatch.setenv(FD.ENV_ALLOWED, str(work_disk))
    for mod in (BENCH, GALLERY, FETCH):
        monkeypatch.setattr(mod, "DRIVE_ROOTS", (media,))
        monkeypatch.setattr(mod, "REPO", repo)
    monkeypatch.setattr(CACHE, "FORBIDDEN_OUT_PREFIXES", (media,))
    monkeypatch.setattr(SPIKE, "_FORBIDDEN_WRITE_ROOTS", (media,))
    monkeypatch.setattr(SPIKE, "REPO_ROOT", repo)
    return work_disk, repo


def _prefix_shapes(work_disk: str):
    """(refused, accepted) spellings around the allowed root `work_disk`."""
    scratch = f"{Path(work_disk).parent}/OtherDisk"
    bad = (f"{work_disk}/../OtherDisk/x", f"{work_disk}/../../OtherDisk", f"{work_disk}-evil/../OtherDisk/x",
           f"{scratch}/../work_disk-evil/x", f"{work_disk}/./x/../../OtherDisk")
    good = (f"{work_disk}/./out/./x", f"{work_disk}//out//x", f"{work_disk}/", f"{work_disk}/out/../x",
            f"{work_disk}-evil/../work_disk/x")
    return bad, good


def test_dotdot_and_slash_tricks_keep_prefix_rules(tmp_path, monkeypatch):
    """'..' and slash variants cannot move a path from a refused drive into the allow or vice versa (the guards
    resolve first: work_disk-evil/../work_disk/x IS work_disk/x, so it is accepted, like its resolved form)."""
    # real roots, default allow: every guard refuses; the accepted spellings are checked for the drive rule only,
    # because a checkout below the real drive makes the guards rightly refuse its ancestors
    bad, good = _prefix_shapes(WORK_DISK)
    for p in bad:
        assert all(_all_guards(p)), p
    for p in good:
        assert FD.is_allowed_drive_path(Path(p).resolve()), p
    # all guards, both directions, on the tmp topology
    work_disk, _ = _media_topology(monkeypatch, tmp_path, "repo")
    bad, good = _prefix_shapes(str(work_disk))
    for p in bad:
        assert all(_all_guards(p)), p
    for p in good:
        assert not any(_all_guards(p)), p


# expected refusals in GUARDS order: bench, gallery, fetch_dest, fetch_target, cache, spike
_REPO_ITSELF = [True, True, True, True, False, True]  # the search cache guard has no repository rule
_REPO_ANCESTOR = [True, True, True, False, False, False]  # only the output-ROOT guards with an ancestor rule


def test_repo_outside_allowed_root_leaves_root_accepted(tmp_path, monkeypatch):
    """The drive policy alone decides for the allowed root when the repository is elsewhere."""
    work_disk, repo = _media_topology(monkeypatch, tmp_path, "repo")
    for p in (work_disk, work_disk / "out" / "run1"):
        assert not any(_all_guards(str(p))), p
    for p in (repo, repo / "sub"):
        assert _all_guards(str(p)) == _REPO_ITSELF, p


def test_repo_inside_allowed_root_is_still_protected(tmp_path, monkeypatch):
    """An allowed drive does not lift repository protection: the root and every ancestor of a repo below it are
    refused by the guards that have an ancestor rule, the repo and its inside by all that have a repo rule."""
    work_disk, repo = _media_topology(monkeypatch, tmp_path, "media/user/work_disk/private/repo")
    for p in (work_disk, repo.parent):
        assert _all_guards(str(p)) == _REPO_ANCESTOR, p
    for p in (repo, repo / "sub"):
        assert _all_guards(str(p)) == _REPO_ITSELF, p
    assert not any(_all_guards(str(work_disk / "out" / "run1")))


def test_env_path_list_shapes(monkeypatch, tmp_path):
    """Empty entries are dropped, '/' and relative entries dropped, the rest replaces the default. '..' is folded
    only on existing components (Path.resolve), so the test uses roots that exist."""
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    monkeypatch.setenv(FD.ENV_ALLOWED, f"{a}::{b}/:relative:/")
    assert {str(r) for r in FD.allowed_drive_roots()} == {str(a), str(b)}
    monkeypatch.setenv(FD.ENV_ALLOWED, ":")
    assert FD.allowed_drive_roots() == ()
    (a / "sub").mkdir()
    monkeypatch.setenv(FD.ENV_ALLOWED, f"{a}/sub/..:{a}")
    assert {str(r) for r in FD.allowed_drive_roots()} == {str(a)}


def test_symlink_from_allowed_to_refused_stays_refused(tmp_path, monkeypatch):
    """tmp/work_disk is the allowed root, tmp/scratch a refused drive root; a link work_disk/lnk -> scratch/x is refused."""
    work_disk, scratch = tmp_path / "work_disk", tmp_path / "scratch"
    (scratch / "x").mkdir(parents=True)
    work_disk.mkdir()
    (work_disk / "lnk").symlink_to(scratch / "x")
    (work_disk / "ok").mkdir()
    monkeypatch.setenv(FD.ENV_ALLOWED, str(work_disk))
    roots = (tmp_path.resolve() / "scratch", tmp_path.resolve() / "work_disk")
    monkeypatch.setattr(BENCH, "DRIVE_ROOTS", roots)
    monkeypatch.setattr(GALLERY, "DRIVE_ROOTS", roots)
    monkeypatch.setattr(FETCH, "DRIVE_ROOTS", roots)
    monkeypatch.setattr(CACHE, "FORBIDDEN_OUT_PREFIXES", roots)
    monkeypatch.setattr(SPIKE, "_FORBIDDEN_WRITE_ROOTS", roots)
    monkeypatch.setattr(SPIKE, "REPO_ROOT", tmp_path / "norepo")
    for g in (_bench, _gallery, _fetch_dest, _fetch_target, _cache, _spike):
        assert g(str(work_disk / "lnk" / "sub")), g.__name__
        assert g(str(scratch / "x")), g.__name__
        assert not g(str(work_disk / "ok" / "sub")), g.__name__
