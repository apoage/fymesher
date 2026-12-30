"""FYM-T29: output directories of the synthetic set builder and the uasset reader (scripts/bench/_safety.py).

Everything lives in tmp_path. Nothing is ever written under /run/media: the drive-root rule is tested with a
monkeypatched root list and with a pure function.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

BENCH = Path(__file__).resolve().parents[2] / "scripts" / "bench"
sys.path.insert(0, str(BENCH))
sys.path.insert(0, str(BENCH / "ue"))
import _safety as S  # noqa: E402
import uasset_read as U  # noqa: E402

BUILD_SET = BENCH / "gen" / "build_set.py"
UASSET = BENCH / "ue" / "uasset_read.py"


def snapshot(root: Path):
    return sorted((str(p.relative_to(root)), p.is_symlink()) for p in root.rglob("*"))


@pytest.fixture
def world(tmp_path, monkeypatch):
    home = tmp_path / "fakehome"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    tree = tmp_path / "gitwt"
    (tree / ".git").mkdir(parents=True)
    return tmp_path, home, tree


def refused(dest, **kw):
    with pytest.raises(S.UnsafeDest) as e:
        S.check_output_dir(dest, **kw)
    assert "\n" not in str(e.value) and str(e.value).startswith("unsafe ")
    return str(e.value)


# ------------------------------------------------------------------------------------------- the helper

def test_git_tree_refused(world):
    tmp, _home, tree = world
    assert "git repository" in refused(tree / "syn")
    assert "git repository" in refused(tree)


def test_dot_git_dir_refused(world):
    _tmp, _home, tree = world
    assert "git repository" in refused(tree / ".git" / "syn")


def test_bare_repo_refused(world):
    tmp, _home, _tree = world
    bare = tmp / "bare.git"
    for sub in ("objects", "refs"):
        (bare / sub).mkdir(parents=True)
    (bare / "HEAD").write_text("ref: refs/heads/main\n")
    assert "git repository" in refused(bare / "syn")


def test_home_refused_and_its_ancestors(world):
    tmp, home, _tree = world
    assert "home directory" in refused(home)
    assert "contains the home" in refused(tmp)
    assert "filesystem root" in refused("/")


def test_repo_ancestor_and_inside_refused():
    assert "inside the repository" in refused(S.REPO / "out")
    assert "contains the repository" in refused(S.REPO.parent)


def test_drive_root_refused_with_patched_roots(world, monkeypatch):
    tmp, _home, _tree = world
    vol = tmp / "x" / "run_media" / "user" / "vol"
    vol.mkdir(parents=True)
    monkeypatch.setattr(S, "DRIVE_ROOTS", (tmp / "x" / "run_media",))
    # tmp may itself live on the allowed drive (TMPDIR on work_disk): this test is about refusal, so no drive is allowed
    monkeypatch.setenv("FYMESHER_ALLOWED_DRIVES", "")
    assert "mounted drives" in refused(vol)
    assert "mounted drives" in refused(vol / "deep" / "er")
    assert "drive root" in refused(tmp / "x")  # an ancestor of a drive root


def test_real_drive_roots_are_listed():
    assert {str(p) for p in S.DRIVE_ROOTS} == {"/run/media", "/media", "/mnt"}
    # pure: no filesystem access under /run/media is needed to know it is refused
    mount = str(Path("/run/media") / "u/vol")
    for p in (mount, mount + "/x/y", "/media/u/vol", "/mnt/disk/a"):
        assert any(Path(p).is_relative_to(r) for r in S.DRIVE_ROOTS)


def test_symlinked_dest_into_git_tree_refused(world):
    tmp, _home, tree = world
    (tree / "inner").mkdir()
    link = tmp / "link"
    link.symlink_to(tree / "inner")
    assert "git repository" in refused(link)
    assert "git repository" in refused(link / "new")
    dotdot = tmp / "ok" / ".." / "gitwt" / "x"
    (tmp / "ok").mkdir()
    assert "git repository" in refused(dotdot)


def test_symlink_to_home_and_repo_refused(world):
    tmp, home, _tree = world
    (tmp / "h").symlink_to(home)
    (tmp / "r").symlink_to(S.REPO)
    assert "home directory" in refused(tmp / "h")
    assert "repository" in refused(tmp / "r" / "sub")


def test_normal_tmp_dest_accepted(world):
    tmp, _home, _tree = world
    d = tmp / "out" / "deeper"
    assert S.check_output_dir(d) == d.resolve()
    assert not d.exists()  # nothing created


def test_default_destination_accepted(world, monkeypatch):
    _tmp, home, _tree = world
    assert S.check_output_dir(home / ".cache" / "fymesher-bench" / "synthetic")


# ------------------------------------------------------------------------------------ build_set.py (CLI)

def run_build(dest: Path, home: Path):
    env = dict(os.environ, HOME=str(home), PYTHONHASHSEED="0")
    env.pop("FYMESHER_BENCH_DIR", None)
    return subprocess.run([sys.executable, str(BUILD_SET), "--dest", str(dest), "--quick", "--max-items", "1"],
                          capture_output=True, text=True, env=env, timeout=120)


def test_build_set_refuses_the_audits_three_writes(world):
    tmp, home, tree = world
    before = snapshot(tmp)
    for dest in (tree / "syn", tree / ".git" / "syn", home):
        r = run_build(dest, home)
        assert r.returncode == 2, (dest, r.stdout, r.stderr)
        assert "unsafe --dest" in r.stderr and len(r.stderr.strip().splitlines()) == 1
    assert snapshot(tmp) == before


def test_build_set_refuses_symlink_into_git_tree(world):
    tmp, home, tree = world
    (tree / "t").mkdir()
    link = tmp / "lnk"
    link.symlink_to(tree / "t")
    before = snapshot(tmp)
    r = run_build(link / "syn", home)
    assert r.returncode == 2 and "unsafe --dest" in r.stderr
    assert snapshot(tmp) == before


def test_build_set_calls_the_helper():
    src = BUILD_SET.read_text()
    assert "check_output_dir(" in src and "UnsafeDest" in src


# ----------------------------------------------------------------------------------- uasset_read.py (CLI)

def run_uasset(args, home: Path, tmp: Path):
    env = dict(os.environ, HOME=str(home))
    return subprocess.run([sys.executable, str(UASSET), *args], capture_output=True, text=True, env=env, cwd=tmp,
                          timeout=60)


def test_uasset_export_refuses_unsafe_out(world):
    tmp, home, tree = world
    f = tmp / "SM_x.uasset"
    f.write_bytes(b"\0" * 16)
    before = snapshot(tmp)
    for out in (tree / "o", tree / ".git" / "o", home):
        r = run_uasset(["export", str(f), "--out", str(out)], home, tmp)
        assert r.returncode == 2, (out, r.stderr)
        assert "unsafe --out" in r.stderr and len(r.stderr.strip().splitlines()) == 1
    assert snapshot(tmp) == before


def test_uasset_scan_refuses_unsafe_out_root(world):
    tmp, home, tree = world
    root = tmp / "content"
    root.mkdir()
    csv = rep_csv(tmp)
    before = snapshot(tmp)
    r = run_uasset(["scan", str(root), "--csv", csv, "--out-root", str(tree / "o")], home, tmp)
    assert r.returncode == 2 and "unsafe --out-root" in r.stderr
    assert snapshot(tmp) == before


def test_uasset_export_accepts_a_normal_out_up_to_parsing(world):
    tmp, home, _tree = world
    f = tmp / "SM_x.uasset"
    f.write_bytes(b"\0" * 16)
    r = run_uasset(["export", str(f), "--out", str(tmp / "fine")], home, tmp)
    assert r.returncode == 2 and "unsafe" not in r.stderr  # refused for the package, not the directory


def test_uasset_read_calls_the_helper():
    src = UASSET.read_text()
    assert src.count("_guard(") >= 3 and "check_output_dir(" in src
    assert U._guard


# ------------------------------------------------------------- REV-FYM-T29: writes INSIDE an accepted dest

def test_repo_ancestor_message_when_the_repo_sits_directly_in_home(monkeypatch):
    # a clone at ~/fymesher: REPO.parent IS the home directory (the main checkout's layout)
    monkeypatch.setenv("HOME", str(S.REPO.parent))
    assert "contains the repository" in refused(S.REPO.parent)


PKG_BYTES = None


def synthetic_package(tmp: Path) -> Path:
    import test_bench_uasset_read as T  # noqa: PLC0415  (the reader's own synthetic package builder)
    f = tmp / "content" / "Pack1" / "SM_Test.uasset"
    f.parent.mkdir(parents=True)
    f.write_bytes(T.build_ue5_package(T.md_new_quad(), 1017))
    return f


def rep_csv(tmp: Path) -> str:
    """A report file in its own scratch dir (tmp itself contains the fake home, so check_output_dir refuses it)."""
    d = tmp / "reports"
    d.mkdir(exist_ok=True)
    return str(d / "c.csv")


def victim(tree: Path) -> Path:
    v = tree / "tracked.txt"
    v.write_text("TRACKED\n")
    return v


def test_build_set_does_not_follow_a_planted_dir_symlink_out_of_dest(world):
    tmp, home, tree = world
    dest = tmp / "dest"
    dest.mkdir()
    (tree / "sub").mkdir()
    (dest / "meshes").symlink_to(tree / "sub")
    before = snapshot(tree)
    r = run_build(dest, home)
    assert r.returncode == 2 and "unsafe" in r.stderr and len(r.stderr.strip().splitlines()) == 1, r.stderr
    assert snapshot(tree) == before


def test_build_set_does_not_follow_a_planted_file_symlink_out_of_dest(world):
    tmp, home, tree = world
    dest = tmp / "dest"
    dest.mkdir()
    v = victim(tree)
    (dest / "manifest.json").symlink_to(v)
    r = run_build(dest, home)
    assert r.returncode == 2 and "unsafe" in r.stderr, r.stderr
    assert v.read_text() == "TRACKED\n"


@pytest.mark.parametrize("name", ["uasset_summary.json", "lod0.glb.tmp", "lod0.glb"])
def test_uasset_export_does_not_follow_a_planted_symlink_out_of_out(world, name):
    tmp, home, tree = world
    pkg = synthetic_package(tmp)
    out = tmp / "out"
    out.mkdir()
    v = victim(tree)
    (out / name).symlink_to(v)
    r = run_uasset(["export", str(pkg), "--out", str(out)], home, tmp)
    assert r.returncode == 2 and "unsafe" in r.stderr and len(r.stderr.strip().splitlines()) == 1, r.stderr
    assert v.read_text() == "TRACKED\n"


def test_uasset_export_replaces_a_hard_link_instead_of_writing_through_it(world):
    tmp, home, tree = world
    pkg = synthetic_package(tmp)
    out = tmp / "out"
    out.mkdir()
    v = victim(tree)
    os.link(v, out / "uasset_summary.json")
    r = run_uasset(["export", str(pkg), "--out", str(out)], home, tmp)
    assert r.returncode == 0, r.stderr
    assert v.read_text() == "TRACKED\n" and (out / "uasset_summary.json").stat().st_nlink == 1


def test_uasset_scan_does_not_follow_a_planted_symlink_in_a_slug_dir(world):
    tmp, home, tree = world
    pkg = synthetic_package(tmp)
    out = tmp / "outroot"
    slug = out / "Pack1" / U.slugify("SM_Test")
    slug.mkdir(parents=True)
    v = victim(tree)
    (slug / "uasset_summary.json").symlink_to(v)
    run_uasset(["scan", str(pkg.parent.parent), "--csv", rep_csv(tmp), "--out-root", str(out)], home, tmp)
    assert v.read_text() == "TRACKED\n"


@pytest.mark.parametrize("flag", ["--csv", "--jsonl"])
def test_uasset_scan_report_files_refuse_git_dirs_symlinks_and_non_regular(world, flag):
    tmp, home, tree = world
    pkg = synthetic_package(tmp)
    v = victim(tree)
    rep = Path(rep_csv(tmp)).parent  # an ACCEPTED dir: only the target's own check can refuse (REV-FYM-T29r)
    (rep / "lnk.csv").symlink_to(v)
    (rep / "a_dir").mkdir()
    os.mkfifo(rep / "fifo")
    cfg = tree / ".git" / "config"
    cfg.write_text("[core]\n")
    other = ["--csv", rep_csv(tmp)] if flag == "--jsonl" else []
    for target, why in ((cfg, "git repository"), (rep / "lnk.csv", "symlink"), (rep / "a_dir", "single-link"),
                        (rep / "fifo", "single-link")):
        before = snapshot(tmp)
        r = run_uasset(["scan", str(pkg.parent.parent), flag, str(target), *other], home, tmp)
        assert r.returncode == 2 and f"unsafe {flag}" in r.stderr and why in r.stderr, (target, r.stderr)
        assert snapshot(tmp) == before
    assert v.read_text() == "TRACKED\n" and cfg.read_text() == "[core]\n"
    ok = tmp / "fine" / "inv.out"
    ok.parent.mkdir()
    r = run_uasset(["scan", str(pkg.parent.parent), flag, str(ok), *other], home, tmp)
    assert r.returncode == 0 and ok.is_file(), r.stderr


# ---------------------------------------------------------------- FYM-T29r: --csv / --jsonl parent dir goes through check_output_dir

@pytest.mark.parametrize("flag", ["--csv", "--jsonl"])
def test_uasset_scan_report_file_in_a_git_work_tree_is_refused_T9(world, flag):
    """T9: `scan --csv <tracked file of another git tree>` overwrote it; now the parent dir is checked like --out-root."""
    tmp, home, tree = world
    pkg = synthetic_package(tmp)
    v = victim(tree)
    other = ["--csv", rep_csv(tmp)] if flag == "--jsonl" else []
    for target in (v, tree / "new_report.out"):
        before = snapshot(tmp)
        r = run_uasset(["scan", str(pkg.parent.parent), flag, str(target), *other], home, tmp)
        assert r.returncode == 2 and f"unsafe {flag}" in r.stderr and "\n" not in r.stderr.strip(), r.stderr
        assert snapshot(tmp) == before
    assert v.read_text() == "TRACKED\n"


@pytest.mark.parametrize("flag", ["--csv", "--jsonl"])
def test_uasset_scan_report_file_dot_git_config_is_refused_T10(world, flag):
    tmp, home, tree = world
    pkg = synthetic_package(tmp)
    cfg = tree / ".git" / "config"
    cfg.write_text("[core]\n")
    other = ["--csv", rep_csv(tmp)] if flag == "--jsonl" else []
    r = run_uasset(["scan", str(pkg.parent.parent), flag, str(cfg), *other], home, tmp)
    assert r.returncode == 2 and f"unsafe {flag}" in r.stderr
    assert cfg.read_text() == "[core]\n"


@pytest.mark.parametrize("flag", ["--csv", "--jsonl"])
def test_uasset_scan_report_file_symlink_and_hard_link_are_refused_T11(world, flag):
    tmp, home, tree = world
    pkg = synthetic_package(tmp)
    v = victim(tree)
    rep = Path(rep_csv(tmp)).parent  # an ACCEPTED dir, so the parent-dir check cannot mask the link checks
    (rep / "sym.out").symlink_to(v)
    os.link(v, rep / "hard.out")
    (rep / "dangling.out").symlink_to(tree / "new.out")
    other = ["--csv", rep_csv(tmp)] if flag == "--jsonl" else []
    for name, why in (("sym.out", "symlink"), ("hard.out", "single-link"), ("dangling.out", "symlink")):
        r = run_uasset(["scan", str(pkg.parent.parent), flag, str(rep / name), *other], home, tmp)
        assert r.returncode == 2 and f"unsafe {flag}" in r.stderr and why in r.stderr, (name, r.stderr)
    assert v.read_text() == "TRACKED\n" and not (tree / "new.out").exists()


def test_check_output_file_parent_goes_through_check_output_dir(world):
    tmp, home, tree = world
    for bad in (tree / "x.csv", home / "x.csv", tmp / "x.csv", S.REPO / "x.csv", Path("/x.csv")):
        with pytest.raises(S.UnsafeDest):
            S.check_output_file(bad, "--csv")
    (tmp / "ok").mkdir()
    assert S.check_output_file(tmp / "ok" / "fine.csv", "--csv") == tmp / "ok" / "fine.csv"
    assert S.check_output_file(os.devnull, "--csv") == Path(os.devnull)


def test_build_set_refusal_with_a_newline_in_dest_is_one_line_T13(world):
    tmp, home, tree = world
    r = run_build(Path(str(tree / "a") + "\nb"), home)
    assert r.returncode == 2
    assert len(r.stderr.strip().splitlines()) == 1, r.stderr


# ---------------------------------------------------------------- REV-FYM-T29r: write where the check looked; README path works

def test_uasset_a_quoted_tilde_is_written_where_it_was_checked(world):
    """`--out '~/scratch'` was checked as $HOME/scratch but written to ./~/scratch (cwd = a git tree): same for
    --out-root and --csv / --jsonl."""
    tmp, home, tree = world
    pkg = synthetic_package(tmp)
    env = dict(os.environ, HOME=str(home))
    runs = (["export", str(pkg), "--out", "~/scratch/e"],
            ["scan", str(pkg.parent.parent), "--csv", "~/scratch/s/inv.csv", "--jsonl", "~/scratch/s/inv.jsonl",
             "--out-root", "~/scratch/s/o"])
    for args in runs:
        r = subprocess.run([sys.executable, str(UASSET), *args], capture_output=True, text=True, env=env, cwd=tree,
                           timeout=60)
        assert r.returncode == 0, r.stderr
    assert not (tree / "~").exists()
    assert (home / "scratch" / "e" / "lod0.glb").is_file() and (home / "scratch" / "s" / "inv.csv").is_file()
    assert (home / "scratch" / "s" / "inv.jsonl").is_file() and (home / "scratch" / "s" / "o").is_dir()


def test_uasset_scan_readme_report_path_works_on_a_fresh_home(world):
    """scripts/bench/ue/README.md: `--csv ~/.cache/fymesher-bench/inventory.csv` when that directory does not exist
    yet (it failed with ENOENT AFTER the scan had written --out-root and --jsonl)."""
    tmp, home, tree = world
    pkg = synthetic_package(tmp)
    bench = home / ".cache" / "fymesher-bench"
    r = run_uasset(["scan", str(pkg.parent.parent), "--csv", str(bench / "inventory.csv"), "--jsonl",
                    str(bench / "inventory.jsonl")], home, tmp)
    assert r.returncode == 0, r.stderr
    assert (bench / "inventory.csv").is_file() and (bench / "inventory.jsonl").is_file()
