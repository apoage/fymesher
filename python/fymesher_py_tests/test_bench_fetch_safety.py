"""FYM-B0r: the benchmark fetch scripts (scripts/bench) must never write outside their destination.

Every test builds a tiny world in tmp_path (sources, a sentinel tree `outside/`, an empty destination), runs the
script with a hostile manifest / destination, and then checks: non-zero exit, an "unsafe" diagnostic, and an
unchanged snapshot of everything under tmp_path except the destination (paths, types, sizes, mtimes, link
targets). Positive controls show the same command line works with a benign manifest, so a refusal is never just an
argparse error. Sources are file:// paths and pre-placed archives: no network is needed (the size-cap test uses a
loopback HTTP server).
"""

from __future__ import annotations

import hashlib
import http.server
import io
import json
import os
import subprocess
import sys
import tarfile
import threading
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

import pytest

BENCH = Path(__file__).resolve().parents[2] / "scripts" / "bench"
sys.path.insert(0, str(BENCH))
import fetch_models as fm  # noqa: E402

OBJ = b"v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n"
PLY = (b"ply\nformat ascii 1.0\nelement vertex 3\nproperty float x\nproperty float y\nproperty float z\n"
       b"element face 1\nproperty list uchar int vertex_indices\nend_header\n0 0 0\n1 0 0\n0 1 0\n3 0 1 2\n")


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def snapshot(root: Path, exclude: Path) -> dict:
    out = {}
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        d = Path(dirpath)
        if d == exclude or d.is_relative_to(exclude):
            dirnames[:] = []
            continue
        for n in dirnames + filenames:
            p = d / n
            if p == exclude or (d == root and n == "manifest.json"):  # the test's own input, written after freeze()
                continue
            st = p.lstat()
            link = os.readlink(p) if p.is_symlink() else None
            out[str(p.relative_to(root))] = (st.st_mode, st.st_size if not p.is_dir() else 0, st.st_mtime_ns, link)
    return out


class World:
    def __init__(self, tmp: Path):
        self.tmp = tmp
        self.src = tmp / "src"
        self.src.mkdir()
        self.obj = self.src / "model.obj"
        self.obj.write_bytes(OBJ)
        self.ply = self.src / "model.ply"
        self.ply.write_bytes(PLY)
        self.outside = tmp / "outside"
        (self.outside / "deep" / "er").mkdir(parents=True)
        (self.outside / "sentinel.txt").write_text("keep\n")
        self.dest = tmp / "dest"
        self.dest.mkdir()
        self.before = None

    def model(self, **kw) -> dict:
        m = {"id": "m1", "classes": ["x"], "url": self.obj.as_uri(), "licence": "test", "format": "obj",
             "sha256": sha(OBJ), "bytes": len(OBJ)}
        m.update(kw)
        return m

    def manifest(self, models: list[dict], name: str = "manifest.json") -> Path:
        p = self.tmp / name
        p.write_text(json.dumps({"models": models}))
        return p

    def private(self, models: list[dict]) -> None:
        (self.dest / "private").mkdir(exist_ok=True)
        (self.dest / "private" / "models.local.json").write_text(json.dumps({"models": models}))

    def freeze(self) -> None:
        self.before = snapshot(self.tmp, self.dest)

    def unchanged(self) -> None:
        after = snapshot(self.tmp, self.dest)
        added = sorted(set(after) - set(self.before))
        changed = sorted(k for k in set(after) & set(self.before) if after[k] != self.before[k])
        removed = sorted(set(self.before) - set(after))
        assert not (added or changed or removed), f"written outside dest: added={added} changed={changed} " \
                                                  f"removed={removed}"


@pytest.fixture
def w(tmp_path):
    return World(tmp_path)


def run(script: str, *args, env_extra: dict | None = None) -> subprocess.CompletedProcess:
    env = {k: v for k, v in os.environ.items() if k != "FYMESHER_BENCH_DIR"}
    env.update(env_extra or {})
    return subprocess.run([sys.executable, str(BENCH / script), *map(str, args)], capture_output=True, text=True,
                          timeout=120, env=env)


def fetch_public(w: World, models: list[dict], *extra) -> subprocess.CompletedProcess:
    return run("fetch_models.py", "--manifest", w.manifest(models), "--dest", w.dest, "--allow-file-urls", *extra)


def fetch_private(w: World, models: list[dict], *extra) -> subprocess.CompletedProcess:
    w.private(models)
    return run("fetch_models.py", "--manifest", w.manifest([]), "--dest", w.dest, "--private", *extra)


def refused(w: World, r: subprocess.CompletedProcess) -> None:
    assert r.returncode != 0, f"rc 0, expected a refusal\n{r.stderr}"
    assert "unsafe" in r.stderr, r.stderr
    w.unchanged()


# ------------------------------------------------------------------------------------------------ controls

def test_control_public_and_private_fetch_and_rerun(w):
    pub = [w.model()]
    priv = [w.model(id="p1", group="scans", url=w.ply.as_uri(), format="ply", sha256=sha(PLY), bytes=len(PLY),
                    convert="ply_to_obj", load_path="private/converted/p1.obj")]
    w.private(priv)
    args = ("--manifest", w.manifest(pub), "--dest", w.dest, "--allow-file-urls", "--private")
    w.freeze()
    r = run("fetch_models.py", *args)
    assert r.returncode == 0, r.stderr
    assert (w.dest / "raw" / "m1" / "model.obj").read_bytes() == OBJ
    assert (w.dest / "private" / "scans" / "p1" / "model.ply").read_bytes() == PLY
    assert "f 1 2 3" in (w.dest / "private" / "converted" / "p1.obj").read_text()
    r2 = run("fetch_models.py", *args)
    assert r2.returncode == 0, r2.stderr
    st = json.loads(r2.stdout)
    assert (st["downloaded"], st["copied"], st["converted"], st["verified"]) == (0, 0, 0, 2)
    w.unchanged()
    assert not list(w.dest.rglob("*.part")) and not list(w.dest.rglob("*.bad"))


# ------------------------------------------------------------------------------------------------ M1: manifest fields

@pytest.mark.parametrize("field,value", [
    ("id", "../../outside/id_escape"),
    ("id", "/ABS/id_escape"),
    ("file_name", "../../../outside/fn_escape.obj"),
    ("file_name", "/ABS/fn_escape.obj"),
    ("id", ""),
    ("id", "a/b"),
    ("id", "x" * 200),
    ("file_name", ".."),
])
def test_public_name_fields(w, field, value):
    value = value.replace("/ABS", str(w.outside))
    w.freeze()
    refused(w, fetch_public(w, [w.model(**{field: value})]))


def test_private_group_escape(w):
    w.freeze()
    refused(w, fetch_private(w, [w.model(group="../../outside/grp")]))


def test_absolute_load_path_with_ply_convert(w):
    w.freeze()
    m = w.model(url=w.ply.as_uri(), format="ply", sha256=sha(PLY), bytes=len(PLY), convert="ply_to_obj",
                load_path=str(w.outside / "abs_escape.obj"))
    refused(w, fetch_public(w, [m]))


def test_relative_load_path_into_a_git_tree(w):
    repo = w.tmp / "fakerepo"
    (repo / ".git").mkdir(parents=True)
    (repo / "scripts").mkdir()
    w.freeze()
    m = w.model(url=w.ply.as_uri(), format="ply", sha256=sha(PLY), bytes=len(PLY), convert="ply_to_obj",
                load_path="../fakerepo/scripts/ESCAPED.obj")
    refused(w, fetch_public(w, [m]))


def test_gltf_strip_load_path_escape(w):
    g = w.src / "m.gltf"
    g.write_text(json.dumps({"asset": {"version": "2.0"}, "buffers": [], "meshes": []}))
    w.freeze()
    m = w.model(url=g.as_uri(), format="gltf", sha256=sha(g.read_bytes()), bytes=g.stat().st_size,
                load_path="converted/../../outside/g.gltf")
    refused(w, fetch_public(w, [m]))


# ------------------------------------------------------------------------------------------------ FYM-T26: raw glTF

def _gltf_world(w: World) -> dict:
    g = w.src / "m.gltf"
    g.write_text(json.dumps({"asset": {"version": "2.0"}, "buffers": [{"uri": "m.bin", "byteLength": 1}],
                             "images": [{"uri": "absent.png"}]}))
    (w.src / "m.bin").write_bytes(b"\0")
    return w.model(url=g.as_uri(), format="gltf", sha256=sha(g.read_bytes()), bytes=g.stat().st_size,
                   extra_files=[{"url": (w.src / "m.bin").as_uri(), "name": "m.bin", "sha256": sha(b"\0"),
                                 "bytes": 1}])


def test_t26_gltf_load_path_is_the_raw_file_and_no_gltf_copy_is_written(w):
    m = _gltf_world(w)
    r = fetch_public(w, [m])
    assert r.returncode == 0, r.stderr
    assert (w.dest / "raw" / "m1" / "m.gltf").is_file() and (w.dest / "raw" / "m1" / "m.bin").is_file()
    assert [p.relative_to(w.dest).as_posix()
                                           for p in w.dest.rglob("*.gltf")] == ["raw/m1/m.gltf"]
    assert not (w.dest / "converted").exists() or not any((w.dest / "converted").iterdir())
    paths = fetch_public(w, [m], "--paths")
    assert paths.returncode == 0 and paths.stdout.split("\t")[-1].strip() == str(w.dest / "raw" / "m1" / "m.gltf")


def test_t26_gltf_strip_images_is_refused(w):
    m = _gltf_world(w)
    m["convert"] = "gltf_strip_images"
    w.freeze()
    r = fetch_public(w, [m])
    assert r.returncode == 2 and "gltf_strip_images" in r.stderr, r.stderr
    w.unchanged()


def test_t26_stale_converted_gltf_is_ignored_and_not_deleted(w):
    m = _gltf_world(w)
    (w.dest / "converted").mkdir()
    stale = w.dest / "converted" / "m1.gltf"
    stale.write_text("{}")
    r = fetch_public(w, [m])
    assert r.returncode == 0, r.stderr
    assert "stale converted/*.gltf" in r.stderr and "left in place" in r.stderr
    assert stale.read_text() == "{}"
    paths = fetch_public(w, [m], "--paths")
    assert paths.stdout.split("\t")[-1].strip() == str(w.dest / "raw" / "m1" / "m.gltf")


def test_t26_committed_manifest_loads_gltf_from_raw():
    doc = json.loads((BENCH / "models.json").read_text(encoding="utf-8"))
    dest = Path("/nonexistent-dest")
    n = 0
    for m in doc["models"]:
        assert m.get("convert") != "gltf_strip_images", m["id"]
        if m["format"] == "gltf":
            n += 1
            assert fm.load_path(dest, m) == dest / "raw" / m["id"] / fm.raw_name(m), m["id"]
    assert n >= 15


def test_extra_file_name_escape(w):
    w.freeze()
    m = w.model(extra_files=[{"url": w.ply.as_uri(), "name": "../../../outside/extra.bin"}])
    refused(w, fetch_public(w, [m]))


# ------------------------------------------------------------------------------------------------ symlinks in dest

def test_symlinked_dir_in_dest(w):
    (w.dest / "raw").symlink_to(w.outside / "deep", target_is_directory=True)
    w.freeze()
    refused(w, fetch_public(w, [w.model()]))


def test_symlinked_raw_file_in_dest(w):
    (w.dest / "raw" / "m1").mkdir(parents=True)
    (w.dest / "raw" / "m1" / "model.obj").symlink_to(w.outside / "sentinel.txt")
    w.freeze()
    refused(w, fetch_public(w, [w.model()]))


def test_symlinked_part_file_in_dest(w):
    (w.dest / "converted").mkdir(parents=True)
    (w.dest / "converted" / "m1.obj.part").symlink_to(w.outside / "sentinel.txt")
    w.freeze()
    m = w.model(url=w.ply.as_uri(), format="ply", sha256=sha(PLY), bytes=len(PLY), convert="ply_to_obj")
    refused(w, fetch_public(w, [m]))


# ------------------------------------------------------------------------------------------------ archives

HTTPS_ARC = "https://example.invalid/pack.{ext}"


def zip_bytes(entries: list[tuple[str, bytes, int | None]], comment: bytes = b"") -> bytes:
    bio = io.BytesIO()
    with zipfile.ZipFile(bio, "w") as z:
        z.comment = comment
        for name, data, mode in entries:
            zi = zipfile.ZipInfo(name)
            if mode is not None:
                zi.external_attr = mode << 16
            z.writestr(zi, data)
    return bio.getvalue()


def tar_bytes(entries: list[tuple[str, bytes | None, str | None]]) -> bytes:
    bio = io.BytesIO()
    with tarfile.open(fileobj=bio, mode="w") as t:
        for name, data, link in entries:
            ti = tarfile.TarInfo(name)
            if link is not None:
                ti.type = tarfile.SYMTYPE
                ti.linkname = link
                t.addfile(ti)
            else:
                ti.size = len(data)
                t.addfile(ti, io.BytesIO(data))
    return bio.getvalue()


def place_archive(w: World, data: bytes, ext: str, **kw) -> dict:
    url = HTTPS_ARC.format(ext=ext)
    m = w.model(url=url, archive_sha256=sha(data), archive_bytes=len(data), **kw)
    arc = fm.archive_path(w.dest, m)
    arc.parent.mkdir(parents=True, exist_ok=True)
    arc.write_bytes(data)
    return m


@pytest.mark.parametrize("member", ["../x.obj", "/ABS/x.obj", "a/../../x.obj"])
def test_archive_member_traversal(w, member):
    member = member.replace("/ABS", str(w.outside))
    m = place_archive(w, tar_bytes([(member, OBJ, None)]), "tar", archive_member=member)
    w.freeze()
    refused(w, run("fetch_models.py", "--manifest", w.manifest([m]), "--dest", w.dest))


def test_archive_member_is_a_tar_symlink(w):
    m = place_archive(w, tar_bytes([("model.obj", None, str(w.outside / "sentinel.txt"))]), "tar",
                      archive_member="model.obj")
    w.freeze()
    refused(w, run("fetch_models.py", "--manifest", w.manifest([m]), "--dest", w.dest))
    assert not (w.dest / "raw" / "m1" / "model.obj").exists()


def test_archive_member_is_a_zip_symlink(w):
    m = place_archive(w, zip_bytes([("model.obj", str(w.outside / "sentinel.txt").encode(), 0o120777)]), "zip",
                      archive_member="model.obj")
    w.freeze()
    refused(w, run("fetch_models.py", "--manifest", w.manifest([m]), "--dest", w.dest))
    assert not (w.dest / "raw" / "m1" / "model.obj").exists()


def test_archive_control_extracts(w):
    m = place_archive(w, zip_bytes([("dir/model.obj", OBJ, None)]), "zip", archive_member="dir/model.obj")
    w.freeze()
    r = run("fetch_models.py", "--manifest", w.manifest([m]), "--dest", w.dest)
    assert r.returncode == 0, r.stderr
    assert (w.dest / "raw" / "m1" / "model.obj").read_bytes() == OBJ
    w.unchanged()


def test_s1_archive_verified_before_extraction(w):
    data = zip_bytes([("model.obj", OBJ, None)], comment=b"pinned")
    m = place_archive(w, data, "zip", archive_member="model.obj")
    arc = fm.archive_path(w.dest, m)
    flipped = bytearray(data)
    flipped[-1] ^= 0x20  # same size, still a valid zip (last byte of the comment): only the pin can tell
    arc.write_bytes(bytes(flipped))
    w.freeze()
    r = run("fetch_models.py", "--manifest", w.manifest([m]), "--dest", w.dest)
    assert r.returncode == 1, r.stderr
    assert "sha256" in r.stderr
    assert not (w.dest / "raw" / "m1" / "model.obj").exists(), "extracted from an archive that failed its pin"
    assert not list(w.dest.rglob("model.obj*"))
    w.unchanged()


def test_s1_member_verified_before_rename(w):
    data = zip_bytes([("model.obj", OBJ, None)])
    m = place_archive(w, data, "zip", archive_member="model.obj")
    m["sha256"] = "0" * 64
    w.freeze()
    r = run("fetch_models.py", "--manifest", w.manifest([m]), "--dest", w.dest)
    assert r.returncode == 1, r.stderr
    assert not (w.dest / "raw" / "m1" / "model.obj").exists()
    w.unchanged()


# ------------------------------------------------------------------------------------------------ S3: destination

def test_dest_inside_a_git_tree(w):
    repo = w.tmp / "fakerepo"
    (repo / ".git").mkdir(parents=True)
    w.freeze()
    r = run("fetch_models.py", "--manifest", w.manifest([w.model()]), "--allow-file-urls", "--dest",
            repo / "sub" / "bench")
    refused(w, r)
    assert not (repo / "sub").exists()


@pytest.mark.parametrize("root", ["/run/media", "/media", "/mnt"])
def test_dest_on_a_mounted_drive(w, root):
    w.freeze()
    r = run("fetch_models.py", "--manifest", w.manifest([w.model()]), "--allow-file-urls", "--list", "--dest",
            f"{root}/fymesher-test-does-not-exist/bench")
    refused(w, r)


def test_dest_under_a_file_source_dir(w):
    w.freeze()
    r = run("fetch_models.py", "--manifest", w.manifest([w.model()]), "--allow-file-urls", "--dest",
            w.src / "bench")
    refused(w, r)
    assert not (w.src / "bench").exists()


def test_private_source_dir_is_never_an_output(w):
    # a private source that lives inside dest: the converted copy may not land next to it
    sdir = w.dest / "private" / "ue" / "a"
    sdir.mkdir(parents=True)
    (sdir / "model.ply").write_bytes(PLY)
    before = snapshot(sdir, w.tmp / "nothing")
    w.freeze()
    m = w.model(group="scans", url=(sdir / "model.ply").as_uri(), format="ply", sha256=sha(PLY), bytes=len(PLY),
                convert="ply_to_obj", load_path="private/ue/a/model.obj")
    refused(w, fetch_private(w, [m]))
    assert snapshot(sdir, w.tmp / "nothing") == before


# ------------------------------------------------------------------------------------------------ S2: schemes

@pytest.mark.parametrize("url", ["http://example.invalid/m.obj", "ftp://example.invalid/m.obj", "FILE"])
def test_public_manifest_https_only(w, url):
    url = w.obj.as_uri() if url == "FILE" else url
    w.freeze()
    r = run("fetch_models.py", "--manifest", w.manifest([w.model(url=url)]), "--dest", w.dest, "--list")
    refused(w, r)


def test_public_extra_url_https_only(w):
    w.freeze()
    m = w.model(url="https://example.invalid/m.obj", extra_files=[{"url": "http://example.invalid/b.bin",
                                                                   "name": "b.bin"}])
    refused(w, run("fetch_models.py", "--manifest", w.manifest([m]), "--dest", w.dest, "--list"))


def test_https_to_http_redirect_refused():
    h = fm.NoDowngradeRedirect()
    req = urllib.request.Request("https://example.invalid/a")
    with pytest.raises(urllib.error.HTTPError, match="unsafe"):
        h.redirect_request(req, None, 302, "Found", {}, "http://example.invalid/b")
    ok = h.redirect_request(req, None, 302, "Found", {}, "https://mirror.invalid/b")
    assert ok.full_url == "https://mirror.invalid/b"


# ------------------------------------------------------------------------------------------------ NOTES: size cap

def test_size_cap_abort_removes_part(w, monkeypatch):
    body = b"x" * 5000

    class H(http.server.BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            self.send_response(200)
            self.end_headers()  # no Content-Length: the cap must trip while streaming
            self.wfile.write(body)

        def log_message(self, *a):
            pass

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        monkeypatch.setattr(fm, "LARGE", 1000)
        monkeypatch.setattr(fm, "PAUSE", 0.0)
        out = fm.safe_target(w.dest, "raw", "m1", "big.obj")
        with pytest.raises(fm.FetchError, match="500 MB|limit"):
            fm.http_get(f"http://127.0.0.1:{srv.server_port}/big.obj", out, False, None, w.dest)
    finally:
        srv.shutdown()
    assert not out.exists()
    assert not list(w.dest.rglob("*.part"))


# ------------------------------------------------------------------------------------------------ helper unit tests

def test_safe_target_unit(tmp_path):
    d = tmp_path / "d"
    d.mkdir()
    assert fm.safe_target(d, "raw", "a", "b.obj") == (d / "raw" / "a" / "b.obj").resolve()
    for parts in (("..", "x"), ("/etc/passwd",), ("raw/../../x",), ()):
        with pytest.raises(fm.FetchError, match="unsafe"):
            fm.safe_target(d, *parts)
    (d / "l").symlink_to(tmp_path)
    with pytest.raises(fm.FetchError, match="unsafe"):
        fm.safe_target(d, "l", "x")


def test_blender_job_outputs(w):
    good = {"id": "b1", "src": str(w.obj), "out_dir": str(w.dest / "converted")}
    obj, glb = fm.blender_job_outputs(good)
    assert obj.parent == (w.dest / "converted").resolve() and obj.name == "b1.obj" and glb.name == "b1_tri.glb"
    repo = w.tmp / "fakerepo"
    (repo / ".git").mkdir(parents=True)
    for bad in ({**good, "id": "../../outside/b"}, {**good, "id": str(w.outside / "b")},
                {**good, "out_dir": str(repo / "x")}, {**good, "out_dir": str(w.src / "conv")},
                {**good, "out_dir": str(Path("/run/media") / "nope")}):
        with pytest.raises(fm.FetchError, match="unsafe"):
            fm.blender_job_outputs(bad)


def test_census_refuses_unsafe_raw_dir(w):
    repo = w.tmp / "fakerepo"
    (repo / ".git").mkdir(parents=True)
    w.freeze()
    r = run("census.py", "--out", w.dest / "c.csv", "--dest", w.dest, "--raw-dir", repo / "raw", "--id",
            "crane-spot", "--bin", "/nonexistent")
    refused(w, r)


def test_scan_inventory_out_guard(w):
    repo = w.tmp / "fakerepo"
    (repo / ".git").mkdir(parents=True)
    (w.dest / "inv.csv").symlink_to(w.outside / "sentinel.txt")
    w.freeze()
    for out in (repo / "inv.csv", w.dest / "inv.csv", w.src / "inv.csv"):
        r = run("scan_inventory.py", w.src, "--out", out)
        assert r.returncode != 0, (out, r.stderr)
        assert "unsafe" in r.stderr or "refusing" in r.stderr, r.stderr
    w.unchanged()
    assert not (repo / "inv.csv").exists()
    r = run("scan_inventory.py", w.src, "--out", w.dest / "ok.csv")
    assert r.returncode == 0, r.stderr
    assert "model.ply" in (w.dest / "ok.csv").read_text()
    w.unchanged()


def test_list_still_works_with_the_real_manifests(tmp_path, monkeypatch, capsys):
    import socket
    # run() enforces a generous 120s subprocess timeout (>= 20x the ~0.1s idle time)
    r = run("fetch_models.py", "--list", "--dest", tmp_path / "bench")
    assert r.returncode == 0, r.stderr
    assert "120 models" in r.stdout

    # In-process check: --list must not make any network calls
    def no_net(*_a, **_kw):
        raise AssertionError("fetch_models.py --list attempted a network call")

    monkeypatch.setattr(urllib.request, "urlopen", no_net)
    monkeypatch.setattr(socket, "create_connection", no_net)
    rc = fm.main(["--list", "--dest", str(tmp_path / "bench_inproc")])
    out = capsys.readouterr().out
    assert rc == 0 and "120 models" in out


# ------------------------------------------------------------------------------------------------ FYM-B0s (M1r, S1r, S2r)

def _fake_git_in_dest(w: World) -> Path:
    proj = w.dest / "proj"
    (proj / ".git").mkdir(parents=True)
    (proj / "scripts").mkdir()
    return proj


def _ply_model(w: World, **kw) -> dict:
    return w.model(url=w.ply.as_uri(), format="ply", sha256=sha(PLY), bytes=len(PLY), convert="ply_to_obj", **kw)


def test_a12_load_path_into_a_git_tree_nested_in_dest(w):
    proj = _fake_git_in_dest(w)
    w.freeze()
    r = fetch_public(w, [_ply_model(w, load_path="proj/scripts/ESC.obj")])
    assert r.returncode != 0 and "unsafe" in r.stderr, r.stderr
    assert not (proj / "scripts" / "ESC.obj").exists()
    w.unchanged()


def test_a12b_symlink_in_dest_into_a_nested_git_tree(w):
    proj = _fake_git_in_dest(w)
    (w.dest / "raw").symlink_to(proj)  # pre-existing dest/raw -> dest/proj
    w.freeze()
    r = fetch_public(w, [w.model()])
    assert r.returncode != 0, r.stderr
    assert "unsafe" in r.stderr or "FAILED" in r.stderr, r.stderr
    assert not list(proj.rglob("model.obj*")), "written into the git tree"
    w.unchanged()


@pytest.mark.parametrize("lp", ["media/user/x.obj", "scripts/ESC.obj", "x/y.obj"])
def test_multipart_load_path_must_start_with_a_layout_dir(w, lp):
    w.freeze()
    refused(w, fetch_public(w, [_ply_model(w, load_path=lp)]))
    assert not (w.dest / lp.split("/")[0]).exists()


def test_layout_load_paths_still_work(w):
    r = fetch_public(w, [_ply_model(w, load_path="converted/deep/er.obj")])
    assert r.returncode == 0, r.stderr
    assert (w.dest / "converted" / "deep" / "er.obj").exists()


def test_dest_inside_a_bare_git_repo(w):
    """FYM-T41 (B0s S1): a bare repository (HEAD + objects/ + refs/, no .git entry) is a git tree too."""
    import subprocess as sp
    bare = w.tmp / "bare.git"
    sp.run(["git", "init", "--bare", "-q", str(bare)], check=True)
    w.freeze()
    r = run("fetch_models.py", "--manifest", w.manifest([w.model()]), "--allow-file-urls", "--dest",
            bare / "sub" / "bench")
    refused(w, r)
    assert not (bare / "sub").exists()
    with pytest.raises(fm.FetchError, match="git"):
        fm.check_dest(bare / "sub" / "bench")
    top = w.tmp / "top2"
    top.mkdir()
    sp.run(["git", "init", "--bare", "-q", str(top / "n.git")], check=True)
    with pytest.raises(fm.FetchError, match="git work tree"):  # a bare repo nested in dest
        fm.safe_target(top, "n.git", "objects", "x.obj")


def test_dest_that_is_an_ancestor_of_a_repo(w):
    top = w.tmp / "top"
    (top / "fake" / ".git").mkdir(parents=True)
    w.freeze()
    # check_dest cannot know every nested tree; safe_target refuses any target below one, whatever dest is
    with pytest.raises(fm.FetchError, match="git work tree"):
        fm.safe_target(top, "fake", "scripts", "x.obj")
    w.unchanged()


@pytest.mark.parametrize("d", ["/", "/run", "/media", "~", "/home"])
def test_forbidden_ancestor_dests_refused_without_writing(w, d):
    d = os.path.expanduser(d)
    w.freeze()
    for flag in ("--paths", "--list"):
        r = run("fetch_models.py", "--dest", d, flag)
        assert r.returncode == 2 and "unsafe" in r.stderr, (d, flag, r.stderr)
    w.unchanged()


def test_repo_ancestor_dest_refused():
    r = run("fetch_models.py", "--dest", fm.REPO.parent, "--paths")
    assert r.returncode == 2 and "unsafe" in r.stderr, r.stderr


def test_symlink_loop_is_a_typed_error(w):
    (w.dest / "converted").mkdir()
    (w.dest / "converted" / "loop").symlink_to("loop")
    with pytest.raises(fm.FetchError, match="unsafe"):
        fm.safe_target(w.dest, "converted", "loop", "x.obj")


def test_control_characters_in_paths_refused(w):
    w.freeze()
    refused(w, fetch_public(w, [_ply_model(w, load_path="converted/a\nb.obj")]))


def test_s1r_hardlinked_part_is_not_written_through(w):
    sentinel = w.outside / "sentinel.txt"
    (w.dest / "converted").mkdir()
    os.link(sentinel, w.dest / "converted" / "m1.obj.part")
    w.freeze()
    r = fetch_public(w, [_ply_model(w, load_path="converted/m1.obj")])
    assert r.returncode == 0, r.stderr
    assert sentinel.read_text() == "keep\n"
    assert "f 1 2 3" in (w.dest / "converted" / "m1.obj").read_text()
    # the raw copy too
    (w.dest / "raw" / "m1").mkdir(parents=True, exist_ok=True)
    (w.dest / "raw" / "m1" / "model.obj").unlink(missing_ok=True)
    os.link(sentinel, w.dest / "raw" / "m1" / "model.obj.part")
    r = fetch_public(w, [w.model()])
    assert r.returncode == 0, r.stderr
    assert sentinel.read_text() == "keep\n"
    assert (w.dest / "raw" / "m1" / "model.obj").read_bytes() == OBJ


def test_s1r_http_resume_does_not_append_through_a_hardlink(w):
    class H(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            rng = self.headers.get("Range")
            if rng:
                self.send_response(206)
                start = int(rng.split("=")[1].rstrip("-"))
                body = OBJ[start:]
                self.send_header("Content-Range", f"bytes {start}-{len(OBJ) - 1}/{len(OBJ)}")
            else:
                self.send_response(200)
                body = OBJ
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass

    srv = http.server.HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        sentinel = w.outside / "sentinel.txt"
        out = w.dest / "raw" / "m1" / "model.obj"
        out.parent.mkdir(parents=True)
        os.link(sentinel, str(out) + ".part")
        fm.PAUSE = 0
        part = fm.http_get(f"http://127.0.0.1:{srv.server_port}/model.obj", out, False, None, w.dest)
        assert sentinel.read_text() == "keep\n"
        assert part.read_bytes() == OBJ
    finally:
        srv.shutdown()


def test_s2r_ply_to_obj_standalone_dest_guard(w):
    repo = w.tmp / "fakerepo"
    (repo / ".git").mkdir(parents=True)
    w.freeze()
    for dst in (repo / "x.obj", w.src / "x.obj", Path("/run/media") / "nope/x.obj"):
        r = run("ply_to_obj.py", w.ply, dst)
        assert r.returncode != 0 and "unsafe" in r.stderr, (dst, r.stderr)
    assert not (repo / "x.obj").exists() and not (w.src / "x.obj").exists()
    w.unchanged()
    ok = run("ply_to_obj.py", w.ply, w.dest / "ok.obj")
    assert ok.returncode == 0, ok.stderr
    forced = run("ply_to_obj.py", w.ply, w.src / "forced.obj", "--force-outside")
    assert forced.returncode == 0 and (w.src / "forced.obj").exists(), forced.stderr
