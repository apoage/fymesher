"""FYM-FIX222 (VAL221 must-fix), probe side: spaced names, refused libraries, continuation / backslash references,
bounded lookups, deep JSON. Blender absent."""
from __future__ import annotations

import struct
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bake  # noqa: E402
import model_probe  # noqa: E402
import test_bake as tb  # noqa: E402

OBJ = "mtllib {lib}\nv 0 0 0\nv 1 0 0\nv 0 1 0\nvt 0 0\nvt 1 0\nvt 0 1\nusemtl m\nf 1/1 2/2 3/3\n"


def _obj(d: Path, mtl: str, lib: str = "m.mtl") -> Path:
    d.mkdir(parents=True, exist_ok=True)
    (d / "m.obj").write_text(OBJ.format(lib=lib))
    (d / "m.mtl").write_text(mtl)
    return d / "m.obj"


def _touch(p: Path) -> Path:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(tb._png_bytes())
    return p.resolve()


@pytest.mark.parametrize("line", ["map_Kd my tex.png", "map_Kd -s 1 1 1 my tex.png", 'map_Kd "my tex.png"'])
def test_spaced_base_colour_name_is_found(tmp_path, line):
    _touch(tmp_path / "my tex.png")
    pr = model_probe.probe(_obj(tmp_path, f"newmtl m\n{line}\n"))
    assert pr["base_color_texture"] and not pr["base_color_texture_missing_file"], pr


@pytest.mark.parametrize("lib", ["../out/o.mtl", "abs", "ok.mtl ../out/o.mtl", '"../out/o.mtl"', "link.mtl"])
@pytest.mark.parametrize("side", ["high", "low"])
def test_outside_library_is_refused_and_named(tmp_path, lib, side):
    d = tmp_path / "model"
    d.mkdir()
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / "o.mtl").write_text("newmtl m\nmap_Kd ../model/bake/basecolor.png\n")
    (d / "ok.mtl").write_text("newmtl x\n")
    (d / "link.mtl").symlink_to(tmp_path / "out" / "o.mtl")
    if lib == "abs":
        lib = str(tmp_path / "out" / "o.mtl")
    obj = _obj(d, "newmtl m\n", lib=lib)
    victim = _touch(d / "bake" / "basecolor.png")
    good = tb.write_glb(tmp_path / "g.glb", texture=side == "low")
    hi, lo = (obj, good) if side == "high" else (good, obj)
    r = tb.run_cli("--high", hi, "--low", lo, "--out", d / "bake", "--size", "64", "--maps", "basecolor")
    assert r.returncode == 2 and "outside the model's directory" in r.stderr and "mtllib" in r.stderr, r.stderr
    assert victim.read_bytes() == tb._png_bytes()


def test_commented_outside_library_is_not_refused(tmp_path):
    d = tmp_path / "model"
    (tmp_path / "o.mtl").write_text("newmtl m\n")
    pr = model_probe.probe(_obj(d, "newmtl m\n", lib="m.mtl # ../o.mtl"))
    assert not pr.get("refused_libraries"), pr


@pytest.mark.parametrize("mtl,target", [
    ("newmtl m\nmap_Bump ma\\\nps/n.png\n", "maps/n.png"),
    ("newmtl m\nmap_Bump -bm 1 \\\nmaps/n.png\n", "maps/n.png"),
    ("newmtl m\nmap_Bump \\\nmaps/n.png\n", "maps/n.png"),
    ("newmtl m\nmap_Bump maps\\n.png\n", "maps/n.png"),
    ("newmtl m\nmap_Kd maps\\n.png\n", "maps/n.png"),
])
def test_continuation_and_backslash_references_are_protected(tmp_path, mtl, target):
    t = _touch(tmp_path / target)
    pr = model_probe.probe(_obj(tmp_path, mtl))
    assert str(t) in pr["referenced_files"], pr["referenced_files"]
    if "map_Kd" in mtl:
        assert pr["base_color_texture"], pr


def test_lookups_are_capped(tmp_path, monkeypatch):
    calls = []
    real = model_probe._resolve_ref
    monkeypatch.setattr(model_probe, "_resolve_ref", lambda f, r: calls.append(1) or real(f, r))
    lines = "".join("map_Kd " + " ".join(f"t{i}_{j}" for j in range(256)) + "\n" for i in range(1000))
    t0 = time.monotonic()
    pr = model_probe.probe(_obj(tmp_path, "newmtl m\n" + lines))
    assert time.monotonic() - t0 < 15
    assert len(calls) < 25_000, len(calls)
    assert any("20000" in u for u in pr["unchecked_references"]), pr.get("unchecked_references")


def test_many_plain_materials_stay_below_the_cap(tmp_path):
    mtl = "".join(f"newmtl m{i}\nmap_Kd tex/a{i}.png\nmap_Bump tex/n{i}.png\n" for i in range(2000))
    assert "unchecked_references" not in model_probe.probe(_obj(tmp_path, mtl))


@pytest.mark.parametrize("ext", ["glb", "gltf"])
def test_deep_json_is_refused_cleanly(tmp_path, ext):
    js = b'{"a":' + b"[" * 200_000 + b"]" * 200_000 + b"}"
    js += b" " * (-len(js) % 4)
    p = tmp_path / f"deep.{ext}"
    p.write_bytes(struct.pack("<4sIIII", b"glTF", 2, 20 + len(js), len(js), 0x4E4F534A) + js if ext == "glb" else js)
    with pytest.raises(model_probe.ProbeError):
        model_probe.probe(p)


# --- round 2 (AGY-FIX222-adv-shouldfix-b1ar-review) ---

@pytest.mark.parametrize("lib", [
    '"a.mtl" "../ext/b c.mtl"',  # C1: quoted list, space
    "\\\n../ext/o.mtl",  # C2: continued mtllib
    "../ext/\\\no.mtl",
    "..\\ext\\o.mtl",  # C16: backslashes
    '"a.mtl" "..\\ext\\b c.mtl"',
    "a.mtl ../ext/o#2.mtl",  # '#' inside a listed name is not a comment
])
def test_outside_library_has_no_other_spelling(tmp_path, lib):
    for n in ("o.mtl", "b c.mtl", "o#2.mtl"):
        p = tmp_path / "ext" / n
        p.parent.mkdir(exist_ok=True)
        p.write_text("newmtl m\n")
    pr = model_probe.probe(_obj(tmp_path / "model", "newmtl m\n", lib=lib))
    assert pr.get("refused_libraries"), pr


def test_continued_inside_library_is_read(tmp_path):
    t = _touch(tmp_path / "n.png")
    pr = model_probe.probe(_obj(tmp_path, "newmtl m\nmap_Kd n.png\n", lib="\\\nm.mtl"))
    assert str(t) in pr["referenced_files"] and pr["base_color_texture"], pr


def _count_lookups(monkeypatch) -> list:
    calls = []
    real = model_probe._resolve_ref
    monkeypatch.setattr(model_probe, "_resolve_ref", lambda f, r: calls.append(1) or real(f, r))
    return calls


def test_lookups_after_the_cap_is_spent_are_zero(tmp_path, monkeypatch):  # C4
    calls = _count_lookups(monkeypatch)
    lines = "".join("map_Kd " + " ".join(f"t{i}_{j}" for j in range(256)) + "\n" for i in range(100))
    pr = model_probe.probe(_obj(tmp_path, "newmtl m\n" + lines + "".join(f"map_Kd x{i}\n" for i in range(5000))))
    assert len(calls) <= 20_000, len(calls)
    assert pr["unchecked_references"]


def test_mtllib_lookups_are_capped(tmp_path, monkeypatch):  # C5
    calls = _count_lookups(monkeypatch)
    lines = "".join("mtllib " + " ".join(f"l{i}_{j}" for j in range(256)) + "\n" for i in range(100))
    (tmp_path / "m.obj").write_text(lines + OBJ.format(lib="m.mtl"))
    (tmp_path / "m.mtl").write_text("newmtl m\n")
    pr = model_probe.probe(tmp_path / "m.obj")
    assert len(calls) <= 20_000, len(calls)
    assert any("20000" in u for u in pr["unchecked_references"]), pr.get("unchecked_references")


def test_repeated_mtllib_lines_are_looked_up_once(tmp_path, monkeypatch):
    calls = _count_lookups(monkeypatch)
    (tmp_path / "m.obj").write_text("mtllib a.mtl b.mtl\n" * 30_000 + OBJ.format(lib="m.mtl"))
    (tmp_path / "m.mtl").write_text("newmtl m\n")
    pr = model_probe.probe(tmp_path / "m.obj")
    assert len(calls) < 20 and "unchecked_references" not in pr, (len(calls), pr)


@pytest.mark.parametrize("lib", ['"my lib.mtl"', '"my lib.mtl" # c', '"a.mtl" "my lib.mtl"'])
def test_quoted_library_is_classified(tmp_path, lib):  # C3
    _touch(tmp_path / "tex.png")
    obj = _obj(tmp_path, "newmtl x\n", lib=lib)
    (tmp_path / "a.mtl").write_text("newmtl x\n")
    (tmp_path / "my lib.mtl").write_text("newmtl m\nmap_Kd tex.png\n")
    pr = model_probe.probe(obj)
    assert pr["base_color_texture"] and not pr["base_color_texture_missing_file"], pr
    low = tb.write_glb(tmp_path / "low.glb", texture=False)
    r = tb.run_cli("--high", obj, "--low", low, "--out", tmp_path / "out", "--size", "64", "--maps", "basecolor")
    assert "no base-colour texture" not in r.stderr, r.stderr


# --- round 3 (AGY-FIX240-bake-handling-r2r-review) ---

HASH_LIBS = ["m.mtl # inner.mtl", '"m.mtl" # inner.mtl', "m.mtl # see ../o.mtl inner.mtl",
             "m.mtl # " + "x " * 300 + "inner.mtl"]


@pytest.mark.parametrize("lib", HASH_LIBS)
def test_inside_library_after_a_hash_is_protected(tmp_path, lib):
    (tmp_path / "o.mtl").write_text("newmtl m\n")
    d = tmp_path / "model"
    obj = _obj(d, "newmtl m\n", lib=lib)
    (d / "inner.mtl").write_text("newmtl s\nmap_Kd victim.png\n")
    victim = _touch(d / "victim.png")
    pr = model_probe.probe(obj)
    assert {str(victim), str((d / "inner.mtl").resolve())} <= set(pr["referenced_files"]), pr["referenced_files"]
    assert not pr.get("refused_libraries"), pr


@pytest.mark.parametrize("lib", HASH_LIBS[:2])
def test_bake_does_not_overwrite_a_texture_of_a_library_after_a_hash(tmp_path, monkeypatch, capsys, lib):
    which = []
    monkeypatch.setattr(bake.shutil, "which", lambda *a, **k: which.append(a))  # None: Blender is absent
    d = tmp_path / "model"
    low = _obj(d, "newmtl m\n", lib=lib)
    (d / "inner.mtl").write_text("newmtl s\nmap_Kd bake/basecolor.png\n")
    victim = _touch(d / "bake" / "basecolor.png")
    high = tb.write_glb(tmp_path / "high.glb", texture=True)
    rc = bake.main(["--high", str(high), "--low", str(low), "--out", str(d / "bake"), "--size", "64",
                    "--maps", "basecolor"])
    err = capsys.readouterr().err
    assert rc == 2 and not which and "named by inner.mtl: map_Kd" in err, (rc, which, err)
    assert victim.read_bytes() == tb._png_bytes()


def test_tokens_after_a_hash_count_against_the_cap(tmp_path, monkeypatch):
    calls = _count_lookups(monkeypatch)
    lines = "".join("mtllib m.mtl # " + " ".join(f"l{i}_{j}" for j in range(250)) + "\n" for i in range(100))
    (tmp_path / "m.obj").write_text(lines + OBJ.format(lib="m.mtl"))
    (tmp_path / "m.mtl").write_text("newmtl m\n")
    pr = model_probe.probe(tmp_path / "m.obj")
    assert len(calls) <= 20_000 and any("20000" in u for u in pr["unchecked_references"]), (len(calls), pr)


def test_outside_library_first_named_in_a_comment_is_still_refused(tmp_path):
    (tmp_path / "o.mtl").write_text("newmtl m\n")
    pr = model_probe.probe(_obj(tmp_path / "model", "newmtl m\n", lib="m.mtl # ../o.mtl\nmtllib ../o.mtl"))
    assert pr.get("refused_libraries") == ["../o.mtl"], pr


def test_quoted_library_with_a_quote_inside_is_protected(tmp_path):
    (tmp_path / "m.obj").write_text('mtllib "a"b.mtl"\nv 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n')
    (tmp_path / 'a"b.mtl').write_text("newmtl s\nmap_Kd victim.png\n")
    (tmp_path / "victim.png").write_bytes(b"x")
    assert str((tmp_path / "victim.png").resolve()) in model_probe.probe(tmp_path / "m.obj")["referenced_files"]
