"""FYM-D9P P3-3: fit_check.py says so on stderr when the stored study numbers were requested but are not there
(synthetic dirs only; nothing under the real out/ or any external drive is read or written)."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "study"))
import fit_check  # noqa: E402


def _run(capsys, monkeypatch, tmp_path, *extra, env_out=None):
    ev = tmp_path / "eval"
    ev.mkdir(exist_ok=True)
    if env_out is None:
        monkeypatch.delenv("FYMESHER_OUT", raising=False)
    else:
        monkeypatch.setenv("FYMESHER_OUT", str(env_out))
    rc = fit_check.main(["--eval", str(ev), *extra])
    cap = capsys.readouterr()
    return rc, cap.err


def _stored(root: Path):
    d = root / "attrs_v07"
    d.mkdir(parents=True)
    (d / "metrics.csv").write_text("model,pct,arm,psnr\nm,25,refuse,30.5\n")


def test_missing_explicit_root_warns_once_with_remedy(capsys, monkeypatch, tmp_path):
    missing = tmp_path / "nope"
    rc, err = _run(capsys, monkeypatch, tmp_path, "--stored-root", str(missing))
    assert rc == 0
    assert err.count("stored study numbers") == 1
    assert str(missing) in err and "--measured-only" in err and "--stored-root" in err
    assert not missing.exists()  # nothing was created


def test_empty_root_and_env_default_warn(capsys, monkeypatch, tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    rc, err = _run(capsys, monkeypatch, tmp_path, env_out=empty)  # default root comes from $FYMESHER_OUT
    assert rc == 0 and err.count("stored study numbers") == 1 and str(empty) in err


def test_default_root_without_env_names_the_repo_out_dir(capsys, monkeypatch, tmp_path):
    monkeypatch.setattr(fit_check, "load_stored", lambda root: {})  # whatever the checkout's out/ holds
    rc, err = _run(capsys, monkeypatch, tmp_path)
    assert rc == 0 and err.count("stored study numbers") == 1 and "out" in err


def test_measured_only_never_warns(capsys, monkeypatch, tmp_path):
    rc, err = _run(capsys, monkeypatch, tmp_path, "--measured-only", "--stored-root", str(tmp_path / "nope"))
    assert rc == 0 and err == ""


def test_valid_stored_data_is_silent_and_unchanged(capsys, monkeypatch, tmp_path):
    root = tmp_path / "root"
    _stored(root)
    assert fit_check.load_stored(root) == {("m", 25): {"K": 30.5}}
    rc, err = _run(capsys, monkeypatch, tmp_path, "--stored-root", str(root))
    assert rc == 0 and err == ""


def _results(root: Path, name: str, doc: dict):
    d = root / "bake_study_v02" / "results"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{name}.json").write_text(__import__("json").dumps(doc))


_ERR = {"B1n": {"error": "no B1 bake in the B3 study"}}


def test_error_only_cell_is_not_stored_and_warns_once(capsys, monkeypatch, tmp_path):
    root = tmp_path / "root"
    _results(root, "m", {"model": "m", "cells": {"25": _ERR}})
    assert fit_check.load_stored(root) == {}
    rc, err = _run(capsys, monkeypatch, tmp_path, "--stored-root", str(root))
    assert rc == 0 and err.count("stored study numbers") == 1 and str(root) in err


def test_empty_cell_is_not_stored_and_warns(capsys, monkeypatch, tmp_path):
    root = tmp_path / "root"
    _results(root, "a", {"model": "m", "cells": {"25": {}}})
    assert fit_check.load_stored(root) == {}
    rc, err = _run(capsys, monkeypatch, tmp_path, "--stored-root", str(root))
    assert rc == 0 and err.count("stored study numbers") == 1


def test_mixed_error_and_valid_cells_keep_only_usable_and_stay_silent(capsys, monkeypatch, tmp_path):
    root = tmp_path / "root"
    _results(root, "m", {"model": "m", "cells": {
        "25": _ERR, "10": {"B1n": {"lit": {"psnr": 28.0}}}, "4": {"A2": {"stored": {"lit": {"psnr": 27.0}}}}}})
    assert fit_check.load_stored(root) == {("m", 10): {"B": 28.0}, ("m", 4): {"A": 27.0}}
    rc, err = _run(capsys, monkeypatch, tmp_path, "--stored-root", str(root))
    assert rc == 0 and err == ""


def test_partial_root_csv_only_and_error_results_keeps_k_silent(capsys, monkeypatch, tmp_path):
    root = tmp_path / "root"
    _stored(root)
    _results(root, "m", {"model": "m", "cells": {"25": _ERR, "10": _ERR}})
    assert fit_check.load_stored(root) == {("m", 25): {"K": 30.5}}  # error-only m/10 dropped, m/25 keeps K
    rc, err = _run(capsys, monkeypatch, tmp_path, "--stored-root", str(root))
    assert rc == 0 and err == ""


def test_valid_zero_psnr_is_usable_data(capsys, monkeypatch, tmp_path):
    root = tmp_path / "root"
    _results(root, "m", {"model": "m", "cells": {"25": {"B1n": {"lit": {"psnr": 0.0}}}}})
    assert fit_check.load_stored(root) == {("m", 25): {"B": 0.0}}
    rc, err = _run(capsys, monkeypatch, tmp_path, "--stored-root", str(root))
    assert rc == 0 and err == ""


def test_error_only_cell_does_not_mark_fit_rows_stored(tmp_path):
    root = tmp_path / "root"
    _results(root, "m", {"model": "m", "cells": {"25": _ERR}})
    stored = fit_check.load_stored(root)
    assert ("m", 25) not in stored  # cells() labels rows 'stored' only for keys present in this dict
