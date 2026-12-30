"""FIX60: the fidelity filter of `analyse_program` must not accept a program that starts with a subtraction.

The search and the pruning pass only build programs whose first op is add. Dropping a rejected term can expose
several leading subtractions, and all of them must go (they subtract from nothing).
"""
import numpy as np
import pytest

import program_search as PS

ADD, SUB = 0, 1


def _cube():
    V = np.array([[x, y, z] for x in (0.0, 1.0) for y in (0.0, 1.0) for z in (0.0, 1.0)])
    F = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1],
                  [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])
    return V, F


def _analyse(monkeypatch, ops, bad):
    """Run the real filter on a fixed program: term i has op ops[i]; the terms in `bad` fail fidelity."""
    def occupancy(spec, P, cell):
        out = np.zeros(len(P), bool)
        out[20 * spec["id"]:20 * spec["id"] + 20] = True  # disjoint, so hypothesis dedupe keeps every term
        return out

    monkeypatch.setattr(PS, "load_obj", lambda mesh: _cube())
    monkeypatch.setattr(PS, "generate", lambda res, Vb, h, curve_profiles=True: [
        {"src": f"t{i}", "spec": {"type": "extrusion", "id": i}} for i in range(len(ops))])
    monkeypatch.setattr(PS, "occupancy", occupancy)
    monkeypatch.setattr(PS, "beam_search",
                        lambda Hp, Tp, nT, lam, beam: {"prog": [[i, op] for i, op in enumerate(ops)]})
    monkeypatch.setattr(PS, "term_fidelity", lambda specs, tree, h, cell: [
        {"exact": spec["id"] not in bad} for spec, _ in specs])
    return PS.analyse_program("unused.obj", {}, lambdas=(PS.LAMBDA_DEFAULT,), beams=(1,), hidden=False,
                              refine=False)


@pytest.mark.parametrize("ops, bad, accepted", [
    ((ADD, SUB, SUB), {0}, []),
    ((ADD, SUB, SUB, ADD), {0}, [3]),
    ((ADD, SUB, SUB, SUB, ADD, SUB), {0}, [4, 5]),
])
def test_all_leading_subtractions_are_dropped(monkeypatch, ops, bad, accepted):
    out = _analyse(monkeypatch, ops, bad)
    assert out["accepted_terms"] == accepted


@pytest.mark.parametrize("ops, bad, accepted", [
    ((ADD, SUB, SUB), set(), [0, 1, 2]),
    ((ADD, SUB, SUB), {1}, [0, 2]),
    ((ADD, SUB, ADD), {0}, [2]),
    ((ADD, ADD, SUB), {0}, [1, 2]),
])
def test_valid_accepted_programs_are_unchanged(monkeypatch, ops, bad, accepted):
    out = _analyse(monkeypatch, ops, bad)
    assert out["accepted_terms"] == accepted
