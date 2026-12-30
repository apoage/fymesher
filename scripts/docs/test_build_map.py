#!/usr/bin/env python3
"""Tests for scripts/docs/build_map.py (stdlib unittest, also runnable via pytest)."""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from html.parser import HTMLParser
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SCRIPTS_DOCS = Path(__file__).resolve().parent
if str(SCRIPTS_DOCS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DOCS))

import build_map  # noqa: E402


def _collect_disk_tree_leaf_ids(repo: Path) -> set[str]:
    """Independently walk every recipes/tree/*.json (excluding budgets/topology_rules) for leaf ids."""
    leaves: set[str] = set()
    for p in sorted((repo / "recipes/tree").glob("*.json")):
        if p.name in ("budgets.json", "topology_rules.json"):
            continue
        raw = json.loads(p.read_text(encoding="utf-8"))
        tid = p.stem.replace("_tree", "")
        if isinstance(raw.get("root"), dict):
            def walk(n: dict) -> None:
                if n.get("candidates") or not n.get("branches"):
                    leaves.add(f"{tid}:{n['id']}")
                for b in n.get("branches") or []:
                    if isinstance(b.get("node"), dict):
                        walk(b["node"])
            walk(raw["root"])
        elif isinstance(raw.get("nodes"), list):
            for n in raw["nodes"]:
                if n.get("candidates") or not n.get("branches"):
                    leaves.add(f"{tid}:{n['id']}")
    return leaves


class TestBuildMap(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.cli_bin = build_map.resolve_cli_bin(None, REPO)

    def test_generator_runs_and_is_deterministic(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            d1, h1 = td_p / "d1.json", td_p / "h1.html"
            d2, h2 = td_p / "d2.json", td_p / "h2.html"
            base_argv = ["--git-sha", "testsha"]
            if self.cli_bin:
                base_argv += ["--cli-bin", self.cli_bin]
            rc1 = build_map.main(base_argv + ["--data-out", str(d1), "--html-out", str(h1)])
            rc2 = build_map.main(base_argv + ["--data-out", str(d2), "--html-out", str(h2)])
            self.assertEqual(rc1, 0)
            self.assertEqual(rc2, 0)
            self.assertEqual(d1.read_bytes(), d2.read_bytes(), "map_data.json must be deterministic")
            self.assertEqual(h1.read_bytes(), h2.read_bytes(), "fymesher_map.html must be deterministic")
            self.assertLess(h1.stat().st_size, 1_500_000, "HTML must stay < 1.5 MB")

    def test_every_cli_module_and_builtin_recipe_appears_in_map_data(self) -> None:
        data = json.loads((REPO / "docs/map/map_data.json").read_text(encoding="utf-8"))
        if not self.cli_bin:
            # FYM-STR8P (AGY STR5a, gate section: the CLI-absent branch compared the committed map_data.json with
            # itself, so whatever was committed passed): fail closed — say what is missing instead of passing on a
            # self-referential check. The gate exports FYMESHER_BIN, so the live check still runs there.
            raise unittest.SkipTest(
                "fymesher CLI not found (set FYMESHER_BIN): without it this test could only compare the committed "
                "map_data.json with itself, which proves nothing")
        cli_mods = json.loads(
            subprocess.check_output([self.cli_bin, "modules", "--json"], cwd=REPO, text=True)
        )
        cli_recs = json.loads(
            subprocess.check_output([self.cli_bin, "recipes", "--json"], cwd=REPO, text=True)
        )

        expected_mod_ids = {m["id"] for m in cli_mods["modules"]}
        expected_rec_ids = {r["id"] for r in cli_recs["recipes"]}
        self.assertGreaterEqual(len(expected_mod_ids), 16)
        self.assertGreaterEqual(len(expected_rec_ids), 19)

        map_mod_ids = {m["id"] for m in data["modules"]}
        map_node_ids = {n["id"] for n in data["nodes"]}
        map_rec_ids = {r["id"] for r in data["builtin_recipes"]}

        self.assertTrue(expected_mod_ids.issubset(map_mod_ids), f"Missing modules: {expected_mod_ids - map_mod_ids}")
        for mid in expected_mod_ids:
            self.assertIn(f"mod:{mid}", map_node_ids, f"Module node missing from canvas: mod:{mid}")

        self.assertTrue(expected_rec_ids.issubset(map_rec_ids), f"Missing recipes: {expected_rec_ids - map_rec_ids}")
        for rid in expected_rec_ids:
            self.assertIn(f"rec:{rid}", map_node_ids, f"Recipe node missing from canvas: rec:{rid}")

    def test_generator_picks_up_every_tree_file_automatically(self) -> None:
        """A fresh generator run (not the committed file) must contain every recipes/tree leaf, and a
        brand-new tree file dropped into a scratch repo must appear without touching the generator."""
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            d1, h1 = td_p / "d.json", td_p / "h.html"
            argv = ["--git-sha", "testsha", "--data-out", str(d1), "--html-out", str(h1)]
            if self.cli_bin:
                argv += ["--cli-bin", self.cli_bin]
            self.assertEqual(build_map.main(argv), 0)
            fresh = json.loads(d1.read_text(encoding="utf-8"))
            missing = _collect_disk_tree_leaf_ids(REPO) - {lf["id"] for lf in fresh["tree_leaves"]}
            self.assertEqual(missing, set(), f"generator dropped tree leaves: {sorted(missing)}")

            scratch = td_p / "repo"
            (scratch / "recipes/tree").mkdir(parents=True)
            probe = {
                "root": {
                    "id": "probe.root",
                    "branches": [{"when": "x", "node": {"id": "probe.new_leaf", "candidates": []}}],
                }
            }
            (scratch / "recipes/tree/zzprobe_tree.json").write_text(json.dumps(probe), encoding="utf-8")
            trees, _ = build_map.collect_trees(scratch)
            ids = {lf["id"] for t in trees for lf in t["leaves"]}
            self.assertIn("zzprobe:probe.new_leaf", ids)

    def test_every_recipes_tree_leaf_appears_in_map_data(self) -> None:
        data = json.loads((REPO / "docs/map/map_data.json").read_text(encoding="utf-8"))
        disk_leaves = _collect_disk_tree_leaf_ids(REPO)
        self.assertGreaterEqual(len(disk_leaves), 40)
        map_leaves = {lf["id"] for lf in data["tree_leaves"]}
        missing = disk_leaves - map_leaves
        self.assertEqual(missing, set(), f"Missing recipes/tree leaves in map_data.json: {sorted(missing)}")

    def test_html_has_no_network_loads_or_private_leaks(self) -> None:
        html_path = REPO / "docs/map/fymesher_map.html"
        html_text = html_path.read_text(encoding="utf-8")
        self.assertLess(len(html_text.encode("utf-8")), 1_500_000)
        self.assertIsNone(re.search(r"https?://", html_text, re.IGNORECASE), "HTML must contain zero http(s) URLs")
        self.assertNotIn("private/", html_text.lower())
        self.assertNotIn("/run/media/", html_text.lower())
        self.assertNotIn("/home/", html_text.lower())
        self.assertIn("generated from main", html_text)
        # Positive sanity on negative guard
        with self.assertRaises(ValueError):
            build_map.validate_no_leaks('<script src="https://cdn.example.com/a.js"></script>', "probe")
        with self.assertRaises(ValueError):
            build_map.validate_no_leaks("path: private/secret.glb", "probe")

    def test_committed_outputs_are_up_to_date_and_screenshots_present(self) -> None:
        argv = ["--check"]
        if self.cli_bin:
            argv += ["--cli-bin", self.cli_bin]
        self.assertEqual(build_map.main(argv), 0, "Committed docs/map/{map_data.json,fymesher_map.html} are stale")
        for shot in ("docs/map/screenshot_overview.jpg", "docs/map/screenshot_panel.jpg"):
            p = REPO / shot
            self.assertTrue(p.is_file(), f"Missing screenshot: {shot}")
            raw = p.read_bytes()
            self.assertTrue(raw.startswith(b"\xff\xd8\xff"), f"{shot} must be JPEG")
            self.assertLess(len(raw), 400_000, f"{shot} must be < 400 KB (got {len(raw)})")

    def _build_fresh(self, td_p: Path) -> tuple[dict, str]:
        d_out, h_out = td_p / "map_data.json", td_p / "fymesher_map.html"
        argv = ["--git-sha", "testsha", "--data-out", str(d_out), "--html-out", str(h_out)]
        if self.cli_bin:
            argv += ["--cli-bin", self.cli_bin]
        rc = build_map.main(argv)
        self.assertEqual(rc, 0)
        return json.loads(d_out.read_text(encoding="utf-8")), h_out.read_text(encoding="utf-8")

    def test_status_board_region_boxes_and_js_controls(self) -> None:
        """Status board region, all 8 required boxes, tree-search/templates visibility, and JS status controls."""
        with tempfile.TemporaryDirectory() as td:
            data, html_text = self._build_fresh(Path(td))

        region_ids = {r["id"]: r for r in data["canvas"]["regions"]}
        self.assertIn("grp_status", region_ids, "Status Board region grp_status missing")
        self.assertEqual(region_ids["grp_status"]["layer"], "status")
        self.assertIn("status", {l["id"] for l in data["layers"]})

        nodes_by_id = {n["id"]: n for n in data["nodes"]}
        required_status = (
            "st_controls",
            "st_flow",
            "st_rings",
            "st_toposcore",
            "st_search",
            "st_attr",
            "st_bake",
            "st_nodes",
        )
        for sid in required_status:
            self.assertIn(sid, nodes_by_id, f"Missing status box: {sid}")
            self.assertEqual(nodes_by_id[sid]["layer"], "status")

        # Owner's original ask: tree search (MCTS/UCT) and templates must remain visible in their layers
        self.assertIn("dec_mcts", nodes_by_id)
        self.assertEqual(nodes_by_id["dec_mcts"]["layer"], "decision")
        self.assertIn("fs_templates", nodes_by_id)
        self.assertEqual(nodes_by_id["fs_templates"]["layer"], "funcsearch")

        # JS layer flag and collapse wiring for status layer
        self.assertRegex(
            html_text,
            r"layers:\s*\{[^}]*\bstatus\s*:\s*true\b",
            "JS state.layers must enable status: true",
        )
        self.assertIn('state.collapsed["grp_status"]', html_text)

    def test_status_region_height_is_a_curated_field(self) -> None:
        """status_region_h (curated) sets the status region height; the canvas grows with it."""
        curated = json.loads((REPO / "docs/map/map_curated.json").read_text(encoding="utf-8"))
        h = curated["status_region_h"]
        with tempfile.TemporaryDirectory() as td:
            data, _ = self._build_fresh(Path(td))
        reg = next(r for r in data["canvas"]["regions"] if r["id"] == "grp_status")
        self.assertEqual(reg["h"], h)
        self.assertGreaterEqual(data["canvas"]["height"], reg["y"] + reg["h"])
        ids = {n["id"] for n in data["nodes"]}
        for sid in ("st_protect", "st_uv", "st_router", "st_mcp", "st_addon", "st_tree", "st_goals", "st_pipeline", "st_changed"):
            self.assertIn(sid, ids, sid)

    def test_layout_geometry_dynamic_counts_and_drawer_no_overlap(self) -> None:
        """All boxes stay inside regions without overlap, honesty tags fit, expanded tree drawer sits below canvas."""
        with tempfile.TemporaryDirectory() as td:
            data, html_text = self._build_fresh(Path(td))

        reg_by_layer = {r["layer"]: r for r in data["canvas"]["regions"]}
        max_region_bottom = max(r["y"] + r["h"] for r in data["canvas"]["regions"])
        self.assertGreaterEqual(data["canvas"]["height"], max_region_bottom)

        nodes = data["nodes"]
        for n in nodes:
            reg = reg_by_layer.get(n["layer"])
            self.assertIsNotNone(reg, f"Node {n['id']} has unknown layer {n['layer']}")
            assert reg is not None
            self.assertGreaterEqual(n["x"], reg["x"], f"{n['id']} overflows left of {reg['id']}")
            self.assertGreaterEqual(n["y"], reg["y"] + 34, f"{n['id']} overlaps header of {reg['id']}")
            self.assertLessEqual(
                n["x"] + n["w"], reg["x"] + reg["w"], f"{n['id']} overflows right of {reg['id']}"
            )
            self.assertLessEqual(
                n["y"] + n["h"], reg["y"] + reg["h"], f"{n['id']} overflows bottom of {reg['id']}"
            )
            tag = n.get("honesty_tag")
            if tag:
                est_w = len(tag) * 5.6 + 10.0
                self.assertLessEqual(
                    est_w + 16.0,
                    n["w"],
                    f"{n['id']} honesty_tag {tag!r} (est {est_w:.1f}px) overflows box width {n['w']}px",
                )

        # Pairwise node non-overlap
        for i, a in enumerate(nodes):
            for b in nodes[i + 1 :]:
                overlaps = (
                    a["x"] < b["x"] + b["w"]
                    and a["x"] + a["w"] > b["x"]
                    and a["y"] < b["y"] + b["h"]
                    and a["y"] + a["h"] > b["y"]
                )
                self.assertFalse(overlaps, f"Nodes overlap: {a['id']} and {b['id']}")

        # Expanded full decision-tree drawer must render strictly below all regions (never over grp_status)
        m_draw = re.search(r"renderFullDecisionTrees\(([^)]+)\)", html_text)
        self.assertIsNotNone(m_draw, "renderFullDecisionTrees call not found in HTML")
        assert m_draw is not None
        draw_arg = m_draw.group(1).strip()
        if draw_arg.isdigit():
            self.assertGreater(
                int(draw_arg),
                max_region_bottom,
                f"renderFullDecisionTrees({draw_arg}) overlaps regions ending at y={max_region_bottom}",
            )
        else:
            self.assertIn("DATA.canvas.height", draw_arg, f"Unexpected drawer startY expr: {draw_arg}")

        # Static HTML button and region titles must reflect live counts, not stale hard-coded V2 numbers
        n_leaves = len(data["tree_leaves"])
        self.assertIn(f"Tree Leaves ({n_leaves})", html_text)
        self.assertNotIn("all 50 merged decision-tree leaves", html_text)
        live_mod_count = len(data["cli_modules_raw"]["modules"])
        mod_reg = next(r for r in data["canvas"]["regions"] if r["id"] == "grp_modules_all")
        self.assertIn(f"{live_mod_count} Registered Rust Modules", mod_reg["title"])

    def test_module_columns_fit_their_region_for_any_module_count(self) -> None:
        """GLM-D9F / audit D9 P2-1: the transform columns' pitch must follow the row count, not a fixed ladder.

        17 transforms (9 + 8 rows after `skin.self_shell` landed in FYM-GM3q) overflowed grp_modules_all with the old
        3-step ladder that only knew 6 / 7 / 8 rows. For every count the columns must (a) stay legible (box >= MODULE_ROW_H_MIN,
        never above the original 38 px), (b) not overlap, and (c) report a band height that the region is sized
        from, so the end-to-end layout test holds for any count.
        """
        curated = json.loads((REPO / "docs/map/map_curated.json").read_text(encoding="utf-8"))
        committed = json.loads((REPO / "docs/map/map_data.json").read_text(encoding="utf-8"))

        def check(n_transforms: int, n_analysis: int) -> int:
            cli_modules = {
                "count": n_transforms + n_analysis,
                "modules": (
                    [{"id": f"analysis.a{i:02d}", "kind": "Analysis", "summary": "", "inputs": [], "provides": []} for i in range(n_analysis)]
                    + [{"id": f"transform.t{i:02d}", "kind": "Transform", "summary": "", "inputs": [], "provides": []} for i in range(n_transforms)]
                ),
                "loaders": committed["cli_modules_raw"].get("loaders", []),
                "writers": committed["cli_modules_raw"].get("writers", []),
            }
            nodes, _, _, band_h = build_map.build_module_layout(cli_modules, curated)
            bottom = build_map.MODULE_BAND_TOP + band_h
            self.assertGreater(band_h, 0, "band height is always positive")
            for n in nodes:
                self.assertGreaterEqual(n["y"], build_map.MODULE_BAND_TOP, f"{n_transforms} transforms: {n['id']} starts above the band")
                self.assertLessEqual(n["y"] + n["h"], bottom, f"{n_transforms} transforms: {n['id']} overflows the band")
                self.assertLessEqual(n["h"], 38, "rows never grow past the original 38 px box")
                self.assertGreaterEqual(n["h"], build_map.MODULE_ROW_H_MIN, "rows stay legible")
            for i, a in enumerate(nodes):
                for b in nodes[i + 1 :]:
                    overlaps = (
                        a["x"] < b["x"] + b["w"] and a["x"] + a["w"] > b["x"]
                        and a["y"] < b["y"] + b["h"] and a["y"] + a["h"] > b["y"]
                    )
                    self.assertFalse(overlaps, f"{n_transforms} transforms: {a['id']} overlaps {b['id']}")
            return band_h

        # The real count fits inside the historic band without shrinking below the legibility floor...
        self.assertLessEqual(check(17, 4), build_map.MODULE_BAND_BOTTOM - build_map.MODULE_BAND_TOP)
        # ...every other count stays legible and reports a band that fits it...
        for n_transforms in (2, 6, 12, 13, 14, 15, 16, 18, 19, 20, 24, 30, 40):
            check(n_transforms, 4)
        for n_analysis in (1, 2, 4, 6, 8, 10, 12):
            check(17, n_analysis)
        # ...and a count past the floor grows the band instead of shrinking boxes further.
        self.assertGreater(check(40, 4), build_map.MODULE_BAND_BOTTOM - build_map.MODULE_BAND_TOP)

    def test_fit_rows_bounds_for_every_band_and_count(self) -> None:
        """FYM-D9P nits: h never above h_max (also in short bands: 2 rows in 81 px), never below h_min, the gap is
        the 8 px of the code or MODULE_GAP_MIN, and the stack fits whenever h is above the floor."""
        self.assertEqual(build_map.fit_rows(2, 0, 81), (38, 3))  # was (39, 3): taller than the original box
        self.assertEqual(build_map.fit_rows(0, 0, 81), (38, 8))
        for n in range(1, 41):
            for avail in range(50, 700):
                h, gap = build_map.fit_rows(n, 0, avail)
                self.assertLessEqual(h, build_map.MODULE_ROW_H_MAX, (n, avail))
                self.assertGreaterEqual(h, build_map.MODULE_ROW_H_MIN, (n, avail))
                self.assertIn(gap, (8, build_map.MODULE_GAP_MIN), (n, avail))
                if h > build_map.MODULE_ROW_H_MIN:
                    self.assertLessEqual((h + gap) * n - gap, avail, (n, avail))
        # the live band: unchanged for the counts the committed map uses (1-7 rows 38 px, 9 rows 28 px)
        top, bot = build_map.MODULE_BAND_TOP, build_map.MODULE_BAND_BOTTOM
        self.assertEqual(build_map.fit_rows(6, top, bot), (38, 8))
        self.assertEqual(build_map.fit_rows(7, top, bot), (38, 3))
        self.assertEqual(build_map.fit_rows(9, top, bot), (28, 3))

    def test_compact_node_title_stays_inside_the_box_for_every_supported_height(self) -> None:
        """FYM-D9P P3-4: the tight (h < 34) title baseline is y+h-15 and the subtitle baseline y+h-3. Ink extents
        were measured in headless Chrome (canvas measureText at 20x, DejaVu Sans Mono): title 11.4 px / 600 rises
        <= 9.4 px above the baseline and falls <= 2.7 below; subtitle 10 px rises <= 7.7 and falls <= 2.4. The old
        floor of 20 px put the title ink top at y-4.4 (outside the box); this test proves the new floor."""
        js = build_map.HTML_TEMPLATE
        self.assertIn("n.y + n.h - 15", js)  # the offsets below are the ones in the JS
        self.assertIn("n.y + n.h - 3", js)
        self.assertIn("const tight = compact && n.h < 34;", js)
        title_up, title_down, sub_up, sub_down = 9.4, 2.7, 7.7, 2.4
        for h in range(build_map.MODULE_ROW_H_MIN, 34):
            t_base, s_base = h - 15, h - 3
            self.assertGreaterEqual(t_base - title_up, 0.0, f"h={h}: title ink above the box top")
            self.assertLess(t_base + title_down, s_base - sub_up, f"h={h}: title and subtitle ink collide")
            self.assertLessEqual(s_base + sub_down, h, f"h={h}: subtitle ink below the box bottom")
        # and the floor is what makes it hold: the old 20 px floor fails the first check
        self.assertLess(20 - 15 - title_up, 0.0)

    def test_module_region_and_status_board_follow_the_module_count(self) -> None:
        """GLM-D9F: a module stack taller than the historic band grows grp_modules_all, pushes grp_status and its
        nodes down by the same amount and the canvas follows; the real count keeps the committed geometry."""
        committed = json.loads((REPO / "docs/map/map_data.json").read_text(encoding="utf-8"))
        cur_path = REPO / "docs/map/map_curated.json"
        with tempfile.TemporaryDirectory() as td:
            # 40 transforms + 4 analysis: needs 20 rows in each transform column -> taller than 346 px
            big = dict(committed["cli_modules_raw"])
            real = committed["cli_modules_raw"]["modules"]
            n_real_transforms = sum(1 for m in real if m.get("kind", "Transform") == "Transform")
            extra = [
                {"id": f"zz.extra{i:02d}", "kind": "Transform", "summary": "", "inputs": [], "provides": [], "classes": [], "params": []}
                for i in range(40 - n_real_transforms)
            ]
            big["modules"] = real + extra
            big["count"] = len(big["modules"])
            big_p = Path(td) / "big_modules.json"
            big_p.write_text(json.dumps(big), encoding="utf-8")
            recs_p = Path(td) / "recipes.json"
            recs_p.write_text(json.dumps(committed["cli_recipes_raw"]), encoding="utf-8")
            data = build_map.collect_map_data(
                REPO, cur_path, cli_bin=None, modules_json=big_p, recipes_json=recs_p, git_sha="testsha"
            )
        # the committed file is the no-growth reference (same curated input, real module count)
        real_data = committed

        regs = {r["id"]: r for r in data["canvas"]["regions"]}
        real_regs = {r["id"]: r for r in real_data["canvas"]["regions"]}
        self.assertEqual(regs["grp_modules_all"]["h"], 346 + (regs["grp_status"]["y"] - 1276), "status shift == module growth")
        self.assertGreater(regs["grp_modules_all"]["h"], real_regs["grp_modules_all"]["h"])
        self.assertEqual(regs["grp_modules_all"]["y"], 914)
        self.assertGreaterEqual(data["canvas"]["height"], regs["grp_status"]["y"] + regs["grp_status"]["h"])
        # every node of every layer sits inside its region
        reg_by_layer = {r["layer"]: r for r in data["canvas"]["regions"]}
        for n in data["nodes"]:
            r = reg_by_layer[n["layer"]]
            self.assertGreaterEqual(n["y"], r["y"] + 34, f"{n['id']} overlaps header of {r['id']}")
            self.assertLessEqual(n["y"] + n["h"], r["y"] + r["h"], f"{n['id']} overflows bottom of {r['id']}")
        # status nodes moved with their region
        dy = regs["grp_status"]["y"] - real_regs["grp_status"]["y"]
        real_status = {n["id"]: n["y"] for n in real_data["nodes"] if n["layer"] == "status"}
        for n in data["nodes"]:
            if n["layer"] == "status":
                self.assertEqual(n["y"], real_status[n["id"]] + dy, f"{n['id']} did not follow the status region")
        # the committed geometry is the no-growth case
        self.assertEqual(real_regs["grp_modules_all"]["h"], 346)
        self.assertEqual(real_regs["grp_status"]["y"], 1276)

    def test_main_rejects_planted_private_leak_in_curated_and_tree(self) -> None:
        """End-to-end leak guard in build_map.main() must fail closed on planted private paths or URLs."""
        base_curated = json.loads((REPO / "docs/map/map_curated.json").read_text(encoding="utf-8"))
        for bad_token in ("private/planted_fake_999.glb", str(Path("/run/media") / "fake_disk/a.obj"),
                          str(Path("/home") / "user/a.obj")):
            with tempfile.TemporaryDirectory() as td:
                td_p = Path(td)
                cur = json.loads(json.dumps(base_curated))
                cur["meta"]["subtitle"] += f" {bad_token}"
                cur_path = td_p / "curated.json"
                cur_path.write_text(json.dumps(cur), encoding="utf-8")
                d_out, h_out = td_p / "d.json", td_p / "h.html"
                argv = [
                    "--curated",
                    str(cur_path),
                    "--git-sha",
                    "testsha",
                    "--data-out",
                    str(d_out),
                    "--html-out",
                    str(h_out),
                ]
                if self.cli_bin:
                    argv += ["--cli-bin", self.cli_bin]
                with self.assertRaises(ValueError, msg=f"main() failed to reject {bad_token!r}"):
                    build_map.main(argv)
                self.assertFalse(d_out.exists(), "Refused build must not write map_data.json")
                self.assertFalse(h_out.exists(), "Refused build must not write fymesher_map.html")

        # Also verify a planted 'private/' inside a recipes/tree/*.json summary triggers validate_no_leaks
        with tempfile.TemporaryDirectory() as td:
            scratch = Path(td) / "repo"
            (scratch / "recipes/tree").mkdir(parents=True)
            bad_tree = {
                "root": {
                    "id": "r",
                    "candidates": [{"id": "c1", "status": "ok", "evidence": {"summary": "saw private/fake.glb"}}],
                }
            }
            (scratch / "recipes/tree/zzleak_tree.json").write_text(json.dumps(bad_tree), encoding="utf-8")
            trees, _ = build_map.collect_trees(scratch)
            with self.assertRaises(ValueError):
                build_map.validate_no_leaks(json.dumps(trees), "zzleak_tree")

    def test_html_inline_script_syntax_and_zero_external_urls(self) -> None:
        """Headless HTML parse: no external URLs, valid embedded JSON, and clean JS syntax under node --check."""
        html_text = (REPO / "docs/map/fymesher_map.html").read_text(encoding="utf-8")

        class _Parser(HTMLParser):
            def __init__(self) -> None:
                super().__init__()
                self.in_script = False
                self.script_type = ""
                self.js_chunks: list[str] = []
                self.json_chunks: list[str] = []
                self.ext_refs: list[tuple[str, str, str]] = []

            def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
                ad = {k: (v or "") for k, v in attrs}
                for attr in ("src", "href", "action", "data"):
                    val = ad.get(attr, "")
                    if val and (re.search(r"^(https?:)?//", val, re.I) or "http" in val.lower()):
                        self.ext_refs.append((tag, attr, val))
                if tag == "script":
                    self.in_script = True
                    self.script_type = ad.get("type", "text/javascript")

            def handle_endtag(self, tag: str) -> None:
                if tag == "script":
                    self.in_script = False
                    self.script_type = ""

            def handle_data(self, data: str) -> None:
                if self.in_script:
                    if self.script_type == "application/json":
                        self.json_chunks.append(data)
                    else:
                        self.js_chunks.append(data)

        parser = _Parser()
        parser.feed(html_text)
        self.assertEqual(parser.ext_refs, [], f"External URLs found in HTML attributes: {parser.ext_refs}")
        embedded = json.loads("".join(parser.json_chunks))
        self.assertEqual(embedded["schema"], "fymesher.map_data/1")
        js_src = "\n".join(parser.js_chunks)
        self.assertTrue(js_src.strip(), "Inline JS block missing")

    def test_html_inline_js_syntax_under_node(self) -> None:
        """FYM-STR8P (AGY STR5a: `if node:` made a missing node silently green — the JS syntax went unchecked).
        Split out of test_html_inline_script_syntax_and_zero_external_urls so the always-on checks above stay
        unconditional; this one states its prerequisite instead of passing without checking."""
        html_text = (REPO / "docs/map/fymesher_map.html").read_text(encoding="utf-8")
        node = shutil.which("node")
        if not node:
            raise unittest.SkipTest(
                "node not on PATH: the inline JS syntax check cannot run (install node, or the JS goes unchecked)")
        # extract the inline JS chunks with a tiny parser of our own (the sibling's _Parser is method-local);
        # `application/json` script blocks are data, not code, and node --check must not see them
        chunks: list[str] = []
        state = {"in_script": False}

        class _Js(HTMLParser):
            def handle_starttag(self, tag, attrs):
                if tag == "script":
                    ad = {k: (v or "") for k, v in attrs}
                    state["in_script"] = ad.get("type", "text/javascript") != "application/json"

            def handle_endtag(self, tag):
                if tag == "script":
                    state["in_script"] = False

            def handle_data(self, data):
                if state["in_script"]:
                    chunks.append(data)

        p = _Js()
        p.feed(html_text)
        js_src = "\n".join(c for c in chunks if c.strip())
        self.assertTrue(js_src.strip(), "Inline JS block missing")
        with tempfile.TemporaryDirectory() as td:
            js_file = Path(td) / "map_inline.js"
            js_file.write_text(js_src, encoding="utf-8")
            res = subprocess.run([node, "--check", str(js_file)], capture_output=True, text=True)
            self.assertEqual(res.returncode, 0, f"node --check failed:\n{res.stderr}")

    def test_merged_repo_items_not_marked_on_branch_or_running(self) -> None:
        """Items already merged on main must not be labelled on-branch or running in map_data.json."""
        data = json.loads((REPO / "docs/map/map_data.json").read_text(encoding="utf-8"))
        nodes_by_id = {n["id"]: n for n in data["nodes"]}
        must_be_main = {
            "dec_routing_v0": "main-spike",
            "dec_arbiter": "main-spike",
            "dec_mcts": "main-spike",
            "fs_rings": "main-spike",
            "fs_templates": "main-spike",
            "fs_uv": "main-spike",
            "fs_colour": "main-spike",
            "fs_bridge": "main-spike",
            "mod:topo.drop_hidden": "main-rust",
            "mod:voxel.remesh": "main-rust",
            "st_router": "main-spike",
        }
        for nid, expected_state in must_be_main.items():
            self.assertIn(nid, nodes_by_id, f"Expected node missing: {nid}")
            self.assertEqual(
                nodes_by_id[nid]["state"],
                expected_state,
                f"{nid} claims state={nodes_by_id[nid]['state']!r} but is merged on main ({expected_state!r})",
            )
        # Every file-recipe directory on disk under recipes/ (except tree/) must have a family card
        on_disk_fams = sorted(
            p.name for p in (REPO / "recipes").iterdir() if p.is_dir() and p.name != "tree"
        )
        fam_nodes = [n for n in data["nodes"] if n.get("kind") == "RecipeFamily"]
        represented = set()
        for fn in fam_nodes:
            for fr in fn.get("file_recipes") or []:
                parts = Path(fr["file"]).parts
                if len(parts) >= 2 and parts[0] == "recipes":
                    represented.add(parts[1])
        self.assertTrue(
            set(on_disk_fams).issubset(represented),
            f"Unrepresented recipe families on disk: {set(on_disk_fams) - represented}",
        )

    def _dump_cli_facts(self, td_p: Path) -> tuple[Path, Path]:
        """Write pre-dumped modules/recipes JSON files from CLI (or committed snapshot) into td_p."""
        mods_p = td_p / "modules.json"
        recs_p = td_p / "recipes.json"
        if self.cli_bin:
            mods_text = subprocess.check_output([self.cli_bin, "modules", "--json"], cwd=REPO, text=True)
            recs_text = subprocess.check_output([self.cli_bin, "recipes", "--json"], cwd=REPO, text=True)
        else:
            committed = json.loads((REPO / "docs/map/map_data.json").read_text(encoding="utf-8"))
            mods_text = json.dumps(committed["cli_modules_raw"])
            recs_text = json.dumps(committed["cli_recipes_raw"])
        mods_p.write_text(mods_text, encoding="utf-8")
        recs_p.write_text(recs_text, encoding="utf-8")
        return mods_p, recs_p

    def test_check_ignores_unrelated_empty_commit_and_detects_real_drift(self) -> None:
        """P2-2: --check exits 0 after an unrelated empty commit in a temp clone, and exits 1 on real drift."""
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            mods_p, recs_p = self._dump_cli_facts(td_p)

            clone = td_p / "clone"
            (clone / "scripts/docs").mkdir(parents=True)
            (clone / "docs/map").mkdir(parents=True)
            shutil.copy2(REPO / "scripts/docs/build_map.py", clone / "scripts/docs/build_map.py")
            shutil.copy2(REPO / "docs/map/map_curated.json", clone / "docs/map/map_curated.json")
            shutil.copytree(REPO / "recipes", clone / "recipes")

            def _git(*git_args: str) -> str:
                res = subprocess.run(
                    [
                        "git",
                        "-c",
                        "user.name=test",
                        "-c",
                        "user.email=test@example.com",
                        "-c",
                        "commit.gpgsign=false",
                        *git_args,
                    ],
                    cwd=clone,
                    capture_output=True,
                    text=True,
                    check=True,
                )
                return res.stdout.strip()

            _git("init", "-q")
            _git("checkout", "-q", "-B", "main")
            _git("add", "-A")
            _git("commit", "-q", "-m", "initial snapshot")

            gen_cmd = [
                sys.executable,
                str(clone / "scripts/docs/build_map.py"),
                "--modules-json",
                str(mods_p),
                "--recipes-json",
                str(recs_p),
            ]
            r_gen = subprocess.run(gen_cmd, cwd=clone, capture_output=True, text=True)
            self.assertEqual(r_gen.returncode, 0, f"build_map failed:\n{r_gen.stderr}")

            _git("add", "-A")
            _git("commit", "-q", "-m", "commit generated map")
            sha_before = _git("rev-parse", "--short", "HEAD")

            r_ok = subprocess.run(gen_cmd + ["--check"], cwd=clone, capture_output=True, text=True)
            self.assertEqual(r_ok.returncode, 0, f"--check failed at commit:\n{r_ok.stderr}")

            # 1) Unrelated empty commit changes HEAD/main SHA: tracked --check must still exit 0
            _git("commit", "-q", "--allow-empty", "-m", "unrelated empty commit")
            sha_after = _git("rev-parse", "--short", "HEAD")
            self.assertNotEqual(sha_before, sha_after)

            r_empty = subprocess.run(gen_cmd + ["--check"], cwd=clone, capture_output=True, text=True)
            self.assertEqual(
                r_empty.returncode,
                0,
                f"--check must exit 0 after unrelated empty commit ({sha_before} -> {sha_after}):\n{r_empty.stderr}",
            )
            tracked_data = json.loads((clone / "docs/map/map_data.json").read_text(encoding="utf-8"))
            self.assertFalse(
                "generated_from_main" in tracked_data,
                "Tracked docs/map/map_data.json must not embed generated_from_main",
            )

            # 2) Mutating a module doc string in pre-dumped modules JSON must make --check exit 1
            mods_mut = json.loads(mods_p.read_text(encoding="utf-8"))
            mods_mut["modules"][0]["summary"] = str(mods_mut["modules"][0].get("summary", "")) + " [drifted doc]"
            mods_mut_p = td_p / "modules_mut.json"
            mods_mut_p.write_text(json.dumps(mods_mut), encoding="utf-8")
            r_mod = subprocess.run(
                [
                    sys.executable,
                    str(clone / "scripts/docs/build_map.py"),
                    "--check",
                    "--modules-json",
                    str(mods_mut_p),
                    "--recipes-json",
                    str(recs_p),
                ],
                cwd=clone,
                capture_output=True,
                text=True,
            )
            self.assertEqual(r_mod.returncode, 1, "Mutated module doc string must make --check exit 1")

            # 3) Mutating a tree leaf must make --check exit 1
            tree_p = clone / "recipes/tree/toposcore_tree.json"
            tree_orig = tree_p.read_bytes()
            tree_obj = json.loads(tree_orig.decode("utf-8"))
            tree_obj["root"]["branches"][0]["node"]["candidates"][0]["evidence"]["summary"] += " [drifted leaf]"
            tree_p.write_text(json.dumps(tree_obj, indent=2), encoding="utf-8")
            r_tree = subprocess.run(gen_cmd + ["--check"], cwd=clone, capture_output=True, text=True)
            self.assertEqual(r_tree.returncode, 1, "Mutated tree leaf must make --check exit 1")
            tree_p.write_bytes(tree_orig)

            # 4) Mutating a curated statement must make --check exit 1
            cur_p = clone / "docs/map/map_curated.json"
            cur_orig = cur_p.read_bytes()
            cur_obj = json.loads(cur_orig.decode("utf-8"))
            cur_obj["pipeline_nodes"][0]["description"] += " [drifted curated]"
            cur_p.write_text(json.dumps(cur_obj, indent=2), encoding="utf-8")
            r_cur = subprocess.run(gen_cmd + ["--check"], cwd=clone, capture_output=True, text=True)
            self.assertEqual(r_cur.returncode, 1, "Mutated curated statement must make --check exit 1")
            cur_p.write_bytes(cur_orig)

            # Restored clone passes --check again
            r_restored = subprocess.run(gen_cmd + ["--check"], cwd=clone, capture_output=True, text=True)
            self.assertEqual(r_restored.returncode, 0, f"Restored clone failed --check:\n{r_restored.stderr}")

    def test_untracked_output_shows_git_sha_and_tracked_omits_it(self) -> None:
        """Non-default output paths (e.g. out/map or scratch) still show detected git SHA; tracked output omits it."""
        committed = json.loads((REPO / "docs/map/map_data.json").read_text(encoding="utf-8"))
        self.assertFalse(
            "generated_from_main" in committed,
            "Committed docs/map/map_data.json must not embed generated_from_main",
        )

        expected_sha = build_map.detect_main_sha(REPO)
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            d_out = td_p / "x.json"
            h_out = td_p / "x.html"
            argv = ["--data-out", str(d_out), "--html-out", str(h_out)]
            if self.cli_bin:
                argv += ["--cli-bin", self.cli_bin]
            self.assertEqual(build_map.main(argv), 0)
            out_data = json.loads(d_out.read_text(encoding="utf-8"))
            out_html = h_out.read_text(encoding="utf-8")
            self.assertEqual(out_data.get("generated_from_main"), expected_sha)
            self.assertIn(f'<span class="sha" id="sha-badge">main {expected_sha}</span>', out_html)

            # Explicit --git-sha override works on non-default paths too
            d_ov = td_p / "ov.json"
            h_ov = td_p / "ov.html"
            argv_ov = ["--git-sha", "deadbee", "--data-out", str(d_ov), "--html-out", str(h_ov)]
            if self.cli_bin:
                argv_ov += ["--cli-bin", self.cli_bin]
            self.assertEqual(build_map.main(argv_ov), 0)
            self.assertEqual(json.loads(d_ov.read_text(encoding="utf-8")).get("generated_from_main"), "deadbee")
            self.assertIn('<span class="sha" id="sha-badge">main deadbee</span>', h_ov.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
