"""Deterministic disk prefix cache and bounded CLI evaluator for recipe tree search.

Key design properties:
  - Every `fymesher` subprocess runs under `nice -n 10 timeout -s KILL <timeout> prlimit --as=12000000000`
    with at most 3 parallel workers (`MAX_WORKERS = 3`).
  - Intermediate Tri-Transform outputs are persisted by hash of `(input_id, prefix)` under `<out_dir>/cache/prefixes/`.
    Because M3 binding invalidates Main-scope analyses across any surface-mutating Transform, any sibling sharing a
    Transform prefix resumes directly from the cached `.glb` with `load.weld = raw`, skipping all earlier stages.
  - Strict disk cap (28 GB soft limit < 30 GB hard cap): stops writing new `.glb` cache files if reached.
  - Every engine tracks its OWN per-run seen prefixes using real measured step durations so cross-engine cache
    sharing never distorts wall-time or prefix-saving comparisons.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

from reward import CellBaseline, RewardResult, evaluate_reward
from space import MUTATING_KINDS, Action, RecipePrefix, RegistryModel

import sys as _sys
_SCRIPTS = str(Path(__file__).resolve().parents[1])
if _SCRIPTS not in _sys.path:
    _sys.path.insert(0, _SCRIPTS)
from fymesher_drives import is_allowed_drive_path  # noqa: E402

MEM_LIMIT_BYTES = 12_000_000_000  # 12 GB per brief
DEFAULT_RUN_TIMEOUT_S = 600  # 600 s per brief
MAX_PARALLEL_WORKERS = 3  # at most 3 fymesher processes in parallel per brief
MAX_CACHE_BYTES = 28 * 1024 * 1024 * 1024  # 28 GB safety ceiling (< 30 GB cap)
FORBIDDEN_OUT_PREFIXES = (
    Path.home() / ".cache" / "fymesher-bench",
    Path("/run/media"),
    Path("/media"),
    Path("/mnt"),
)


def check_safe_out_dir(out_dir: Path) -> Path:
    resolved = out_dir.expanduser().resolve()
    for bad in FORBIDDEN_OUT_PREFIXES:
        try:
            bad_r = bad.expanduser().resolve()
        except OSError:
            bad_r = bad
        if (resolved == bad_r or resolved.is_relative_to(bad_r)) and not is_allowed_drive_path(resolved):
            raise ValueError(f"refusing unsafe output directory inside read-only area: {resolved}")
    if resolved in (Path("/"), Path.home().resolve()):
        raise ValueError(f"refusing unsafe root/home output directory: {resolved}")
    return resolved


def run_bounded_cli(
    cmd: Sequence[str],
    *,
    timeout_s: int = DEFAULT_RUN_TIMEOUT_S,
    mem_bytes: int = MEM_LIMIT_BYTES,
    rayon_threads: int = 4,
) -> tuple[int, str, str, float]:
    """Run one CLI command under `nice -n 10 timeout -s KILL <timeout> prlimit --as=<mem>`."""
    wrapped = [
        "nice",
        "-n",
        "10",
        "timeout",
        "-s",
        "KILL",
        str(int(timeout_s)),
        "prlimit",
        f"--as={int(mem_bytes)}",
        *cmd,
    ]
    env = dict(os.environ)
    env["RAYON_NUM_THREADS"] = str(int(rayon_threads))
    env["NO_COLOR"] = "1"
    t0 = time.monotonic()
    try:
        proc = subprocess.run(
            wrapped,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
            timeout=timeout_s + 15,
            check=False,
        )
        wall = time.monotonic() - t0
        return proc.returncode, proc.stdout, proc.stderr, wall
    except subprocess.TimeoutExpired:
        wall = time.monotonic() - t0
        return 137, "", f"python hard timeout after {timeout_s + 15}s", wall


@dataclass
class EvalRecord:
    """Complete deterministic result of evaluating one terminal recipe prefix."""

    prefix: RecipePrefix
    prefix_hash: str
    eval_key: str
    reward_result: RewardResult
    metrics: dict[str, Any]
    rc: int
    status: str
    error: str
    # Real measured timing breakdown (seconds)
    exec_wall_s: float  # wall time of the CLI run that actually ran (suffix if prefix-cached)
    full_exec_wall_s: float  # sum of all step durations from scratch (without prefix caching)
    score_wall_s: float  # bench-score wall time
    step_wall_s: list[float] = field(default_factory=list)  # per-step measured duration
    # Real disk cache stats on this physical execution
    disk_eval_hit: bool = False
    prefix_cache_hit: bool = False
    cached_prefix_len: int = 0
    prefix_saved_wall_s: float = 0.0
    output_mesh_path: str = ""
    # Prefix keys of all intermediate Tri-Transforms along this recipe: [(step_count, cache_key, cum_wall_s)]
    transform_prefixes: list[tuple[int, str, float]] = field(default_factory=list)

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "prefix": self.prefix.canonical_obj(),
            "prefix_signature": self.prefix.signature(),
            "prefix_hash": self.prefix_hash,
            "eval_key": self.eval_key,
            "reward": self.reward_result.to_dict(),
            "metrics": self.metrics,
            "rc": self.rc,
            "status": self.status,
            "error": self.error,
            "exec_wall_s": round(self.exec_wall_s, 4),
            "full_exec_wall_s": round(self.full_exec_wall_s, 4),
            "score_wall_s": round(self.score_wall_s, 4),
            "step_wall_s": [round(x, 4) for x in self.step_wall_s],
            "prefix_cache_hit": self.prefix_cache_hit,
            "cached_prefix_len": self.cached_prefix_len,
            "prefix_saved_wall_s": round(self.prefix_saved_wall_s, 4),
            "output_mesh_path": self.output_mesh_path,
            "transform_prefixes": [
                {"steps": n, "key": k, "cum_wall_s": round(w, 4)} for n, k, w in self.transform_prefixes
            ],
        }


class BaseEvaluator:
    """Common evaluator interface shared by real CLI evaluation and fake unit-test registries."""

    def __init__(self, registry: RegistryModel, baseline: CellBaseline) -> None:
        self.registry = registry
        self.baseline = baseline

    def evaluate(self, prefix: RecipePrefix) -> EvalRecord:
        raise NotImplementedError

    def evaluate_batch(self, prefixes: Sequence[RecipePrefix]) -> list[EvalRecord]:
        return [self.evaluate(p) for p in prefixes]


class DiskPrefixCache:
    """Thread-safe disk cache for intermediate prefix surfaces and evaluation JSONs."""

    def __init__(self, cache_dir: Path, max_bytes: int = MAX_CACHE_BYTES) -> None:
        self.cache_dir = check_safe_out_dir(cache_dir)
        self.prefixes_dir = self.cache_dir / "prefixes"
        self.evals_dir = self.cache_dir / "evals"
        self.prefixes_dir.mkdir(parents=True, exist_ok=True)
        self.evals_dir.mkdir(parents=True, exist_ok=True)
        self.max_bytes = int(max_bytes)
        self.limit_reached = False
        self._lock = threading.Lock()
        self._approx_bytes = self._measure_bytes()

    def _measure_bytes(self) -> int:
        total = 0
        for root_d in (self.prefixes_dir, self.evals_dir):
            if not root_d.exists():
                continue
            for p in root_d.rglob("*"):
                try:
                    if p.is_file():
                        total += p.stat().st_size
                except OSError:
                    pass
        if total >= self.max_bytes:
            self.limit_reached = True
        return total

    @property
    def approx_bytes(self) -> int:
        return self._approx_bytes

    def prefix_mesh_path(self, key: str) -> Path:
        return self.prefixes_dir / key[:2] / key / "surface.glb"

    def prefix_meta_path(self, key: str) -> Path:
        return self.prefixes_dir / key[:2] / key / "meta.json"

    def eval_json_path(self, key: str) -> Path:
        return self.evals_dir / key[:2] / f"{key}.json"

    def get_prefix(self, key: str) -> tuple[Path, dict[str, Any]] | None:
        mp = self.prefix_mesh_path(key)
        jp = self.prefix_meta_path(key)
        if mp.is_file() and jp.is_file():
            try:
                meta = json.loads(jp.read_text(encoding="utf-8"))
                if meta.get("status") == "ok" and mp.stat().st_size > 0:
                    return mp, meta
            except (OSError, ValueError):
                return None
        return None

    def put_prefix(self, key: str, src_glb: Path, meta: Mapping[str, Any]) -> Path | None:
        if not src_glb.is_file():
            return None
        sz = src_glb.stat().st_size
        with self._lock:
            if self.limit_reached or (self._approx_bytes + sz > self.max_bytes):
                self.limit_reached = True
                return None
            mp = self.prefix_mesh_path(key)
            jp = self.prefix_meta_path(key)
            if mp.is_file() and jp.is_file():
                return mp
            mp.parent.mkdir(parents=True, exist_ok=True)
            tmp_m = mp.with_suffix(f".glb.part.{os.getpid()}.{threading.get_ident()}")
            tmp_j = jp.with_suffix(f".json.part.{os.getpid()}.{threading.get_ident()}")
            try:
                meta_bytes = (json.dumps(meta, indent=2) + "\n").encode("utf-8")
                shutil.copy2(src_glb, tmp_m)
                tmp_j.write_bytes(meta_bytes)
                os.replace(tmp_m, mp)
                os.replace(tmp_j, jp)
                self._approx_bytes += sz + len(meta_bytes)
                return mp
            except OSError:
                tmp_m.unlink(missing_ok=True)
                tmp_j.unlink(missing_ok=True)
                return None

    def get_eval(self, key: str) -> dict[str, Any] | None:
        ep = self.eval_json_path(key)
        if not ep.is_file():
            return None
        try:
            return json.loads(ep.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None

    def put_eval(self, key: str, data: Mapping[str, Any]) -> None:
        ep = self.eval_json_path(key)
        ep.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(data, indent=2) + "\n"
        with self._lock:
            tmp = ep.with_suffix(f".json.part.{os.getpid()}.{threading.get_ident()}")
            try:
                tmp.write_text(payload, encoding="utf-8")
                os.replace(tmp, ep)
                self._approx_bytes += len(payload)
            except OSError:
                tmp.unlink(missing_ok=True)


def compute_prefix_cache_key(
    input_id: str,
    prefix: RecipePrefix,
    budget_tris: int,
    input_tris: int | None = None,
) -> str:
    """Content key for a prefix on an input mesh; omits budget if no step depends on budget."""
    uses_budget = any(s.target_mode != "none" for s in prefix.steps)
    key_obj = {
        "input_id": input_id,
        "budget": int(budget_tris) if uses_budget else None,
        "input_tris": int(input_tris) if (uses_budget and input_tris is not None) else None,
        "prefix": prefix.canonical_obj(),
    }
    raw = json.dumps(key_obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:24]


class CliRecipeEvaluator(BaseEvaluator):
    """Real fymesher CLI evaluator with sibling prefix caching and bounded parallel execution."""

    def __init__(
        self,
        *,
        fymesher_bin: str,
        registry: RegistryModel,
        baseline: CellBaseline,
        input_mesh: Path,
        score_ref_mesh: Path,
        input_id: str,
        cache: DiskPrefixCache,
        tmp_root: Path,
        score_samples: int = 40_000,
        score_seed: int = 1,
        run_timeout_s: int = 120,
        quad_timeout_s: int = 90,
        score_timeout_s: int = 180,
        max_workers: int = MAX_PARALLEL_WORKERS,
        use_prefix_cache: bool = True,
        save_final_mesh_in_cache: bool = True,
        rayon_threads: int = 4,
    ) -> None:
        super().__init__(registry, baseline)
        self.fymesher_bin = str(fymesher_bin)
        self.input_mesh = Path(input_mesh)
        self.score_ref_mesh = Path(score_ref_mesh)
        self.input_id = input_id
        self.cache = cache
        self.tmp_root = Path(tmp_root)
        self.tmp_root.mkdir(parents=True, exist_ok=True)
        self.score_samples = int(score_samples)
        self.score_seed = int(score_seed)
        self.run_timeout_s = int(run_timeout_s)
        self.quad_timeout_s = int(quad_timeout_s)
        self.score_timeout_s = int(score_timeout_s)
        self.max_workers = max(1, min(int(max_workers), MAX_PARALLEL_WORKERS))
        self.use_prefix_cache = bool(use_prefix_cache)
        self.save_final_mesh_in_cache = bool(save_final_mesh_in_cache)
        self.rayon_threads = int(rayon_threads)

    def eval_key_for(self, prefix: RecipePrefix) -> str:
        obj = {
            "v": 2,
            "input_id": self.input_id,
            "budget": self.baseline.budget,
            "samples": self.score_samples,
            "seed": self.score_seed,
            "use_prefix_cache": self.use_prefix_cache,
            "prefix": prefix.canonical_obj(),
        }
        return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()[:24]

    def evaluate_batch(self, prefixes: Sequence[RecipePrefix]) -> list[EvalRecord]:
        if len(prefixes) <= 1 or self.max_workers <= 1:
            return [self.evaluate(p) for p in prefixes]
        with ThreadPoolExecutor(max_workers=min(self.max_workers, len(prefixes))) as ex:
            return list(ex.map(self.evaluate, prefixes))

    def evaluate(self, prefix: RecipePrefix) -> EvalRecord:
        ekey = self.eval_key_for(prefix)
        phash = prefix.prefix_hash()

        cached = self.cache.get_eval(ekey)
        if cached is not None:
            return self._record_from_cached_json(prefix, phash, ekey, cached)

        # Find longest cached Tri-Transform ancestor prefix (if prefix caching is enabled)
        start_step = 0
        run_input = self.input_mesh
        override_weld: dict[str, Any] | None = None
        cached_cum_wall = 0.0
        cached_step_walls: list[float] = []
        cached_transform_prefixes: list[tuple[int, str, float]] = []
        prefix_hit = False

        if self.use_prefix_cache and len(prefix.steps) > 1:
            for j in range(len(prefix.steps) - 1, 0, -1):
                sub_pref = RecipePrefix(load_weld=prefix.load_weld, steps=prefix.steps[:j])
                last_spec = self.registry.get(sub_pref.steps[-1].module)
                if last_spec is None or last_spec.kind not in MUTATING_KINDS or last_spec.output_surface == "poly":
                    continue
                pkey = compute_prefix_cache_key(
                    self.input_id, sub_pref, self.baseline.budget, input_tris=self.baseline.input_tris
                )
                hit = self.cache.get_prefix(pkey)
                if hit is not None:
                    mesh_p, meta = hit
                    start_step = j
                    run_input = mesh_p
                    override_weld = {"mode": "raw"}
                    cached_cum_wall = float(meta.get("cum_wall_s", 0.0))
                    cached_step_walls = [float(x) for x in meta.get("step_wall_s", [])]
                    cached_transform_prefixes = [
                        (int(tp["steps"]), str(tp["key"]), float(tp["cum_wall_s"]))
                        for tp in meta.get("transform_prefixes", [])
                    ]
                    if not cached_transform_prefixes or cached_transform_prefixes[-1][0] != j:
                        cached_transform_prefixes.append((j, pkey, cached_cum_wall))
                    prefix_hit = True
                    break

        has_quad = any(s.module == "quad.route_a" for s in prefix.steps[start_step:])
        run_to = self.quad_timeout_s if has_quad else self.run_timeout_s

        with tempfile.TemporaryDirectory(dir=str(self.tmp_root), prefix="fym_eval_") as td:
            td_p = Path(td)
            rec_path = td_p / "recipe.json"
            out_dir = td_p / "out"
            recipe_dict, inter_saves, final_rel = self.registry.compile_recipe(
                prefix,
                recipe_id=f"cand-{phash[:10]}",
                budget_tris=self.baseline.budget,
                input_tris=self.baseline.input_tris,
                start_step=start_step,
                save_intermediate_transforms=self.use_prefix_cache,
                override_load_weld=override_weld,
            )
            rec_path.write_text(json.dumps(recipe_dict, indent=2), encoding="utf-8")

            rc, stdout, stderr, exec_wall = run_bounded_cli(
                [self.fymesher_bin, "run", str(rec_path), str(run_input), "-o", str(out_dir)],
                timeout_s=run_to,
                rayon_threads=self.rayon_threads,
            )

            # Parse per-step wall times from run.json if present
            new_step_walls: list[float] = []
            run_json_p = out_dir / "run.json"
            if run_json_p.is_file():
                try:
                    rj = json.loads(run_json_p.read_text(encoding="utf-8"))
                    for tr in rj.get("trace", []):
                        rep = tr.get("report")
                        if isinstance(rep, dict) and tr.get("module"):
                            new_step_walls.append(float(rep.get("seconds", 0.0)))
                except (OSError, ValueError):
                    pass

            n_suffix = len(prefix.steps) - start_step
            if len(new_step_walls) != n_suffix:
                per = exec_wall / max(n_suffix, 1)
                new_step_walls = [per] * n_suffix

            all_step_walls = list(cached_step_walls)
            if len(all_step_walls) != start_step:
                all_step_walls = [cached_cum_wall / max(start_step, 1)] * start_step
            all_step_walls.extend(new_step_walls)
            full_exec_wall = cached_cum_wall + exec_wall

            transform_prefixes = list(cached_transform_prefixes)

            if rc not in (0, 4):  # FYM-BH1 / BH1v: 4 = EXIT_BUDGET_MISSED (mesh written; evaluate_reward judges tris_out)
                status = "timeout" if rc in (124, 137) else "run_error"
                err_msg = (stderr or stdout or status).strip()[-500:]
                metrics_bad: dict[str, Any] = {"rc": rc, "status": status}
                rr = evaluate_reward(metrics_bad, self.baseline)
                rec = EvalRecord(
                    prefix=prefix,
                    prefix_hash=phash,
                    eval_key=ekey,
                    reward_result=rr,
                    metrics=metrics_bad,
                    rc=rc,
                    status=status,
                    error=err_msg,
                    exec_wall_s=exec_wall,
                    full_exec_wall_s=full_exec_wall,
                    score_wall_s=0.0,
                    step_wall_s=all_step_walls,
                    disk_eval_hit=False,
                    prefix_cache_hit=prefix_hit,
                    cached_prefix_len=start_step,
                    prefix_saved_wall_s=cached_cum_wall if prefix_hit else 0.0,
                    transform_prefixes=transform_prefixes,
                )
                self.cache.put_eval(ekey, rec.to_json_dict())
                return rec

            # Persist intermediate Tri-Transform outputs to disk prefix cache!
            if self.use_prefix_cache:
                for pref_len, rel_glb in inter_saves:
                    src_glb = out_dir / rel_glb
                    if src_glb.is_file():
                        sub_pref = RecipePrefix(load_weld=prefix.load_weld, steps=prefix.steps[:pref_len])
                        pkey = compute_prefix_cache_key(
                            self.input_id, sub_pref, self.baseline.budget, input_tris=self.baseline.input_tris
                        )
                        cum_w = sum(all_step_walls[:pref_len])
                        tp_so_far = list(transform_prefixes) + [(pref_len, pkey, cum_w)]
                        self.cache.put_prefix(
                            pkey,
                            src_glb,
                            {
                                "status": "ok",
                                "prefix_hash": sub_pref.prefix_hash(),
                                "prefix_signature": sub_pref.signature(),
                                "cum_wall_s": round(cum_w, 4),
                                "step_wall_s": [round(x, 4) for x in all_step_walls[:pref_len]],
                                "transform_prefixes": [
                                    {"steps": n, "key": k, "cum_wall_s": round(w, 4)} for n, k, w in tp_so_far
                                ],
                            },
                        )
                        transform_prefixes = tp_so_far

            final_mesh = out_dir / final_rel
            if not final_mesh.is_file():
                metrics_bad = {"rc": 2, "status": "missing_output"}
                rr = evaluate_reward(metrics_bad, self.baseline)
                rec = EvalRecord(
                    prefix=prefix,
                    prefix_hash=phash,
                    eval_key=ekey,
                    reward_result=rr,
                    metrics=metrics_bad,
                    rc=2,
                    status="missing_output",
                    error=f"missing {final_rel}",
                    exec_wall_s=exec_wall,
                    full_exec_wall_s=full_exec_wall,
                    score_wall_s=0.0,
                    step_wall_s=all_step_walls,
                    disk_eval_hit=False,
                    prefix_cache_hit=prefix_hit,
                    cached_prefix_len=start_step,
                    prefix_saved_wall_s=cached_cum_wall if prefix_hit else 0.0,
                    transform_prefixes=transform_prefixes,
                )
                self.cache.put_eval(ekey, rec.to_json_dict())
                return rec

            # Cache final mesh if Tri (so polish steps can reuse it AND Blender can render it later!)
            saved_mesh_path = ""
            final_spec = self.registry.get(prefix.steps[-1].module)
            if self.save_final_mesh_in_cache:
                fkey = compute_prefix_cache_key(
                    self.input_id, prefix, self.baseline.budget, input_tris=self.baseline.input_tris
                )
                if final_spec is not None and final_spec.output_surface != "poly":
                    tp_final = list(transform_prefixes) + [(len(prefix.steps), fkey, full_exec_wall)]
                    cached_p = self.cache.put_prefix(
                        fkey,
                        final_mesh,
                        {
                            "status": "ok",
                            "prefix_hash": phash,
                            "prefix_signature": prefix.signature(),
                            "cum_wall_s": round(full_exec_wall, 4),
                            "step_wall_s": [round(x, 4) for x in all_step_walls],
                            "transform_prefixes": [
                                {"steps": n, "key": k, "cum_wall_s": round(w, 4)} for n, k, w in tp_final
                            ],
                        },
                    )
                    if cached_p is not None:
                        saved_mesh_path = str(cached_p)
                    transform_prefixes = tp_final
                else:
                    # Save triangulated quad LOD0 for visual inspection under eval key
                    q_key = f"poly_{ekey}"
                    cached_p = self.cache.put_prefix(
                        q_key,
                        final_mesh,
                        {
                            "status": "ok",
                            "poly_lod0": True,
                            "prefix_hash": phash,
                            "cum_wall_s": round(full_exec_wall, 4),
                        },
                    )
                    if cached_p is not None:
                        saved_mesh_path = str(cached_p)

            # Score output against reference via `fymesher bench-score`
            s_rc, s_out, s_err, score_wall = run_bounded_cli(
                [
                    self.fymesher_bin,
                    "bench-score",
                    str(self.score_ref_mesh),
                    str(final_mesh),
                    "--samples",
                    str(self.score_samples),
                    "--seed",
                    str(self.score_seed),
                    "--json",
                ],
                timeout_s=self.score_timeout_s,
                rayon_threads=self.rayon_threads,
            )

            if s_rc != 0:
                status = "score_timeout" if s_rc in (124, 137) else "score_error"
                metrics_bad = {"rc": s_rc, "status": status}
                rr = evaluate_reward(metrics_bad, self.baseline)
                rec = EvalRecord(
                    prefix=prefix,
                    prefix_hash=phash,
                    eval_key=ekey,
                    reward_result=rr,
                    metrics=metrics_bad,
                    rc=s_rc,
                    status=status,
                    error=(s_err or s_out).strip()[-500:],
                    exec_wall_s=exec_wall,
                    full_exec_wall_s=full_exec_wall,
                    score_wall_s=score_wall,
                    step_wall_s=all_step_walls,
                    disk_eval_hit=False,
                    prefix_cache_hit=prefix_hit,
                    cached_prefix_len=start_step,
                    prefix_saved_wall_s=cached_cum_wall if prefix_hit else 0.0,
                    output_mesh_path=saved_mesh_path,
                    transform_prefixes=transform_prefixes,
                )
                self.cache.put_eval(ekey, rec.to_json_dict())
                return rec

            try:
                sdoc = json.loads(s_out)
            except ValueError as exc:
                metrics_bad = {"rc": 2, "status": "score_bad_json"}
                rr = evaluate_reward(metrics_bad, self.baseline)
                rec = EvalRecord(
                    prefix=prefix,
                    prefix_hash=phash,
                    eval_key=ekey,
                    reward_result=rr,
                    metrics=metrics_bad,
                    rc=2,
                    status="score_bad_json",
                    error=str(exc),
                    exec_wall_s=exec_wall,
                    full_exec_wall_s=full_exec_wall,
                    score_wall_s=score_wall,
                    step_wall_s=all_step_walls,
                    disk_eval_hit=False,
                    prefix_cache_hit=prefix_hit,
                    cached_prefix_len=start_step,
                    prefix_saved_wall_s=cached_cum_wall if prefix_hit else 0.0,
                    output_mesh_path=saved_mesh_path,
                    transform_prefixes=transform_prefixes,
                )
                self.cache.put_eval(ekey, rec.to_json_dict())
                return rec

            metrics = _flatten_bench_score(sdoc)
            rr = evaluate_reward(metrics, self.baseline)
            rec = EvalRecord(
                prefix=prefix,
                prefix_hash=phash,
                eval_key=ekey,
                reward_result=rr,
                metrics=metrics,
                rc=rc,
                status=str(metrics.get("status", "ok")),
                error="",
                exec_wall_s=exec_wall,
                full_exec_wall_s=full_exec_wall,
                score_wall_s=score_wall,
                step_wall_s=all_step_walls,
                disk_eval_hit=False,
                prefix_cache_hit=prefix_hit,
                cached_prefix_len=start_step,
                prefix_saved_wall_s=cached_cum_wall if prefix_hit else 0.0,
                output_mesh_path=saved_mesh_path,
                transform_prefixes=transform_prefixes,
            )
            self.cache.put_eval(ekey, rec.to_json_dict())
            return rec

    def _record_from_cached_json(
        self,
        prefix: RecipePrefix,
        phash: str,
        ekey: str,
        cached: Mapping[str, Any],
    ) -> EvalRecord:
        metrics = dict(cached.get("metrics") or {})
        rr = evaluate_reward(metrics, self.baseline)
        tps = [
            (int(tp["steps"]), str(tp["key"]), float(tp["cum_wall_s"]))
            for tp in cached.get("transform_prefixes", [])
        ]
        return EvalRecord(
            prefix=prefix,
            prefix_hash=phash,
            eval_key=ekey,
            reward_result=rr,
            metrics=metrics,
            rc=int(cached.get("rc", 0)),
            status=str(cached.get("status", "ok")),
            error=str(cached.get("error", "")),
            exec_wall_s=float(cached.get("exec_wall_s", 0.0)),
            full_exec_wall_s=float(cached.get("full_exec_wall_s", 0.0)),
            score_wall_s=float(cached.get("score_wall_s", 0.0)),
            step_wall_s=[float(x) for x in cached.get("step_wall_s", [])],
            disk_eval_hit=True,
            prefix_cache_hit=bool(cached.get("prefix_cache_hit", False)),
            cached_prefix_len=int(cached.get("cached_prefix_len", 0)),
            prefix_saved_wall_s=float(cached.get("prefix_saved_wall_s", 0.0)),
            output_mesh_path=str(cached.get("output_mesh_path", "")),
            transform_prefixes=tps,
        )


def _flatten_bench_score(sdoc: Mapping[str, Any]) -> dict[str, Any]:
    m = dict(sdoc.get("metrics") or {})
    t2c = sdoc.get("truth_to_candidate") or {}
    out: dict[str, Any] = {
        "rc": 0,
        "status": str(sdoc.get("status") or "ok"),
        "tris_out": sdoc.get("tris_out"),
        "t2c_mean_vis": t2c.get("mean_vis"),
    }
    out.update(m)
    return out
