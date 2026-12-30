"""Print a JSON file with volatile keys (timings, RSS, paths) removed, keys sorted: for before/after diffs."""
import json, sys
VOL = {"seconds", "seconds_total", "load_seconds", "peak_rss_mb", "input", "output", "report", "dump", "reference", "candidate"}
# feature_length sums a HashSet in hash order (random per process): last-bit noise even for one binary (pre-existing,
# FYM-T12 finding); compared at 12 significant digits
ROUND = {"feature_length"}
def strip(x):
    if isinstance(x, dict):
        return {k: (float(f"{v:.12g}") if k in ROUND and isinstance(v, float) else strip(v)) for k, v in x.items() if k not in VOL}
    if isinstance(x, list):
        return [strip(v) for v in x]
    return x
print(json.dumps(strip(json.load(open(sys.argv[1]))), sort_keys=True, indent=1))
