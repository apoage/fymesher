"""Print a JSON file with timing / memory keys removed (FYM-Q4 byte check). Usage: norm_json.py <file>"""
import json
import sys

VOL = ("seconds", "secs", "time", "rss", "elapsed", "_ms", "duration", "input", "out")


def clean(v):
    if isinstance(v, dict):
        return {k: clean(x) for k, x in sorted(v.items()) if not any(t in k.lower() for t in VOL)}
    if isinstance(v, list):
        return [clean(x) for x in v]
    return v


try:
    t = json.dumps(clean(json.load(open(sys.argv[1]))), sort_keys=True)
    # the two runs write to <dir>/main/ and <dir>/branch/: mask that path segment
    print(t.replace("/main/", "/<side>/").replace("/branch/", "/<side>/"))
except ValueError:
    print(open(sys.argv[1]).read())
