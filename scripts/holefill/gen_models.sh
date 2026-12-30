#!/usr/bin/env bash
# FYM-H1 measurement (b): the 12 public generated models: clean (fill = minimal / refine / fair) -> quad 5,000 tris
# and decimate 5 %; plus the raw input (no clean) as the "without consolidation" reference.
# Usage: gen_models.sh <cli> <out dir> [model ...]. One fymesher process at a time; every run under timeout + prlimit.
set -u
B=$1; O=$2; shift 2
R=$HOME/.cache/fymesher-bench/raw
MODELS=${*:-"arena-3dtopia-xl-sweatshirt arena-hi3dgen-bowl arena-hi3dgen-ornate-harp arena-instantmesh-nerdy-bear arena-sf3d-tshirt arena-spar3d-fox arena-trellis-bowl arena-trellis-sweatshirt arena-trellis2-baseball-hat arena-trellis2-bowl arena-triposg-fox arena-triposg-monarch-butterfly"}
run() { timeout -s KILL 900 prlimit --as=12000000000 "$@"; }
for m in $MODELS; do
  raw=$(ls $R/$m/*.glb | head -1)
  if [ -n "${GEO:-}" ] && [ -f "$GEO/$m.obj" ]; then raw=$GEO/$m.obj; fi  # geometry-only copy (webp textures)
  d0=$O/$m; mkdir -p $d0
  run $B info "$raw" > $d0/info_in.json 2>/dev/null; echo "$m info rc=$?"
  fin=$(python3 -c "import json;print(json.load(open('$d0/info_in.json'))['topology']['faces'])" 2>/dev/null || echo 0)
  t=$(( fin / 20 )); [ $t -lt 100 ] && t=100
  for arm in ${ARMS:-raw minimal refine fair}; do
    d=$d0/$arm; mkdir -p $d
    if [ $arm = raw ]; then f=$raw; else
      f=$d/clean.glb; rm -f $f $d/clean.json
      /usr/bin/time -f "%e %M" -o $d/clean_time.txt timeout -s KILL 900 prlimit --as=12000000000 $B clean "$raw" -o $f --report $d/clean.json --allow-open --params "{\"fill\":\"$arm\"}" > $d/clean_sum.json 2> $d/clean.err; echo "$m $arm clean rc=$? $(tail -1 $d/clean_time.txt)"
      run $B info $f > $d/clean_info.json 2>/dev/null
    fi
    rm -rf $d/quad $d/dec.glb
    /usr/bin/time -f "%e %M" -o $d/dec_time.txt timeout -s KILL 900 prlimit --as=12000000000 $B decimate "$f" -o $d/dec.glb --target-faces $t > $d/dec.json 2> $d/dec.err; echo "$m $arm dec rc=$? t=$t"
    run $B info $d/dec.glb > $d/dec_info.json 2>/dev/null
    run $B bench-score "$raw" $d/dec.glb --samples 100000 > $d/dec_score.json 2>/dev/null; echo "$m $arm dec score rc=$?"
    /usr/bin/time -f "%e %M" -o $d/quad_time.txt timeout -s KILL 900 prlimit --as=12000000000 $B quad "$f" --out $d/quad --budgets 5000 > $d/quad.json 2> $d/quad.err; echo "$m $arm quad rc=$?"
    q=$(ls $d/quad/lod*_v01.glb 2>/dev/null | head -1)
    if [ -n "$q" ]; then
      run $B info $q > $d/quad_info.json 2>/dev/null
      run $B bench-score "$raw" $q --samples 100000 > $d/quad_score.json 2>/dev/null; echo "$m $arm quad score rc=$?"
    fi
  done
done
