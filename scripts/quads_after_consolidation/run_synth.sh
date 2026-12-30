#!/usr/bin/env bash
# FYM-GM2 step 3: the controlled synthetics (synth.py) through `quad` at 5,000 triangles; one process at a time.
# Usage: run_synth.sh <cli> <synth_dir> <out_dir>.  Layout: <out>/<case>/<arm>/ (same as run_models.sh; tables.py reads it).
set -u
CLI=$1; SD=$2; O=$3
HERE=$(cd "$(dirname "$0")" && pwd)
run() {  # case input arm params
  local d=$O/$1/x/$3; [ -f $d/quad/quad_report.json ] && return 0; mkdir -p $d
  FYM_DEBUG_STAGES=$d/stages /usr/bin/time -f "%e %M" -o $d/time.txt timeout -s KILL 1800 prlimit --as=12000000000 $CLI quad "$2" --out $d/quad --budgets 5000 --params "$4" > $d/quad.json 2> $d/quad.err; echo "$1 $3 quad rc=$? $(tail -1 $d/time.txt)"
  [ -f $d/quad/lod0_v01.glb ] && { timeout -s KILL 900 prlimit --as=12000000000 $CLI bench-score "$2" $d/quad/lod0_v01.glb --samples 100000 > $d/score.json 2>/dev/null; echo "$1 $3 score rc=$?"; }
}
for c in ha_k0 ha_k4 ha_k12 ha_k24 hs_k12 hs_k24; do
  run ${c}_closed $SD/${c}_closed.obj g '{}'
  run ${c}_closed $SD/${c}_closed.obj gA '{"close":{"mode":"always"}}'
  run ${c}_open $SD/${c}_open.obj g '{}'
done
run hb_sheet $SD/hb_sheet.obj g '{}'
run hb_sheet $SD/hb_sheet.obj gO '{"close":{"mode":"off"}}'
for t in 4 2 1 0.5 0.25; do run hb_slab_t$t $SD/hb_slab_t$t.obj g '{}'; done
mkdir -p $O/hc_union_build
[ -f $O/hc_union_build/union.glb ] || { timeout -s KILL 900 prlimit --as=12000000000 $CLI run $HERE/union.json $SD/hc_two.obj -o $O/hc_union_build > $O/hc_union_build/run.json 2>&1; echo "union rc=$?"; }
run hc_two $SD/hc_two.obj g '{}'
run hc_union $O/hc_union_build/union.glb g '{}'
run hc_union $O/hc_union_build/union.glb gF '{"feature_angle":179.0,"field":{"hard_features":false}}'
run hc_two $SD/hc_two.obj gF '{"feature_angle":179.0,"field":{"hard_features":false}}'
