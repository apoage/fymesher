#!/usr/bin/env bash
# FYM-GM2 step 1/2: raw vs consolidated -> quad 5,000 triangles, per arm; one process at a time (bounded loops).
# Usage: run_models.sh <cli> <out_dir> <geo_dir (trellis2 geometry-only GLBs)> [arms...]
# Arms: g (greedy default), f (integer_solver flow), gA (greedy, close always), gT (greedy, close tris_per_handle 0),
#       gO (greedy, close off).  Writes <out>/<model>/{raw,con}/<arm>/ (quad dir, quad.json, score.json, stages/).
set -u
CLI=$1; O=$2; GEO=$3; shift 3
ARMS=${*:-g f gA gO}
HERE=$(cd "$(dirname "$0")" && pwd)
REC=$HERE/../../recipes/gallery/generated_consolidate.json
R=$HOME/.cache/fymesher-bench/raw
MODELS=${MODELS:-"arena-hi3dgen-ornate-harp arena-triposg-monarch-butterfly arena-instantmesh-nerdy-bear arena-trellis2-bowl arena-trellis2-baseball-hat arena-triposg-fox"}
params() { case $1 in g) echo '{}';; f) echo '{"integer_solver":"flow"}';; gA) echo '{"close":{"mode":"always"}}';;
  gT) echo '{"close":{"tris_per_handle":0}}';; gO) echo '{"close":{"mode":"off"}}';; fA) echo '{"integer_solver":"flow","close":{"mode":"always"}}';;
  fT) echo '{"integer_solver":"flow","close":{"tris_per_handle":0}}';; esac; }
for m in $MODELS; do
  case $m in arena-trellis2-*) raw=$GEO/$m.glb;; *) raw=$(ls $R/$m/*.glb | head -1);; esac
  mkdir -p $O/$m
  if [ ! -f $O/$m/con/consolidated.glb ]; then
    mkdir -p $O/$m/con
    timeout -s KILL 900 prlimit --as=12000000000 $CLI run $REC "$raw" -o $O/$m/con > $O/$m/con/run.json 2> $O/$m/con/run.err; echo "$m consolidate rc=$?"
  fi
  con=$O/$m/con/consolidated.glb
  for side in ${SIDES:-raw con}; do
    if [ $side = raw ]; then f=$raw; else f=$con; fi
    mkdir -p $O/$m/$side
    [ -f $O/$m/$side/info.json ] || { timeout -s KILL 900 prlimit --as=12000000000 $CLI info "$f" --weld 1e-6 > $O/$m/$side/info.json 2>/dev/null; echo "$m $side info rc=$?"; }
    for a in $ARMS; do
      d=$O/$m/$side/$a
      [ -f $d/quad/quad_report.json ] && continue
      mkdir -p $d
      FYM_DEBUG_STAGES=$d/stages /usr/bin/time -f "%e %M" -o $d/time.txt timeout -s KILL 1800 prlimit --as=12000000000 $CLI quad "$f" --out $d/quad --budgets 5000 --params "$(params $a)" > $d/quad.json 2> $d/quad.err; echo "$m $side $a quad rc=$? $(tail -1 $d/time.txt)"
      q=$d/quad/lod0_v01.glb
      [ -f $q ] && { timeout -s KILL 900 prlimit --as=12000000000 $CLI bench-score "$raw" $q --samples 100000 > $d/score.json 2>/dev/null; echo "$m $side $a score rc=$?"; }
    done
  done
done
