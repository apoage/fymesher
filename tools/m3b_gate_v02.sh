#!/bin/bash
# M3B gate chain v02 (rework-1, brief FYMESHER-M3B-rework-1; v01 kept): per prop at the project's budgets, three fymesher arms
#   rb    = route B, each LOD quantised directly + the per-LOD guard against route A (fallbacks in rb/route_b_report.json)
#   rbraw = route B's own LODs from the same rb run (before the guard's choice; rb/raw, linked as rbraw)
#   ra    = route A (the permissive backend, main's chain)
# all quad-dominant, vs the project's
# voxel + COLLAPSE lane (the judge_v01 items, read in place), each measured the same way:
#   - the project's integrity gate (prim.py gate: c0_nonmanifold, c0_same_direction, d_backface <= 0.01), read in place;
#   - dense two-way distance to the cleaned HIGH (fymesher dist; the VC items mapped back from the project's bench frame);
#   - the project's S1 IoU (score_sharp_v01.py, read in place; both arms in one scorer run per prop, in the bench frame).
# Game files are read-only: every output goes under $OUT. The caller schedules heavy jobs.
# usage: tools/m3b_gate_v02.sh <out dir (new)> <fymesher binary> [props...]
#   props: barrel crate (DEV) cooler shotgun cult_altar food_cart (HELD-OUT). CLEAN_HELD = dir with <p>/clean_v01.glb
#   for cult_altar / food_cart (default $FY/out/m3br1_v01/clean); the others read $CLEAN_ROOT/<p>/clean_v01.glb
#   (default ~/fymesher/out/m1_v02, the M1 cleans).
set -u
OUT=$1; BIN=$2; shift 2
PROPS=${*:-"barrel shotgun cooler crate"}
FY=${FY:-$(cd "$(dirname "$0")/.." && pwd)}   # set FY when running a frozen copy outside tools/
GAME_PROPS=${FYMESHER_GAME_PROPS_ROOT:-$HOME/game_props}
KP=$GAME_PROPS/assets_staging/shellclean_env_v03/bin/python
SCORE=$GAME_PROPS/assets_staging/prim_w4_v01/sharp_v01/score_v01
ITEMS=$GAME_PROPS/assets_staging/prim_w4_v01/sharp_v01/judge_v01/batch_judge_v01/in/items
mkdir -p "$OUT" || exit 2
declare -A KID=( [barrel]=oil_barrel [crate]=wooden_crate [cooler]=cooler_box [shotgun]=wpn_boat_shotgun_pump [cult_altar]=cult_altar [food_cart]=food_cart )
declare -A BUD=( [barrel]=508,380,124 [crate]=264,188,96 [cooler]=598,390,180 [shotgun]=3200,1600,500 [cult_altar]=214,144,68 [food_cart]=793,519,235 )
CLEAN_ROOT=${CLEAN_ROOT:-$HOME/fymesher/out/m1_v02}; CLEAN_HELD=${CLEAN_HELD:-$FY/out/m3br1_v01/clean}
declare -A FRAME=( [barrel]=$GAME_PROPS/assets_staging/bench_v01/cache/oil_barrel/bakeref_v01.json
                   [crate]=$GAME_PROPS/assets_staging/bench_v01/cache/wooden_crate/bakeref_v01.json
                   [cooler]=$GAME_PROPS/assets_staging/bench_v01/cache/cooler_box/bakeref_v01.json
                   [shotgun]=$GAME_PROPS/assets_staging/mesh_search_v01/cache/wpn_boat_shotgun_pump/bakeref_v01.json
                   [cult_altar]=$GAME_PROPS/assets_staging/bench_v01/cache/cult_altar/bakeref_v01.json
                   [food_cart]=$GAME_PROPS/assets_staging/bench_v01/cache/food_cart/bakeref_v01.json )
echo "start $(date -Is) bin=$BIN props=$PROPS"
for p in $PROPS; do
  k=${KID[$p]}; d=$OUT/$p; mkdir -p $d
  clean=$CLEAN_ROOT/$p/clean_v01.glb; case $p in cult_altar|food_cart) clean=$CLEAN_HELD/$p/clean_v01.glb;; esac
  echo "== $p $(date -Is)"
  for arm in rb ra; do
    case $arm in rb) be="--backend route-b";; ra) be="--backend route-a";; esac
    /usr/bin/time -v $BIN quad $clean -o $d/$arm --budgets ${BUD[$p]} --mode quad-dominant $be \
      > $d/$arm.json 2> $d/$arm.log; echo "  $arm exit $? $(date -Is)"
  done
  # rbraw = route B's own LODs from the rb run (written by the driver before the guard's choice)
  [ -d $d/rb/raw ] && ln -sfn rb/raw $d/rbraw
  # reference lane items (VC = the project's voxel + COLLAPSE; the shotgun's reference rung is the 0.5 % ladder VC005)
  refs="VC_L0.glb VC_L1.glb VC_L2.glb"; [ $p = shotgun ] && refs="$refs VC005_L0.npz VC005_L1.npz"
  mkdir -p $d/ref
  for r in $refs; do
    src=$ITEMS/$k/$r; name=${r%.*}
    if [ ${r##*.} = npz ]; then $KP -I -c "
import sys, numpy as np; sys.path.insert(0, '$FY/tools'); import glb_np
z = np.load('$src'); V = z['V']
# the project's npz items are z up, a GLB is y up (the project's reader turns (x, y, z) -> (x, -z, y)): store (x, z, -y)
glb_np.save('$d/ref/$name.glb', np.stack([V[:, 0], V[:, 2], -V[:, 1]], 1), z['F'])"; else cp $src $d/ref/$name.glb; fi
  done
  # the project's integrity gate + distances, both arms
  for g in $d/rb/lod*_v01.glb $d/rbraw/lod*_v01.glb $d/ra/lod*_v01.glb $d/ref/*.glb; do
    tag=$(echo ${g#$d/} | tr '/' '_' | sed 's/.glb$//')
    case $g in */ref/*) fr="--cand-bench-frame ${FRAME[$p]}"; gfr="--frame zup";; *) fr=""; gfr="";; esac
    $KP -I $GAME_PROPS/tools/asset_bench/prim.py gate --mesh $g --out $d/kgate_$tag > $d/kgate_$tag.log 2>&1
    $BIN dist $clean $g --samples 200000 $fr > $d/dist_$tag.json 2> /dev/null
  done
  # the project's S1 IoU: fymesher LODs mapped into the bench frame, one scorer run with both arms
  mkdir -p $d/bench
  items=""
  for mode in rb rbraw ra; do for L in 0 1 2; do
    f=$d/$mode/lod${L}_v01.glb; [ -e $f ] || continue
    python3 -I $FY/tools/to_bench_frame.py ${FRAME[$p]} $f $d/bench/${mode}_L$L.glb > /dev/null
    items="$items fy_${mode}_L$L=$d/bench/${mode}_L$L.glb"
  done; done
  for r in $d/ref/*.glb; do items="$items ref_$(basename $r .glb)=$r"; done
  cache=$SCORE/cache_v02
  if [ $p = shotgun ]; then
    cache=$OUT/score_cache_shotgun
    if [ ! -e $cache/${k}_orig_s1_v01.npz ]; then
      mkdir -p $cache
      $KP -I -c "
import sys, runpy; sys.path.insert(0, '$SCORE/scripts_v01'); sys.dont_write_bytecode = True
import sharp_common_v01 as SC; SC.BENCH = '$GAME_PROPS/assets_staging/mesh_search_v01/cache'
sys.argv = ['prep_orig_v01.py', '$k', '$cache']; runpy.run_path('$SCORE/scripts_v01/prep_orig_v01.py', run_name='__main__')" \
        > $d/score_prep.log 2>&1; echo "  prep exit $?"
    fi
    $KP -I -c "
import sys, runpy; sys.path.insert(0, '$SCORE/scripts_v01'); sys.dont_write_bytecode = True
import sharp_common_v01 as SC; SC.BENCH = '$GAME_PROPS/assets_staging/mesh_search_v01/cache'
sys.argv = ['score_sharp_v01.py', '$k', '$cache', '$d/score_v01.json', '$d/score_imgs'] + '$items'.split()
runpy.run_path('$SCORE/scripts_v01/score_sharp_v01.py', run_name='__main__')" > $d/score_v01.log 2>&1
  else
    $KP -I -B $SCORE/scripts_v01/score_sharp_v01.py $k $cache $d/score_v01.json $d/score_imgs $items > $d/score_v01.log 2>&1
  fi
  echo "  score exit $? $(date -Is)"
done
echo "done $(date -Is)"
