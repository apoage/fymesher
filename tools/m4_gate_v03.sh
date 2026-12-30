#!/bin/bash
# M4 gate chain v03 (FYMESHER-M4 rework-2: barrel guides v03 (keep_at_lod), shambler with the symmetry gate (default:
# skipped) and with the symmetry forced (arm guides_symforced), guide checks read the run's report (released loops, a
# skipped symmetry)). v02: (FYMESHER-M4 rework-1: shambler guides v02, score cache reuse; docs/ROADMAP.md "## M4"): per prop, route A quad-dominant at the project's budgets, arms with and without the
# hand-made guides, each measured like M3: the project's integrity gate (prim.py gate, read in place), dense two-way distance to
# the cleaned HIGH (fymesher dist), the project's S1 IoU (score_sharp_v01.py, read in place; all arms + the project's VC refs in one
# scorer run per prop, bench frame) and, for guided arms, the guide checks the CLI writes (lod<k>_guides_check_v01.json).
# Game files are read-only: every output goes under $OUT. The caller schedules heavy jobs.
# usage: tools/m4_gate_v03.sh <out dir (new)> <fymesher binary> [props...]   (props: barrel shambler)
# M4_STAGE=run: quad arms + guide checks + game gate + distances only (light); M4_STAGE=score: the project's S1 IoU only (heavy).
set -u
OUT=$1; BIN=$2; shift 2
PROPS=${*:-"barrel shambler"}
FY=${FY:-$(cd "$(dirname "$0")/.." && pwd)}
GAME_PROPS=${FYMESHER_GAME_PROPS_ROOT:-$HOME/game_props}
KP=$GAME_PROPS/assets_staging/shellclean_env_v03/bin/python
SCORE=$GAME_PROPS/assets_staging/prim_w4_v01/sharp_v01/score_v01
ITEMS=$GAME_PROPS/assets_staging/prim_w4_v01/sharp_v01/judge_v01/batch_judge_v01/in/items
mkdir -p "$OUT" || exit 2
declare -A KID=( [barrel]=oil_barrel [shambler]=shambler )
declare -A BUD=( [barrel]=508,380,124 [shambler]=5000,2000,1000 )
declare -A CLEAN=( [barrel]=$HOME/fymesher/out/m1_v02/barrel/clean_v01.glb [shambler]=${SHAMBLER_CLEAN:-$FY/out/m4_v01/shambler_clean_light/clean_v01.glb} )
declare -A FRAME=( [barrel]=$GAME_PROPS/assets_staging/bench_v01/cache/oil_barrel/bakeref_v01.json
                   [shambler]=$GAME_PROPS/assets_staging/mesh_search_v01/cache/shambler/bakeref_v01.json )
declare -A BENCH=( [barrel]=$GAME_PROPS/assets_staging/bench_v01/cache [shambler]=$GAME_PROPS/assets_staging/mesh_search_v01/cache )
declare -A ARMS=( [barrel]="none:- hoops_nosym:$FY/examples/guides/${BARREL_NOSYM:-barrel_hoops_nosym_v05.json} hoops_sym:$FY/examples/guides/${BARREL_SYM:-barrel_hoops_v05.json}"
                  [shambler]="none:- guides_symforced:$FY/examples/guides/shambler_v02.json guides:$FY/examples/guides/shambler_v02.json" )
# per-arm QuadParams (JSON) added to the run
declare -A ARMP=( [shambler_guides_symforced]='{"guide":{"symmetry_max_asym_rel":1.0}}' )
echo "start $(date -Is) bin=$BIN props=$PROPS"
for p in $PROPS; do
  k=${KID[$p]}; d=$OUT/$p; mkdir -p $d; clean=${CLEAN[$p]}
  echo "== $p $(date -Is)"
  arms=""
  for a in ${ARMS[$p]}; do arms="$arms ${a%%:*}"; done
  if [ "${M4_STAGE:-all}" != score ]; then
  for a in ${ARMS[$p]}; do
    name=${a%%:*}; g=${a#*:}
    gopt=""; [ "$g" != "-" ] && gopt="--guides $g"
    ap=${ARMP[${p}_$name]:-${M4_PARAMS:-}}
    /usr/bin/time -v $BIN quad $clean -o $d/$name --budgets ${BUD[$p]} --mode quad-dominant $gopt ${ap:+--params "$ap"} \
      > $d/$name.json 2> $d/$name.log; echo "  $name exit $? $(date -Is)"
  done
  # guide checks of every arm against the prop's main guide file (the last arm's), on the arm's own working copy
  gmain=${ARMS[$p]##*:}
  for name in $arms; do
    s0=$(python3 -I -c "import json; print(json.load(open('$d/${arms##* }/quad_report.json'))['report']['guides']['s0'])")
    for L in 0 1 2; do
      ropt=""; [ "$name" != none ] && ropt="--report $d/$name/quad_report.json --lod $L"
      $BIN guide-check $d/$name/lod${L}_quads_v01.obj --guides $gmain --surface $d/$name/work_v01.glb --s0 $s0 $ropt > $d/gcheck_${name}_L$L.json 2>/dev/null
    done
  done
  refs="VC_L0.glb VC_L1.glb VC_L2.glb"
  mkdir -p $d/ref
  for r in $refs; do cp $ITEMS/$k/$r $d/ref/$r; done
  for g in $(for a in $arms; do ls $d/$a/lod*_v01.glb; done) $d/ref/*.glb; do
    tag=$(echo ${g#$d/} | tr '/' '_' | sed 's/.glb$//')
    case $g in */ref/*) fr="--cand-bench-frame ${FRAME[$p]}";; *) fr="";; esac
    $KP -I $GAME_PROPS/tools/asset_bench/prim.py gate --mesh $g --out $d/kgate_$tag > $d/kgate_$tag.log 2>&1
    $BIN dist $clean $g --samples 200000 $fr > $d/dist_$tag.json 2> /dev/null
  done
  fi
  [ "${M4_STAGE:-all}" = run ] && continue
  mkdir -p $d/bench
  items=""
  for a in $arms; do for L in 0 1 2; do
    f=$d/$a/lod${L}_v01.glb; [ -e $f ] || continue
    python3 -I $FY/tools/to_bench_frame.py ${FRAME[$p]} $f $d/bench/${a}_L$L.glb > /dev/null
    items="$items fy_${a}_L$L=$d/bench/${a}_L$L.glb"
  done; done
  for r in $d/ref/*.glb; do items="$items ref_$(basename $r .glb)=$r"; done
  cache=$SCORE/cache_v02
  # a cache made by an earlier gate run (SCORE_CACHE_DIRS: dirs searched for <game_props id>_orig_s1_v01.npz)
  if [ ! -e $cache/${k}_orig_s1_v01.npz ]; then
    for c in ${SCORE_CACHE_DIRS:-}; do [ -e $c/${k}_orig_s1_v01.npz ] && cache=$c && break; done
  fi
  if [ ! -e $cache/${k}_orig_s1_v01.npz ]; then
    cache=$OUT/score_cache_$p
    if [ ! -e $cache/${k}_orig_s1_v01.npz ]; then
      mkdir -p $cache
      $KP -I -c "
import sys, runpy; sys.path.insert(0, '$SCORE/scripts_v01'); sys.dont_write_bytecode = True
import sharp_common_v01 as SC; SC.BENCH = '${BENCH[$p]}'
sys.argv = ['prep_orig_v01.py', '$k', '$cache']; runpy.run_path('$SCORE/scripts_v01/prep_orig_v01.py', run_name='__main__')" \
        > $d/score_prep.log 2>&1; echo "  prep exit $? $(date -Is)"
    fi
  fi
  $KP -I -c "
import sys, runpy; sys.path.insert(0, '$SCORE/scripts_v01'); sys.dont_write_bytecode = True
import sharp_common_v01 as SC; SC.BENCH = '${BENCH[$p]}'
sys.argv = ['score_sharp_v01.py', '$k', '$cache', '$d/score_v01.json', '$d/score_imgs'] + '$items'.split()
runpy.run_path('$SCORE/scripts_v01/score_sharp_v01.py', run_name='__main__')" > $d/score_v01.log 2>&1
  echo "  score exit $? $(date -Is)"
done
echo "end $(date -Is)"
