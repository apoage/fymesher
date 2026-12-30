#!/usr/bin/env bash
# Memory acceptance (FYM-T12 harness, in-repo since FYM-M1hr): same seeded meshes through two fymesher binaries; every output must be identical
# (meshes .glb/.obj byte for byte; JSON reports, feature dumps and stdout after norm_json.py) and the peak-RSS ratio new/base is printed per stage.
# usage: accept.sh BASE_BIN NEW_BIN OUTDIR [small|mid|big] [stage=maxratio ...]
#   small ~0.5-0.65 M tris (identity, ~1 min); mid ~2.2-2.6 M (RSS ratio, ~5 min); big ~8.6-10.5 M (~35 min).
#   Run mid/big under `orch-res run heavy --`. stage = clean|info|featdih|featvote|decimate|remesh; the ratio
#   new/base peak RSS of that stage must be <= maxratio on BOTH meshes (box, ico).
# exit 0 = all identical (and ratios met); 1 = some output differs; 2 = a command failed; 3 = a ratio bound missed.
set -u
BASE=$1; NEW=$2; O=$3; SIZE=${4:-small}; shift 4 2>/dev/null || shift $#; BOUNDS="$*"; over=0
H=$(cd "$(dirname "$0")" && pwd); R=$(cd "$H/../.." && pwd)
# python with numpy: $PY, else the repo .venv, else python3
PY=${PY:-$( [ -x "$R/.venv/bin/python" ] && echo "$R/.venv/bin/python" || echo python3 )}
mkdir -p "$O/in"
case $SIZE in big) BOX=600; ICO=9 ;; mid) BOX=300; ICO=8 ;; *) BOX=150; ICO=7 ;; esac
$PY -I "$H/gen_mesh.py" "$O/in/box.glb" box $BOX --inner 0.97 --holes 0.002 --noise 0.0005 --seed 7 >/dev/null || exit 2
$PY -I "$H/gen_mesh.py" "$O/in/ico.glb" ico $ICO --inner 0.97 --holes 0.001 --seed 3 >/dev/null || exit 2
fail=0; bad=0
printf '%-22s %10s %10s %7s %s\n' stage base_MB new_MB ratio identical
for m in box ico; do
  for arm in base new; do
    B=$BASE; [ $arm = new ] && B=$NEW
    d=$O/$arm/$m; mkdir -p $d
    run() { local tag=$1; shift; "$H/measure.sh" $tag $d -- "$@" >/dev/null || { echo "FAILED $arm $m $tag" >&2; fail=1; }; }
    run clean     $B clean $O/in/$m.glb -o $d/clean.glb --report $d/clean_report.json
    # downstream stages read the BASE arm's clean output, so a clean difference cannot hide a downstream one
    c=$O/base/$m/clean.glb
    run info      $B info $c
    run featdih   $B features $c --mode dihedral --dump $d/feat_dih.json
    run featvote  $B features $c --mode voting --dump $d/feat_vote.json
    run decimate  $B decimate $c -o $d/dec.glb --target-faces 20000
    run remesh    $B remesh $c -o $d/rem.obj --target-faces 3200
  done
  for s in clean info featdih featvote decimate remesh; do
    pb=$(awk -F: '/Maximum resident/{gsub(/ /,"",$2);print $2}' $O/base/$m/$s.time); pn=$(awk -F: '/Maximum resident/{gsub(/ /,"",$2);print $2}' $O/new/$m/$s.time)
    same=yes
    $PY -I "$H/norm_json.py" $O/base/$m/$s.stdout > $O/base/$m/$s.norm 2>/dev/null
    $PY -I "$H/norm_json.py" $O/new/$m/$s.stdout > $O/new/$m/$s.norm 2>/dev/null
    cmp -s $O/base/$m/$s.norm $O/new/$m/$s.norm || same=NO
    printf '%-22s %10.0f %10.0f %7.3f %s\n' "$m/$s" $((pb/1024)) $((pn/1024)) $(echo "$pn / $pb" | bc -l) $same
    [ $same = yes ] || bad=1
    for bd in $BOUNDS; do
      if [ "${bd%%=*}" = $s ] && [ "$(echo "$pn > ${bd#*=} * $pb" | bc -l)" = 1 ]; then echo "  RATIO BOUND MISSED: $m/$s > ${bd#*=}"; over=1; fi
    done
  done
  for f in clean.glb clean_report.json feat_dih.json feat_vote.json dec.glb rem.obj; do
    a=$O/base/$m/$f; b=$O/new/$m/$f
    if [ "${f##*.}" = json ]; then $PY -I "$H/norm_json.py" $a > $a.norm; $PY -I "$H/norm_json.py" $b > $b.norm; a=$a.norm; b=$b.norm; fi
    if cmp -s $a $b; then echo "  $m/$f identical"; else echo "  $m/$f DIFFERS"; bad=1; fi
  done
done
[ $fail = 1 ] && exit 2
[ $bad = 1 ] && exit 1
[ $over = 1 ] && exit 3
exit 0
