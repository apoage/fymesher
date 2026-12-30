#!/bin/bash
# M3 band: the quad extraction at the barrel's LOD0-2 budgets on every working copy of the M2 sweep band (sw8: 72
# neighbouring S1b settings, out/m2r2_v01/sw8/*/work.glb) and on default S1b copies at 12k-20k faces (the face-count
# fragility of V-FYMESHER-M2.3). One line per copy in <out>/band.log (tools/m3_band_table_v01.py makes the table).
# usage: [BAND_STRIDE=n] tools/m3_band_v01.sh <out dir> <fymesher binary> <shard k> <shards n>  (finished copies are skipped)
set -u
OUT=$1; BIN=$2; K=$3; N=$4
cd "$(dirname "$0")/.."
mkdir -p $OUT/fc
clean=out/m1_v02/barrel/clean_v01.glb
list=()
j=0
for w in out/m2r2_v01/sw8/*/work.glb; do  # BAND_STRIDE (default 1): every n-th sw8 setting in name order
  j=$((j+1)); [ $(( (j - 1) % ${BAND_STRIDE:-1} )) -eq 0 ] || continue
  list+=("$(basename $(dirname $w))|$w"); done
for fc in 12000 13000 14000 15000 15500 16000 16500 17000 18000 19000 20000; do list+=("fc$fc|$OUT/fc/fc$fc.glb"); done
i=0
for e in "${list[@]}"; do
  i=$((i+1)); [ $(( (i - 1) % N )) -eq $K ] || continue
  tag=${e%%|*}; w=${e#*|}
  [ -e $OUT/$tag/quad_report.json ] && [ -e $OUT/$tag/dist_L0.json ] && continue
  if [ ! -e $w ]; then
    $BIN decimate out/m2_v01/barrel/work200k_v01.glb -o $w --target-faces ${tag#fc} --work '{}' > $OUT/fc/$tag.json 2>/dev/null
  fi
  $BIN quad $clean --work $w -o $OUT/$tag --budgets 508,380,124 > $OUT/$tag.json 2> $OUT/$tag.log
  echo "$tag exit $?" >> $OUT/band_$K.log
  $BIN dist $clean $OUT/$tag/lod0_v01.glb --samples 200000 > $OUT/$tag/dist_L0.json 2>/dev/null
done
echo "shard $K done $(date -Is)" >> $OUT/band_$K.log
