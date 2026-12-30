#!/bin/bash
# docs/m3 sheets (JPEG <= 300 KB, < 1950 px tall): per prop, fymesher quad-dominant LOD0 / LOD1 / LOD2, quad mode LOD0,
# and the project's voxel + COLLAPSE LOD0 (the comparison arm, mapped back from the bench frame), quad wireframe over shaded.
# usage: tools/m3_sheets_v01.sh <gate run dir> <out dir> <version tag>
set -u
R=$1; O=$2; V=$3
cd "$(dirname "$0")/.."
KP=${FYMESHER_GAME_PROPS_ROOT:-$HOME/game_props}/assets_staging/shellclean_env_v03/bin/python
GAME_PROPS=${FYMESHER_GAME_PROPS_ROOT:-$HOME/game_props}/assets_staging
J=$GAME_PROPS/prim_w4_v01/sharp_v01/judge_v01/batch_judge_v01/in/items
declare -A KID=( [barrel]=oil_barrel [crate]=wooden_crate [cooler]=cooler_box [shotgun]=wpn_boat_shotgun_pump )
declare -A FR=( [barrel]=$GAME_PROPS/bench_v01/cache/oil_barrel/bakeref_v01.json [crate]=$GAME_PROPS/bench_v01/cache/wooden_crate/bakeref_v01.json
                [cooler]=$GAME_PROPS/bench_v01/cache/cooler_box/bakeref_v01.json [shotgun]=$GAME_PROPS/mesh_search_v01/cache/wpn_boat_shotgun_pump/bakeref_v01.json )
declare -A VW=( [barrel]="3q,top,3qlow,bottom" [crate]="3q,top,3qlow,back3q" [cooler]="3q,top,3qlow,back3q" [shotgun]="front,3q,back3q,top" )
declare -A BUD=( [barrel]="508/380/124" [crate]="264/188/96" [cooler]="598/390/180" [shotgun]="3200/1600/500" )
mkdir -p $O
for p in ${M3_SHEET_PROPS:-barrel shotgun cooler crate}; do
  d=$R/$p; [ -d $d ] || continue
  v4=${VW[$p]}; v2=$(echo $v4 | cut -d, -f1,2)
  ref=$J/${KID[$p]}/VC_L0.glb; [ $p = shotgun ] && ref=$d/ref/VC005_L0.glb
  reflab="game voxel + COLLAPSE LOD0 (comparison arm; triangles)"; [ $p = shotgun ] && reflab="game voxel 0.5 % + COLLAPSE LOD0 (comparison arm; triangles)"
  SHEET_PX=${SHEET_PX:-380} $KP -I tools/quad_sheet_v01.py $O/${p}_quads_$V.jpg "$p: ${M3_SHEET_TITLE:-fymesher ${M3_SHEET_LABEL:-M3 route A}} at game budgets ${BUD[$p]} (BEFORE REVIEW). Grey quads, orange triangles; dots: valence 3 blue, 5 red, 6+ magenta" \
    "fymesher quad-dominant LOD0|$d/quad-dominant/lod0_quads_v01.obj|$v4" \
    "fymesher quad-dominant LOD1|$d/quad-dominant/lod1_quads_v01.obj|$v2" \
    "fymesher quad-dominant LOD2|$d/quad-dominant/lod2_quads_v01.obj|$v2" \
    "fymesher --mode quad LOD0|$d/quad/lod0_quads_v01.obj|$v2" \
    "$reflab|$ref|$v2|${FR[$p]}"
done
