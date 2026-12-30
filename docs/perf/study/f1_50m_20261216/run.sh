#!/usr/bin/env bash
# FYM-F1 item 9: 50 M + 20 M measurements on main's CLI (81beeaf); one process at a time, fixed list, no loops beyond it
W=$TMPDIR/m9; CLI=$TMPDIR/bin/fymesher-main-81beeaf; GEN=$TMPDIR/bin/bigmesh_gen-shared-20261215
BASE=<bench>/raw/crane-spot/spot_triangulated.obj
cd $W || exit 9
export RAYON_NUM_THREADS=4
run() { # tag, then the command
  local tag=$1; shift
  echo "== $tag $(date +%T) load: $(cut -d' ' -f1-3 /proc/loadavg)" >> $W/runs.txt
  /usr/bin/time -v timeout -s KILL 1800 prlimit --as=18000000000 "$@" > $W/logs/$tag.json 2> $W/logs/$tag.err
  local rc=$?
  echo "$tag rc=$rc" | tee -a $W/runs.txt
}
mkdir -p logs out
run gen50 $GEN $BASE 50000000 0.003 1 $W/organic_50m
rm -f $W/organic_50m.obj $W/organic_50m.ply
run m50_voxel_on      $CLI voxel $W/organic_50m.glb -o out/v50.glb --faces 100000 --prepass on
run m50_decimate_on   $CLI decimate $W/organic_50m.glb -o out/d50.glb --target-faces 100000 --prepass on
run m50_vis_auto      $CLI visibility $W/organic_50m.glb --dirs 64
rm -f $W/organic_50m.glb out/v50.glb out/d50.glb
run gen20 $GEN $BASE 20000000 0.003 1 $W/organic_20m
rm -f $W/organic_20m.obj $W/organic_20m.ply
run m20_voxel_off     $CLI voxel $W/organic_20m.glb -o out/v20a.glb --faces 100000 --prepass off
run m20_voxel_on      $CLI voxel $W/organic_20m.glb -o out/v20b.glb --faces 100000 --prepass on
run m20_decimate_off  $CLI decimate $W/organic_20m.glb -o out/d20a.glb --target-faces 100000 --prepass off
run m20_decimate_on   $CLI decimate $W/organic_20m.glb -o out/d20b.glb --target-faces 100000 --prepass on
run m20_vis_off       $CLI visibility $W/organic_20m.glb --dirs 64 --prepass off
run m20_vis_auto      $CLI visibility $W/organic_20m.glb --dirs 64
rm -f $W/organic_20m.glb out/*.glb
echo "done $(date +%T)" >> $W/runs.txt
