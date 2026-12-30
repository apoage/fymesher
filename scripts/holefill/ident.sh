#!/usr/bin/env bash
# FYM-H1 byte identity: 16 default invocations, branch CLI vs main CLI. usage: ident.sh <branch-cli> <main-cli> <outdir> <holey.obj>
set -u
BR=$1; MN=$2; O=$3; H=$4; mkdir -p $O
G=$(ls $HOME/.cache/fymesher-bench/raw/arena-trellis-bowl/*.glb | head -1)
C=$HOME/.cache/fymesher-bench/raw/unirig-tripo-carrot/tripo_carrot.glb
run() { n=$1; shift
  for side in br mn; do
    if [ $side = br ]; then B=$BR; else B=$MN; fi
    d=$O/$side/$n; rm -rf $d; mkdir -p $d
    args=(); for a in "$@"; do args+=("${a//@OUT@/$d}"); done
    timeout -s KILL 900 prlimit --as=12000000000 $B "${args[@]}" > $d/stdout.txt 2> $d/stderr.txt; echo "$n $side rc=$?"
  done; }
run clean_glb clean $G -o @OUT@/c.glb
run clean_report clean $G -o @OUT@/c.obj --report @OUT@/rep.json
run clean_holes clean $H -o @OUT@/c.obj --report @OUT@/rep.json
run clean_carrot clean $C -o @OUT@/c.glb --report @OUT@/rep.json --allow-open
run clean_params clean $H -o @OUT@/c.obj --params '{"passes": 1, "seal_dp_max": 64}'
run clean_minimal_explicit clean $H -o @OUT@/c.obj --params '{"fill": "minimal"}'
run run_clean run builtin:clean $G --out @OUT@/run
run run_clean_attr run builtin:clean $G --out @OUT@/run --attributes
run run_clean_holes run builtin:clean $H --out @OUT@/run
run run_decimate run builtin:decimate $G --out @OUT@/run
run decimate decimate $H -o @OUT@/d.obj --target-faces 2000
run remesh remesh $G -o @OUT@/r.glb
run quad quad $G --out @OUT@/q --budgets 2000
run info info $H
run recipes recipes --json
run modules_clean modules clean.t210 --json
cd $O/br; for f in $(find . -type f | sort); do if cmp -s "$f" "$O/mn/$f"; then echo "IDENT $f"; else echo "DIFF $f"; fi; done
