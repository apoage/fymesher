#!/usr/bin/env bash
# FYM-H1 measurement (c): the 4 closed public models `clean` opens (WT1v): default clean vs fill refine / fair.
# Usage: closed4.sh <cli> <out dir>. One fymesher process at a time.
set -u
B=$1; O=$2; R=$HOME/.cache/fymesher-bench/raw
for kv in crane-chiba-city=city_triangulated.obj gso-squirrel=model.obj obja-abandoned-washed-up-boat-a806f2=a806f2016fd34f80be69dca8956da0f7.glb unirig-tripo-carrot=tripo_carrot.glb; do
  m=${kv%%=*}; f=$R/$m/${kv#*=}
  for mode in ${MODES:-minimal refine fair}; do
    d=$O/$m/$mode; mkdir -p $d; rm -f $d/c.glb $d/rep.json
    /usr/bin/time -f "%e %M" -o $d/time.txt timeout -s KILL 900 prlimit --as=12000000000 $B clean "$f" -o $d/c.glb --report $d/rep.json --params "{\"fill\":\"$mode\"}" > $d/sum.json 2> $d/err.txt
    echo "$m $mode rc=$? $(tail -1 $d/time.txt)"
  done
done
