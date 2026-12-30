#!/usr/bin/env bash
# FYM-Q4: 12 default `quad --budgets 5000` invocations, main CLI vs branch CLI; every output file compared with `cmp`
# (JSON files after norm_json.py drops timing / RSS keys). Usage: bytecheck.sh <main_cli> <branch_cli> <out_dir> <in>...
set -u
A=$1; B=$2; O=$3; shift 3
HERE=$(cd "$(dirname "$0")" && pwd)
n=0; same=0
for f in "$@"; do
  n=$((n+1)); [ $n -gt 12 ] && break
  for side in main branch; do
    cli=$A; [ $side = branch ] && cli=$B
    d=$O/$n/$side; rm -rf "$d"; mkdir -p "$d"
    timeout -s KILL 1800 prlimit --as=12000000000 $cli quad "$f" --out "$d/q" --budgets 5000 > "$d/stdout.json" 2> "$d/stderr.txt"; echo "$?" > "$d/rc"
  done
  ok=1
  for p in $(cd $O/$n/main && find . -type f | sort); do
    a=$O/$n/main/$p; b=$O/$n/branch/$p
    [ -f "$b" ] || { echo "  $n missing $p"; ok=0; continue; }
    case $p in
      *.json) python3 "$HERE/norm_json.py" "$a" > "$a.norm"; python3 "$HERE/norm_json.py" "$b" > "$b.norm"; cmp -s "$a.norm" "$b.norm" || { echo "  $n differs $p"; ok=0; } ;;
      *.norm) ;;
      *) cmp -s "$a" "$b" || { echo "  $n differs $p"; ok=0; } ;;
    esac
  done
  [ $ok = 1 ] && same=$((same+1))
  echo "$n $(basename $f) rc main $(cat $O/$n/main/rc) branch $(cat $O/$n/branch/rc) identical=$ok"
done
echo "identical $same / $n"
