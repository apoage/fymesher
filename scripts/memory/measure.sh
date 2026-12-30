#!/usr/bin/env bash
# measure.sh <tag> <outdir> -- <cmd...> : /usr/bin/time -v + VmRSS samples every 0.2 s (t_seconds rss_kb) + stderr log
set -u
tag=$1; od=$2; shift 3
mkdir -p "$od"
t0=$(date +%s.%N)
/usr/bin/time -v -o "$od/$tag.time" "$@" > "$od/$tag.stdout" 2> "$od/$tag.stderr" &
tp=$!
sleep 0.05
child=$(pgrep -P $tp | head -1)
: > "$od/$tag.rss"
while kill -0 $tp 2>/dev/null; do
  [ -n "$child" ] && r=$(awk '/VmRSS/{print $2}' /proc/$child/status 2>/dev/null) && [ -n "$r" ] && \
    echo "$(echo "$(date +%s.%N) - $t0" | bc) $r" >> "$od/$tag.rss"
  sleep 0.2
done
wait $tp; rc=$?
echo "$tag exit=$rc peak_kb=$(awk -F: '/Maximum resident/{gsub(/ /,"",$2);print $2}' "$od/$tag.time") wall=$(awk '/Elapsed/{print $NF}' "$od/$tag.time")"
exit $rc
