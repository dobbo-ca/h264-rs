#!/bin/sh
# speed.sh: speed and memory of $H264_ORACLE against single thread ffmpeg, report only. Inputs:
# the 1080p stream of one corpus clip, and two 4K High streams encoded from it here. The 4K
# streams are also checked bit exact. Fails on a mismatch or a decode error, never on speed.
# CI only; needs GNU time.
set -u
. "$(dirname "$0")/lib.sh"
clip=hnc-20260626-1000
fetch $clip "$w/1080p.h264" || exit 1

# encode <out> <size> <level>: 5 reference frames is the most levels 5.1 and 5.2 allow at these
# sizes (MaxDpbMbs 184320, Table A-1); 4096x2304 is the largest 16:9 frame of level 5.2.
encode() {
  ffmpeg -nostdin -v error -i "$w/1080p.h264" -frames:v 300 -vf "scale=$2" -pix_fmt yuv420p \
    -c:v libx264 -profile:v high -level "$3" -preset medium -g 250 -bf 3 -refs 5 \
    -f h264 "$w/$1.h264" 2> /dev/null || { echo "$1: encode failed"; exit 1; }
}
encode 4k 3840:2160 5.1
encode 4k-max-dpb 4096:2304 5.2

# best <command...>: the least wall time of 3 runs, in seconds; fails if a run fails.
best() {
  : > "$w/times"
  for _ in 1 2 3; do
    /usr/bin/time -f %e -o "$w/time" "$@" > /dev/null 2>&1 < /dev/null || return 1
    cat "$w/time" >> "$w/times"
  done
  sort -n "$w/times" | head -n 1
}

fps() { awk -v n="$1" -v t="$2" 'BEGIN { if (t > 0) printf "%.1f", n / t; else printf "-" }'; }

fail=0
cpu=$(lscpu | sed -n 's/^Model name: *//p')
echo "CPU: $cpu"
{
  echo "CPU: $cpu"
  echo
  echo "| input | frames | oracle fps | ffmpeg 1 thread fps | peak_alloc bytes | max RSS KiB | bit exact |"
  echo "|---|---|---|---|---|---|---|"
} >> "$summary"
for name in 1080p 4k 4k-max-dpb; do
  s=$w/$name.h264
  result=-
  if [ $name != 1080p ]; then
    check $name "$s"
    [ $result = ok ] || fail=1
  fi
  n=$("$H264_ORACLE" --frames "$s" 2> /dev/null) || { echo "$name: decode error"; fail=1; continue; }
  t=$(best "$H264_ORACLE" --frames "$s") || { echo "$name: decode error"; fail=1; continue; }
  tf=$(best ffmpeg -nostdin -v error -threads 1 -i "$s" -f null -) ||
    { echo "$name: ffmpeg error"; fail=1; continue; }
  /usr/bin/time -v -o "$w/rss" "$H264_ORACLE" --frames --peak "$s" > /dev/null 2> "$w/peak" ||
    { echo "$name: decode error"; fail=1; continue; }
  peak=$(awk '$1 == "peak_alloc" { print $2 }' "$w/peak")
  rss=$(sed -n 's/.*Maximum resident set size (kbytes): //p' "$w/rss")
  row="| $name | $n | $(fps "$n" "$t") | $(fps "$n" "$tf") | $peak | $rss | $result |"
  echo "$row"
  echo "$row" >> "$summary"
done
exit $fail
