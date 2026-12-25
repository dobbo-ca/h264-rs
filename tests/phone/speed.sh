#!/bin/sh
# speed.sh <input> <part>: <input> is 1080p (the stream of one corpus clip) or 4k or 4k-max-dpb
# (4K High streams encoded from it here). <part> is speed (speed and memory of $H264_ORACLE against
# single thread ffmpeg, report only) or exact (a 4K stream checked bit exact). Fails on a mismatch
# or a decode error, never on speed. CI only; speed needs GNU time.
set -u
# No arguments: every part. /ci on a PR still calls it that way until corpus.yml on main changes.
if [ $# -eq 0 ]; then
  rc=0
  for p in "1080p speed" "4k exact" "4k speed" "4k-max-dpb exact" "4k-max-dpb speed"; do
    sh "$0" $p || rc=1
  done
  exit $rc
fi
[ $# -eq 2 ] || { echo "usage: speed.sh <1080p|4k|4k-max-dpb> <exact|speed>" >&2; exit 2; }
input=$1 part=$2
case $input/$part in
  1080p/speed | 4k/exact | 4k/speed | 4k-max-dpb/exact | 4k-max-dpb/speed) ;;
  *) echo "speed.sh: no $part of $input" >&2; exit 2 ;;
esac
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
case $input in
  4k) encode 4k 3840:2160 5.1 ;;
  4k-max-dpb) encode 4k-max-dpb 4096:2304 5.2 ;;
esac
s=$w/$input.h264
if [ "$part" = exact ]; then
  check "$input" "$s"
  echo "$input bit exact with ffmpeg: $result" >> "$summary"
  [ $result = ok ]
  exit
fi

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

cpu=$(lscpu | sed -n 's/^Model name: *//p')
echo "CPU: $cpu"
{
  echo "CPU: $cpu"
  echo
  echo "| input | frames | oracle fps | ffmpeg 1 thread fps | peak_alloc bytes | max RSS KiB |"
  echo "|---|---|---|---|---|---|"
} >> "$summary"
n=$(/usr/bin/time -v -o "$w/rss" "$H264_ORACLE" --frames --peak "$s" 2> "$w/peak") || { echo "$input: decode error"; exit 1; }
t=$(best "$H264_ORACLE" --frames "$s") || { echo "$input: decode error"; exit 1; }
tf=$(best ffmpeg -nostdin -v error -threads 1 -i "$s" -f null -) || { echo "$input: ffmpeg error"; exit 1; }
peak=$(awk '$1 == "peak_alloc" { print $2 }' "$w/peak")
rss=$(sed -n 's/.*Maximum resident set size (kbytes): //p' "$w/rss")
row="| $input | $n | $(fps "$n" "$t") | $(fps "$n" "$tf") | $peak | $rss |"
echo "$row"
echo "$row" >> "$summary"
