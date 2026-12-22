#!/bin/sh
# run.sh <cache-dir> <report-dir> "<gates>": for every [[file]] of corpus.toml (next to this script) of the requested
# gates (streams of other gates are not run), decode the bitstream with $H264_ORACLE (our
# decoder, example `oracle`) and compare
#   1. its framemd5 md5 column with ffmpeg's framemd5 of the same bitstream, and
#   2. the md5 of its raw yuv420p output (--raw) with the md5 of the JVT reference yuv.
# Writes <report-dir>/summary.md, <report-dir>/diff/<stream>.txt (capped) and <report-dir>/status
# (1 if any requested stream fails, else 0). Prints only stream names, md5s and counts. CI only.
set -u
[ $# -eq 3 ] || { echo "usage: run.sh <cache-dir> <report-dir> <gates>" >&2; exit 2; }
dir=$1 rep=$2 gates=$3
toml=$(dirname "$0")/corpus.toml
: "${H264_ORACLE:?H264_ORACLE not set}"
tab=$(printf '\t')
mkdir -p "$rep/diff" "$rep/w"
w=$rep/w
fail=0 n=0
{
  echo "| stream | gate | vs ffmpeg | vs JVT yuv | notes |"
  echo "|---|---|---|---|---|"
} > "$rep/summary.md"
awk -F' = ' -v OFS='\t' '
  function emit() { if (p != "") print p, g, b, y, t; p = g = b = y = t = "" }
  /^\[\[file\]\]/ { emit() }
  $1 == "path" { p = $2 } $1 == "gate" { g = $2 } $1 == "bitstream" { b = $2 } $1 == "yuv" { y = $2 }
  $1 == "note" { t = $2 }
  END { emit() }' "$toml" | tr -d '"' > "$w/list.tsv"
while IFS=$tab read -r path gate bit yuv note; do
  case " $gates " in *" $gate "*) ;; *) continue ;; esac
  name=${path%.zip}
  x=$dir/x/$name
  b=$x/$(basename "$bit") y=$x/$(basename "$yuv")
  n=$((n + 1))
  notes=$note
  # Our decoder: framemd5 lines, then raw yuv420p.
  "$H264_ORACLE" "$b" > "$w/ours.framemd5" < /dev/null 2> /dev/null; rc1=$?
  "$H264_ORACLE" --raw "$b" > "$w/ours.yuv" < /dev/null 2> /dev/null; rc2=$?
  cut -d, -f6 "$w/ours.framemd5" | tr -d ' ' > "$w/ours.md5s"
  # ffmpeg.
  ffmpeg -nostdin -v error -flags unaligned -i "$b" -f framemd5 -pix_fmt yuv420p - 2> /dev/null | grep -v '^#' | cut -d, -f6 | tr -d ' ' > "$w/ff.md5s"
  if [ "$rc1" = 0 ] && [ -s "$w/ff.md5s" ] && cmp -s "$w/ours.md5s" "$w/ff.md5s"; then
    ffr=ok
  else
    ffr=FAIL
    notes="$notes oracle exit $rc1; frames ours $(wc -l < "$w/ours.md5s") ffmpeg $(wc -l < "$w/ff.md5s");"
    diff "$w/ours.md5s" "$w/ff.md5s" | head -n 40 > "$rep/diff/$name.ffmpeg.txt"
  fi
  want=$(md5sum < "$y" 2> /dev/null | cut -d' ' -f1)
  got=$(md5sum < "$w/ours.yuv" | cut -d' ' -f1)
  if [ "$rc2" = 0 ] && [ -n "$want" ] && [ "$want" = "$got" ]; then
    jr=ok
  else
    jr=FAIL
    notes="$notes yuv md5 ours $got jvt $want size ours $(wc -c < "$w/ours.yuv") jvt $(wc -c < "$y" 2> /dev/null);"
  fi
  [ "$ffr" = ok ] && [ "$jr" = ok ] || fail=1
  echo "| $name | $gate | $ffr | $jr | $notes |" >> "$rep/summary.md"
  echo "$name $gate ffmpeg=$ffr jvt=$jr"
done < "$w/list.tsv"
rm -rf "$w"
echo "streams: $n, status: $fail"
echo "streams run: $n" >> "$rep/summary.md"
echo "$fail" > "$rep/status"
