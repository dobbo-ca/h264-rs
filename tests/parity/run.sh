#!/bin/sh
# run.sh <cache-dir> <report-dir> "<gates>": for every [[file]] of corpus.toml (next to this script) of the requested
# gates (streams of other gates are not run), decode the bitstream with $H264_ORACLE (our
# decoder, example `oracle`) and compare
#   1. its framemd5 md5 column with ffmpeg's framemd5 of the same bitstream, and
#   2. the md5 of its raw yuv420p output (--raw) with the md5 of the JVT reference yuv,
# and both again for the stream rewrapped as an avcC record and MP4 samples (--avcc).
# It also compares the two oracles, ffmpeg's frames with the JVT yuv (report only).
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
  echo "| stream | gate | vs ffmpeg | vs JVT yuv | as MP4 samples | ffmpeg vs JVT yuv | notes |"
  echo "|---|---|---|---|---|---|---|"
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
  ffmpeg -nostdin -v error -flags unaligned -i "$b" -f framemd5 -pix_fmt yuv420p - 2> /dev/null | grep -v '^#' > "$w/ff.framemd5"
  cut -d, -f6 "$w/ff.framemd5" | tr -d ' ' > "$w/ff.md5s"
  # ffmpeg against the JVT yuv, cut into frames of ffmpeg's frame size.
  size=$(head -n 1 "$w/ff.framemd5" | cut -d, -f5 | tr -d ' ')
  : > "$w/jvt.md5s"
  [ -z "$size" ] || split -b "$size" --filter=md5sum "$y" | cut -d' ' -f1 > "$w/jvt.md5s"
  if [ -s "$w/ff.md5s" ] && cmp -s "$w/ff.md5s" "$w/jvt.md5s"; then
    fj=ok
  else
    fj=FAIL
    notes="$notes frames ffmpeg $(wc -l < "$w/ff.md5s") jvt $(wc -l < "$w/jvt.md5s");"
    diff "$w/ff.md5s" "$w/jvt.md5s" | head -n 40 > "$rep/diff/$name.ffmpeg-jvt.txt"
  fi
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
  # The same md5s from the avcC record and samples. The decoder's messages are fixed texts.
  "$H264_ORACLE" --avcc "$b" > "$w/avcc.framemd5" < /dev/null 2> "$w/avcc.err"; rc3=$?
  "$H264_ORACLE" --avcc --raw "$b" > "$w/avcc.yuv" < /dev/null 2> /dev/null; rc4=$?
  cut -d, -f6 "$w/avcc.framemd5" | tr -d ' ' > "$w/avcc.md5s"
  if [ "$rc3" = 0 ] && [ "$rc4" = 0 ] && [ -s "$w/ff.md5s" ] && cmp -s "$w/avcc.md5s" "$w/ff.md5s" &&
    [ -n "$want" ] && [ "$want" = "$(md5sum < "$w/avcc.yuv" | cut -d' ' -f1)" ]; then
    mr=ok
  else
    mr=FAIL
    notes="$notes avcc exit $rc3 $rc4, frames $(wc -l < "$w/avcc.md5s") $(head -n 1 "$w/avcc.err");"
  fi
  [ "$ffr" = ok ] && [ "$jr" = ok ] && [ "$mr" = ok ] || fail=1
  echo "| $name | $gate | $ffr | $jr | $mr | $fj | $notes |" >> "$rep/summary.md"
  echo "$name $gate ffmpeg=$ffr jvt=$jr avcc=$mr ffmpeg-vs-jvt=$fj"
done < "$w/list.tsv"
rm -rf "$w"
echo "streams: $n, status: $fail"
echo "streams run: $n" >> "$rep/summary.md"
echo "$fail" > "$rep/status"
