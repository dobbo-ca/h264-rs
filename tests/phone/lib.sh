# Sourced by run.sh, speed.sh and warm.sh. CI only. Most clips carry a location payload: nothing
# here may print a url, a file or any metadata, and no media outlives the script (docs/parity.md),
# but for the extracted video stream, without the container's metadata, that $CLIPS keeps.
phone=$(dirname "$0")
: "${H264_ORACLE:?H264_ORACLE not set}"
summary=${GITHUB_STEP_SUMMARY:-/dev/stdout}
w=$(mktemp -d) || exit 1
trap 'rm -rf "$w"' EXIT
trap 'exit 1' HUP INT TERM
[ -z "${CLIPS:-}" ] || mkdir -p "$CLIPS"

clips() { sed -n 's/^id = "\(.*\)"$/\1/p' "$phone/corpus.toml"; }

# field <id> <key>: the value of <key> in the [[clip]] of <id>.
field() {
  awk -F' = ' -v id="\"$1\"" -v key="$2" '
    $1 == "id" { on = ($2 == id) }
    on && $1 == key { gsub(/"/, "", $2); print $2 }' "$phone/corpus.toml"
}

# fetch <id> <out>: downloads the clip, checks size and sha256, extracts the Annex B stream to
# <out> and deletes the original. With $CLIPS set, the stream is kept there under the sha256 of the
# original (ci-cache.yml saves it from main) and a kept one is used without a download.
fetch() {
  url=$(field "$1" url) size=$(field "$1" size) sum=$(field "$1" sha256)
  kept=${CLIPS:+$CLIPS/$sum.h264}
  if [ -f "$kept" ]; then
    cp "$kept" "$2"
    return
  fi
  try=0
  while :; do
    rm -f "$2.original"
    curl -fsL --retry 3 -o "$2.original" "$url" 2> /dev/null
    got=$(stat -c %s "$2.original" 2> /dev/null || echo 0)
    [ "$got" = "$size" ] && break
    try=$((try + 1))
    [ $try -lt 5 ] || { echo "$1: size $got, want $size"; rm -f "$2.original"; return 1; }
    sleep $((try * 20))
  done
  rc=0
  if ! echo "$sum  $2.original" | sha256sum -c --status; then
    echo "$1: sha256 mismatch"
    rc=1
  elif ! ffmpeg -nostdin -v error -i "$2.original" -map 0:v:0 -c:v copy \
    -bsf:v h264_mp4toannexb -f h264 "$2" 2> /dev/null; then
    echo "$1: extract failed"
    rc=1
  fi
  rm -f "$2.original"
  [ $rc != 0 ] || [ -z "$kept" ] || cp "$2" "$kept"
  return $rc
}

# check <name> <stream>: compares the framemd5 md5 column of the oracle with ffmpeg's. Sets
# result (ok or FAIL), ours and theirs (picture counts). The format filter keeps a full range
# stream full range; -pix_fmt yuv420p would rescale it.
check() {
  "$H264_ORACLE" "$2" > "$w/ours" 2> /dev/null < /dev/null; rc1=$?
  "$H264_ORACLE" --avcc "$2" > "$w/avcc" 2> /dev/null < /dev/null; rc3=$?
  ffmpeg -nostdin -v error -flags unaligned -i "$2" -fps_mode passthrough \
    -vf 'format=pix_fmts=yuv420p|yuvj420p' -f framemd5 - > "$w/theirs" 2> /dev/null; rc2=$?
  cut -d, -f6 "$w/ours" | tr -d ' ' > "$w/ours.md5"
  cut -d, -f6 "$w/avcc" | tr -d ' ' > "$w/avcc.md5"
  grep -v '^#' "$w/theirs" | cut -d, -f6 | tr -d ' ' > "$w/theirs.md5"
  ours=$(($(wc -l < "$w/ours.md5"))) theirs=$(($(wc -l < "$w/theirs.md5")))
  result=FAIL
  if [ $rc1 = 0 ] && [ $rc2 = 0 ] && [ $rc3 = 0 ] && [ $theirs -gt 0 ] &&
    cmp -s "$w/ours.md5" "$w/theirs.md5" && cmp -s "$w/avcc.md5" "$w/theirs.md5"; then
    result=ok
  fi
  echo "$1: $result, frames ours $ours ffmpeg $theirs, exit ours $rc1 ffmpeg $rc2," \
    "as MP4 samples exit $rc3 frames $(($(wc -l < "$w/avcc.md5")))," \
    "md5 of md5s ours $(md5sum < "$w/ours.md5" | cut -d' ' -f1)" \
    "ffmpeg $(md5sum < "$w/theirs.md5" | cut -d' ' -f1)"
}
