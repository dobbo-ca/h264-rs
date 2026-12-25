#!/bin/sh
# run.sh: every clip of corpus.toml (next to this script), decoded by $H264_ORACLE (example
# `oracle`) and by ffmpeg; the framemd5 md5 columns must be equal. One clip on disk at a time.
# $SHARDS and $SHARD (from 0) run one part of the clips; the parts together are all of them.
# Writes a table to the step summary; exit 1 on any failure. CI only.
set -u
. "$(dirname "$0")/lib.sh"
fail=0
{
  echo "| clip | frames ours | frames ffmpeg | result |"
  echo "|---|---|---|---|"
} >> "$summary"
for id in $(clips | awk -v n="${SHARDS:-1}" -v i="${SHARD:-0}" 'NR % n == i'); do
  if fetch "$id" "$w/stream.h264"; then
    check "$id" "$w/stream.h264"
  else
    result=FAIL ours=- theirs=-
  fi
  rm -f "$w/stream.h264"
  [ $result = ok ] || fail=1
  echo "| $id | $ours | $theirs | $result |" >> "$summary"
done
exit $fail
