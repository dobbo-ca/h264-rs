#!/bin/sh
# warm.sh: downloads every clip of corpus.toml into $CLIPS, all at once. ci-cache.yml only.
set -u
H264_ORACLE=- # lib.sh asks for it; nothing is decoded here.
. "$(dirname "$0")/lib.sh"
: "${CLIPS:?CLIPS not set}"
pids=
for id in $(clips); do
  fetch "$id" "$w/$id.h264" &
  pids="$pids $!"
done
rc=0
for p in $pids; do wait "$p" || rc=1; done
exit $rc
