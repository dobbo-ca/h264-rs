# 0004: unpaired fields

Status: accepted in review (PR 4 of `interlace.md`).

## Decision

A field that no picture completes to a pair is output as a frame of its own. Each decoded row is
copied to the missing row beside it, and the frame's POC is that of the field. This holds for a
missing first field and a missing second field. A second field that fails to decode is not the
same: its frame is not output, and the first field stays a reference.

## Why

C.4 does not say what the missing rows of such a frame hold. ffmpeg fills them the same way
("duplicating field"), so a stream with a lost field gives the same frames in both. Leaving them
black or grey would halve the brightness of the picture or comb it.

## Check

No conformance stream has an unpaired field. `tests/parity/run.sh` makes two from `FI1_Sony_E`
(the first field of one pair and the second field of another removed) and requires the frames to
equal ffmpeg's, as Annex B and as MP4 samples.
