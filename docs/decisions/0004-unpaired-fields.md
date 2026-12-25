# 0004: unpaired fields

Status: accepted in review (PR 4 of `interlace.md`).

## Decision

A field that no picture completes to a pair is output as a frame of its own. Each decoded row is
copied to the missing row beside it, and the frame's POC is that of the field. This holds for a
missing first field and a missing second field. A second field that fails to decode is not the
same: its frame is not output, and the first field stays a reference.

## Why

C.4 outputs a non-paired field like a frame, but does not say what the missing rows hold. Copying
the decoded rows keeps the picture's brightness and height without combing; black or grey rows
would not.

## ffmpeg differs

ffmpeg 6.1 outputs no frame at all for a lone field of a raw H.264 stream, with or without
`-threads 1`, `-flags2 +showall` and `-flags +output_corrupt`. So the fill has no ffmpeg output to
compare with; we keep the frame, because C.4 outputs it and dropping it loses a picture.

## Check

No conformance stream has an unpaired field. `tests/parity/run.sh` makes two from `FI1_Sony_E`
(the second field of the second pair and the first field of the fifth removed). We must give 17
frames, as Annex B and as MP4 samples, and those without the second and fifth must equal ffmpeg's
15. A unit test in `decoder.rs` checks the copied rows.
