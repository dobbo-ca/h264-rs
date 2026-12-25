# 0004: unpaired fields

Status: accepted in review (PR 4 of `interlace.md`).

## Decision

A field that no picture completes to a pair is output as a frame of its own. Each decoded row is
copied to the missing row beside it, and the frame's POC is that of the field. This holds for a
missing first field and a missing second field. A second field that fails to decode is not the
same: its frame is not output, and the first field stays a reference.

In a push, a lost field is not hidden as an unpaired one:

- A push that fails also drops the open first field (not one cancelled before its first slice,
  which can be sent again).
- The other field of a failed one, and a failed second field sent again, are refused until
  another picture starts. Sending the pair again from its first field works.
- P and B pictures are refused while the first field of a frame that lost its second is still a
  reference: a frame reference list would skip that frame, a field list would miss the lost field.
- Such a frame that is sent again from its first field, before another reference picture,
  replaces the old one (but see below), so the P fields of the pair decode. Should that field
  fail then, the next reference picture is a frame_num gap.
- It does not replace the old one if storing that first field changed the marking of another
  reference (the sliding window or a memory_management_control_operation), which cannot be
  undone: a P field sent again would be predicted from a shorter list. P and B pictures stay
  refused while the old frame is a reference. Once the sliding window is full, storing any
  reference first field does this, so the replacement works only while the window has room
  (with max_num_ref_frames 1, never after an IDR picture).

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
15. Unit tests in `decoder.rs` check the copied rows and the refusals after a lost field.
