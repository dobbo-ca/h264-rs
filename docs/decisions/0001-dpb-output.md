# 0001: Output order and DPB size

Status: accepted (M1b).

## Decision

Pictures leave the decoder in the order of the output order conformance decoder of Annex C.4:

- Storage and removal follow C.4.4 and C.4.5.1/C.4.5.2. A reference picture, or a non-reference
  picture that does not have the lowest POC of the waiting pictures, is stored after "bumping"
  (C.4.5.3) has freed a frame buffer; a non-reference picture with the lowest POC is output at
  once when the DPB is full.
- Bumping outputs the picture with the smallest PicOrderCnt among those needed for output (the
  earliest stored on a tie).
- An IDR picture, or a picture with memory_management_control_operation 5, outputs every waiting
  picture first (no_output_of_prior_pics_flag 1 discards them instead; it is inferred when the
  frame size or the DPB size changes, C.4.4).
- At the end of the stream every waiting picture is output in POC order (`Decoder::flush`).

The DPB size in frames is `max_dec_frame_buffering` of the VUI bitstream_restriction when the
SPS sends it, else MaxDpbFrames = Min(MaxDpbMbs / (PicWidthInMbs * FrameHeightInMbs), 16) with
MaxDpbMbs from Table A-1 for the level (16 for an unknown level). It is never below
Max(1, max_num_ref_frames), so the reference frames always fit. `max_num_reorder_frames` is
parsed but not used: output waits for a full DPB, as C.4 specifies, instead of leaving early.

## Reference for correctness

The JVT conformance yuv files are the primary gate: the decoder must reproduce them
sample for sample, in their frame order and count. ffmpeg is the secondary oracle. Where it
disagrees only in how many pictures it emits at the end of a stream (it may drop or add pictures
that the DPB still holds), that difference is recorded below and the decoder is not changed to
match it.

## Known differences from ffmpeg

None recorded yet.
