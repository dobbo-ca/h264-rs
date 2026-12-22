# 0003: `max_pictures` default

Status: accepted (M1f).

## Decision

`Limits::max_pictures` keeps its meaning (pictures decoded by one call or one streaming
decoder) and its default goes from 4096 to `1 << 20` (1 048 576).

## Why

The count runs over the decoder's whole life, so with 4096 any video longer than about two
minutes at 30 pictures per second failed. `1 << 20` is over nine hours at that rate. The limit
does not need to be small: memory is bounded by `max_alloc`, and a taken picture releases its
bytes. It remains a cap on the work and output of one stream; a caller with untrusted input can
lower it, one with longer videos can raise it.

## Other counters on a long stream

- `frame_num` wraps modulo `MaxFrameNum` (8.2.4.1, 8.2.5.2); the gap process is bounded by
  `MaxFrameNum` (at most 65536) frames per picture.
- The picture order count state is 64-bit; `PicOrderCnt` itself is 32-bit as the Recommendation
  requires, and a value outside it is `Error::InvalidData`. An IDR picture or mmco5 restarts it.
- The picture count and the slice number saturate.
- The ledger counts bytes in use, not bytes ever allocated, except for the pictures of
  `decode_into`, which stay booked until the call returns.
