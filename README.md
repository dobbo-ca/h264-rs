# h264

A pure-Rust H.264 (AVC) decoder with strict resource limits. It is written from the ITU-T H.264
Recommendation, has no dependencies and denies `unsafe` code everywhere but its SIMD module
(`src/simd/`). `H264_SIMD=scalar|avx2|neon` forces a SIMD tier; a tier
the CPU does not have selects the best one it has.

Status: milestone 1 (`docs/m1-report.md`) and milestone 2, speed (`docs/performance.md`), are
complete: one thread decodes progressive 1080p faster than 30 frames/s on GitHub-hosted x86_64
(AVX2) and arm64 (NEON) runners. Interlace (`docs/interlace.md`) is complete too: field pictures
(PAFF) and MBAFF frames, also both in one stream; the two fields of a pair are one picture. I, P
and B slices are decoded in
CAVLC and CABAC (Intra_4x4, Intra_8x8, Intra_16x16, I_PCM, P_Skip and the P macroblock types, the
B macroblock types with direct spatial and temporal prediction, bi-prediction, explicit and
implicit weighted prediction, quarter-sample motion compensation, the 4x4 and 8x8 transforms, 4x4
and 8x8 scaling lists), with multi-slice pictures, deblocking, cropping, reference picture
marking, frame_num gaps and output in C.4 bumping order through a streaming `Decoder`. The plan
and the milestones are in `docs/design.md`.

Scope: progressive and interlaced, 8-bit 4:2:0, profiles 66, 77, 88 and 100, CAVLC and CABAC.
FMO, other chroma formats, other bit depths, SP/SI slices and data partitioning give
`Error::Unsupported`; ASO (slices out of order) is not supported: `decode` and `push_nal` do not
detect it and can give wrong pictures; `push` gives `InvalidData` when the first slice of a picture
is not sent first.
`docs/limits.md` lists what an interlaced stream can still be refused for.

## Input

Annex B streams (`decode`, `decode_into`), single NAL units (`Decoder::push_nal`), or MP4 samples:
`Decoder::with_avcc` takes the `avcC` record, `push(sample, tag, cancel)` one sample at a time, and
`pull()` returns each picture in output order with the tag of its sample (a field pair: that of its
first field). `probe_avcc` reads the record alone. `push` refuses a picture that its slices do not
cover, SVC and MVC NAL units, a picture before the first IDR picture, a frame_num gap that the SPS
does not allow (a lost picture), and after a field that failed to
decode, the pictures that would need it (`docs/limits.md`).

`Options::metadata` (off by default) adds the VUI sample aspect ratio and colour values
(`Info::vui`) and the raw SEI
messages (`Picture::sei`) to each picture; a malformed SEI and a picture timing clock timestamp are
then errors.

## Limits

Every call takes a `Limits`. There is no unlimited entry point.

| Field | Default | Over it |
|---|---|---|
| `max_alloc` | 1 GiB (peak bytes of one call) | `Error::AllocLimit` |
| `max_width` | 16384 luma samples | `Error::WidthLimit` |
| `max_height` | 16384 luma rows | `Error::HeightLimit` |
| `max_pixels` | `1 << 28` (coded width x height) | `Error::PixelLimit` |
| `max_pictures` | `1 << 20` pictures per decoder | `Error::PictureLimit` |

## License

Apache-2.0; see `LICENSE` and `NOTICE`.

## Patents and use

H.264 (AVC) is covered by third-party patents. The Apache-2.0 licence of this code grants no rights
under patents held by others. Anyone who uses or distributes this code, commercially in particular,
is responsible for getting the licences they need. The author's own use is personal and
non-commercial. This notice does not change the terms of the Apache-2.0 licence.
