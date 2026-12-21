# h264

A pure-Rust H.264 (AVC) decoder with strict resource limits. It is written from the ITU-T H.264
Recommendation, has no dependencies and forbids `unsafe` code.

Status: M1a in progress. The crate parses NAL units, sequence and picture parameter sets (with
scaling lists) and slice headers. Slice decoding is not implemented yet: `decode` returns
`Error::Unsupported("slice decoding")` once it has parsed the first slice header. The plan and
the milestones are in `docs/design.md`.

Scope of milestone 1: progressive frames, 8-bit 4:2:0, profiles 66, 77, 88 and 100, CAVLC and
CABAC. Interlace, FMO/ASO, other chroma formats, other bit depths, SP/SI slices and data
partitioning give `Error::Unsupported`.

## Limits

Every call takes a `Limits`. There is no unlimited entry point.

| Field | Default | Over it |
|---|---|---|
| `max_alloc` | 1 GiB (peak bytes of one call) | `Error::AllocLimit` |
| `max_width` | 16384 luma samples | `Error::WidthLimit` |
| `max_height` | 16384 luma rows | `Error::HeightLimit` |
| `max_pixels` | `1 << 28` (coded width x height) | `Error::PixelLimit` |
| `max_pictures` | 4096 pictures per call | `Error::PictureLimit` |

## License

Apache-2.0; see `LICENSE` and `NOTICE`.
