# Resource limits

There is no unlimited entry point: every call takes a `Limits`.

| Field | Default | Checked | Over it |
|---|---|---|---|
| `max_alloc` | 1 GiB | before each allocation that scales with the input | `AllocLimit` (`OutOfMemory` if the allocator refuses) |
| `max_width` | 16384 luma samples | coded width, when the SPS is parsed | `WidthLimit` |
| `max_height` | 16384 luma rows | coded height, when the SPS is parsed | `HeightLimit` |
| `max_pixels` | `1 << 28` | coded width x height, when the SPS is parsed | `PixelLimit` |
| `max_pictures` | `1 << 20` | at the first slice of each picture (a field pair counts once), over the decoder's life | `PictureLimit` |

The cancel flag is not a `Limits` field. It is read before every NAL unit and every
macroblock (`Cancelled`).

## Interlaced streams: what is still refused

Field pictures and MBAFF frames decode (`interlace.md`). These refusals can still hit an
interlaced stream that is within the profiles and formats of the README:

| Stream | Entry points | Error |
|---|---|---|
| A B slice while the DPB holds a "non-existing" frame of a frame_num gap, with `pic_order_cnt_type` 1 or 2 | all | `Unsupported` |
| A picture timing SEI with a clock timestamp (the SPS has `pic_struct_present_flag` 1) | all, with `Options::metadata` | `Unsupported` |
| Every picture before the first IDR picture, as in a stream cut at a recovery point | `push` | `Unsupported` |
| A frame_num gap that the SPS does not allow | `push` | `InvalidData` |
| The other field of one that failed to decode in a push, until another picture starts (`decisions/0004`) | `push` | `InvalidData` |
| P and B pictures while the first field of a frame whose second field failed is still a reference (`decisions/0004`) | `push` | `InvalidData` |

A field that is simply missing is not an error: the one that is there is output alone.

`push` also has the checks that do not depend on the coding (see `Decoder::push`).

None of the 73 interlaced streams of the gates has weighted prediction, an unpaired field, mmco 2,
5 or 6 in a field or an MBAFF frame, `pic_order_cnt_type` 2, `disable_deblocking_filter_idc` 2,
non-zero deblocking offsets or cropping (`interlace.md` section 1; section 5 says how each is covered instead).

## What is charged against `max_alloc`

| Buffer | Bytes | Released |
|---|---|---|
| Fixed reserve | 64 KiB | never (booked at the start) |
| Frame of the DPB pool, per macroblock: planes | 384 | when the frame is freed (size change, drop of the decoder) |
| Same frame, per macroblock: `MbInfo` (modes, coefficient counts, the motion store) | `size_of::<MbInfo>()` | with the frame |
| Half-height frame a field is decoded in, per macroblock of a field | `384 + size_of::<MbInfo>()` | size change, drop of the decoder |
| Output picture | cropped width x height x 3/2, plus the picture, plane and queue records | when `next_picture` hands it out; `decode_into` keeps it until it returns |
| Unescaped NAL payload (RBSP) | payload length | after the NAL unit |
| SEI message (`Options::metadata`) | payload length plus two `SeiMessage` records | with the output picture that carries it, else when its picture is dropped or its frame reused; a waiting one at `flush` |
| Parameter sets (32 SPS, 256 PPS at most) | one record per stored id | with the decoder |

The pool holds at most 17 frames (a DPB of 16 and the picture being decoded).

The fixed reserve covers what the syntax bounds and so is not charged one by one: the lists of a
slice header, the POC cycle offsets of the sequence parameter sets (255 entries, 32 sets), the
reference picture lists, the DPB entries and the NAL unit list of an `avcC` record (286 entries).

Not charged: the input stream (the caller's), the caller's own vector of pictures, spare capacity
of the output queue and of the `decode_into` vector, and allocator overhead.

## Measured peak bytes

Method: `cargo build --release --example oracle`, then `oracle --frames --peak <stream>` prints
`peak_alloc <bytes>` (`Decoder::peak_alloc`) to stderr. It is the most bytes booked at once by the
streaming decoder, the fixed reserve included, with every picture taken as soon as it is ready.
It is the ledger's count, not the process's resident size.

| Stream | Coded size | Pictures | Peak bytes |
|---|---|---|---|
| 1080p phone clip (High) | 1920x1088 | 472 | 42383724 |
| 4K High, level 5.1, 5 reference frames | 3840x2160 | 300 | 189890656 |
| 4K High, level 5.2, 5 reference frames | 4096x2304 | 300 | 216013963 |

The largest of these, 216 MB, is about one fifth of the default `max_alloc`. Five reference
frames is the most that levels 5.1 and 5.2 allow at these sizes. The streams come from
`tests/phone/speed.sh`, which also reports the process's maximum resident size.
