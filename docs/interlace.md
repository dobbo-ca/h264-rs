# Interlaced decoding: PAFF, then MBAFF

Design for issue #34. Status: implemented; gates i1 to i9 are in `tests/parity/gates`.

**Bar:** bit exact on the 73 interlaced 8-bit 4:2:0 conformance streams below, against both oracles
of `parity.md` (the JVT yuv and ffmpeg), with no measurable loss on the progressive clips.

**Shape of the solution:**

- **Field pictures** are decoded into a half-height scratch frame with ordinary strides, deblocked
  there, then woven into the frame of the DPB. Only motion compensation reads a field of a frame.
- **MBAFF frames** are decoded in place. A field macroblock is written with a row offset and a
  doubled stride. All MBAFF rules sit behind one const generic, so progressive and field pictures
  run the code they run today.

Clause numbers are those of ITU-T H.264 (08/2024). `file:line` refers to commit `8fd7468`, the head
of the MP4 input change (#36) on which this builds. "Inferred" marks a conclusion of this design
that the Recommendation does not state in those words.

## 1. Conformance streams and gates

Every zip is in the ITU listing, at the URL pattern `corpus.toml` uses:

- Main and Extended: `https://www.itu.int/wftp3/av-arch/jvt-site/draft_conformance/AVCv1/<name>.zip`
- High (gates i4 and i8, and the names marked H): the same with `FRExt/` instead of `AVCv1/`

The features come from the files, not from the H.264.1 text: the SPS, PPS and slice headers of all
73 streams were parsed for this document. In all 73, `direct_8x8_inference_flag` is 1, and the yuv
holds exactly one picture per frame or field pair. "Deblocking off" means
`disable_deblocking_filter_idc` 1 in every slice. Together the zips are 1.1 GB.

The `direct` column is `direct_spatial_mv_pred_flag` of the slice headers, not use: the readmes of
`CVMP_MOT_FLD_L30_B`, `CVMP_MOT_FRM_L31_B`, `CAMP_MOT_MBAFF_L30` and `_L31` say those streams have
no direct macroblocks.

A gate passes when its streams and all earlier gates, `m1a` to `m1e` included, are bit exact against
both oracles, as Annex B and as MP4 samples. Later streams must give `Unsupported` or decode; they
must not panic.

`run.sh` selects whole gates only, so `corpus.toml` splits two of them: `i1a` is `FI1_Sony_E` and
`i1b` the other six of i1; `i6a` is `CVMANL1_TOSHIBA_B` and `CVMANL2_TOSHIBA_B`, and `i6b` the other
five of i6. "Gate i1" or "gate i6" means both halves.

**i1: field pictures, I and P, CAVLC (7).** Field pairs, weaving, field scan, field reference lists.

| stream | size | entropy | slices | direct | pictures | also |
|---|---|---|---|---|---|---|
| `FI1_Sony_E` | 192x128 | CAVLC | I | - | 34 fields | - |
| `CVNLFI1_Sony_C` | 720x480 | CAVLC | I P | - | 34 fields | deblocking off, multi-slice |
| `Sharp_MP_Field_1_B` | 720x480 | CAVLC | I P | - | 30 fields | deblocking off, POC type 1 |
| `Sharp_MP_Field_2_B` | 720x480 | CAVLC | I P | - | 30 fields | deblocking off, POC type 1 |
| `CVFI1_Sony_D` | 720x480 | CAVLC | I P | - | 34 fields | multi-slice |
| `CVFI1_SVA_C` | 720x480 | CAVLC | I P | - | 14 fields | - |
| `MR6_BT_B` | 192x128 | CAVLC | I P | - | 120 fields | POC type 1, list modification, mmco 1/3/4, profile_idc 88 |

**i2: B field pictures, CAVLC (8).** Field direct modes, field POC distances.

| stream | size | entropy | slices | direct | pictures | also |
|---|---|---|---|---|---|---|
| `CVNLFI2_Sony_H` | 720x480 | CAVLC | I P B | temporal | 34 fields | deblocking off, multi-slice |
| `Sharp_MP_Field_3_B` | 720x480 | CAVLC | I P B | spatial | 30 fields | deblocking off, POC type 1 |
| `CVFI2_Sony_H` | 720x480 | CAVLC | I P B | temporal | 34 fields | multi-slice |
| `CVFI2_SVA_C` | 720x480 | CAVLC | I P B | spatial | 26 fields | POC type 1 |
| `cavlc_mot_fld0_full_B` | 720x480 | CAVLC | I P B | spatial | 60 fields | - |
| `CVMP_MOT_FLD_L30_B` | 720x480 | CAVLC | I P B | temporal | 60 fields | - |
| `CVMP_MOT_FRM_L31_B` | 720x480 | CAVLC | I P B | temporal | 60 fields | - |
| `MR8_BT_B` | 192x128 | CAVLC | I P B | temporal | 116 fields | POC type 1, list modification, mmco 3/4, profile_idc 88 |

**i3: CABAC field pictures (3).** Field contexts for the significance map.

| stream | size | entropy | slices | direct | pictures | also |
|---|---|---|---|---|---|---|
| `CABREF3_Sand_D` | 352x288 | CABAC | I P B | temporal | 100 fields | - |
| `CAFI1_SVA_C` | 720x480 | CABAC | I P B | spatial | 66 fields | - |
| `cabac_mot_fld0_full` | 720x480 | CABAC | I P B | temporal | 60 fields | - |

**i4: High profile field pictures (10), all H.** 8x8 field scan (CAVLC and CABAC), scaling lists.

| stream | size | entropy | slices | direct | pictures | also |
|---|---|---|---|---|---|---|
| `HVLCFI0_Sony_B` | 720x480 | CAVLC | I P B | spatial | 38 fields | SPS scaling lists |
| `HPCVFLNL_BRCM_A` | 352x288 | CAVLC | I P B | temporal | 600 fields | deblocking off |
| `HPCVFL_BRCM_A` | 352x288 | CAVLC | I P B | temporal | 600 fields | - |
| `brcm_freh6` | 352x288 | CAVLC | I P B | temporal | 200 fields | SPS scaling lists |
| `HPCAFLNL_BRCM_C` | 352x288 | CABAC | I P B | temporal | 600 fields | deblocking off |
| `HPCAFL_BRCM_C` | 352x288 | CABAC | I P B | temporal | 600 fields | - |
| `brcm_freh4` | 352x288 | CABAC | I P B | spatial | 200 fields | SPS scaling lists |
| `freh7_b` | 352x288 | CABAC | I P B | temporal | 200 fields | SPS scaling lists |
| `brcm_freh10` | 352x288 | CABAC | I P B | temporal | 200 fields | deblocking off, SPS scaling lists |
| `brcm_freh11` | 352x288 | CABAC | I P B | temporal | 200 fields | SPS scaling lists |

**i5: frames and field pairs in one stream (9).** Direct prediction and marking across structures.

| stream | size | entropy | slices | direct | pictures | also |
|---|---|---|---|---|---|---|
| `Sharp_MP_PAFF_1r2` | 720x480 | CAVLC | I P B | spatial | 16 fields, 7 frames | deblocking off, POC type 1 |
| `CVPA1_TOSHIBA_B` | 352x288 | CAVLC | I P B | temporal | 96 fields, 42 frames | - |
| `cavlc_mot_picaff0_full_B` | 720x480 | CAVLC | I P B | spatial | 30 fields, 15 frames | - |
| `MR7_BT_B` | 192x128 | CAVLC | I P | - | 12 fields, 54 frames | POC type 1, list modification, mmco 1/3/4, profile_idc 88 |
| `Sharp_MP_PAFF_2r` | 720x480 | CABAC | I P B | spatial | 16 fields, 7 frames | deblocking off, POC type 1 |
| `CAPA1_TOSHIBA_B` | 352x288 | CABAC | I P B | temporal | 96 fields, 42 frames | - |
| `cabac_mot_picaff0_full` | 720x480 | CABAC | I P B | temporal | 30 fields, 15 frames | - |
| `HVLCPFF0_Sony_B` H | 720x480 | CAVLC | I P B | spatial | 22 fields, 8 frames | SPS scaling lists |
| `HCAFF1_HHI_B` H | 352x288 | CABAC | I P B | spatial | 8 fields, 6 frames | SPS scaling lists |

**i6: MBAFF frames, CAVLC (7).** The first two test everything except MBAFF deblocking.

| stream | size | entropy | slices | direct | pictures | also |
|---|---|---|---|---|---|---|
| `CVMANL1_TOSHIBA_B` | 352x288 | CAVLC | I P B | spatial | 90 MBAFF | deblocking off |
| `CVMANL2_TOSHIBA_B` | 352x288 | CAVLC | I P B | temporal | 90 MBAFF | deblocking off |
| `CVMA1_Sony_D` | 720x480 | CAVLC | I | - | 5 MBAFF | - |
| `CVMAQP2_Sony_G` | 192x128 | CAVLC | I P | - | 17 MBAFF | - |
| `CVMAQP3_Sony_D` | 192x128 | CAVLC | I P B | temporal | 17 MBAFF | - |
| `CVMA1_TOSHIBA_B` | 352x288 | CAVLC | I P B | spatial | 90 MBAFF | - |
| `cavlc_mot_mbaff0_full_B` | 720x480 | CAVLC | I P B | spatial | 30 MBAFF | - |

**i7: MBAFF frames, CABAC (14).**

| stream | size | entropy | slices | direct | pictures | also |
|---|---|---|---|---|---|---|
| `CANLMA2_Sony_C` | 720x480 | CABAC | I P | - | 17 MBAFF | deblocking off |
| `CANLMA3_Sony_C` | 720x480 | CABAC | I P | - | 17 MBAFF | deblocking off |
| `CVCANLMA2_Sony_C` | 720x480 | CAVLC+CABAC | I P | - | 17 MBAFF | deblocking off |
| `CAMANL1_TOSHIBA_B` | 352x288 | CABAC | I P B | spatial | 90 MBAFF | deblocking off |
| `CAMANL2_TOSHIBA_B` | 352x288 | CABAC | I P B | temporal | 90 MBAFF | deblocking off |
| `CAMANL3_Sand_E` | 352x288 | CABAC | I P B | temporal | 50 MBAFF | deblocking off |
| `CAMA1_Sony_C` | 720x480 | CABAC | I | - | 5 MBAFF | - |
| `CAMA1_TOSHIBA_B` | 352x288 | CABAC | I P B | spatial | 90 MBAFF | - |
| `CAMA3_Sand_E` | 352x288 | CABAC | I P B | temporal | 50 MBAFF | - |
| `CAMASL3_Sony_B` | 192x128 | CABAC | I P B | temporal | 17 MBAFF | multi-slice |
| `CAMACI3_Sony_C` | 192x128 | CABAC | I P B | temporal | 17 MBAFF | constrained intra |
| `cabac_mot_mbaff0_full` | 720x480 | CABAC | I P B | temporal | 30 MBAFF | - |
| `CAMP_MOT_MBAFF_L30` | 720x480 | CABAC | I P B | temporal | 30 MBAFF | - |
| `CAMP_MOT_MBAFF_L31` | 720x480 | CABAC | I P B | temporal | 30 MBAFF | - |

**i8: High profile MBAFF frames (4), all H.**

| stream | size | entropy | slices | direct | pictures | also |
|---|---|---|---|---|---|---|
| `FREXT02_JVC_C` | 352x288 | CAVLC | I P B | spatial | 16 MBAFF | SPS scaling lists |
| `FREXT01_JVC_D` | 352x288 | CABAC | I P B | spatial | 16 MBAFF | SPS scaling lists |
| `HCAMFF1_HHI_B` | 352x288 | CABAC | I P B | spatial | 10 MBAFF | SPS scaling lists |
| `brcm_freh5` | 352x288 | CABAC | I P B | spatial | 100 MBAFF | SPS scaling lists |

**i9: field pairs and MBAFF frames in one stream (11).**

| stream | size | entropy | slices | direct | pictures | also |
|---|---|---|---|---|---|---|
| `CVMAPAQP3_Sony_E` | 720x480 | CAVLC | I P B | temporal | 12 fields, 2 MBAFF | - |
| `CAPAMA3_Sand_F` | 352x288 | CABAC | I P B | temporal | 58 fields, 21 MBAFF | - |
| `cama1_vtc_c` | 720x480 | CABAC | I P B | spatial | 2 fields, 3 MBAFF | bottom field first |
| `cama2_vtc_b` | 720x576 | CABAC | I P B | spatial | 2 fields, 3 MBAFF | deblocking off |
| `cama3_vtc_b` | 720x576 | CABAC | I P B | spatial | 2 fields, 3 MBAFF | - |
| `MR9_BT_B` | 192x128 | CABAC | I P B | temporal | 12 fields, 52 MBAFF | POC type 1, list modification, mmco 1/3/4 |
| `FRExt2_Panasonic_C` H | 352x288 | CAVLC | I P B | temporal | 14 fields, 8 MBAFF | list modification, mmco 1, SPS scaling lists |
| `FRExt4_Panasonic_B` H | 352x288 | CABAC | I P B | spatial | 10 fields, 5 MBAFF | SPS scaling lists |
| `HVLCMFF0_Sony_B` H | 720x480 | CAVLC | I P B | spatial | 22 fields, 8 MBAFF | SPS scaling lists |
| `HPCAMAPALQ_BRCM_B` H | 352x288 | CABAC | I P B | temporal | 316 fields, 142 MBAFF | SPS scaling lists |
| `HCHP3_HHI_A` H | 720x576 | CABAC | I P B | spatial | 130 fields, 185 MBAFF | list modification, frame_num gaps allowed |

**Where H.264.1 (02/2016) or the readme disagrees with the file, the file wins:**

- `CVMP_MOT_FRM_L31_B` holds only field pictures (H.264.1: MBAFF; readme: frames).
- `brcm_freh4`, `brcm_freh6` and `freh7_b` hold only field pictures (H.264.1: frames and fields, with
  MBAFF frames in the last two).
- `MR7_BT_B` mixes frames and field pairs (H.264.1: fields only); `MR9_BT_B` mixes MBAFF frames and
  field pairs (H.264.1: MBAFF frames only).
- `CVNLFI2_Sony_H` uses temporal direct (H.264.1: spatial). `CVFI2_SVA_C` uses spatial direct and POC
  type 1 (H.264.1: temporal, type 0).

**Left out:** 4:2:2 and 10-bit streams (`Hi422*`, `FREH10-*`, `FREXT1..3_TANDBERG_A`), monochrome
(`HPCAMOLQ`, `HPCVMOLQ`), auxiliary pictures (`alphaconformanceG`), and the FMO and SP streams.

**What no stream of this set tests** (from the same headers):

- weighted prediction, explicit or implicit
- unpaired fields
- mmco 2, 5 and 6 in a field or an MBAFF frame
- POC type 2, and `disable_deblocking_filter_idc` 2
- non-zero deblocking offsets, and cropping

Section 5 says how each is covered instead.

## 2. What changes, by spec area

### Parameter sets and slice header (7.3.2.1.1, 7.3.3, 7.3.4)

| change | code |
|---|---|
| Read `frame_mbs_only_flag`, then `mb_adaptive_frame_field_flag`. FrameHeightInMbs = (2 - frame_mbs_only_flag) * map units (7-18). Reject `direct_8x8_inference_flag` 0 with field coding (7.4.2.1.1) | `ps.rs:382-385` |
| CropUnitY is 4 instead of 2 (7-22) | `ps.rs:400-417` |
| `field_pic_flag` and `bottom_field_flag` after `frame_num`; no `delta_pic_order_cnt_bottom` or `delta_pic_order_cnt[1]` in a field | `slice.rs:150`, `162`, `171` |
| `first_mb_in_slice` counts field macroblocks, or macroblock pairs in MBAFF (CurrMbAddr = 2 * first_mb) | `slice.rs:144` |
| Up to 32 reference indices in a field; MaxPicNum and the LongTermPicNum range double | `slice.rs:189-194`, `266`, `326` |
| Both flags take part in the detection of a new picture (7.4.1.2.4) | `decoder.rs:26-51` |

`Unsupported("interlace")` moves from the SPS to the start of the first picture that needs a missing
feature, so parameter sets parse from the second pull request on.

### Picture order count (8.2.1)

`PocState::next` (`poc.rs:24-127`) returns `[top, bottom]` instead of their minimum:

- A field has only its own value (8-4, 8-5, 8-13).
- After an mmco5 in a bottom field, prevPicOrderCntLsb is 0; otherwise it is the TopFieldOrderCnt
  after the reset (8.2.1.1).
- Everything that asks for the POC of a frame or pair takes the minimum (8-1). An unpaired field
  gives its own value.

### Reference lists (8.2.4)

| change | code |
|---|---|
| PicNum is 2 * FrameNumWrap + 1 for the same parity and 2 * FrameNumWrap for the other (8-30 to 8-33); CurrPicNum is 2 * frame_num + 1 | `reflist.rs:14`, `21`, `99-100` |
| Field lists: order the frames first, with the first field of the current frame included, then alternate parity from the current one and skip missing fields (8.2.4.2.2, .4, .5). In a B field, list 0 starts with POC <= current and list 1 with POC > current (a frame uses < for list 0) | `reflist.rs:55`, `186` |
| A frame uses only entries with both fields marked | `reflist.rs:55`, `186` |
| `RefPic` gets a parity and both field POCs. `id` becomes `slot << 2 \| parity` (0 frame, 1 top, 2 bottom) and still fits its `u8` | `frame.rs:252-267` |

A second field may now refer to its own frame, so the promise "never the slot of the current
picture" at `RefPic::id` goes away.

### DPB, marking and output (8.2.5, C.4)

- `Entry` (`dpb.rs:44-58`) holds a marking per field, `[top, bottom]` POCs, which fields are present,
  and the coding structure (frame, field pair, MBAFF frame) that direct prediction needs.
- The second field of a reference pair joins the entry of the first without bumping (C.4.5.1). It
  skips the sliding window only if the first field is marked short-term; after a long-term first
  field (mmco 6, or an IDR with `long_term_reference_flag` 1) the window runs as usual (8.2.5.3):
  `dpb.rs:299-310`, `339`.
- In a field, mmco 1, 2 and 3 act on one field. A long-term index already held by the other field of
  the same frame is kept (8.2.5.4.3, 8.2.5.4.6): `dpb.rs:432`, `443`, `453-510`.
- A first field that is not a reference waits outside the DPB until its pair is complete, then
  C.4.5.2 runs once with the POC of the pair. Nothing can refer to it, and nothing is decoded in
  between, so the output order is the same (inferred).
- The DPB size needs no change: Table A-1 already works on the frame height (`ps.rs:192`), and the DPB
  counts frames.

### Field pairs, output pictures and the push path

**When two fields are a pair** (3.36, 3.37): consecutive, opposite parity, same `frame_num`, both
reference or both not, the second not IDR and without mmco5. An IDR field followed by a P or I field
is a pair; 41 of the 48 streams with field pictures have one. A reference field followed by a
non-reference field of the same `frame_num` cannot occur in a conforming stream (7.4.3).

**One pair gives one `Picture`**: rows interleaved, POC the minimum of the two, counted once by
`max_pictures`.

**On the push path** (`decoder.rs:121-148`, `312-339`):

- The end of a push finishes the coded *picture*, so a field is complete there. "A picture split over
  two calls is an error" stays true for each field, and `NotDecoded` is checked per field.
- A finished first field stays open as half a frame. The next field completes it, whether it comes in
  the same push or the next one. Both layouts of MP4 samples therefore work.
- The output picture carries the tag of the push that held its **first** field. In a file with one
  sample per field, the tag of the second field never comes back; `Decoder::push` and `pull` must say
  so (`lib.rs:325-360`).
- A picture that does not complete the pair, an IDR picture or `flush` closes the frame unpaired.
- If the second field fails to decode, the frame is not output. Its first field stays available as a
  reference, and the push returns the error; but in a push, P and B pictures are refused while it is
  one (`decisions/0004`).

The oracle's `--avcc` mode starts a sample at each slice with `first_mb_in_slice` 0, so it tests one
sample per field. A unit test in `decoder.rs` covers both fields in one sample.

### Storage

`take_frame` (`dpb.rs:211`) lends the whole frame to the decoder, but a second P field must read the
first field of that same frame. So:

1. Decode each field into one reusable scratch `Frame` of half the height, and deblock it there.
2. When the field is finished, copy its rows into the pool frame at `parity * stride`, step
   `2 * stride`. Put its macroblock records in the first (top) or second (bottom) half of `mbs`.

This costs one plane copy per field and half a frame of memory, charged to the ledger when the first
field arrives. In return no transform, intra, deblocking or prediction write knows about fields. The
alternative, writing fields in place, needs either shared mutable planes or a split borrow of every
second row, which safe Rust does not offer.

An MBAFF frame keeps the raster of `mbs` (the pair at rows 2k and 2k + 1) and adds
`MbInfo::field`. `MbInfo` has 269 bytes of fields in 272, so the flag costs no memory.

### Macroblock loop in MBAFF (7.3.4, 7.4.4)

`decode_slice` and `decode_slice_cabac` (`mb.rs:84-178`) get a loop over pairs:

- `mb_field_decoding_flag` is read once per pair, before the first macroblock that is not skipped.
- If the top macroblock is skipped and the bottom one is not, the flag comes *after* the top one, but
  the top one needs it to predict its motion. CAVLC looks one bit ahead. CABAC decodes the bottom
  `mb_skip_flag` first, then the field flag, then predicts the top.
- The inferred flag is that of the left pair, else of the pair above, each only in the same slice,
  else frame (7.4.4). It is final when both macroblocks are skipped.
- With CABAC, every top `mb_skip_flag` of a P or B slice, and the bottom one after a skipped top,
  chooses its context with the inferred flag, as the real one is not decoded yet (9.3.3.1.1.1).
- With CABAC, `end_of_slice_flag` follows the bottom macroblock only.
- A field macroblock reads `ref_idx_lX` even with one active reference, and its range is 0 to
  2 * num_ref_idx_lX_active_minus1 + 1 (7.3.5.1, 7.3.5.2, 7.4.5.1). So the count at `mb.rs:277`
  doubles there, for te(v) and CABAC (pull requests 11 and 13).

### Neighbours in MBAFF: CAVLC, CABAC, motion (6.4.12.2, Table 6-4)

One function implements Table 6-4: `(xN, yN)` and the current macroblock in, macroblock address and
`yM` out. A unit test holds every row of the table. Its users are:

| user | code |
|---|---|
| nC of coeff_token (9.2.1) | `mb.rs:1301` |
| CABAC ctxIdxInc of skip, mb_type, cbp, coded_block_flag, 8x8 transform flag, intra_chroma_pred_mode | `cabac_mb.rs:81-174`, `467`, `480-587` |
| ref_idx ctxIdxInc: "greater than 1" instead of 0 for a field neighbour of a frame macroblock (9-12) | `cabac_mb.rs:242` |
| mvd ctxIdxInc: vertical part doubled or halved (9-15, 9-16) | `cabac_mb.rs:328-335` |
| motion prediction: vertical vector and refIdx scaled between frame and field neighbours (8.4.1.3.1) | `mvpred.rs:35-88` |
| Intra 4x4 and 8x8 mode prediction | `mb.rs:1076` |

One substitute "left macroblock" record is not enough. For a field macroblock beside a frame pair,
two rows of one 8x8 quadrant fall in different quadrants of the neighbour, and `ref_idx` is stored
per quadrant.

### CABAC contexts and coefficient scans for field macroblocks

Both apply to field pictures as well as MBAFF field macroblocks.

| change | code |
|---|---|
| significant and last flags use offsets 277 and 338, and 436 and 451 for 8x8 blocks, instead of 105, 166, 402 and 417 (Table 9-34) | `cabac_mb.rs:654-690` |
| the field column of Table 9-43 for the 8x8 significant flag | `cabac_mb.rs:633` |
| `mb_field_decoding_flag` uses contexts 70 to 72 (9.3.3.1.1.2) | new |
| 4x4 and 8x8 field scans (Tables 8-13, 8-14); scaling lists keep the zig-zag scan (8.5.6, 8.5.7) | `transform.rs:34`, `37` |

The initial values of all 1024 contexts are already in `cabac_tables.rs`.

### Direct prediction (8.4.1.2)

- `mvpred.rs:231` takes the co-located macroblock at the same address. Tables 8-6 and 8-8 replace
  that: the choice of the field or frame of RefPicList1[0], the address (mbAddrCol1 to 7) and
  vertMvScale. A frame picture chooses between the two fields of a pair by POC distance.
- Temporal: mvCol is halved or doubled (8-193, 8-194), and MapColToList0 (`mvpred.rs:283-286`)
  compares slot and parity as vertMvScale asks. DistScaleFactor uses field POCs for a field
  macroblock (`mvpred.rs:298`).
- Spatial: neighbour refIdx and vectors are scaled as above; colZeroFlag uses mvCol unscaled.

### Intra prediction (8.3)

- Field pictures: no change.
- MBAFF: every row of Table 6-4 was checked, and each one gives the sample that is next to the
  current macroblock in its own row step: one row up in a frame macroblock, one row of the same parity
  up in a field macroblock (inferred). So `intra.rs:323` works unchanged on a plane that starts at
  `parity * stride` with step `2 * stride`.
- Only availability needs the table. Beside a pair of the other kind, the left column touches both
  macroblocks of that pair: alternating rows for a frame macroblock, upper and lower half for a field
  macroblock. With `constrained_intra_pred_flag` 1 one may be intra and the other not. A frame
  macroblock then has no left column; a field macroblock has one flag per half (`mb.rs:452-459`).

### Motion compensation (8.4.2.1, 8.4.1.4)

- `interpolate` (`mc.rs:212-263`) builds its `Ref` for a field: data from `parity * stride`, step
  `2 * stride`, half the height. Clamping then follows the field (8.4.2.2.1). `Ref` and `Win` need no
  change.
- The vertical chroma vector shifts when the parities differ (Table 8-10): reference bottom and
  current top, -2; reference top and current bottom, +2, in units of 1/8 chroma sample.
- In an MBAFF field macroblock, refIdx >> 1 selects the frame, and refIdx & 1 the opposite parity:
  each slice builds the field lists of both parities once (`mbaff::FieldSlice`).
- `predict_bi` (`mc.rs:301`) writes through the row offset and step of the macroblock.

### Weighted prediction (8.4.2.3)

- Explicit: an MBAFF field macroblock uses the entry at refIdx >> 1 (8-284, 8-285): `weight.rs:49`.
- Implicit: a field macroblock uses the POC of the current field and of the reference fields:
  `weight.rs:74-87`.

### Deblocking (8.7)

Field pictures need two changes in the existing filter:

- A horizontal macroblock edge with an intra side has bS 3, not 4: `deblock.rs:147`.
- The vertical vector limit is 2 in field units, not 4 (8.7.2.1, NOTE 3): `deblock.rs:109`.

An MBAFF frame gets its own macroblock loop next to `deblock_frame` (`deblock.rs:390`), in pair order:

- **The two field rules** are chosen per macroblock: a horizontal macroblock edge with an intra side
  has bS 3 if either side is a field macroblock, and a field macroblock has the vertical limit 2.
- **Left edge** between a frame pair and a field pair: the neighbour changes from row to row, with up
  to 8 bS and QP values. These edges use the scalar filter, one row group at a time.
- **Top edge** of a frame macroblock under a field pair: filtered twice in field steps, once against
  each field of the pair, with bS below 4.
- **Mixed edges** have bS at least 1.
- **All other edges** use the existing kernels, with step `2 * stride` in field macroblocks.

## 3. Pull requests

Every pull request must keep `ci.yml`, `parity.yml` (x86_64 and arm64, all gates passed so far),
`corpus.yml` and `fuzz.yml` green, and must report `profile.yml` base against head. The table gives
the check that is new in each. A pull request that passes a gate appends it to `tests/parity/gates`.

| # | content | new check |
|---|---|---|
| 1 | The 73 `corpus.toml` entries; a report column "ffmpeg vs JVT yuv" in `run.sh`; a `base` input for `profile.yml`; correct `parity.md` | `parity.yml` dispatched for all interlace gates: the new column is ok for all 73, before any decoder code |
| 2 | SPS and slice header fields, crop unit, index and PicNum ranges; `Unsupported` moves to the picture | unit tests on written headers; the 73 streams give `Unsupported`, no panic |
| 3 | POC pair; field marking in the DPB; `RefPic` parity; field lists | unit tests per clause of 8.2.1, 8.2.4 and 8.2.5, with equal field POCs and a long-term first field; no output change |
| 4 | Field pairs: scratch frame, weaving, output, push tag, 4x4 field scan, field deblocking; I slices; `FI1_Sony_E` as a fuzz seed | **gate i1a**; unit tests for the tag and for both sample layouts; unpaired field test against ffmpeg, with its decision record |
| 5 | P fields: field references, chroma vector shift; a P field fuzz seed | **gate i1** (appends `i1b`); unit tests of explicit weights in fields |
| 6 | B fields: both direct modes, implicit weights by field POC | **gate i2**; unit tests of implicit weights in fields |
| 7 | CABAC field contexts | **gate i3** |
| 8 | 8x8 field scan and its CABAC table | **gate i4** |
| 9 | Frames and field pairs in one stream: Table 8-6 and 8-8 rows without MBAFF | **gate i5** |
| 10 | Table 6-4 function and the MBAFF const generic; no change in behaviour | unit test of every table row; profile unchanged |
| 11 | MBAFF with CAVLC: pair loop, intra, motion, direct, weights; an MBAFF fuzz seed | **gate i6a**; unit tests of 8-277 to 8-285 in MBAFF |
| 12 | MBAFF deblocking | **gate i6** (appends `i6b`) |
| 13 | MBAFF with CABAC | **gate i7** |
| 14 | MBAFF with the 8x8 transform | **gate i8** |
| 15 | Field pairs and MBAFF frames together: the remaining rows of Tables 8-6 and 8-8 | **gate i9** |
| 16 | `limits.md`, README, API docs | none new |

PAFF is complete after 9 and can be released then. 11 is the largest: no stream of i6 tests I and P
alone without deblocking, so splitting it would leave its first half without a stream.

## 4. Keeping the progressive path fast

**Check:** `profile.yml` builds base and head on the same host for x86_64 and arm64. It is dispatched for
every pull request that touches `src/`, and no progressive clip may lose more than 2% on either. A larger loss is
run again; if it repeats, it is fixed before the merge. (2% is a proposal: `performance.md` treated
a change of about 1% as noise.)

Losses under that limit add up over the pull requests. So at least at 9, 10 and 15 the head is also
compared with one fixed commit, the last one before pull request 2, with the same 2% limit on the
total. A manual run of `profile.yml` compares with `origin/main`, hence the `base` input of 1.

**Rules for hot code:**

- `MBAFF` is a const generic of the slice loop and of the functions that find neighbours. With
  `false` the compiler sees today's code: `Frame::avail` (`frame.rs:332`), `left_up` and `nc`
  (`mb.rs:564`, `1301`), `mvpred::neighbour`.
- `deblock_frame` stays; MBAFF has its own loop. The two field picture rules are values set once per
  picture (the vertical limit and the bS of horizontal intra edges), not a test per sample.
- The scan table and the CABAC offsets are chosen once per macroblock and passed as references. No
  test per coefficient.
- No field test inside the loops of `mc.rs`, `transform.rs`, `intra.rs` or `deblock.rs`. They take a
  plane slice and a step, as today.
- `MbInfo` stays at 272 bytes, `RefPic` stays `Copy`, and Table 6-4 is never consulted outside MBAFF.

**SIMD kernels** need no new versions:

- MC (`simd/mc.rs`) reads a window with its own stride, so a field reference is only a larger stride.
- Deblocking (`simd/deblock.rs:22`) takes a plane slice and a stride. MBAFF field macroblocks pass
  the offset slice and the doubled stride. Mixed left edges stay scalar, because the kernel expects 4
  bS values over 16 rows.
- The `tiers` fuzz target compares SIMD with scalar; its inputs must include doubled strides (the seeds of 5 and 11).

## 5. Risks

| risk | answer |
|---|---|
| **Weighted prediction has no interlaced stream.** An error there passes all nine gates | Unit tests with hand-worked values for 8-277 to 8-285 in fields and MBAFF. If the encoder in the CI ffmpeg can write MBAFF with implicit weights, add one generated clip to `corpus.yml` (one oracle only) |
| **Unpaired fields have no stream, and C.4 does not say what fills the missing rows** | Copy each decoded row to the missing row beside it. Compare with ffmpeg on a stream with one field removed, and write a decision record |
| mmco 2, 5 and 6 on fields, POC type 2, `disable_deblocking_filter_idc` 2, deblocking offsets and cropping are not covered | Unit tests in 2, 3, 4 and 12. The frame code already handles each of them |
| The two oracles disagree on a stream | Pull request 1 finds out before any code depends on it. The JVT yuv wins; the case goes into `parity.md` |
| MP4 files may store a pair as one sample or two. ISO/IEC 14496-15 was not checked | Both work by design, and both are tested in 4 |
| A caller that expects one picture per push stalls on field samples | Documented at `push` and `pull`; `flush` always empties the decoder |
| MBAFF skipped pairs: the flag comes after the macroblock that needs it | Handled in the pair loop (section 2). Untested by I-only streams, so 11 starts with P and B streams |
| Const generics compile the slice loop twice and grow the binary | Accepted; report the size in 10 |
| A hostile stream alternates structures to force copies or memory | One scratch frame, reused and charged to the ledger. One weave per field, never more than the samples decoded |
| `parity.yml` downloads 1.1 GB more | The zips are cached per gate set. If the run nears its 120 minute limit, run i1 to i9 as a second matrix entry |
