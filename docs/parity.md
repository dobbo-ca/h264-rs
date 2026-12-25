# Parity harness

The CI job `parity` (`.github/workflows/parity.yml`) decodes the public JVT H.264 conformance
streams with this crate and compares the result with two independent oracles. Nothing here runs
locally and nothing here ships.

## Pieces

- `tests/parity/corpus.toml`: one `[[file]]` per conformance zip (173 8-bit 4:2:0 streams: 100
  progressive and 73 interlaced): `path`, `url`, `size`, `sha256`, `gate` (`m1a` .. `m1e`, `i1a` ..
  `i9`), `bitstream` and `yuv` (member names inside the zip) and an optional `note`.
- `tests/parity/gates`: one line, the gates the job runs (for example `m1a`). Each milestone PR
  moves it. A manual run can override it with the `gates` input.
- `tests/parity/fetch.sh <cache-dir> [gates]`: downloads the zips of the gates (browser user
  agent, retries, size and sha256 check) and extracts only the bitstream and the reference yuv.
- `tests/parity/run.sh <cache-dir> <report-dir> <gates>`: runs the comparison and writes
  `summary.md`, capped diffs under `diff/` and `status` (1 if any requested stream fails, else 0).
  Streams of other gates are not run. It prints only stream names, md5s and counts.
- The job builds `examples/oracle.rs` (`cargo build --release --example oracle`) and passes it to
  `run.sh` as `H264_ORACLE`. While that file does not exist, the job writes "oracle not built
  yet" to the step summary and passes.

## The oracle binary

`oracle <bitstream>` prints one ffmpeg `framemd5`-style line per output picture
(`0, pts, pts, 1, size, md5`); only the md5 column is compared. `oracle --raw <bitstream>` writes
the decoded pictures as raw yuv420p to stdout.

`oracle --avcc <bitstream>` (with or without `--raw`) rewraps the stream as an `avcC` record and
MP4 samples, a new sample at each slice with `first_mb_in_slice` 0, and decodes those with
`Decoder::with_avcc` and `push`. `run.sh` and the phone clip scripts hold its output to the same
md5s.

## The two oracles

1. **ffmpeg** (installed from the Ubuntu archive in CI): `ffmpeg -flags unaligned -i <bitstream> -f framemd5
   -pix_fmt yuv420p -`. The md5 sequence must equal ours picture by picture. ffmpeg is a CI-only
   oracle: it is never linked, vendored or shipped. `-flags unaligned` makes ffmpeg apply the
   frame cropping exactly as the SPS gives it; without it, ffmpeg drops a left crop that is not
   aligned (seen on `CVFC1_Sony_C`, where our output matches the JVT reference yuv).
2. **The JVT reference yuv** shipped in each zip: the md5 of the whole file must equal the md5 of
   our raw output. For the `CVSE*` streams the reference is the `-norpt` yuv, because the main yuv
   repeats fields and frames as the picture timing SEI asks. For `CVFC1_Sony_C` it is the cropped
   `_nogray.yuv`, because the plain yuv is not cropped.

A stream passes when both match, as Annex B and as MP4 samples. `summary.md` lists each stream
with `ok` or `FAIL` for the two oracles and for the MP4 samples.

The column `ffmpeg vs JVT yuv` compares the oracles with each other, without our decoder: the
reference yuv, cut into frames of ffmpeg's frame size, must give ffmpeg's md5 sequence. It is a
report only and does not change the status. Where the two disagree, the JVT yuv wins.

No conformance stream has an unpaired field, so `run.sh` makes two: from `FI1_Sony_E` it removes
the second field of the second pair and the first field of the fifth. Our frames (as Annex B and
as MP4 samples) without those two must equal the frames of ffmpeg `-fps_mode passthrough`, which
outputs none for a lone field (`decisions/0004`).

## Gates

- `m1a`: Baseline CAVLC basics (BA, NL, SVA, PCM streams).
- `m1b`: the rest of Baseline and Constrained Baseline (multiple slices, multiple reference
  frames, reordering, POC types, SEI).
- `m1c`: Main profile CABAC, I and P.
- `m1d`: Main profile B pictures, weighted prediction, multi-frame motion and the large motion
  streams.
- `m1e`: every progressive FRExt stream (High profile, 8x8 transform, scaling lists).
- `i1a`, `i1b` (together gate i1): field pictures, I and P, CAVLC.
- `i2`: B field pictures, CAVLC.
- `i3`: CABAC field pictures.
- `i4`: High profile field pictures.
- `i5`: frames and field pairs in one stream.
- `i6a`, `i6b` (together gate i6): MBAFF frames, CAVLC.
- `i7`: MBAFF frames, CABAC.
- `i8`: High profile MBAFF frames.
- `i9`: field pairs and MBAFF frames in one stream.

The streams of each interlaced gate are listed in `interlace.md` section 1. A gate joins
`tests/parity/gates` in the pull request that passes it.

The interlaced zips are 1.1 GB together. All zips, among them the two big ones `MV1_BRCM_D`
(264 MB, mostly a trace file) and `FRExt_MMCO4_Sony_B` (90 MB), are cached between runs with
`actions/cache`, one cache per gate, keyed on the hash of `corpus.toml`. `ci-cache.yml` saves them
from `main`. An older cache is restored after an edit: `fetch.sh` fetches again each zip whose size,
sha256 or url changed.

## Recon notes: where the sources disagree

The corpus was chosen from the ITU listing of 242 zips (135 AVCv1, 69 FRExt, 38 Professional
profiles). The criteria: 8-bit, 4:2:0, and no FMO, ASO, redundant slices, SP/SI or data
partitioning; the progressive set takes frame-only coding, the interlaced set field pictures and
MBAFF frames. All Professional-profile zips are out (10/14-bit or 4:2:2/4:4:4). For each stream the
recon read the H.264.1 text, the readme in the zip and the start of the decoder trace. Where they
disagree, the trace was trusted over the readme and the spec. For the interlaced streams the SPS,
PPS and slice headers were parsed later, and they win (`interlace.md` section 1 lists those cases).

- `HPCVFL_BRCM_A`, `HPCVFLNL_BRCM_A`: the readme says frame coded; the trace and the spec say
  field pictures. In gate i4.
- `CVMP_MOT_FRM_L31_B`: the spec says MBAFF, the readme says frame; the slice headers show only
  field pictures. In gate i2.
- `LS_SVA_D`: trace POC type 1; spec and readme say 0.
- `CABA3_TOSHIBA_E`: trace POC type 2; spec says 0.
- `CAQP1_Sony_B`: trace POC type 0; spec says 1.
- `CANL3_Sony_C`: trace says temporal direct; spec says spatial.
- `HCAFR2_HHI_A`, `HCAFR3_HHI_A`, `HCAFR4_HHI_A`: trace says spatial direct; spec says temporal.
- `SVA_CL1_E`: the spec says constrained_intra_pred_flag is 1; readme and trace say 0.
- `AUD_MW_E`: trace and readme show I and P slices; spec says I only.
- `HCBP1_HHI_A`, `HCBP2_HHI_A`, `HCMP1_HHI_A`, `MR1_MW_A`, `MR2_MW_A`: the spec says more than one
  slice per picture; the readmes say one.

Not checked by the recon: the MVC and SVC folders (out of scope); the Thomson 4:4:4 streams and the
Sejong readmes (excluded as 4:4:4); trace heads cover only the first pictures, so weighted
prediction, long-term and MMCO use later in a stream came from the spec or readme. There is no
trace for the HHI `HCBP`/`HCMP`/`HCHP` streams, `cabac_mot_frm0_full`, `cavlc_mot_frm0_full_B` or
the Sharp/VTC streams, so their frame/field status was spec plus readme at the recon. The Hi422 file-to-test-ID
mapping is uncertain. Nothing was decoded or md5-checked during recon.

# Phone clips

The CI job `corpus` (`.github/workflows/corpus.yml`) runs the decoder on 12 openly licensed H.264
camera clips (Main 720p and High 1080p). It runs on `/ci` when the pull request touches `src/`, `examples/`,
`tests/phone/`, `Cargo.toml`, `Cargo.lock`, the toolchain file or a workflow, and on manual dispatch.

- `tests/phone/corpus.toml`: one `[[clip]]` per clip: `id`, `url`, `size`, `sha256`, `licence`,
  and `author` for the CC-BY clips (attribution in `NOTICE`).
- `tests/phone/run.sh`: CI runs it as 6 shards. Per clip, one at a time: take the cached stream, or
  download, check size and sha256, extract the Annex B stream with ffmpeg and delete the original;
  compare the md5 column of `oracle` with ffmpeg's `framemd5`, delete the stream. ffmpeg runs with `-fps_mode passthrough`, so it neither drops nor
  duplicates frames, and keeps a full range stream full range. It writes a table to the step
  summary and fails if any clip fails.
- `tests/phone/speed.sh`: report only. Three inputs: the 1080p stream of one clip; a 4K
  (3840x2160, level 5.1) High stream encoded from it in CI with libx264; and a 4096x2304 level
  5.2 stream with 5 reference frames, the largest DPB those levels allow. For each it reports the
  frames per second of `oracle --frames` and of single thread ffmpeg (wall time, best of 3), the
  CPU model, `peak_alloc` of `oracle --frames --peak` and the max RSS. The 4K streams must also be bit
  exact with ffmpeg. It fails on a mismatch or a decode error, never on speed.

Most of the clips carry location metadata. So no original is cached or uploaded, the scripts print
only clip ids, counts and md5s (and, for speed, the measured numbers), and each original is deleted
as soon as its stream is extracted. The one thing cached is the extracted video stream, without the
container's metadata: `ci-cache.yml` saves it from `main` (`tests/phone/warm.sh`), named by the
sha256 of the original. A run that finds it does not download the clip or check the original again.
