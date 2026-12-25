# h264: Milestone 1 plan

The crate is named `h264`. It is Apache-2.0, has no dependencies, denies `unsafe` code outside `src/simd/`, and is written from the ITU-T H.264 Recommendation. The repository takes squash merges only.

## 1. Crate layout

```
src/lib.rs        API, lint block (deny unsafe; deny unwrap/expect/panic/indexing outside tests)
src/simd/         SIMD tier selection (performance.md section 4), the only place `unsafe` is allowed
src/limits.rs     Limits                     src/ledger.rs  allocation budget
src/error.rs      Error                      src/bits.rs    bit reader, ue/se (te is added with the macroblock layer)
src/nal.rs        Annex B + length-prefixed split, unescape, 1-byte NAL header
src/ps.rs         SPS/PPS, scaling lists     src/slice.rs   header, RPLM, pwt, dec_ref_pic_marking
src/poc.rs        POC 0/1/2                  src/dpb.rs     marking, MMCO, gaps, bumping, output
src/reflist.rs    P/B list init + modification
src/cavlc.rs      9.2 residual tables        src/cabac.rs   engine + H.264 context tables
src/mb.rs         macroblock_layer, mb_pred, sub_mb_pred, residual (both entropy modes)
src/mbaff.rs      MBAFF neighbouring locations (interlace.md)     src/sei.rs  SEI messages
src/intra.rs      4x4, 8x8 (reference filter), 16x16, chroma, constrained intra
src/mvpred.rs     MV prediction, P_Skip, direct spatial/temporal   src/mc.rs  6-tap luma, chroma bilinear
src/weight.rs     explicit + implicit weighted prediction          src/transform.rs  4x4/8x8 IDCT, DC transforms, dequant
src/deblock.rs    bS, alpha/beta/tC0, 8x8 edges                    src/frame.rs  planes (u8), crop, Picture
examples/oracle.rs  CLI: stream -> framemd5 lines (CI only)
tests/  unit tests and synthetic streams;  tests/parity/ (CI only);  tests/fuzz/ (cargo-fuzz crate)
docs/   design.md, limits.md, parity.md, decisions/
```

Only the files up to `src/slice.rs`, plus `lib.rs`, exist after M1a's first pull request. The rest are added by the sub-milestones in section 2. `mbaff.rs` and `sei.rs` came after milestone 1.

API (the same shape as the HEVC crate in this family, plus one streaming type so that callers can decode long videos one frame at a time):
- `decode(stream, &Options, &Limits, &AtomicBool) -> Result<Vec<Picture>>`, `decode_into`, `probe -> Info`.
- `Decoder::new(Options, Limits)`, `push_nal(&[u8], &cancel)`, `next_picture() -> Option<Picture>`, `flush()`. `decode` wraps it.
- `Picture` holds `info`, three 8-bit planes (Y, Cb, Cr, cropped) and the POC.
- Unsupported features (FMO, 4:2:2, more than 8 bits, SP/SI, data partitioning) give `Error::Unsupported`, never a panic. Interlace was outside milestone 1 and was added later (`interlace.md`).

Rules for all code: no panics on any input, checked arithmetic on every value derived from the bitstream, and every allocation that scales with the input is charged to the ledger against `Limits::max_alloc`. Allocations bounded by the syntax (for example the 255-entry POC offset list) are covered by the fixed `ledger::SMALL` reserve.

## 2. Sub-milestones and gates

A gate passes when every stream of its set and every earlier set is bit-exact against both oracles. Streams of later sets must give `Unsupported` or decode cleanly; they must never panic.

| Step | Scope | Gate set (JVT, progressive 8-bit 4:2:0) |
|---|---|---|
| M1a | Scaffold, CI, NAL/SPS/PPS/slice header, CAVLC I slices, intra pred, 4x4 transform, I_PCM, deblocking, crop | BA1_Sony_D, BAMQ1_JVC_C, BASQP1_Sony_C, NL1_Sony_D, NLMQ1_JVC_C, SVA_BA1_B, SVA_NL1_B, CVPCMNL1_SVA_C, CVPCMNL2_SVA_C (9) |
| M1b | CAVLC P, MV pred, P_Skip, MC, DPB, POC 0/1/2, MMCO 1-6, long-term, frame_num gaps, RPLM, output order, multi-slice | BA_MW_D, BA2_Sony_F, BANM_MW_D, BA1_FT_C, BAMQ2_JVC_C, NL2_Sony_H, NLMQ2_JVC_C, SVA_BA2_D, SVA_Base_B, SVA_FM1_E, SVA_NL2_E, SVA_CL1_E, CI_MW_D, CI1_FT_B, CVFC1_Sony_C, MIDR_MW_D, MPS_MW_A, NRF_MW_E, AUD_MW_E, MR1_BT_A, MR1_MW_A, MR2_MW_A, MR2..MR5_TANDBERG, LS_SVA_D, HCBP1_HHI_A, HCBP2_HHI_A, CVSE2_Sony_B (31) |
| M1c | CABAC engine + context tables, CABAC I and P | CABA1_Sony_D, CABA1_SVA_B, CABA2_Sony_E, CABA2_SVA_B, CABA3_TOSHIBA_E, CANL1_Sony_E, CANL1_SVA_B, CANL1_TOSHIBA_G, CANL2_Sony_E, CANL2_SVA_B, CANL3_SVA_B, CAPCM1_Sand_E, CAPCMNL1_Sand_E, CAQP1_Sony_B (14) |
| M1d | B slices, direct spatial/temporal, bi-pred, explicit + implicit WP (both entropy modes) | BA3_SVA_C, cavlc_mot_frm0_full_B, CVBS3_Sony_C, NL3_SVA_E, SL1_SVA_B, CVSE3_Sony_H, CVSEFDFT3_Sony_E, CVWP1/2/3/5_TOSHIBA_E, CABA3_Sony_C, CABA3_SVA_B, cabac_mot_frm0_full, CABACI3_Sony_B, CABAST3_Sony_E, CABASTBR3_Sony_B, CACQP3_Sony_D, CANL3_Sony_C, CANL4_SVA_B, CAPM3_Sony_D, CAWP1_TOSHIBA_E, CAWP5_TOSHIBA_E, HCMP1_HHI_A, MV1_BRCM_D (26) |
| M1e | High: transform_8x8, Intra 8x8, CAVLC/CABAC 8x8 residual, scaling matrices, second chroma QP offset | FRExt1_Panasonic_D, FRExt3_Panasonic_E, FRExt_MMCO4_Sony_B, HCAFR1..4_HHI, HCHP1_HHI_B, HCHP2_HHI_A, HPCA_BRCM_C, HPCADQ_BRCM_B, HPCALQ_BRCM_B, HPCANL_BRCM_C, HPCAQ2LQ_BRCM_B, HPCV_BRCM_A, HPCVNL_BRCM_A, brcm_freh3/8/9, freh1_b, freh2_b, freh12_b (22) |
| M1f | Hardening: fuzz targets in CI, limits tests, M1 close report | all 100 streams |

Of the 242 JVT conformance streams, 100 are progressive 8-bit 4:2:0 (from the H.264.1 tables, the readme in each zip, and the trace heads). Conflicts between the spec text and the traces are listed in docs/parity.md; the trace wins. CVSE* streams compare against the `-norpt` yuv.

## 3. CI and parity design

- GitHub-hosted runners only (ubuntu-24.04). No tokens beyond GITHUB_TOKEN; the crate has no private dependencies, so no GitHub App is needed.
- PR CI starts from a `/ci` comment (`pr.yml`), which calls the workflows below and semgrep and sets the `ci` status. `ci-cache.yml` saves the caches on `main`.
- `ci.yml` (PR gate): `cargo fmt --check`, `clippy -D warnings`, `cargo test`, all with `--locked`. Plain jobs, no Docker, pinned toolchain (`rust-toolchain.toml`), `actions/cache` for the target dir.
- `parity.yml` (`/ci` as a report, dispatch): `tests/parity/fetch.sh` reads `corpus.toml` (url, size, sha256), caches the zips with `actions/cache`, and checks the sums. For each stream in the active gate sets:
  1. `examples/oracle` writes our framemd5.
  2. `ffmpeg -i s.264 -f framemd5 -pix_fmt yuv420p -` writes the reference (ffmpeg pinned by apt version, printed in the report).
  3. The md5 of our concatenated output must equal the md5 of the JVT reference yuv from the zip.
  The report is a markdown table in the step summary plus an artifact. The job fails only on streams in a passed gate (regression) or the current gate set.
- `fuzz.yml`: weekly and on dispatch, cargo-fuzz on nightly, targets `annexb`, `avcc`, `nal` and `tiers` (SIMD against scalar).
- Only public conformance streams run in CI. Any other test clip runs there only if it is synthetic or openly licensed.

## 4. Risks

1. CABAC context init tables (1024 contexts x 4 tables) and CAVLC VLC tables: a transcription error is silent. Mitigation: generate from the spec tables, check them against rust_h264 (study oracle) in a unit test that pins a table hash, and gate on CABA* streams early.
2. Output order: ffmpeg can output frames in a different order or count from the JVT yuv when the stream relies on bumping (MR4/MR5 have non-increasing POC). Mitigation: the JVT yuv md5 is the primary gate; ffmpeg framemd5 compares per frame by POC order; disagreements go to a decision record.
3. Feedback loop: CI is the only place the crate is built. Each PR is therefore small, and CI must be fast (cache, `opt-level=1` tests).
4. Large fixtures: MV1_BRCM_D.zip is 264 MB, FRExt_MMCO4_Sony_B.zip is 90 MB. Mitigation: cache by sha256; extract only the bitstream and the yuv.
5. Streams with an Extended profile_idc (BA3_SVA_C, 88) but no Extended tools: accept profile_idc 88 when no Extended-only syntax appears.
