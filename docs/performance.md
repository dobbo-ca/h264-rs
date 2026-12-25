# Performance plan

Status: steps 1-8 are merged; see the result at the end of section 3. The text below is the plan.

**In short.** At one thread, 1080p30 is realistic: about 33 to 42 frames/s on the x86_64 runner and
46 to 55 on the arm64 runner after scalar and SIMD work. On x86_64 the low end has little margin,
so two pipeline threads come after that. The two pipeline threads alone, on today's code, give at
most 21.8 frames/s on x86_64 and 31 on arm64. Frame threads might reach 30 (about 33 and 56 if they
scale as ffmpeg's do) but are not planned, for the reasons in section 5. 4K30 is not a goal of this
plan.

*Measured* numbers come from a CI profile. *Estimates* come from reading the code and arithmetic on
that profile: no optimised code has been built or timed.

## 1. Baseline (measured)

`tests/profile/profile.sh` (workflow `profile.yml`) on GitHub-hosted 4-vCPU runners: AMD EPYC 9V74
(AVX2, no AVX-512 flag) and Neoverse-N2. Frames per second, best of 3, whole process, each cell
x86_64 / arm64. "ours" is one thread. The 4K stream is encoded from the 1080p clip in CI.

| stream | ours | ffmpeg 1 thread | ffmpeg 4 threads | ffmpeg 1 thread, no SIMD |
|---|---|---|---|---|
| 1080p, CABAC, 472 pictures (I 16, P 261, B 195) | 13.2 / 18.2 | 86.1 / 92.4 | 213.6 / 286.1 | 43.9 / 56.7 |
| 4K, CABAC, 300 pictures | 4.1 / 5.6 | 37.5 / 39.0 | 92.9 / 132.2 | 16.3 / 21.0 |
| 720p, CAVLC, 514 pictures (no B) | 30.6 / 44.0 | 279.3 / 293.7 | 619.3 / 767.2 | 119.3 / 156.2 |

Without SIMD, ffmpeg is still 3.1 to 4.0 times faster than we are. So most of the gap is the shape
of our scalar code, not missing vector instructions. Every stream has one slice per picture.

Where the time goes at 1080p (measured share x 1000 / fps):

| stage | x86_64 | ms/frame | arm64 | ms/frame | main cause |
|---|---|---|---|---|---|
| motion compensation (MC) | 42.6% | 32.3 | 44.2% | 24.3 | works per sample: each tap clamps x and y and does a checked read (`mc.rs:28`); `j1` makes 36 reads per sample (`mc.rs:51`) |
| deblocking | 23.4% | 17.8 | 26.1% | 14.3 | `filter_line` loads 8 checked samples before it tests bS 0 (`deblock.rs:190-195`); records copied by value |
| entropy decoding | 9.9% | 7.5 | 9.8% | 5.4 | serial by nature |
| libc and kernel (memcpy, memset, faults) | 6.3% | 4.8 | 2.8% | 1.5 | see below |
| intra prediction | 5.5% | 4.2 | 4.7% | 2.6 | one closure call and mode match per sample (`intra.rs:339`) |
| macroblock layer | 5.2% | 4.0 | 4.7% | 2.6 | |
| inverse transform | 4.4% | 3.3 | 4.7% | 2.6 | checked write per sample, column by column (`transform.rs:234`) |
| other (frame, MV prediction, rest) | 2.6% | 2.0 | 3.1% | 1.7 | |
| **total** | | **75.8** | | **54.9** | |

**Copies.** `MbInfo` is 272 bytes and `Residual` 2,684 (`mb.rs:390`). Per macroblock, deblocking can
copy up to 27 records (`deblock.rs:290-296`, `311`, `321`) and `mb.rs:157`, `431` and `932` up to 6;
`Residual` is cleared and returned by value. The profile has no call graph, so how memcpy splits
between them is unknown. The plan removes both.

## 2. Target: 1080p30 faster than real time (33.3 ms per frame)

| 1080p, estimate | x86_64 ms | x86_64 fps | arm64 ms | arm64 fps |
|---|---|---|---|---|
| today (measured) | 75.8 | 13.2 | 54.9 | 18.2 |
| scalar work only, 1 thread | 28-36 | 28-36 | 19-25 | 40-52 |
| scalar + SIMD, 1 thread | 24-30 | **33-42** | 18-22 | **46-55** |
| + deblocking thread (2 threads), upper bound | 21-25.5 | 39-48 | 15.5-18 | 55-65 |
| + parse thread (3 threads), upper bound | 12-13.5 | 74-82 | 8.5-10 | 100-117 |

Assumed factors, x86_64 (arm64), with the steps of section 3 that have to deliver them:

| stage | scalar + SIMD | steps |
|---|---|---|
| MC | 6-10x (5-8x); scalar alone 5-7x | 1, 7 |
| deblocking | 4-6x (4-5x); scalar alone 2.5-4x | 2, 3, 8 |
| inverse transform | 2-3x (2-2.5x) | 5, 9 |
| intra | 1.5-2x | 5 |
| libc and kernel | 2.4-4x | 4 |
| entropy, macroblock layer, other | none | |

For x86_64 at one thread that gives, in ms (best / worst case):

    MC 3.2/5.4 + deblock 3.0/4.4 + entropy 7.5 + libc 1.2/2.0 + intra 2.0/3.0
      + mb 4.0 + transform 1.1/1.7 + other 2.0 = 24/30 ms -> 42/33 fps

- **Break-even.** With the worst case elsewhere (20.2 ms), 30 fps on x86_64 needs MC and deblocking
  together to be 3.8x faster (50.1 to 13.1 ms); 4.5x and 3x only just do (30.0 fps). All of this
  rests on one clip at one bit rate.
- **Scalar only** is enough on arm64. On x86_64 it straddles 30 fps: too close to rely on. ffmpeg
  without SIMD needs 22.8 ms for the whole decode, so the fast end needs safe Rust kernels nearly as
  good as its plain C. The HEVC crate in this family also found batched scalar deblocking slower
  than per-line filtering (5273.4 against 5216.7 ms), so steps 2 and 3 must be measured, not assumed.
- **Scalar + SIMD** meets the target on both. The x86_64 low end is only about 11% above 30.
- **First fallback:** if x86_64 is below about 36 fps after step 9, work on entropy decoding (1.3x
  there is about 1.7 ms) before the threads.
- **Threads only** (both pipeline threads, no SIMD): at most 1000 / (75.8 x 0.606) = 21.8 on x86_64
  and 1000 / (54.9 x 0.587) = 31 on arm64.
- **Threads after SIMD** give the real margin. The bounds assume perfect overlap and no loss from
  shared cores. With 3 threads the slowest stage decides: on x86_64, parsing (entropy, macroblock
  layer, MV prediction) takes 12.2 ms and reconstruction 8.8 to 13.4 ms.

**4K (3840x2160)** with any margin needs frame threads, and on x86_64 it is borderline even then. The
same speedup factors applied to the 4K profile:

| 4K fps, estimate | x86_64 | arm64 |
|---|---|---|
| scalar + SIMD, 1 thread | 11-14 | 16-19 |
| + both pipeline threads, upper bound | 20-27 | 28-37 |
| 4 frame threads instead, if they scale as ffmpeg's do (2.48x, 3.39x) | 28-38 | 53-67 |

## 3. Pull requests, in order

Gate for each: the 100 JVT streams and the 12 camera clips stay bit exact (`parity.yml`,
`corpus.yml`), and `profile.yml` is dispatched on the branch (it does not run by itself). The fps columns are cumulative estimates.

| # | change | x86_64 fps | arm64 fps |
|---|---|---|---|
| 0 | Profile script also builds and times the base commit on the same host | 13.2 | 18.2 |
| 1 | MC per block, safe scalar | 20-21 | 28-29 |
| 2 | Deblocking: skip early, filter on fixed arrays | with 3 | with 3 |
| 3 | Deblocking: borrow records, compute bS per macroblock | 25-29 | 36-42 |
| 4 | Remove record copies and buffer clears | 27-33 | 37-46 |
| 5 | Transform and intra, safe scalar (two PRs) | 28-36 | 40-52 |
| 6 | SIMD base: tiers, lint change, arm64 CI job. No kernels | same | same |
| 7 | MC kernels: luma, chroma, then average and weighted prediction | 30-38 | 41-52 |
| 8 | Deblocking edge kernels | 32-41 | 45-54 |
| 9 | Inverse transform kernels | 33-42 | 46-55 |
| 10 | Row-local reconstruction and deblocking, no threads; prepares 11 and 12 | same | same |
| 11 | Deblocking thread | 39-48 max | 55-65 max |
| 12 | Parse thread | 74-82 max | 100-117 max |

**Result:** after steps 1-8, measured on main, one thread: 1080p x86_64 (EPYC 9V74) 46.2 fps, arm64
(Neoverse-N2) 45.6 fps; 4K 15.6 / 15.4 fps. The 1080p30 target is met, so steps 10-12 (threads) are
not started.

**Decision points:** after 5 and after 9, profile again and replace these estimates. They give SIMD
only 4 to 6 ms on x86_64 beyond good scalar code, while ffmpeg gains about 2x from SIMD there. So
either SIMD is worth more or the scalar estimate is too optimistic; step 5 tells which. A kernel
that shows no gain over the scalar code is not merged.

**Step 9 result:** AVX2 and NEON inverse transform kernels gave no gain above run noise (1080p, one
thread, same host: x86_64 35.4 -> 35.7 fps, arm64 45.1 -> 45.3), so they are not merged. Step 8
gave x86_64 33.6 -> 40.1 and arm64 35.4 -> 39.3.

**Step 9 again:** after the later bit reader, MC, deblocking and CABAC changes, scaling, transform and
add were 6-12% of the self time. `src/simd/transform.rs` has the transform and add kernels: 4x4 for
NEON, 8x8 for AVX2 and NEON. An AVX2 4x4 kernel gave no gain. Dequantisation stays scalar.

- **0.** Hosted CPUs vary: this clip gave 13.2 fps here, 14.0 and 15.7 in `benchmarks.md`. A step
  worth a few percent can only be judged against its base in the same run.
- **1.** One `fetch` function returns `(slice, stride)` for the `(w+5) x (h+5)` window: the plane
  itself when the window is inside it, else a clamped copy on the stack. Match `(fx, fy)` once per
  block, then run row loops for widths 4, 8 and 16. The first pass fits i16 (-2550 to 10710), the
  second needs i32, chroma fits u16 (at most 16352). Whole-sample vectors become row copies.
  Weights 32/32 with logWD 5 and offset 0 equal the plain average and take that path.
- **2.** Return when all bS are 0, or when indexA or indexB is below 16 (alpha or beta is 0, so no
  line can pass). Separate loops for luma bS < 4, luma bS 4 and chroma.
- **3.** Split the borrow of `mbs` and `planes`. bS is constant inside an intra macroblock;
  otherwise test a 16-bit mask of coded blocks, widened to whole 8x8 blocks when `transform_8x8` is
  set (separately for the p and q macroblocks; CAVLC counts are per 4x4 block), then do the bS 1
  motion test as today. A P_Skip or non-direct 16x16 macroblock without coefficients has bS 0 on all
  internal edges (`MbInfo` needs a flag for the 16x16 case). B_Skip and direct 16x16 do not qualify:
  their motion can differ between blocks.
- **4.** Drop the `.copied()` neighbour records. Keep one `Residual` per slice, clear only what was
  coded, and skip it for inter macroblocks with cbp 0. In `take_frame`, reset only `MbInfo::kind`
  (every reader outside the tests checks it first), and zero only the samples of macroblocks still
  `NotDecoded` when the picture ends. Build output rows without zeroing first.
- **5.** Transpose, then add whole rows; add a DC-only path. Intra: match the mode once per block.
- **10.** Most of the work of the threads is here, in safe Rust with no thread yet:
  - `chunks_mut` splits the planes and `mbs` into macroblock rows. A finished row is downgraded from
    `&mut [MbInfo]` to `&[MbInfo]`, which can be copied to the deblocking side and kept as the upper
    row.
  - Everything that takes the whole current `Frame` changes to take row views: in `mb.rs`
    `decode_slice`, `decode_slice_cabac`, `macroblock`, `skip_mb`, `p_skip_mb`, `b_skip_mb`,
    `inter_mb`, `pcm`, `derive`, `mc_block`, `reconstruct` and `mb_pos`; `Frame::avail` and
    `Frame::mb`; `mvpred::neighbour`, `predict`, `p_skip` and `direct`; `mc::predict_bi`; the intra
    predictors (the row above comes from a saved line); `deblock_frame` and `deblock::neighbour`.
    Reference frames are unchanged.
  - A deblocking frontier in `Current`: during `push_nal` only complete macroblock rows contiguous
    from row 0 are filtered. A partial row waits for the slice that completes it. Whatever is left,
    including everything after a gap, is filtered in `finish_picture`, so an edge next to a
    macroblock that a later slice decodes is never skipped.
  - Tests: a slice ending mid-row, and slices out of order.

## 4. SIMD and `unsafe`

**Tiers:** scalar, AVX2 and NEON, detected once at run time. No SSE4.1: older x86_64 CPUs get the new
scalar code. No AVX-512: the profiled host does not report it, and the HEVC crate in this family
dropped its AVX-512 intra and deblocking kernels for lack of gain. No `std::simd`: it is nightly only
and the crate pins stable 1.101.0.

| kernel | unit of work | lanes |
|---|---|---|
| luma h, v, hv | one block, widths 16, 8, 4 | i16; i32 for the hv second pass |
| chroma bilinear | one block, widths 8, 4, 2 | i16 |
| deblocking luma and chroma, normal and strong | one edge: 16 luma or 8 chroma lines | i16 |
| 4x4 and 8x8 inverse transform | one block | i32, wrapping as the scalar code does |
| average and weighted prediction | one block | u8 for the plain average; otherwise i32 (multiply-add pairs; 255 x 128 x 2 overflows i16) |

- Large units. In the HEVC crate, kernels that filtered single lines gave no gain and were
  removed; 16-line batches took its test set from 3041 to 2783 ms.
- Transform lanes stay i32: levels are untrusted, and i16 would decode hostile input differently.

**Containing `unsafe`:**
- `forbid(unsafe_code)` in `lib.rs` becomes `deny(unsafe_code, unsafe_op_in_unsafe_fn,
  clippy::undocumented_unsafe_blocks)`, with one `allow`, on `mod simd` (`src/simd/`).
- `unsafe` has two forms only: load/store helpers that take `&[T; N]`, so the type proves the
  bounds, and the call of a `#[target_feature]` kernel in a match arm that has just checked the
  feature. The kernels themselves are safe functions.
- Dispatch is once per block or edge. Anything a kernel does not cover runs scalar.
- `H264_SIMD=scalar|avx2|neon`, read once, forces a tier for tests and timing. No cargo feature.
- This ends the "forbids `unsafe`" promise in `README.md` and `docs/design.md`; step 6 must change
  that text in the same pull request.

**Tests:** today's per-sample `luma`, `chroma` and `filter_line` stay as test-only references. Every
tier must equal scalar for all 16 luma and 64 chroma positions, every block size, windows over each
picture edge, all bS values, extreme coefficients, and extreme weights and offsets. One fuzz target compares the tiers. CI asserts
that its hosts have AVX2 and NEON, and runs the parity set on arm64 too (today x86_64 only).

## 5. Threads

Two pipeline stages inside one picture, both within one `push_nal`:

- **Deblocking thread (11).** `chunks_mut` splits each plane into macroblock rows. A finished row
  moves through a bounded channel to a thread that filters it one row behind; samples need no locks.
  H.264 filters macroblocks in address order, so the HEVC crate's parallel bands would change the
  output and cannot be reused.
- **Parse thread (12).** One thread does syntax and motion vectors and queues, per macroblock, the
  levels and a copy of its `MbInfo` (which carries the motion); the other predicts and
  reconstructs. After SIMD this is worth more than 11, but 11 is simpler and shows what thread start
  and wake-up cost here.

| extra memory | 1080p | 4K |
|---|---|---|
| deblocking: one unfiltered line of Y, Cb, Cr (at every thread count) | 3,840 bytes | 7,680 bytes |
| parse thread: queue of 6 macroblock rows x (`Residual` 2,684 + `MbInfo` 272 = 2,956 bytes) | 2.13 MB | 4.26 MB |

The queue slot also needs a few bytes for the prediction modes and neighbour flags that `MbInfo`
lacks; I_PCM samples travel in the place of the levels.

- **Memory:** buffers are charged to `max_alloc` before they are used and freed within one slice
  decode, so they cannot make a later charge (`Frame::new`, `Frame::output`, `nal::unescape`) fail.
  If the queue does not fit, the picture is decoded without it. `peak_alloc` includes the queue, so
  with threads it depends on the thread count; the exact-peak test in `tests/limits.rs` runs with
  `max_threads: 1`. Thread stacks come on top and are not charged.
- **No panic:** start threads with `thread::Builder::spawn_scoped` and a small stack (`scope.spawn`
  panics when the OS refuses), before any row or buffer is handed over; on error decode serially.
  Join by handle, so a panic in a stage does not propagate. A stage that stops early drops its
  channel ends, so the other cannot block.
- **Control:** `Limits::max_threads`, default `available_parallelism`; 1 starts no thread. It is a
  new public field, so code that lists every field of `Limits` must change.
- **Slices:** the decoder sees one slice at a time and cannot know what follows, so there is no
  fallback based on the slice count or order; the frontier of step 10 handles both. Small pictures
  are decoded serially.
- **Same result for every thread count.** A failed slice drops its picture as today
  (`decoder.rs:170`). The parse stage checks that each intra mode has the neighbours it needs, where
  the serial decoder reports it, so reconstruction cannot fail and the first parse error is the
  serial error. `Cancelled` depends on timing and is excluded. Gate: 1 to 4 threads give the same
  output and errors, also on truncated streams and with a tight `max_alloc`.
- **Not planned:** slice threads (these clips have one slice per picture) and frame threads, which
  cost 5.35 MB each at 1080p (21.3 MB at 4K) plus bitstream, report errors late, add pictures of
  delay and need a DPB rollback. They are the way to 4K30 if that becomes a goal; `fetch` from step 1
  keeps the MC part of that change local.

## 6. Risks and what is not done

- **Unknown inputs:** how many edges have bS 0 (step 2 depends on it), whether the compiler
  vectorises the scalar MC loops (x86_64 builds get SSE2 only), and whether 4 vCPUs are 4 cores. If
  they are 2, step 12 falls well below its bound.
- **Reused buffers** (step 4) could leak old data: a unit test must cover undecoded macroblocks.
- **Entropy decoding is not in the plan.** At 7.5 ms it becomes the largest stage on x86_64 and is
  the next candidate, for both CABAC (1080p and 4K clips) and CAVLC (720p clip).
- **Kernel time at 4K,** mainly page faults, is about 6 ms per frame on x86_64 (measured). Reusing
  output buffers would need an API change and is left out.
- **Not measured:** slowest-picture time, other CPUs, higher bit rates (more entropy decoding).
