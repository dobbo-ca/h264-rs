# Milestone 1 report

Milestone 1 is a decoder for progressive, 8-bit, 4:2:0 H.264 in the Constrained Baseline, Main
and High profiles. It is complete.

| Check | Result |
|---|---|
| JVT conformance streams of the scope (gates m1a to m1e) | 100 of 100 bit exact with the JVT reference yuv and with ffmpeg |
| Openly licensed camera clips (`tests/phone`) | 12 of 12 bit exact with ffmpeg |
| 4K streams encoded in CI | bit exact with ffmpeg |
| Fuzzing (`fuzz.yml`, targets `annexb` and `nal`) | runs on every pull request and weekly |
| Memory at 4K, level 5.2 | 216 MB peak (`docs/limits.md`), default limit 1 GiB |
| Speed | 6 to 8 times slower than single-thread ffmpeg (`docs/benchmarks.md`) |

Not in milestone 1: High 10, 4:2:2, interlace (PAFF, MBAFF), FMO, ASO, redundant slices, SVC,
MVC and an encoder. Container parsing (`avcC`) was not part of the crate either: the input was an
Annex B stream or single NAL units. Interlace and `avcC` input were added later (`interlace.md`).
