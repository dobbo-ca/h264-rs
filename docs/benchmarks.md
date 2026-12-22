# Speed

Report only: there is no speed bar. `tests/phone/speed.sh` (workflow `corpus.yml`) measures it on
every change to the decoder, on a GitHub-hosted `ubuntu-24.04` runner. It decodes without writing
or hashing the output, takes the best of 3 runs, and prints the CPU model of the runner. Runners
differ, so compare the two decoders within one run, not between runs.

First measurement (milestone 1, one thread each). The CPU model of this run was not kept; a
second run on an Intel Xeon Platinum 8573C gave 15.7, 4.9 and 4.0 frames/s against 93.7, 39.4 and
30.9 for ffmpeg.


| input | frames | h264 frames/s | ffmpeg 1 thread frames/s | ratio |
|---|---|---|---|---|
| 1080p High, camera clip | 472 | 14.0 | 90.1 | 6.4 |
| 4K High, level 5.1 | 300 | 4.5 | 37.0 | 8.2 |
| 4K High, level 5.2 | 300 | 3.7 | 30.8 | 8.3 |

Milestone 1 has no SIMD and no threads. Both are the known sources of the gap. Nothing has been
profiled yet.
