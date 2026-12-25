#!/bin/sh
# profile.sh: report only. Where $H264_ORACLE spends its time (perf, self time), the structure of
# the streams (for judging threading), its speed against $H264_ORACLE_BASE (the oracle of the base
# commit) and what ffmpeg's threads and SIMD give on the same inputs. Inputs as tests/phone/speed.sh
# makes them. The report goes to $PROFILE_OUT and the step summary.
# CI only; needs perf, GNU time, addr2line, readelf, and an oracle built with line info. Prints
# symbols, source lines and counts only; perf.data stays in the temp directory.
set -u
export LC_ALL=C
. "$(dirname "$0")/../phone/lib.sh"
phone=$(dirname "$0")/../phone
root=$(cd "$phone/../.." && pwd)
bin=$(readlink -f "$H264_ORACLE")
basebin=$(readlink -f "${H264_ORACLE_BASE:?H264_ORACLE_BASE not set}")
out=${PROFILE_OUT:-profile.txt}
: > "$out"
trap 'cat "$out" >> "$summary"; rm -rf "$w"' EXIT

say() { printf '%s\n' "$*" | tee -a "$out"; }
# block: stdin as a code block.
block() { say '```'; tee -a "$out"; say '```'; say ''; }

P=/usr/lib/linux-tools/$(uname -r)/perf
[ -x "$P" ] || P=$(ls /usr/lib/linux-tools*/*/perf 2> /dev/null | sort -V | tail -n 1)
[ -n "$P" ] || { say "no perf binary"; exit 1; }

cpu=$(lscpu | sed -n 's/^Model name: *//p' | head -n 1)
simd=$(grep -m1 -E '^(flags|Features)' /proc/cpuinfo | tr ' \t' '\n\n' |
  grep -xE 'sse2|ssse3|sse4_1|sse4_2|avx|avx2|bmi2|avx512[a-z0-9_]*|neon|asimd|asimddp|i8mm|sve2?' |
  sort -u | tr '\n' ' ')
say "## Profile: $(uname -m)"
say ''
say "CPU: $cpu, nproc $(nproc). SIMD flags: ${simd:-none}"
say ''

fetch hnc-20260626-1000 "$w/1080p.h264" || exit 1
ffmpeg -nostdin -v error -i "$w/1080p.h264" -frames:v 300 -vf scale=3840:2160 -pix_fmt yuv420p \
  -c:v libx264 -profile:v high -level 5.1 -preset medium -g 250 -bf 3 -refs 5 \
  -f h264 "$w/4k.h264" 2> /dev/null || { say "4k: encode failed"; exit 1; }
fetch dg-wave-play "$w/720p.h264" || exit 1

# The hosted VMs do not all expose a hardware cycle counter: take the first event that samples.
event=
for e in cycles cpu-clock task-clock; do
  "$P" record -N -e $e -F 1999 -o "$w/probe.data" -- "$bin" --frames "$w/720p.h264" > /dev/null 2>&1
  if [ "$("$P" script -i "$w/probe.data" -F ip 2> /dev/null | wc -l)" -gt 10 ]; then
    event=$e
    break
  fi
done
[ -n "$event" ] || { say "no perf event gives samples"; exit 1; }
say "perf event: $("$P" evlist -i "$w/probe.data" 2> /dev/null | grep -v '^dummy' | head -n 1)"
say ''

# The executable LOAD segment: virtual address minus file offset.
set -- $(readelf -lW "$bin" | awk '$1 == "LOAD" && / R E / { print $2, $3; exit }')
delta=$(($2 - $1))

# top <n>: sums "period<tab>key" lines by key and prints the n largest in percent.
top() {
  awk -F'\t' '{ s[$2] += $1; t += $1 }
    END { for (k in s) printf "%.2f%%\t%s\n", 100 * s[k] / t, k }' | sort -rn | head -n "$1"
}

# structure <stream>: counts only. The trace holds SEI payloads: it goes straight into awk, which
# prints no input line. A picture starts at a slice with first_mb_in_slice 0 (frames, no ASO).
structure() {
  ffmpeg -nostdin -hide_banner -v trace -i "$1" -c copy -bsf:v trace_headers -f null - 2>&1 |
    awk '
      function end_picture() {
        if (!n) return
        pics++; slices += n
        if (min == "" || n < min) min = n
        if (n > max) max = n
        count[b ? "B" : p ? "P" : "I"]++
        if (!ref) nonref++
        n = b = p = 0
      }
      NF < 4 { next }
      $(NF-3) == "nal_ref_idc" { idc = $NF + 0 }
      $(NF-3) == "first_mb_in_slice" { if ($NF + 0 == 0) end_picture(); n++; ref = idc }
      $(NF-3) == "slice_type" { t = $NF % 5; if (t == 1) b = 1; else if (t == 0 || t == 3) p = 1 }
      END {
        end_picture()
        printf "pictures %d, slices %d, slices per picture min %d max %d\n", pics, slices, min, max
        printf "pictures by slice type: I %d, P %d, B %d\n", count["I"], count["P"], count["B"]
        printf "non-reference pictures (nal_ref_idc 0): %d\n", nonref
      }'
}

# once <times file> <command...>: appends the wall time of one run, in seconds.
once() {
  f=$1
  shift
  /usr/bin/time -f %e -o "$w/time" "$@" > /dev/null 2>&1 < /dev/null || return 1
  cat "$w/time" >> "$f"
}

# best <command...>: the least wall time of 3 runs, in seconds; fails if a run fails.
best() {
  : > "$w/times"
  for _ in 1 2 3; do
    once "$w/times" "$@" || return 1
  done
  sort -n "$w/times" | head -n 1
}

# pair <stream>: best of 3 for both oracles, runs alternating so that host drift hits both. Sets t
# (head) and tb (base, empty if a base run fails); fails if a head run fails.
pair() {
  : > "$w/t.base"
  : > "$w/t.head"
  ok=1
  for _ in 1 2 3; do
    once "$w/t.base" "$basebin" --frames "$1" || ok=0
    once "$w/t.head" "$bin" --frames "$1" || return 1
  done
  t=$(sort -n "$w/t.head" | head -n 1) tb=
  [ $ok = 0 ] || tb=$(sort -n "$w/t.base" | head -n 1)
}

fps() { awk -v n="$1" -v t="$2" 'BEGIN { if (t > 0) printf "%.1f", n / t; else printf "-" }'; }

# ff <frames> <stream> <ffmpeg input options...>: decode to null, in fps.
ff() {
  n=$1 s=$2
  shift 2
  t=$(best ffmpeg -nostdin -v error "$@" -i "$s" -f null -) || { printf error; return; }
  fps "$n" "$t"
}

fail=0
for name in 1080p 4k 720p; do
  s=$w/$name.h264
  say "## $name, $(uname -m)"
  say ''
  structure "$s" | block

  n=$("$bin" --frames "$s" 2> /dev/null) || { say "$name: decode error"; fail=1; continue; }
  pair "$s" || { say "$name: decode error"; fail=1; continue; }
  say "| frames | oracle fps base / head | ffmpeg 1 thread | ffmpeg 4 threads | ffmpeg 1 thread, no SIMD |"
  say "|---|---|---|---|---|"
  say "| $n | $(fps "$n" "$tb") / $(fps "$n" "$t") | $(ff "$n" "$s" -threads 1) |" \
    "$(ff "$n" "$s" -threads 4) | $(ff "$n" "$s" -cpuflags 0 -threads 1) |"
  say ''

  # About 15 s of decoding under perf.
  reps=$(awk -v t="$t" 'BEGIN { printf "%d", 15 / (t > 0.01 ? t : 0.01) + 1 }')
  "$P" record -N -e "$event" -F 1999 -o "$w/perf.data" -- sh -c \
    'i=0; while [ $i -lt $2 ]; do "$0" --frames "$1" || exit 1; i=$((i + 1)); done' \
    "$bin" "$s" "$reps" > /dev/null 2>&1 || { say "$name: perf record failed"; fail=1; continue; }

  # samples: period, "bin" and the virtual address (or the other dso), symbol.
  "$P" script -i "$w/perf.data" --show-mmap-events -F comm,period,ip,sym,dso 2> /dev/null |
    awk -v bin="$bin" -v delta="$delta" '
      function hex(s,   i, v) {
        sub(/^0x/, "", s)
        for (i = 1; i <= length(s); i++) v = v * 16 + index("0123456789abcdef", substr(s, i, 1)) - 1
        return v
      }
      /PERF_RECORD_MMAP2/ {
        if ($NF == bin && $(NF-1) ~ /x/ && match($0, /\[0x[0-9a-f]+\(/)) {
          base = hex(substr($0, RSTART + 1, RLENGTH - 2))
          match($0, / @ (0x)?[0-9a-f]+/)
          base -= hex(substr($0, RSTART + 3, RLENGTH - 3))
        }
        next
      }
      $1 == "oracle" && match($0, /\([^()]*\)$/) {
        dso = substr($0, RSTART + 1, RLENGTH - 2)
        sym = ""
        for (i = 4; i <= NF && $i !~ /^\(/; i++) sym = sym (sym == "" ? "" : " ") $i
        if (dso == bin) printf "%s\tbin\t0x%x\t%s\n", $2, hex($3) - base + delta, sym
        else { sub(/^.*\//, "", dso); printf "%s\text\t%s\t%s\n", $2, dso, sym }
      }' > "$w/samples"
  awk -F'\t' '$2 == "bin" { print $3 }' "$w/samples" | sort -u |
    addr2line -e "$bin" -a -f -C -i > "$w/loc"
  [ -s "$w/samples" ] && [ -s "$w/loc" ] || { say "$name: no samples in the oracle binary"; fail=1; continue; }

  # attr: period, stage, file, line. An address counts at its innermost frame inside this
  # repository, so inlined std code counts at the caller.
  awk -F'\t' -v root="$root/" -v attr="$w/attr" '
    BEGIN {
      split("cavlc cabac cabac_mb cabac_tables bits", names, " ")
      for (i in names) stage["src/" names[i] ".rs"] = "entropy (CAVLC/CABAC)"
      stage["src/mc.rs"] = stage["src/weight.rs"] = "motion compensation"
      stage["src/simd/mc.rs"] = "motion compensation"
      stage["src/intra.rs"] = "intra prediction"
      stage["src/transform.rs"] = stage["src/simd/transform.rs"] = "inverse transform/dequant"
      stage["src/deblock.rs"] = stage["src/simd/deblock.rs"] = "deblocking"
      stage["src/mvpred.rs"] = "MV prediction"
      stage["src/dpb.rs"] = stage["src/frame.rs"] = copies = "DPB/frame copies and allocation"
      stage["src/mb.rs"] = "macroblock layer (mb.rs: syntax order and glue)"
    }
    NR == FNR {
      if ($0 ~ /^0x[0-9a-f]+$/) { a = $0; sub(/^0x0*/, "0x", a); k = 0; next }
      if (++k % 2 == 0 && !(a in line) && index($0, root) == 1) {
        l = substr($0, length(root) + 1); sub(/ \(discriminator [0-9]+\)$/, "", l)
        line[a] = l
      }
      next
    }
    {
      total += $1
      if ($2 == "bin") { own += $1; l = ($3 in line) ? line[$3] : "" } else l = ""
      if (l != "") { hit += $1; f = l; sub(/:[^:]*$/, "", f) }
      else { f = ($2 == "bin" ? "oracle" : $3); l = f ": " $4 }
      s = (f in stage) ? stage[f] : "other"
      if ($2 == "ext" && $3 ~ /kernel|^libc\./) s = copies " (libc and kernel: memcpy, memset, page faults)"
      else if (s == "other" && $4 ~ /mem(cpy|set|move)|alloc/) s = copies
      printf "%s\t%s\t%s\t%s\n", $1, s, f, l > attr
    }
    END {
      printf "samples %d; in the oracle binary %.1f%%, of which %.1f%% resolved to a repository source line\n", \
        FNR, total ? 100 * own / total : 0, own ? 100 * hit / own : 0
    }' "$w/loc" "$w/samples" > "$w/coverage"
  say "perf: $reps decodes, $(cat "$w/coverage")"
  say ''

  say "### $name: self time by stage"
  say ''
  cut -f1,2 "$w/attr" | top 20 | block
  say "### $name: self time per symbol (top 40)"
  say ''
  "$P" report -i "$w/perf.data" --comms oracle --no-children --sort dso,symbol --stdio 2> /dev/null |
    grep -v -e '^#' -e '^$' | head -n 40 | cut -c1-200 | block
  say "### $name: self time by source file"
  say ''
  cut -f1,3 "$w/attr" | top 30 | block
  say "### $name: top 60 source lines"
  say ''
  cut -f1,4 "$w/attr" | top 60 | cut -c1-200 | block
done
exit $fail
