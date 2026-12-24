#!/bin/sh
# fetch.sh <cache-dir> [gates]: for every [[file]] of corpus.toml (next to this script) whose gate is in
# [gates] (default: all), download the zip into <dir>/<path> once (size and sha256 checked;
# sha256 = "TODO" prints the computed sum instead of failing), and extract only its bitstream and
# reference yuv members into <dir>/x/<name>/. CI only.
set -eu
[ $# -ge 1 ] || { echo "usage: fetch.sh <cache-dir> [gates]" >&2; exit 2; }
dir=$1 gates=${2:-m1a m1b m1c m1d m1e i1a i1b i2 i3 i4 i5 i6a i6b i7 i8 i9}
toml=$(dirname "$0")/corpus.toml
tab=$(printf '\t')
ua='Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0 Safari/537.36'
mkdir -p "$dir/x"
# One line per [[file]]: path url size sha256 gate bitstream yuv, tab separated.
awk -F' = ' -v OFS='\t' '
  function emit() { if (p != "") print p, u, s, h, g, b, y; p = u = s = h = g = b = y = "" }
  /^\[\[file\]\]/ { emit() }
  $1 == "path" { p = $2 } $1 == "url" { u = $2 } $1 == "size" { s = $2 } $1 == "sha256" { h = $2 }
  $1 == "gate" { g = $2 } $1 == "bitstream" { b = $2 } $1 == "yuv" { y = $2 }
  END { emit() }' "$toml" | tr -d '"' |
while IFS=$tab read -r path url size sum gate bit yuv; do
  case " $gates " in *" $gate "*) ;; *) continue ;; esac
  name=${path%.zip}
  f=$dir/$path x=$dir/x/$name
  if [ ! -f "$f.ok" ] || [ "$(stat -c %s "$f")" != "$size" ]; then
    echo "fetch $path ($size bytes)"
    rm -f "$f.ok" "$x.ok"
    try=0
    while :; do
      rm -f "$f.part"
      curl -fsSL --retry 3 -A "$ua" -o "$f.part" "$url" || true
      got=$(stat -c %s "$f.part" 2> /dev/null || echo 0)
      [ "$got" = "$size" ] && break
      try=$((try + 1))
      [ $try -lt 5 ] || { echo "$path: size $got, want $size" >&2; exit 1; }
      echo "$path: short reply ($got bytes), retry $try"
      sleep $((try * 20))
    done
    if [ "$sum" = TODO ]; then
      echo "$path: sha256 TODO, computed $(sha256sum "$f.part" | cut -d' ' -f1)"
    else
      echo "$sum  $f.part" | sha256sum -c --quiet - || { echo "$path: sha256 mismatch" >&2; rm -f "$f.part"; exit 1; }
    fi
    mv "$f.part" "$f"
    touch "$f.ok"
  fi
  if [ ! -f "$x.ok" ]; then
    rm -rf "$x"
    mkdir -p "$x"
    # -j: flat, -o: overwrite. Member names are exact (they may contain no wildcard characters).
    unzip -q -j -o "$f" "$bit" "$yuv" -d "$x" || { echo "$path: extract failed" >&2; exit 1; }
    touch "$x.ok"
  fi
  echo "$name: ok"
done
