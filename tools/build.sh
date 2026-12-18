#!/bin/sh
# Native C++ build on the board for every runtime/cpp* project of this repository.
set -e
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
for d in "$ROOT"/runtime/cpp*; do
    [ -f "$d/build.sh" ] || continue
    echo "[build] $d"
    (cd "$d" && bash ./build.sh "$@")
done
