#!/bin/sh
# Build tools/bench/bsnn_bench natively on the board (needs g++ and libbsnnrt 0.13.0 in /usr/lib).
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
g++ -O2 -std=c++17 -I"$ROOT/runtime/common" -I"$ROOT/runtime/cpp/include" -I/usr/include/bsnn \
    "$HERE/bsnn_bench.cpp" -o "$HERE/bsnn_bench" -L/usr/lib -lbsnnrt -lbsrpc -lpthread -ldl
echo "built $HERE/bsnn_bench"
