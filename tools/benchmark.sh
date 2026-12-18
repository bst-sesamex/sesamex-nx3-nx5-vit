#!/bin/sh
# Board-side NPU latency of every part of MODEL with tools/bench/bsnn_bench
# (3 rounds x N synchronous run+wait, median; pre/post-processing excluded).
#   sh tools/benchmark.sh yolov8n-det --chip c1200
exec python3 "$(dirname "$0")/zoo.py" bench "$@"
