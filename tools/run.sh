#!/bin/sh
# Load every part of MODEL with PyBSNN and run one forward pass (board side).
#   sh tools/run.sh yolov8n-det --chip c1200
exec python3 "$(dirname "$0")/zoo.py" smoke "$@"
