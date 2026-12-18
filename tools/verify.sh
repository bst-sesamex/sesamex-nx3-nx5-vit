#!/bin/sh
# Check unpacked model packages against the SHA256 recorded in manifest.yaml / package.yaml.
exec python3 "$(dirname "$0")/zoo.py" verify "$@"
