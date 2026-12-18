#!/bin/sh
# Make sure PyBSNN is importable on the board. NX-3 / NX-5 system images with libbsnnrt 0.13.0
# ship PyBSNN; otherwise install the wheel that comes with the release package (deps/).
if python3 -c "import pybsnn" 2>/dev/null; then
    echo "[ok] pybsnn importable: $(python3 -c 'import pybsnn; print(pybsnn.__file__)')"
    exit 0
fi
WHL="${1:-}"
if [ -z "$WHL" ]; then
    WHL="$(ls "$(dirname "$0")"/../deps/pybsnn-*.whl 2>/dev/null | head -n 1)"
fi
if [ -z "$WHL" ] || [ ! -f "$WHL" ]; then
    echo "[error] pybsnn is not installed. Usage: sh tools/install_pybsnn.sh <pybsnn-*.whl>" >&2
    exit 1
fi
pip3 install --no-deps "$WHL"
