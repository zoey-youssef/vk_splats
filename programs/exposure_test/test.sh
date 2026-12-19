#!/bin/sh
# exposure_test with validation: test.sh <binary> <output dir>. make_case.py's case, then the same
# with a frame whose tile entries didn't fit (no state may change). A <binary> ending in .js is the
# web build (test-web.sh), run under $NODE (node by default). $PYTHON (python3 by default) needs numpy.
set -eu
binary=$1
out=$2
python=${PYTHON:-python3}

rm -rf "$out"
mkdir -p "$out"

program() {  # the native binary, or the web build under Node
    case $binary in
        *.js) "${NODE:-node}" "$binary" "$@" ;;
        *) "$binary" "$@" ;;
    esac
}

args=$("$python" "$(dirname "$0")/make_case.py" "$out/case")
for extra in "" --overflowed; do
    log="$out/run$extra.log"
    # shellcheck disable=SC2086 # the arguments are words without spaces
    if program --validation --frames 64 $args $extra > "$log" 2>&1; then
        grep '^exposure_test:' "$log"
    else
        cat "$log"
        echo "exposure_test: ${extra:-the case} FAILED"
        exit 1
    fi
done
