#!/bin/sh
# Run in an empty, writable results directory, with CANN's set_env.sh already sourced.
set -eu
src=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
fixture=${1:-"$src/../../evidence/offline-20261207/fixture-224351.json"}
: "${ASCEND_HOME_PATH:?source the installed CANN set_env.sh first}"
test ! -e timings.tsv && test ! -e ports.bin || { echo 'select a fresh output directory' >&2; exit 2; }
python3 "$src/prepare.py" "$fixture" .
g++ -O2 -std=c++17 -I. -I"$ASCEND_HOME_PATH/include" "$src/replay.cpp" \
    -L"$ASCEND_HOME_PATH/lib64" -Wl,-rpath,"$ASCEND_HOME_PATH/lib64" -lopapi -lnnopbase -lascendcl -o replay
./replay "${RKF_ROUNDS:-8}"
