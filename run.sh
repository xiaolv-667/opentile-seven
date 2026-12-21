#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
ROOT=$(realpath ..)
source "$ROOT/venv/bin/activate"
export PATH="$ROOT/build/as/bin:$PATH"
export TRITON_BACKEND=opentile TRITON_BACKENDS_IN_TREE=1 TRITON_DEBUG=1 TRITON_KERNEL_DUMP=1
export TRITON_CACHE_DIR="$ROOT/cache/triton" TRITON_DUMP_DIR="$ROOT/dumps"
export OPENTILE_ENABLE_APPROX=0 OPENTILE_ENABLE_FTZ=0
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=2 PYTHONUNBUFFERED=1
export PYTHONPATH="$PWD:$ROOT/reference/src:$ROOT/reference"
unset TRITON_INTERPRET
export LD_LIBRARY_PATH="$(printf '%s' "$LD_LIBRARY_PATH" | tr ':' '\n' | grep -v '/devlib' | paste -sd: -)"
mkdir -p "$ROOT/dumps" "$ROOT/results"
test -x "$ROOT/build/as/bin/tile-opt"
test -x "$ROOT/build/as/bin/opentileas"
check_free(){
    local state
    state=$(LD_LIBRARY_PATH=/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common:/usr/local/Ascend/driver/lib64 npu-smi info) || return 1
    awk -F'|' -v id="$1" '
      $2 ~ /[0-9]/ && $2+0==id && $3 ~ /Ascend950PR/ && $4 ~ / OK / {
        getline; count=split($5,v," "); if (count==7 && v[1]=="0" && v[5]+0<20000 && v[7]+0>=120000) healthy=1
      }
      $0 ~ ("No running processes found in NPU " id " ") {empty=1}
      END {exit !(healthy && empty)}' <<< "$state"
}
for id in 0 1 2 3 4 5 6; do
    [[ " ${EXCLUDE_NPU:-} " == *" $id "* ]] && continue
    exec 9<>"/run/lock/ascend-npu/device-$id.lock"
    if flock -n 9 && check_free "$id"; then
        export ASCEND_RT_VISIBLE_DEVICES=$id TILEOPS_PHYSICAL_DEVICE=$id OPENTILE_TEST_DEVICE=0
        echo "physical=$id logical=0 OpenTileAS=$(command -v opentileas)"
        if [[ "$1" == rms ]]; then
            exec python -m pytest -q -rs -s "$ROOT/../OpenTilIR/OpenTileConverter/third_party/opentile/test/Kernels/rms_norm/test_rmsnorm.py"
        fi
        exec python "$@"
    fi
    exec 9>&-
done
echo "No healthy idle device with a free lock" >&2
exit 75
