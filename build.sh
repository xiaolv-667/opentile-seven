#!/usr/bin/env bash
# Run with bash from ot7/src, with the source repository next to ot7.
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT=$PWD
repo=$(realpath ../OpenTilIR)
: "${LLVM_SYSPATH:?point to the pinned LLVM installation for Converter}"
: "${AS_LLVM:?point to LLVM with the Triton libraries for OpenTileAS}"
for p in "$LLVM_SYSPATH" "$AS_LLVM"; do
    grep -q f6ded0be897e2878612dd903f7e8bb85448269e5 "$p/include/llvm/Support/VCSRevision.h"
done
mkdir -p build logs
if [[ ! -d venv ]]; then python3 -m venv --system-site-packages venv; fi
source venv/bin/activate
export PATH="/usr/lib/llvm-15/bin:$PATH"
python -m pip install einops lit
export TRITON_OFFLINE_BUILD=1 TRITON_SKIP_NVIDIA_DOWNLOAD=1 TRITON_BUILD_WITH_CCACHE=OFF
export TRITON_HOME="$ROOT/cache" MAX_JOBS=12 TRITON_PARALLEL_LINK_JOBS=1
export TRITON_APPEND_CMAKE_ARGS="-DTRITON_BUILD_UT=OFF -DCMAKE_POLICY_VERSION_MINIMUM=3.5 -DCMAKE_CXX_FLAGS_RELEASE=-O1 -DCMAKE_C_FLAGS_RELEASE=-O1"
cd "$repo/OpenTileConverter"
nice -n 12 python -m pip install --no-deps --no-build-isolation --no-cache-dir -v . > "$ROOT/logs/rebuild-converter" 2>&1
cd "$repo/OpenTileAS"
for d in triton llvm-project; do
    for patch in "$PWD"/build-tools/patches/"$d"/*.patch; do
        if ! git -C third_party/"$d" apply --reverse --check "$patch" 2>/dev/null; then
            git -C third_party/"$d" apply "$patch"
        fi
    done
done
export CC=clang CXX=clang++
cmake -G Ninja -S . -B "$ROOT/build/as" -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CXX_FLAGS_RELEASE="-O1 -DNDEBUG" -DCMAKE_C_FLAGS_RELEASE="-O1 -DNDEBUG" \
    -DCMAKE_EXE_LINKER_FLAGS="-fuse-ld=lld" -DLLVM_DIR="$AS_LLVM/lib/cmake/llvm" \
    -DMLIR_DIR="$AS_LLVM/lib/cmake/mlir" -DCMAKE_POLICY_VERSION_MINIMUM=3.5
if ! nice -n 12 ninja -C "$ROOT/build/as" -j10 opentileas tile-opt tile-translate > "$ROOT/logs/rebuild-as" 2>&1; then
    # Reinstantiate the exact pinned Triton template for clang-15's mangling.
    grep -q 'undefined symbol: .*expandMatrixShapeWithBatch' "$ROOT/logs/rebuild-as" || exit 1
    {
        echo '#include "llvm/ADT/ArrayRef.h"'
        echo 'namespace mlir::triton::gpu {template<class T> llvm::SmallVector<T> expandMatrixShapeWithBatch(llvm::ArrayRef<T>);}'
        sed -n '3587,3599p' third_party/triton/lib/Dialect/TritonGPU/IR/Dialect.cpp
    } > "$ROOT/build/batch.cpp"
    cd "$ROOT/build/as"
    clang++ -std=c++17 -O1 -DNDEBUG -I"$AS_LLVM/include" -c ../batch.cpp -o ../batch.o
    /usr/bin/ar r lib/libTritonAscendGPUToLLVM.a ../batch.o
    nice -n 12 ninja -j3 tile-opt opentileas tile-translate
fi
