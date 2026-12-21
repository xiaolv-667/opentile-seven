# Ascend 950PR 上的七个 Triton 算子

本项目提供七个可独立调用的 Triton 算子，覆盖采样、状态空间模型、FP8 分组矩阵乘、注意力前向与反向。编译使用 **OpenTileConverter + OpenTileAS**，数值验证使用 TileOPs 的工作负载、数学参考和误差标准。项目以正确性为目标，未做性能评测。

- **阅读实现**　从 [ops.py](ops.py) 的同名类进入，沿下表找到对应的 `@triton.jit` 函数。
- **只生成目标文件**　完成第 1–4 节后运行第 5 节。无需选择 NPU，也无需下载 TileOPs 测试数据。
- **运行七个算子**　继续第 6–8 节。已有完整工作目录时，可直接使用下方的快速入口。

```bash
# 已搭建环境的工作目录，按实际位置调整 WS
export WS="${WS:-$HOME/ot7-work}"
export OT7="$WS/ot7"
source /usr/local/Ascend/cann/set_env.sh
export PATH="/usr/local/Ascend/cann/bin:$PATH"
cd "$OT7/src"
bash run.sh verify.py smoke          # 七个算子各运行一个样例
bash run.sh verify.py manifest mla   # 仅验证 MLA 的 26 个正式用例
```

## 算子与计算路径

| 命令名 | Python 接口 | Triton 内核及实现思路 | 正式用例 |
|---|---|---|---:|
| `minp` | MinPMaskFwdOp | [`_row_max`、`_mask`](minp.py) 计算行阈值，按位保留通过筛选的 logits | 8 |
| `ssd` | SSDChunkStateFwdOp | [`_weight`、`_bmm`](linear.py) 生成衰减权重，按块末序列 ID 过滤并收缩状态 | 6 |
| `moe` | MoEGroupedGemmFP8FwdOp | [`_unpack`、`_expert`](fp8.py) 解码 E4M3FN，按 128 个 K 元素应用块缩放，只写专家有效行 | 14 |
| `index` | FP8LightningIndexerFwdOp | [`_unpack`、`_index_reduce`](fp8.py) 配合 `_bmm` 完成 QK、ReLU、头权重归约和窗口掩码 | 18 |
| `mla` | MLADecodeWithKVCacheFwdOp | [`mla`、`_normalize`](attention.py) 分批处理 KV 缓存，拼接位置分量计算分数，K 同时作为 V | 26 |
| `nsa` | NSACompressedVarlenFwdOp | [`nsa`、`_normalize`](attention.py) 按请求处理已闭合的压缩块，输出 O 和自然对数 LSE | 3 |
| `gqa` | GQADenseBwdOp | [`_delta`、`_grad_scores`](gqa.py) 重算注意力概率，按共享 KV 头归约并输出 dQ、dK、dV | 16 |

[`_bmm`](linear.py) 是多个算子共用的分块矩阵乘内核。算子调用按输入形状、数据类型和编译期常量生成专用代码。一个算子可以调用多个内核，一个内核也会产生多个版本。

```text
ops.py → Triton @jit → TTIR → OpenTileConverter → OpenTile IR
       → open-tile-ir-opt → 优化后的 OpenTile IR
       → opentileas（tile-opt → tile-translate → ccec）→ AI Core .o → NPU
```

## 1. 目录与系统环境

以下命令在 **Linux x86_64 的同一个 Bash 会话**中执行。起始目录是包含本 README 和 `ops.py` 的源码目录。选择独立的可写工作目录，首次搭建请使用空目录。构建树、依赖和测试结果均放在 Git 工作区外。

```bash
set -eo pipefail
export SRC="$(pwd -P)"
test -f "$SRC/ops.py" && test -f "$SRC/build.sh"
export WS="${WS:-$HOME/ot7-work}"
export OT7="$WS/ot7"
export COMPILER="$WS/OpenTilIR"
export AS="$COMPILER/OpenTileAS"
mkdir -p "$OT7"/{src,logs,results}
cp "$SRC"/*.py "$SRC"/*.sh "$SRC/README.md" "$OT7/src/"
cd "$OT7/src"
```

```text
$WS/
├── OpenTilIR/                         编译器聚合仓库
├── ot7/
│   ├── src/                           本项目的运行副本
│   ├── venv/                          Python 环境
│   ├── build/as/bin/                  opentileas、tile-opt、tile-translate
│   ├── reference/                     TileOPs 接口、工作负载及校验器
│   └── cache/、dumps/、logs/、results/  本机生成
└── opentile-pr-sources-20261221-files/ 边界回归所需的四份原始测试
```

脚本按 `src/` 的父目录定位资源。修改 Git 工作区的源码后，重新执行 `cp "$SRC"/*.py "$SRC"/*.sh "$OT7/src/"` 更新运行副本。

**验证环境**为 Ubuntu 24.04、Python 3.11.15、Clang/LLD 15、CANN 9.2.0、PyTorch 2.10.0+cpu、torch_npu 2.10.0.post7。目标为 `opentile_ascend / Ascend950PR_9579`。建议使用已安装匹配驱动、CANN、PyTorch 和 torch_npu 的 950PR 开发镜像。系统还需 Git、curl、tar、GNU Make、Python 开发头文件与 venv、C++17 工具链、zlib 开发包及 util-linux 的 flock。

```bash
source /usr/local/Ascend/cann/set_env.sh
export PATH="/usr/local/Ascend/cann/bin:$PATH"
export LD_LIBRARY_PATH="$(printf '%s' "$LD_LIBRARY_PATH" | tr ':' '\n' | grep -v '/devlib' | paste -sd: -)"
command -v python3 clang clang++ ld.lld cmake ninja ccec npu-smi flock
python3 -c 'import torch, torch_npu; print(torch.__version__, torch_npu.__version__)'
```

安装路径不同时，统一调整 CANN 的 `set_env.sh`、`bin` 和 [run.sh](run.sh) 中的驱动库目录。**编译 NPU 目标码时，`command -v ld.lld` 应指向 CANN。** 主机 LLVM 的链接器只在构建工具链的子进程中使用。

## 2. 获取编译器源码

| 组件 | 已验证版本 |
|---|---|
| [OpenTilIR](https://github.com/xiaolv-667/OpenTilIR/tree/ab1595f954d5edcdd14159f12870248fb896b449) | `ab1595f954d5edcdd14159f12870248fb896b449` |
| LLVM / MLIR | `f6ded0be897e2878612dd903f7e8bb85448269e5` |
| AS 使用的 Triton | `7c56a5e40f7fd928dfd5c72902d5def0097db73a`，应用 AS 补丁 |
| 两个组件使用的 OpenTileIR | `010b4d203cb5ae52404aaf5b202cadea406a44ef` |

AS 原本锁定 `6d4fc8b4`，该 GitCode 依赖在验证环境中无法读取。以下步骤从聚合仓库自身的历史取出 Converter 所用的 `010b4d20`，供两端共用。保留聚合仓库完整历史，避免浅克隆丢失对应提交。

```bash
git clone https://github.com/xiaolv-667/OpenTilIR.git "$COMPILER"
git -C "$COMPILER" checkout --detach ab1595f954d5edcdd14159f12870248fb896b449
git -C "$COMPILER" submodule update --init --depth 1 -- \
  OpenTileAS/third_party/llvm-project OpenTileAS/third_party/triton

git -C "$COMPILER" submodule init
ir=010b4d203cb5ae52404aaf5b202cadea406a44ef
git -C "$COMPILER" cat-file -e "$ir^{commit}"
for dir in "$AS/third_party/OpenTileIR" \
           "$COMPILER/OpenTileConverter/third_party/opentile/OpenTileIR"; do
  git init -q "$dir"
  git -C "$dir" fetch --depth 1 "$COMPILER" "$ir"
  git -C "$dir" checkout --detach "$ir"
done
git -C "$COMPILER" submodule status
```

AS 的 OpenTileIR 在 `git submodule status` 中会显示 `+`。后续应用补丁还会使 LLVM 和 Triton 子模块出现本地修改。请保留这些构建用修改，避免再次递归更新覆盖它们。

## 3. 准备 Python 和两套 LLVM

[build.sh](build.sh) 使用 `--no-build-isolation` 构建 Converter，先将构建依赖装入项目 venv。系统的 torch 和 torch_npu 通过 `--system-site-packages` 复用。

```bash
python3 -m venv --system-site-packages "$OT7/venv"
source "$OT7/venv/bin/activate"
python -m pip install setuptools==79.0.1 wheel==0.48.0 pybind11==3.1.0 \
  cmake==4.4.4 ninja==1.13.2 einops==0.8.2 lit==23.1.8 \
  pytest==8.4.2 PyYAML==6.0.3 numpy==1.26.4
```

**已有工具库**时，将下面两个变量指向已有目录，检查通过后转到第 4 节。Converter 使用 LLVM 安装目录，AS 还需要 Triton 静态库和生成的头文件。

```bash
export LLVM_SYSPATH="$WS/llvm-pinned"
export AS_LLVM="$WS/llvm-as"
test -f "$LLVM_SYSPATH/lib/cmake/mlir/MLIRConfig.cmake"
test -f "$AS_LLVM/lib/libTritonGPUIR.a"
test -d "$AS_LLVM/tools/triton/include"
test -x "$AS_LLVM/bin/mlir-src-sharder"
```

**首次搭建**时，按下列两步准备依赖。

### 3.1 Converter 的 LLVM 预编译包

包名与地址取自固定版本的 [OpenTileConverter/setup.py](https://github.com/xiaolv-667/OpenTilIR/blob/ab1595f954d5edcdd14159f12870248fb896b449/OpenTileConverter/setup.py)。也可通过团队制品库取得同一版本，指定解压后包含 `include/`、`lib/`、`bin/` 的目录。

```bash
rev=$(cut -c1-8 "$COMPILER/OpenTileConverter/cmake/llvm-hash.txt")
pkg="llvm-${rev}-ubuntu-x64"
curl -fL --retry 3 "https://oaitriton.blob.core.windows.net/public/llvm-builds/$pkg.tar.gz" \
  -o "$WS/$pkg.tar.gz"
tar -xzf "$WS/$pkg.tar.gz" -C "$WS"
export LLVM_SYSPATH="$WS/$pkg"
test -x "$LLVM_SYSPATH/bin/FileCheck"
```

### 3.2 AS 的 LLVM、MLIR 和 Triton

在构建 LLVM 前应用 [OpenTileAS 的补丁](https://github.com/xiaolv-667/OpenTilIR/tree/ab1595f954d5edcdd14159f12870248fb896b449/OpenTileAS/build-tools/patches)。聚合仓库中的 AS 位于子目录，以下命令显式定位两个依赖目录，跳过已应用的补丁。保留整个构建树作为 `AS_LLVM`，其中包含 `tools/triton/include`。

```bash
for d in triton llvm-project; do
  for patch in "$AS/build-tools/patches/$d/"*.patch; do
    if ! git -C "$AS/third_party/$d" apply --reverse --check "$patch" 2>/dev/null; then
      git -C "$AS/third_party/$d" apply "$patch"
    fi
  done
done
export AS_LLVM="$WS/llvm-as"
(
export PATH="/usr/lib/llvm-15/bin:$PATH"
cmake -G Ninja -S "$AS/third_party/llvm-project/llvm" -B "$AS_LLVM" \
  -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++ \
  -DCMAKE_BUILD_TYPE=Release -DLLVM_ENABLE_LLD=ON \
  -DLLVM_ENABLE_PROJECTS=mlir -DLLVM_EXTERNAL_PROJECTS=triton \
  -DLLVM_EXTERNAL_TRITON_SOURCE_DIR="$AS/third_party/triton" \
  -DLLVM_TARGETS_TO_BUILD=Native -DLLVM_ENABLE_ASSERTIONS=ON \
  -DLLVM_BUILD_EXAMPLES=OFF -DTRITON_BUILD_UT=OFF \
  -DTRITON_BUILD_PROTON=OFF -DTRITON_BUILD_PYTHON_MODULE=OFF
cmake --build "$AS_LLVM" --parallel 8
)
```

两套库均应在 `include/llvm/Support/VCSRevision.h` 中记录上表的 LLVM 提交。基线构建复用了已有的两套 LLVM 库。此处的源码构建路径已检查 CMake 配置和生成的 Ninja 目标，尚未从零完成整套 LLVM 编译。

## 4. 编译 OpenTileConverter 和 OpenTileAS

```bash
cd "$OT7/src"
bash build.sh
source "$OT7/venv/bin/activate"
export PATH="$OT7/build/as/bin:$PATH"
command -v opentileas tile-opt tile-translate ccec
TRITON_BACKENDS_IN_TREE=1 TRITON_BACKEND=opentile python - <<'PY'
from pathlib import Path
import triton, triton.backends.opentile
from triton._C import libtriton
opt = Path(libtriton.__file__).with_name("open-tile-ir-opt")
print(triton.__file__, triton.backends.opentile.__file__, opt, sep="\n")
assert opt.is_file()
PY
```

[build.sh](build.sh) 在 venv 中执行 `python -m pip install --no-deps --no-build-isolation --no-cache-dir -v .` 构建 `triton-opentile`，随后用 CMake 和 Ninja 构建 AS。脚本检查 LLVM 版本，并为部分已有 Triton 库与 Clang 15 之间的 `expandMatrixShapeWithBatch` 链接问题提供兼容处理。

- Python 打印的 `triton` 和 `triton.backends.opentile` 路径应来自项目 venv。检查后端时以实际导入路径为准。
- 构建日志位于 `$OT7/logs/rebuild-converter` 和 `$OT7/logs/rebuild-as`。只修改 Triton 算子时可直接重新运行第 5 或第 7 节。

## 5. 离线生成 IR 和目标文件

[offline.py](offline.py) 使用固定的 950PR 目标与代表性输入签名调用 `triton.compile`，关闭依赖设备信息的 AutoBlockify。该模式适合检查编译器支持和阅读中间产物。

```bash
cd "$OT7/src"
(
  export TRITON_BACKEND=opentile TRITON_BACKENDS_IN_TREE=1
  export TRITON_KERNEL_DUMP=1 TRITON_DEBUG=1 TORCH_DEVICE_BACKEND_AUTOLOAD=0
  export TRITON_CACHE_DIR="$OT7/offline-cache" TRITON_DUMP_DIR="$OT7/offline-dumps"
  unset TRITON_INTERPRET
  python offline.py 2>&1 | tee "$OT7/logs/offline.log"
)
```

预期输出 **12 条 `COMPILED` 和 `FAILED []`**，覆盖 10 个不同内核名。只编译某个内核时，将命令改为 `python offline.py _normalize`。这里使用表中的下划线内核名，运行时的 `verify.py` 使用算子短名。离线检查不执行 NPU 数值验证。

## 6. 准备正确性参考和边界测试

正式测试使用 [advanced_compiler_agent 的固定快照](https://github.com/theBei/advanced_compiler_agent/tree/aae89ee07c17d34669478d79d9fd5d53cebd5abb/TileOPs-ascend950)。以下命令只复制 `src` 和 `workloads`。将序列元数据中的 `tilelang.cdiv` 换成等价整数运算，并使用上游支持 FP8 输入保护检查的 `numerics.py`。修改仅发生在测试副本。

```bash
git clone --filter=blob:none --no-checkout --single-branch \
  --branch feat/op-GQADenseBwdOp \
  https://github.com/theBei/advanced_compiler_agent.git "$WS/agent"
git -C "$WS/agent" checkout aae89ee07c17d34669478d79d9fd5d53cebd5abb -- \
  TileOPs-ascend950/src TileOPs-ascend950/workloads
mkdir -p "$OT7/reference"
cp -R "$WS/agent/TileOPs-ascend950/"{src,workloads} "$OT7/reference/"

ref="$OT7/reference/workloads"
sed -i 's/^import tilelang$/def _cdiv(x, y): return (x + y - 1) \/\/ y/; s/tilelang.cdiv/_cdiv/g' \
  "$ref/sequence_metadata.py"
upstream=8cf40a874dc7a982cb3d26c6377413f9d78e812a
curl -fL --retry 3 \
  "https://raw.githubusercontent.com/xiaolv-667/advanced_compiler_agent/$upstream/TileOPs-ascend950/workloads/numerics.py" \
  -o "$ref/numerics.py"
test "$(git hash-object --no-filters "$ref/numerics.py")" = 441eecf66b9201419782bd607b7bdfd39c40be17
```

可先在 CPU 上运行 Triton 解释器，检查输入生成、计算逻辑和参考结果。命令作用域内关闭 NPU 自动加载。

```bash
cd "$OT7/src"
PYTHONPATH="$PWD:$OT7/reference/src:$OT7/reference" \
  TORCH_DEVICE_BACKEND_AUTOLOAD=0 TRITON_INTERPRET=1 \
  TRITON_BACKENDS_IN_TREE=1 TRITON_BACKEND=opentile python verify.py smoke
```

[check_minp.py](check_minp.py) 和 [edge.py](edge.py) 从以下固定版本读取原测试函数。下载后校验 Git blob ID。只运行 smoke 和 manifest 时可跳过这一段。

```bash
snap="$WS/opentile-pr-sources-20261221-files"
raw=https://raw.githubusercontent.com/theBei/advanced_compiler_agent
fetch_test() {
  local sha=$1 op=$2 file=$3 oid=$4
  local dst="$snap/$op/tests/$file"
  mkdir -p "$(dirname "$dst")"
  curl -fL --retry 3 "$raw/$sha/03-%E7%AE%97%E5%AD%90%E4%BA%A4%E4%BB%98/$op/tests/$file" -o "$dst"
  test "$(git hash-object --no-filters "$dst")" = "$oid"
}
fetch_test a6d8c5f0e5961fc7cd9b1b973c09d2e850f171df MinPMaskFwdOp \
  test_min_p_mask.py b5f152a223291cf9f8a26b323a8dc24cddb8119f
fetch_test ecdbe8fe167fcea841bbd9b7b0291ed94ea4484e MoEGroupedGemmFP8FwdOp \
  run.py 796cca4695123bbdc15fd656c64d913bd7fcbf89
fetch_test b5471c9609794dedc57cb40ddf29f247aa899f90 FP8LightningIndexerFwdOp \
  test_fp8_lightning_indexer.py a39c1c8d9b748823b67282cb137d371469f5fe25
fetch_test 1f31ae670ee95f539f0a34e459557ded38e621a6 NSACompressedVarlenFwdOp \
  test_nsa.py f31bdb1c42d5617b30f5d4af6e00e4a9986c4ac2
```

## 7. 在 950PR 上生成并验证算子

[run.sh](run.sh) 自动启用 OpenTile 后端、调试产物和独立缓存。脚本扫描物理卡 0–6，要求健康、利用率为零、无运行进程、HBM 占用低于 20000 MB，并取得共享设备锁。运行账户需能打开 `/run/lock/ascend-npu/device-<id>.lock`。选中的单卡映射为逻辑卡 0。可用 `export EXCLUDE_NPU="2 5"` 排除指定卡。找不到可用卡时返回 75。

```bash
cd "$OT7/src"
bash run.sh rms
bash run.sh verify.py smoke minp
bash run.sh verify.py smoke
```

RMSNorm 验证仓库自带的前向示例。随后七个 smoke 用例依次调用 [ops.py](ops.py) 中的类。预期后端为 `GPUTarget(backend='opentile_ascend', arch='Ascend950PR_9579', ...)`。首次调用会触发 JIT 编译，后续调用可命中缓存。

### Python 调用示例

```bash
cd "$OT7/src"
bash run.sh - <<'PY'
import torch
import torch_npu
from ops import MinPMaskFwdOp

torch.npu.set_device(0)  # run.sh 将选中的物理卡映射为逻辑卡 0
x = torch.randn((4, 513), device="npu", dtype=torch.float16)
p = torch.tensor([0., 0.1, 0.5, 1.], device="npu")
y = MinPMaskFwdOp()(x, p)
torch.npu.synchronize()
assert torch.equal(y[0], x[0])
print(y.shape, y.dtype)
PY
```

### 完整正确性回归

先执行上面的七算子 smoke，再依次运行以下命令。保留两组 manifest 的顺序和分组，[evidence.py](evidence.py) 通过对应的文件名读取结果。程序会写入同名结果文件，历史运行应单独归档。

```bash
cd "$OT7/src"
bash run.sh verify.py manifest minp ssd nsa gqa mla 2>&1 | tee ../logs/manifest-main.log
bash run.sh verify.py manifest moe index 2>&1 | tee ../logs/manifest-fp8.log
bash run.sh check_minp.py
bash run.sh -m pytest edge.py -q --tb=short --junitxml=../results/edge.xml
bash run.sh ssd_seeds.py
python evidence.py
```

| 检查项 | 基线结果 | 证据位置 |
|---|---:|---|
| 正式 manifest | 91/91 | `results/npu-manifest-*.json` |
| MinP 与补充回归 | 29 + 74 项通过 | `results/test_minp.xml`、`results/edge.xml` |
| SSD 多种子 | 6 个用例各 3 个种子 | 正式用例加 `results/ssd-extra.json` 的 12 次验证 |
| 七个类接口 | 7/7 | `results/npu-smoke-*.json` |

基线正式用例通过函数入口验证，类适配层另跑七个 smoke。当前 [verify.py](verify.py) 的 NPU 路径通过同名类调用这些函数。附加回归首次运行有两项测试接入失败，修复后相关 12 项复测通过。汇总按测试名去重，若存在较新的 `edge-recheck.xml`，以其中同名测试的复测结果为准。各组覆盖存在交叉，不累加为独立算子用例数。

## 8. 查看编译结果和排查错误

```bash
find "$OT7/dumps" -type f -name '_normalize.*' | sort
find "$OT7/dumps" -name '*.o' -printf '%f\n' | sort | uniq -c
```

以 MLA 和 NSA 共用的 `_normalize` 为例，依次查看 `_normalize.ttir.mlir`、`_normalize.opentile.mlir`、`_normalize.opentileir.mlir` 和 `_normalize.o`。运行时产物在 `$OT7/dumps/`，离线产物在 `$OT7/offline-dumps/`。Triton 可能把 `.npubin` 放在不同哈希目录。汇总脚本通过内容哈希核对 ELF 目标文件和 `.npubin`，生成 `results/summary.json` 和 `results/objects.json`。

| 现象 | 检查方法 |
|---|---|
| `unknown emulation: aicorelinux` | 用 `command -v ld.lld` 检查链接器。将 CANN 的 `bin` 放到系统 LLVM 之前，在新进程重试。 |
| `libruntime_common.so: undefined symbol` | 检查 `LD_LIBRARY_PATH` 中的 CANN `devlib`，重新执行第 1 节的环境设置。 |
| 导入了其他 Triton，或找不到 `open-tile-ir-opt` | 激活项目 venv，执行第 4 节的路径检查。检查是否有外部 `PYTHONPATH` 覆盖。 |
| 编译成功却没有 dump | 已有缓存可能跳过编译。用 `TRITON_ALWAYS_COMPILE=1 bash run.sh verify.py smoke mla` 仅重新生成目标算子。 |
| 缺少 `workloads` 或测试快照 | 对照第 1 节目录树，检查第 6 节的复制路径和文件哈希。 |

## 实现范围

- 本项目提供独立调用接口，不修改 TileOPs 的后端注册表。MLA 沿用 [C145](https://github.com/theBei/advanced_compiler_agent/commit/f343437f37bc9328c21e33ab6b9ba2ae8221dc94) 的输入输出契约，按批分片计算，未复刻尾波调度。
- E4M3FN 输入在 Triton 内解码为 FP16 后参与矩阵乘。Indexer 的 BF16 输入直接使用 BF16。MoE 只比较有效行。NSA 假定请求按 offsets 连续排列，`token_indices` 与该排列一致。GQA 计算保存完整分数矩阵，中间显存随序列长度平方增长。
- 正确性按原工作负载判定。核验不包含跨设备 GPU 对比、性能基准、锁频或 profiling。

## 源码分发

提交本目录的 `README.md`、`*.py`、`build.sh`、`run.sh`、`.gitattributes` 和 `.gitignore` 即可。编译器、LLVM、CANN、Python 环境、测试快照及产物均在目标机器准备。可在源码目录运行下列命令预览将加入版本控制的文件。

```bash
git add --dry-run -- README.md .gitignore .gitattributes *.py build.sh run.sh
```
