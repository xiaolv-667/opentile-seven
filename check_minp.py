"""Run the original PR tests with only the operator and data-provider imports adapted."""
from pathlib import Path
import sys
import torch
import torch_npu
import pytest
import triton
from workloads.device import set_run_device

torch.npu.set_device(0)
set_run_device("npu")
torch.manual_seed(1729)
target = triton.runtime.driver.active.get_current_target()
print(target)
assert target.backend == "opentile_ascend"
root = Path(__file__).resolve().parents[1]
source = root.parent / "opentile-pr-sources-20261221-files/MinPMaskFwdOp/tests/test_min_p_mask.py"
suite = source.read_text().replace("from tileops.sampling import MinPMaskFwdOp", "from minp import MinPMaskFwdOp")
suite = suite.replace("from min_p_delivery import gen_inputs", """
from workloads.sampling import MinPMaskWorkload
from workloads.workload_base import manifest_call

def gen_inputs(batch, vocab, dtype):
    return MinPMaskWorkload(manifest_call("MinPMaskFwdOp", {"T": str(dtype).split(".")[-1]}, B=batch, V=vocab)).gen_inputs()
""")
out = root / "results" / "test_minp.py"
out.write_text(suite)
status = pytest.main([str(out), "-q", "-s", "--tb=short", f"--junitxml={out.with_suffix('.xml')}", *sys.argv[1:]])
torch.npu.synchronize()
sys.exit(status)
