"""Numerical tests only. Run via run.sh for NPU or TRITON_INTERPRET=1 for CPU."""
import os
import sys
import traceback
import json
import zlib
from pathlib import Path

import torch
import triton
from workloads.device import set_run_device
from workloads.numerics import compare_outputs
from workloads.workload_base import manifest_call
from workloads.mamba import SSDChunkStateFwdWorkload, SSDChunkStateFwdCall
from workloads.moe import MoEGroupedGemmFP8Workload
from workloads.attention.mla import MLADecodeWorkload, MLADecodeCall
from workloads.attention.nsa import NSACompressedFwdWorkload, NSACompressedFwdCall
from workloads.attention.gqa.dense_bwd import GQADenseBwdWorkload, GQADenseBwdCall
from workloads.attention.fp8_lightning_indexer import FP8LightningIndexerWorkload, FP8LightningIndexerCall
from workloads.sampling import MinPMaskWorkload
from tileops.manifest import load_adts,load_manifest,load_workloads
from tileops.manifest.plan import entry_plan
from tileops.manifest.workload import instantiate
from minp import min_p
from linear import ssd
from fp8 import moe,indexer
from attention import mla,nsa
from gqa import gqa

cpu = os.environ.get("TRITON_INTERPRET") == "1"
device = "cpu" if cpu else "npu"
if not cpu:
    assert os.environ.get("TILEOPS_PHYSICAL_DEVICE")
    import torch_npu
    torch.npu.set_device(0)
    target = triton.runtime.driver.active.get_current_target()
    print(target)
    assert target.backend == "opentile_ascend"
set_run_device(device)
ops = {
    "minp": ("MinPMaskFwdOp", MinPMaskWorkload, min_p),
    "ssd": ("SSDChunkStateFwdOp", SSDChunkStateFwdCall, ssd),
    "moe": ("MoEGroupedGemmFP8FwdOp", MoEGroupedGemmFP8Workload, moe),
    "index": ("FP8LightningIndexerFwdOp", FP8LightningIndexerCall, indexer),
    "mla": ("MLADecodeWithKVCacheFwdOp", MLADecodeCall, mla),
    "nsa": ("NSACompressedVarlenFwdOp", NSACompressedFwdCall, nsa),
    "gqa": ("GQADenseBwdOp", GQADenseBwdCall, gqa),
}


def smoke(name):
    half = torch.float16
    if name == "minp":
        return MinPMaskWorkload(manifest_call("MinPMaskFwdOp",{"T":"float16"},B=4,V=513))
    if name == "ssd":
        return SSDChunkStateFwdWorkload(1,2,64,4,64,32,1,half,True)
    if name == "mla":
        return MLADecodeWorkload(1,16,2,65,128,64,half)
    if name == "nsa":
        return NSACompressedFwdWorkload(2,128,4,32,32,2,32**-0.5,32,half,[63,65])
    if name == "gqa":
        return GQADenseBwdWorkload(1,4,2,73,24,False,half,11,-1,0.15,2.)
    if name == "moe":
        return MoEGroupedGemmFP8Workload(manifest_call(ops[name][0],
            layout={"masked":{"max_m":65}},E=2,N=128,K=256,T=65))
    return FP8LightningIndexerWorkload(1,4,10,64,137,2)


def check(name,w,seed):
    torch.manual_seed(seed)
    fn = ops[name][2]
    if type(w) is FP8LightningIndexerWorkload:
        q = torch.randn(1,4,10,64).to(torch.float8_e4m3fn).to(device)
        k = torch.randn(1,137,2,64).to(torch.float8_e4m3fn).to(device)
        sc = torch.rand(1,137,2,device=device)
        weights = torch.randn(4,10,device=device)
        l,r = [torch.tensor(seq,dtype=torch.int32,device=device) for seq in ([0,3,117,12],[137,3,131,2])]
        inputs = (q,k,weights,l,r,sc)
        expected = w.ref_program(q,k.float()*sc.unsqueeze(-1),weights,l,r)
    else:
        inputs = tuple(w.gen_inputs())
        if name == "moe":
            # Match the delivery test's CPU FP32 expert-wise reference.
            counts = inputs[-1].cpu().clamp(0, inputs[0].shape[1])
            expected = torch.zeros((*inputs[0].shape[:2], inputs[2].shape[1]),dtype=torch.bfloat16)
            for group,count in enumerate(counts.tolist()):
                if count:
                    single = [a[group:group+1].cpu() for a in inputs[:-1]]
                    expected[group:group+1] = w.ref_program(*single,counts[group:group+1])
        else:
            expected = w.ref_program(*inputs)
    kwargs = {}
    if name == "gqa":
        kwargs = {p:getattr(w,p) for p in ("is_causal","window_size_left","window_size_right","sm_scale","softcap")}
    elif name == "nsa":
        kwargs = {"block_size":w.bs,"scale":w.scale}
    elif name == "index":
        kwargs = {"clean_logits":w.clean_logits}
    snapshots = [a.clone() if isinstance(a,torch.Tensor) else None for a in inputs]
    if not cpu:
        import ops as public
        options = kwargs
        if name == "nsa":
            options = {"scale": w.scale, "bs": w.bs}
        elif name == "moe":
            options = {"layout": w.call.params["layout"]}
        op = getattr(public,ops[name][0])(**options)
        got = op(*inputs)
    else:
        got = fn(*inputs,**kwargs)
    if not cpu:
        torch.npu.synchronize()
    for a,b in zip(inputs,snapshots):
        if b is not None:
            assert torch.equal(a.contiguous().view(torch.uint8),b.contiguous().view(torch.uint8)), "input modified"
    if name == "moe":
        verdict = compare_outputs(got.cpu(),expected,w.verification(*inputs[:-1],counts))
    else:
        verdict = compare_outputs(got,expected,w.verification(*inputs))
    assert verdict.checked_outputs > 0 and verdict.checked_outputs == verdict.total_outputs, verdict
    if not cpu:
        torch.npu.synchronize()
    return dict(checked=verdict.checked_outputs,max_abs_err=verdict.max_abs_err)


def cases(name,mode):
    if mode == "smoke":
        yield "smoke",smoke(name)
        return
    op,cls,_ = ops[name]
    plan = entry_plan(op,load_manifest()[op],load_adts(),resolve=False)
    for row in load_workloads(op):
        for dt in row.get("dtype_cases",[{}]):
            yield row["label"]+str(dt),cls(instantiate(plan,row,dt))


if __name__ == "__main__":
    mode = sys.argv[1]
    assert mode in ("smoke","manifest")
    results = []
    output = Path(__file__).resolve().parents[1]/"results"
    output.mkdir(exist_ok=True)
    names = sys.argv[2:] or list(ops)
    path = output / f"{device}-{mode}-{'_'.join(names)}.json"
    for name in names:
        for label,w in cases(name,mode):
            seed = zlib.crc32((name+label).encode())
            row = dict(op=name,case=label,seed=seed,device=device,physical=os.getenv("TILEOPS_PHYSICAL_DEVICE"))
            try:
                row.update(check(name,w,seed))
                row["status"]="PASS"
            except Exception as e:
                traceback.print_exc()
                row.update(status="FAIL",reason=str(e)[:500])
            print(row["status"],name,label,flush=True)
            results.append(row)
            path.write_text(json.dumps(results,indent=2))
            if row["status"]=="FAIL" and mode=="manifest":
                break
    sys.exit(int(not results or any(r["status"]!="PASS" for r in results)))
