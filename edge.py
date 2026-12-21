"""Exercise delivery boundary conditions with the OpenTile callables."""
import sys
from pathlib import Path
import pytest
from verify import (torch, compare_outputs, mla, gqa, ssd, moe, indexer, nsa,
                    cases, MLADecodeWorkload, GQADenseBwdWorkload, SSDChunkStateFwdWorkload,
                    cpu)
from workloads.mamba import SSDChunkStateFwdFixture,ssd_chunk_state_fwd_ref
from workloads.device import run_device

ROOT = Path(__file__).resolve().parents[1]
DELIVERY = ROOT.parent / "opentile-pr-sources-20261221-files"
torch.manual_seed(1729)


def compare(w,fn,inputs):
    before = [i.clone() if i is not None else None for i in inputs]
    got = fn(*inputs)
    ref = w.ref_program(*inputs)
    check = compare_outputs(got,ref,w.verification(*inputs))
    assert check.checked_outputs == check.total_outputs and check.checked_outputs > 0
    for a,b in zip(before,inputs):
        if a is not None:
            assert torch.equal(a,b)
    return got


@pytest.mark.parametrize("dtype",[torch.float16,torch.bfloat16])
@pytest.mark.parametrize("shape",[
    (2,128,1,256,128,64),(2,96,1,256,512,64),(2,128,2,256,512,64),
    (2,128,1,127,128,0),(2,128,1,1,512,64),(2,128,1,63,512,64),
    (2,128,1,65,512,64),(2,128,1,129,512,64),(2,128,1,0,512,64)])
def test_mla_boundary(shape,dtype):
    w=MLADecodeWorkload(*shape,dtype)
    compare(w,mla,w.gen_inputs())


@pytest.mark.parametrize("dtype",[torch.float16,torch.bfloat16])
@pytest.mark.parametrize("shape",[(1,128,1,256,512,64),(16,128,1,256,512,64),
                                  (2,96,1,256,512,64),(2,128,2,65,128,64)])
def test_mla_strided(shape,dtype):
    w=MLADecodeWorkload(*shape,dtype)
    inputs=[]
    for x in w.gen_inputs():
        view=x.new_empty((*x.shape[:-1],x.size(-1)*2))[...,::2]
        view.copy_(x)
        inputs.append(view)
    compare(w,mla,inputs)


@pytest.mark.parametrize("d,dtype,causal,cap,left",[
    (64,torch.bfloat16,True,None,-1),(24,torch.float16,False,2.,11),
    (64,torch.bfloat16,True,None,32),(64,torch.float16,True,3.,-1)])
def test_gqa(d,dtype,causal,cap,left):
    w=GQADenseBwdWorkload(2,4,2,73,d,causal,dtype,left,-1,0.15,cap)
    inputs=w.gen_inputs()
    def fn(*args):
        return gqa(*args,causal,left,-1,0.15,cap)
    compare(w,fn,inputs)
    for grad in fn(*inputs[:-1],torch.full_like(inputs[-1],-torch.inf)):
        assert torch.count_nonzero(grad).item()==0


@SSDChunkStateFwdFixture
def test_ssd(batch,num_chunks,chunk_len,n_heads,d_head,d_state,n_groups,dtype,tune,has_seq_idx):
    w=SSDChunkStateFwdWorkload(batch,num_chunks,chunk_len,n_heads,d_head,d_state,n_groups,dtype,has_seq_idx)
    compare(w,ssd,w.gen_inputs())


def test_ssd_negative_end():
    w=SSDChunkStateFwdWorkload(1,2,64,4,64,32,1,torch.float16,True)
    args=w.gen_inputs()
    args[-1][:,:64]=-1
    result=compare(w,ssd,args)
    assert torch.count_nonzero(result[:,0]).item()==0
    assert result[:,1].abs().max().item()>0
    compare(w,ssd,(*args[:-1],None))


class MoEGroupedGemmFP8FwdOp:
    def __init__(self,layout=None,**kwargs):
        self.layout=layout
    def __call__(self,*args,**kwargs):
        return moe(*args,**kwargs)


def MaskedLayoutSpec(max_m):
    return {"max_m":max_m}


class FP8LightningIndexerFwdOp:
    def __init__(self,clean_logits):
        self.clean=clean_logits
    def __call__(self,*args):
        return indexer(*args,clean_logits=self.clean)


@pytest.mark.parametrize("m,counts,n,k",[
    (64,[64,0,1,99],128,128),(65,[65,0,64,1],256,256),
    (128,[128,-1000,1,0],256,512),(129,[0,1,64,65,129,200],256,512),
    (100,[100,0,100],256,512),(1152,[1100],256,128),(0,[0,0],128,128)])
def test_moe_boundary(m,counts,n,k):
    boundary_case(m,counts,n,k)


@pytest.mark.parametrize("name",["a","a_scale","b","b_scale","layout_metadata"])
@pytest.mark.parametrize("overlap",[False,True])
def test_moe_alias(name,overlap):
    alias_case(name,overlap)


def test_moe_e5m2():
    wrong_dtype()


def nsa_cases():
    from types import SimpleNamespace
    return [SimpleNamespace(id=label, workload=w,inputs=w.gen_inputs(),reference=w.ref_program)
            for label,w in cases("nsa","manifest")]


def seed(label):
    return 1729


def optimized(case):
    return lambda *a: nsa(*a,block_size=case.workload.bs,scale=case.workload.scale)


# Adapt imports only. Load named functions from the pinned, reviewed PR test snapshots.
def extract(path,selected):
    import ast
    source = path.read_text()
    if path.name == "run.py":
        # Use the manifest's masked layout value directly. Materializing the
        # TileLang class via arguments() imports unrelated accelerator kernels.
        source = source.replace("workload.call.arguments({})", "workload.call.params")
    module=ast.parse(source)
    module.body=[n for n in module.body if isinstance(n,ast.FunctionDef) and n.name in selected]
    assert {n.name for n in module.body} == set(selected)
    exec(compile(module,str(path),"exec"),globals())


import hashlib
from workloads.gemm import fp8_matmul_verification
from workloads.moe import MoEGroupedGemmFP8Workload
from workloads.workload_base import manifest_call
OP="MoEGroupedGemmFP8FwdOp"
SENTINEL,GUARD=-12288.0,4096
extract(DELIVERY/OP/"tests/run.py",["workload_for","compare_reference","guarded_output","boundary_case","alias_case","wrong_dtype"])
extract(DELIVERY/"FP8LightningIndexerFwdOp/tests/test_fp8_lightning_indexer.py",[
    "test_small_normal_weights_and_mutable_windows","test_fp8_input_preservation_check"])
extract(DELIVERY/"NSACompressedVarlenFwdOp/tests/test_nsa.py",[
    "test_manifest_outputs","test_unused_ragged_chunks_do_not_propagate_nan","test_runtime_boundaries_and_long_fallback"])
# In the NSA delivery suite, cases() takes no arguments.
original_cases=cases
def cases(*args):
    return original_cases(*args) if args else nsa_cases()
