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
from workloads.sampling import MinPMaskWorkload, TopKMaskWorkload, TopPMaskWorkload, TopKTopPMaskWorkload
from workloads.elementwise import ElementwiseCall
from workloads.reduction import ReductionCall
from workloads.rope import RoPECall
from tileops.manifest import load_adts,load_manifest,load_workloads
from tileops.manifest.plan import entry_plan
from tileops.manifest.workload import instantiate
from minp import min_p
from linear import ssd
from fp8 import moe,indexer
from attention import mla,nsa
from gqa import gqa
from elementwise import add
from reduction import amax
from masks import top_k_mask,top_p_mask,top_k_top_p_mask
from rope import rope
from workloads.attention.merge_states import MergeAttentionStatesCall
from workloads.gemm import GemmWorkload
from workloads.mamba import CausalConv1dFwdCall, CausalConv1dUpdateFwdCall
from workloads.moe import FusedTopKWorkload, MoEPermuteAlignWorkload
from merge import merge_states
from gemm import gemm
from conv1d import causal_conv1d_fwd, causal_conv1d_update
from workloads.mamba import SSDChunkCumsumFwdCall, SSDChunkCouplingFwdCall, SSDStatePassingFwdCall, SSDDecodeFwdCall
from ssd_ops import chunk_cumsum, chunk_coupling, state_passing, ssd_recurrent
from router_ops import fused_topk, permute_align
import math
from workloads.mamba import SelectiveScanFwdCall, SSDChunkScanFwdCall, Mamba2FwdCall
from workloads.sequence_modeling.mhc import MHCPreWorkload, MHCPostWorkload
from workloads.sequence_modeling.engram import EngramDecodeWorkload, EngramGateConvFwdWorkload, EngramGateConvBwdWorkload
from engram import engram_gate_conv_fwd, engram_gate_conv_bwd
from workloads.moe import (SharedExpertMLPWorkload, MoEPrePermuteWorkload, MoEPostPermuteWorkload,
                           IndexedExpertMLPWorkload, MoEGroupedGemmWorkload, MoEExpertMLPWorkload,
                           FusedMoEWorkload, FusedMoESharedExpertWorkload, MoEExpertsWorkload)
from workloads.attention.gqa.dense import GQADenseWithLSECall, GQADensePrefillCall
from workloads.attention.gqa.paged import GQAPagedCall
from workloads.attention.gqa.varlen import GQAVarlenScaledCall
from workloads.sampling import ChainSpeculativeSamplingWorkload
from workloads.convolution import Conv2dWorkload
from workloads.fft import FFTWorkload
from workloads.device import run_device
from gqa_dense import gqa_dense_with_lse, gqa_dense_fwd
from workloads.attention.mha import MHADecodePagedCall
from workloads.attention.dsa import DSAPagedCall, DSADecodeCall
from dsa_ops import dsa_paged_fwd, dsa_decode_fwd
from workloads.attention.nsa import NSATopKCall, NSAFwdCall
from workloads.attention.topk_select import TopKSelectCall
from topk_select_ops import topk_select
from workloads.quantization.fp8_quant import FP8QuantWorkload
from workloads.norm import NormCall
from workloads.sampling import SamplingFromProbsWorkload
from rmsnorm import rms_norm
from sampling_ops import sampling_from_probs
from chunk_ops import gla_chunk_fwd, deltanet_chunk_fwd, deltanet_chunk_bwd, gla_chunk_bwd
from mhc import mhc_pre, mhc_post
from moe_extra import shared_expert_mlp, pre_permute, post_permute, indexed_expert_mlp
from moe_grouped import grouped_gemm, expert_mlp
from hadamard import hadamard_transform
from scan import selective_scan
from paged_mha import mha_decode_paged
from fp8_quant import fp8_quant
from engram import engram_decode
from workloads.attention.paged_cache_write import PagedKVCacheWriteCall
from workloads.attention.paged_cache_gather import PagedKVCacheGatherCall
from workloads.linear_attention.gla import GLADecodeCall, GLAChunkwiseCall
from workloads.linear_attention.deltanet import DeltaNetDecodeCall, DeltaNetChunkwiseCall
from workloads.linear_attention.kda import KDAFwdCall
from workloads.linear_attention.gdn import GDNFwdCall
from mla_bwd_ops import (MLADenseBwdWorkload, MLAVarlenBwdWorkload, mla_bwd_cases)
from gla_dn_ref import GLAFwdRefCall, DeltaNetFwdRefCall
from kda_ops import kda_fwd
from fused_moe import fused_moe, fused_moe_shared_expert, fused_moe_experts
from gqa_paged_varlen import gqa_paged_fwd, gqa_varlen_fwd
from chain_sampling import chain_speculative_sampling
from conv2d import conv2d_fwd
from fft_ops import fft_c2c
from gdn_ops import gdn_fwd
from mla_bwd_ops import mla_dense_bwd, mla_varlen_bwd
from gla_dn_ops import gla_fwd, deltanet_fwd
from kv_cache_ops import paged_kv_write, paged_kv_gather, mla_kv_write
from workloads.attention.mla_cache_write import MLAKVCacheWriteCall
from workloads.attention.mla import MLAPagedCall, MLAVarlenCall
from mla_paged import mla_paged_fwd
from mla_varlen import mla_varlen_fwd
from nsa_ops import nsa_topk, nsa_varlen
from ssd_scan import ssd_chunk_scan, mamba2_fwd
from recurrent_ops import glar_recurrent, deltanet_recurrent


def _cget(call, key, default=None):
    for d in (getattr(call, "indices", None), getattr(call, "params", None)):
        try:
            if d is not None and key in d:
                return d[key]
        except TypeError:
            pass
    return default


class _MHCPreCall(MHCPreWorkload):
    def __init__(self, call):
        q = _cget(call, "Q")
        n = int((math.isqrt(4 + 4 * q) - 2) // 2)
        super().__init__(_cget(call, "B"), n, _cget(call, "C") // n, torch.bfloat16,
                         alpha_pre=_cget(call, "alpha_pre"),
                         alpha_post=_cget(call, "alpha_post"),
                         alpha_res=_cget(call, "alpha_res"),
                         sinkhorn_repeat=_cget(call, "sinkhorn_repeat", 20),
                         sinkhorn_eps=_cget(call, "sinkhorn_eps", 0.02))

    def arguments(self):
        return {"alpha_pre": self.alpha_pre, "alpha_post": self.alpha_post,
                "alpha_res": self.alpha_res, "sinkhorn_repeat": self.sinkhorn_repeat,
                "sinkhorn_eps": self.sinkhorn_eps}


class _MHCPostCall(MHCPostWorkload):
    def __init__(self, call):
        super().__init__(_cget(call, "B"), _cget(call, "n"), _cget(call, "c_x"), torch.bfloat16)

    def arguments(self):
        return {}


class _HadamardCall:
    def __init__(self, call):
        bs = _cget(call, "B")
        self.batch_shape = tuple(bs) if isinstance(bs, (list, tuple)) else (bs,)
        self.n = _cget(call, "n")
        self.dtype = getattr(torch, _cget(call, "T"))
        self.base_order = _cget(call, "base_order", 1)

    def gen_inputs(self):
        from workloads.device import run_device
        x = torch.randn(*self.batch_shape, self.n, device=run_device(), dtype=self.dtype)
        return (x,)

    def ref_program(self, x):
        from hadamard import _BASES
        base, m = self.base_order, self.n // self.base_order
        v = x.float().reshape(-1, base, m)
        h = 1
        while h < m:
            pairs = v.reshape(-1, base, m // (2 * h), 2, h)
            a, b = pairs[..., 0, :], pairs[..., 1, :]
            v = torch.stack([a + b, a - b], dim=-2).reshape(-1, base, m)
            h *= 2
        if base > 1:
            rows = _BASES[base]
            bm = torch.tensor(
                [[1.0 if s == "+" else -1.0 for s in row] for row in rows], device=v.device)
            v = torch.einsum("rak,ac->rck", v, bm)
        return (v / math.sqrt(self.n)).reshape(x.shape).to(x.dtype)

    def verification(self, *inputs):
        from workloads.numerics import Exact
        return Exact()

    def arguments(self):
        return {"base_order": self.base_order}


class _FP8Call(FP8QuantWorkload):
    def __init__(self, call):
        w = FP8QuantWorkload.from_call(call)
        super().__init__(w.batch, w.seq_len_kv, w.kv_group, w.index_dim, w.in_dtype)

    def arguments(self):
        return {}


class _EngramDecodeCall(EngramDecodeWorkload):
    def __init__(self, call):
        super().__init__(
            _cget(call, "batch"), _cget(call, "d_mem"), _cget(call, "d"),
            _cget(call, "max_conv_len"), _cget(call, "conv_kernel_size"),
            _cget(call, "dilation"), getattr(torch, _cget(call, "T")),
            eps=_cget(call, "eps", 1e-6), conv_len=_cget(call, "L"))

    def arguments(self):
        return {"batch": self.batch, "d_mem": self.d_mem, "d": self.d,
                "max_conv_len": self.max_conv_len,
                "conv_kernel_size": self.conv_kernel_size,
                "dilation": self.dilation, "eps": self.eps}


class _EngramGateCall(EngramGateConvFwdWorkload):
    def __init__(self, call):
        super().__init__(_cget(call, "M"), _cget(call, "seq_len"), _cget(call, "d"),
                         getattr(torch, _cget(call, "T")), eps=_cget(call, "eps", 1e-6))

    def arguments(self):
        return {"M": self.M, "seq_len": self.seq_len, "d": self.d, "eps": self.eps}


class _EngramGateBwdCall(EngramGateConvBwdWorkload):
    def __init__(self, call):
        super().__init__(_cget(call, "M"), _cget(call, "seq_len"), _cget(call, "d"),
                         getattr(torch, _cget(call, "T")), eps=_cget(call, "eps", 1e-6))

    def arguments(self):
        return {"M": self.M, "seq_len": self.seq_len, "d": self.d, "eps": self.eps}


class _GemmCall(GemmWorkload):
    def __init__(self, call):
        w = GemmWorkload.from_call(call)
        super().__init__(w.m, w.n, w.k, w.dtype, w.trans_a, w.trans_b)
        self.call = call

    def arguments(self):
        return {"trans_a": self.trans_a, "trans_b": self.trans_b}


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
class FFTManifestWorkload(FFTWorkload):
    def __init__(self, call):
        idx = call.indices
        super().__init__(idx["n"], getattr(torch, idx["T"]), tuple(idx["B"]))

    def gen_inputs(self):
        x = torch.randn(*self.batch_shape, self.n, dtype=self.dtype)
        return (x.to(run_device()),)


ops = {
    "minp": ("MinPMaskFwdOp", MinPMaskWorkload, min_p),
    "ssd": ("SSDChunkStateFwdOp", SSDChunkStateFwdCall, ssd),
    "moe": ("MoEGroupedGemmFP8FwdOp", MoEGroupedGemmFP8Workload, moe),
    "index": ("FP8LightningIndexerFwdOp", FP8LightningIndexerCall, indexer),
    "mla": ("MLADecodeWithKVCacheFwdOp", MLADecodeCall, mla),
    "nsa": ("NSACompressedVarlenFwdOp", NSACompressedFwdCall, nsa),
    "gqa": ("GQADenseBwdOp", GQADenseBwdCall, gqa),
    "add": ("AddFwdOp", ElementwiseCall, add),
    "amax": ("AmaxFwdOp", ReductionCall, amax),
    "topk": ("TopKMaskFwdOp", TopKMaskWorkload, top_k_mask),
    "topp": ("TopPMaskFwdOp", TopPMaskWorkload, top_p_mask),
    "topktopp": ("TopKTopPMaskFwdOp", TopKTopPMaskWorkload, top_k_top_p_mask),
    "rope": ("RoPEFwdOp", RoPECall, rope),
    "merge": ("MergeAttentionStatesFwdOp", MergeAttentionStatesCall, merge_states),
    "gemm": ("GemmFwdOp", _GemmCall, gemm),
    "conv1d": ("CausalConv1dFwdOp", CausalConv1dFwdCall, causal_conv1d_fwd),
    "convup": ("CausalConv1dUpdateFwdOp", CausalConv1dUpdateFwdCall, causal_conv1d_update),
    "ssd_cumsum": ("SSDChunkCumsumFwdOp", SSDChunkCumsumFwdCall, chunk_cumsum),
    "ssd_coupling": ("SSDChunkCouplingFwdOp", SSDChunkCouplingFwdCall, chunk_coupling),
    "ssd_statepass": ("SSDStatePassingFwdOp", SSDStatePassingFwdCall, state_passing),
    "ssd_recurrent": ("SSDRecurrentFwdOp", SSDDecodeFwdCall, ssd_recurrent),
    "fused_topk": ("FusedTopKFwdOp", FusedTopKWorkload, fused_topk),
    "moe_align": ("MoEPermuteAlignFwdOp", MoEPermuteAlignWorkload, permute_align),
    "mhc_post": ("MHCPostFwdOp", _MHCPostCall, mhc_post),
    "mhc_pre": ("MHCPreFwdOp", _MHCPreCall, mhc_pre),
    "shared_mlp": ("SharedExpertMLPFwdOp", SharedExpertMLPWorkload, shared_expert_mlp),
    "pre_permute": ("MoEPrePermuteFwdOp", MoEPrePermuteWorkload, pre_permute),
    "post_permute": ("MoEPostPermuteFwdOp", MoEPostPermuteWorkload, post_permute),
    "hadamard": ("HadamardTransformFwdOp", _HadamardCall, hadamard_transform),
    "scan": ("SelectiveScanFwdOp", SelectiveScanFwdCall, selective_scan),
    "mha_paged": ("MHADecodePagedWithKVCacheFwdOp", MHADecodePagedCall, mha_decode_paged),
    "fp8_quant": ("FP8QuantFwdOp", _FP8Call, fp8_quant),
    "engram": ("EngramDecodeFwdOp", _EngramDecodeCall, engram_decode),
    "paged_write": ("PagedKVCacheWriteFwdOp", PagedKVCacheWriteCall, paged_kv_write),
    "paged_gather": ("PagedKVCacheGatherFwdOp", PagedKVCacheGatherCall, paged_kv_gather),
    "gla_rec": ("GLARecurrentFwdOp", GLADecodeCall, glar_recurrent),
    "dn_rec": ("DeltaNetRecurrentFwdOp", DeltaNetDecodeCall, deltanet_recurrent),
    "mla_write": ("MLAKVCacheWriteFwdOp", MLAKVCacheWriteCall, mla_kv_write),
    "engram_gf": ("EngramGateConvFwdOp", _EngramGateCall, engram_gate_conv_fwd),
    "rmsnorm": ("RMSNormFwdOp", NormCall, rms_norm),
    "sample_pred": ("SamplingFromProbsFwdOp", SamplingFromProbsWorkload, sampling_from_probs),
    "engram_gb": ("EngramGateConvBwdOp", _EngramGateBwdCall, engram_gate_conv_bwd),
    "indexed_mlp": ("IndexedExpertMLPFwdOp", IndexedExpertMLPWorkload, indexed_expert_mlp),
    "gla_chunk": ("GLAChunkFwdOp", GLAChunkwiseCall, gla_chunk_fwd),
    "dn_chunk": ("DeltaNetChunkFwdOp", DeltaNetChunkwiseCall, deltanet_chunk_fwd),
    "gqa_lse": ("GQADenseWithLSEFwdOp", GQADenseWithLSECall, gqa_dense_with_lse),
    "mla_paged": ("MLAPagedFwdOp", MLAPagedCall, mla_paged_fwd),
    "ssd_scan": ("SSDChunkScanFwdOp", SSDChunkScanFwdCall, ssd_chunk_scan),
    "mamba2": ("Mamba2FwdOp", Mamba2FwdCall, mamba2_fwd),
    "gqa_fwd": ("GQADenseFwdOp", GQADensePrefillCall, gqa_dense_fwd),
    "nsa_topk": ("NSATopKVarlenFwdOp", NSATopKCall, nsa_topk),
    "nsa_varlen": ("NSAVarlenFwdOp", NSAFwdCall, nsa_varlen),
    "dn_chunk_bwd": ("DeltaNetChunkBwdOp", DeltaNetChunkwiseCall, deltanet_chunk_bwd),
    "gla_chunk_bwd": ("GLAChunkBwdOp", GLAChunkwiseCall, gla_chunk_bwd),
    "dsa_paged": ("DSAPagedFwdOp", DSAPagedCall, dsa_paged_fwd),
    "grouped_gemm": ("MoEGroupedGemmFwdOp", MoEGroupedGemmWorkload, grouped_gemm),
    "expert_mlp": ("MoEExpertMLPFwdOp", MoEExpertMLPWorkload, expert_mlp),
    "mla_varlen": ("MLAVarlenFwdOp", MLAVarlenCall, mla_varlen_fwd),
    "topk_select": ("TopKSelectFwdOp", TopKSelectCall, topk_select),
    "dsa_decode": ("DSADecodeWithKVCacheFwdOp", DSADecodeCall, dsa_decode_fwd),
    "kda": ("KDAFwdOp", KDAFwdCall, kda_fwd),
    "fused_moe": ("FusedMoEFwdOp", FusedMoEWorkload, fused_moe),
    "fused_shared": ("FusedMoESharedExpertFwdOp", FusedMoESharedExpertWorkload, fused_moe_shared_expert),
    "fused_experts": ("FusedMoEExpertsFwdOp", MoEExpertsWorkload, fused_moe_experts),
    "gqa_paged": ("GQAPagedFwdOp", GQAPagedCall, gqa_paged_fwd),
    "gqa_varlen": ("GQAVarlenFwdOp", GQAVarlenScaledCall, gqa_varlen_fwd),
    "chain_spec": ("ChainSpeculativeSamplingFwdOp", ChainSpeculativeSamplingWorkload, chain_speculative_sampling),
    "conv2d": ("Conv2dFwdOp", Conv2dWorkload.from_call, conv2d_fwd),
    "fft": ("FFTC2CFwdOp", FFTManifestWorkload, fft_c2c),
    "gdn": ("GDNFwdOp", GDNFwdCall, gdn_fwd),
    "mla_dense_bwd": ("MLADenseBwdOp", MLADenseBwdWorkload, mla_dense_bwd),
    "mla_varlen_bwd": ("MLAVarlenBwdOp", MLAVarlenBwdWorkload, mla_varlen_bwd),
    "gla_fwd": ("GLAFwdOp", GLAFwdRefCall, gla_fwd),
    "dn_fwd": ("DeltaNetFwdOp", DeltaNetFwdRefCall, deltanet_fwd),
}
NEW = {"add", "amax", "topk", "topp", "topktopp", "rope", "merge", "gemm", "conv1d", "convup",
       "ssd_cumsum", "ssd_coupling", "ssd_statepass", "ssd_recurrent", "fused_topk", "moe_align",
       "mhc_post", "mhc_pre", "shared_mlp", "pre_permute", "post_permute", "hadamard", "scan",
       "mha_paged", "fp8_quant", "engram", "paged_write", "paged_gather", "gla_rec", "dn_rec",
       "mla_write", "engram_gf", "rmsnorm", "sample_pred", "engram_gb", "indexed_mlp",
       "gla_chunk", "dn_chunk", "gqa_lse", "mla_paged", "ssd_scan", "mamba2",
       "gqa_fwd", "nsa_topk", "nsa_varlen", "dn_chunk_bwd", "gla_chunk_bwd", "dsa_paged",
       "grouped_gemm", "expert_mlp", "mla_varlen", "topk_select", "dsa_decode", "kda",
       "fused_moe", "fused_shared", "fused_experts", "gqa_paged", "gqa_varlen",
       "chain_spec", "conv2d", "gdn", "mla_dense_bwd", "mla_varlen_bwd",
       "gla_fwd", "dn_fwd"}
MUTATED = {"conv1d": (2,), "convup": (2,), "ssd_recurrent": (5,),
           "paged_write": (2, 3), "paged_gather": (0,), "mla_write": (2,),
           "indexed_mlp": (0,)}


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
    if name == "add":
        return ElementwiseCall(manifest_call("AddFwdOp",{"T":"float16"},A=[4,8],B=[8],alpha=1))
    if name == "amax":
        return ReductionCall(manifest_call("AmaxFwdOp",{"T":"float16"},S=[4,8],dim=-1))
    if name == "topk":
        return TopKMaskWorkload(manifest_call("TopKMaskFwdOp",{"T":"float16"},V=32,k_list=[1,3,40]))
    if name == "topp":
        return TopPMaskWorkload(manifest_call("TopPMaskFwdOp",{"T":"float16"},B=2,V=32))
    if name == "topktopp":
        return TopKTopPMaskWorkload(manifest_call("TopKTopPMaskFwdOp",{"T":"float16"},V=32,k_list=[3,40]))
    if name == "rope":
        return RoPECall(manifest_call("RoPEFwdOp",{"T":"float16"},rope_layout="neox",input_layout="1d",S=8,D=8,base=10000.0))
    if name == "merge":
        return MergeAttentionStatesCall(manifest_call("MergeAttentionStatesFwdOp",{"T":"float16"},T_q=4,H=2,D=8))
    if name == "gemm":
        return _GemmCall(manifest_call("GemmFwdOp",{"T":"float16"},M=16,N=32,K=32,trans_a=False,trans_b=True))
    if name == "conv1d":
        return CausalConv1dFwdCall(manifest_call("CausalConv1dFwdOp",{"T":"float16"},D=8,W=3,Tt=8,seq_lens=[5,3],some=["bias","has_initial_state"]))
    if name == "convup":
        return CausalConv1dUpdateFwdCall(manifest_call("CausalConv1dUpdateFwdOp",{"T":"bfloat16"},B=2,D=16,W=4,some=["bias"]))
    if name == "ssd_cumsum":
        return SSDChunkCumsumFwdCall(manifest_call("SSDChunkCumsumFwdOp",{},B=1,S=128,H=4,chunk_len=64,out_dtype="float16",dt_softplus=True,some=["dt_bias"]))
    if name == "ssd_coupling":
        return SSDChunkCouplingFwdCall(manifest_call("SSDChunkCouplingFwdOp",{"T":"float16"},B=1,S=128,G=1,N=16,chunk_len=64))
    if name == "ssd_statepass":
        return SSDStatePassingFwdCall(manifest_call("SSDStatePassingFwdOp",{"T":"float16"},B=1,NC=2,H=4,N=16,some=["initial_states"]))
    if name == "ssd_recurrent":
        return SSDDecodeFwdCall(manifest_call("SSDRecurrentFwdOp",{"T":"float16"},B=1,H=4,P=8,G=1,N=16))
    if name == "fused_topk":
        return FusedTopKWorkload(manifest_call("FusedTopKFwdOp",{"G":"float16"},T=4,E=32,top_k=4,scoring_func="softmax",renormalize=True))
    if name == "moe_align":
        return MoEPermuteAlignWorkload(manifest_call("MoEPermuteAlignFwdOp",{},T=4,K=2,num_experts=8,block_size=4))
    if name == "mhc_post":
        return _MHCPostCall(manifest_call("MHCPostFwdOp",{},B=1,n=4,c_x=16))
    if name == "mhc_pre":
        return _MHCPreCall(manifest_call("MHCPreFwdOp",{},B=1,C=16,Q=8,alpha_pre=1.0,alpha_post=1.0,alpha_res=1.0,sinkhorn_repeat=1))
    if name == "shared_mlp":
        return SharedExpertMLPWorkload(manifest_call("SharedExpertMLPFwdOp",{"D":"float16"},T=4,H=8,S=4))
    if name == "pre_permute":
        return MoEPrePermuteWorkload(manifest_call("MoEPrePermuteFwdOp",{"D":"float16"},T=4,H=8,K=2,num_local_experts=4,layout={"contiguous":{"packing":"tight","metadata_kind":"physical_psum","alignment":1}}))
    if name == "post_permute":
        return MoEPostPermuteWorkload(manifest_call("MoEPostPermuteFwdOp",{"D":"float16"},T=4,K=2,P=8,H=8,layout={"contiguous":{"packing":"tight","metadata_kind":"physical_psum","alignment":1}}))
    if name == "hadamard":
        return _HadamardCall(manifest_call("HadamardTransformFwdOp",{"T":"float16"},B=[4],n=8,base_order=1))
    if name == "scan":
        return SelectiveScanFwdCall(manifest_call("SelectiveScanFwdOp",{"T":"float16"},B=1,S=6,D=4,N=4,G=1,some=["D_in","z","delta_bias"]))
    if name == "mha_paged":
        return MHADecodePagedCall(manifest_call("MHADecodePagedWithKVCacheFwdOp",{"T":"float16"},S_q=1,H=2,D=8,N_kv=32,W=2,kv_lens=[32],page_size=16))
    if name == "fp8_quant":
        return _FP8Call(manifest_call("FP8QuantFwdOp",{"T":"float16"},batch=1,seq_len_kv=4,kv_group=1,index_dim=8))
    if name == "engram":
        return _EngramDecodeCall(manifest_call("EngramDecodeFwdOp",{"T":"float16"},batch=1,d_mem=8,d=8,max_conv_len=4,conv_kernel_size=4,dilation=1,L=4))
    if name == "paged_write":
        return PagedKVCacheWriteCall(manifest_call("PagedKVCacheWriteFwdOp",{"T":"float16","KV":"float16"},N=8,H_kv=2,D=8,NP=4,PS=4))
    if name == "paged_gather":
        return PagedKVCacheGatherCall(manifest_call("PagedKVCacheGatherFwdOp",{"KV":"float16"},T_q=8,NP=2,PS=4,W=2,E=[4],seq_lens=[5,3]))
    if name == "gla_rec":
        return GLADecodeCall(manifest_call("GLARecurrentFwdOp",{"T":"bfloat16"},B=1,H=4,DK=16,DV=16,scale=0.25))
    if name == "dn_rec":
        return DeltaNetDecodeCall(manifest_call("DeltaNetRecurrentFwdOp",{"T":"float16"},B=1,H=4,DK=16,DV=16))
    if name == "mla_write":
        return MLAKVCacheWriteCall(manifest_call("MLAKVCacheWriteFwdOp",{"T":"float16","KV":"float16"},N=8,DC=16,PE=8,NP=4,PS=4))
    if name == "engram_gf":
        return _EngramGateCall(manifest_call("EngramGateConvFwdOp",{"T":"float16"},M=1,seq_len=4,d=8,eps=1e-6))
    if name == "rmsnorm":
        return NormCall(manifest_call("RMSNormFwdOp",{"T":"float16"},B=[2],normalized_shape=[8],eps=1e-6,some=["weight"]))
    if name == "sample_pred":
        return SamplingFromProbsWorkload(manifest_call("SamplingFromProbsFwdOp",{},B=4,V=32))
    if name == "engram_gb":
        return _EngramGateBwdCall(manifest_call("EngramGateConvBwdOp",{"T":"float16"},M=1,seq_len=4,d=8,eps=1e-6))
    if name == "indexed_mlp":
        return IndexedExpertMLPWorkload(manifest_call("IndexedExpertMLPFwdOp",{"D":"float16"},T=4,H=8,F=4,E=4,K=2))
    if name == "gla_chunk":
        return GLAChunkwiseCall(manifest_call("GLAChunkFwdOp",{"T":"float16"},B=1,S=64,H=2,DK=16,DV=16,chunk_size=16,scale=0.25))
    if name == "dn_chunk":
        return DeltaNetChunkwiseCall(manifest_call("DeltaNetChunkFwdOp",{"T":"float16"},B=1,H=2,L=64,DK=16,DV=16,chunk_size=16))
    if name == "gqa_lse":
        return GQADenseWithLSECall(manifest_call("GQADenseWithLSEFwdOp",{"T":"float16"},B=1,S_q=16,S_kv=16,H=2,H_kv=1,D=8,is_causal=True))
    if name == "mla_paged":
        return MLAPagedCall(manifest_call("MLAPagedFwdOp",{"T":"bfloat16","KV":"bfloat16"},S_q=1,H=2,DK=16,NP=4,PS=4,W=2,kv_lora_rank=8,cache_lens=[4]))
    if name == "ssd_scan":
        return SSDChunkScanFwdCall(manifest_call("SSDChunkScanFwdOp",{"T":"float16"},B=1,NC=2,Q=32,H=2,P=32,G=1,N=32))
    if name == "mamba2":
        return Mamba2FwdCall(manifest_call("Mamba2FwdOp",{"T":"bfloat16"},Bsz=1,S=64,H=2,P=8,G=1,N=8,chunk_size=32,dt_softplus=True))
    if name == "gqa_fwd":
        return GQADensePrefillCall(manifest_call("GQADenseFwdOp",{"T":"float16"},B=1,S_q=16,S_kv=32,H=2,H_kv=1,D=16))
    if name == "nsa_topk":
        return NSATopKCall(manifest_call("NSATopKVarlenFwdOp",{"T":"float16"},H=32,H_kv=2,D=16,C=4,scale=0.25,selected_block_num=4,bs=16,seq_lens=[32,32]))
    if name == "nsa_varlen":
        return NSAFwdCall(manifest_call("NSAVarlenFwdOp",{"T":"float16"},H=16,H_kv=1,D=16,SEL=2,is_causal=True,scale=0.25,block_size=8,seq_lens=[24,24]))
    if name == "dn_chunk_bwd":
        return DeltaNetChunkwiseCall(manifest_call("DeltaNetChunkBwdOp",{"T":"float16"},B=1,H=2,L=64,DK=16,DV=16,chunk_size=16))
    if name == "gla_chunk_bwd":
        return GLAChunkwiseCall(manifest_call("GLAChunkBwdOp",{"T":"float16"},B=1,S=64,H=2,DK=16,DV=16,chunk_size=16,scale=0.25,has_initial_state=False))
    if name == "dsa_paged":
        return DSAPagedCall(manifest_call("DSAPagedFwdOp",{},S_q=1,H=2,K=8,NP=4,PS=4,W=2,cache_lens=[8]))
    if name == "grouped_gemm":
        return MoEGroupedGemmWorkload(manifest_call("MoEGroupedGemmFwdOp",{"D":"float16"},P=16,K=8,E=4,N=8,layout={"contiguous":{"packing":"tight","metadata_kind":"physical_psum","alignment":1}}))
    if name == "expert_mlp":
        return MoEExpertMLPWorkload(manifest_call("MoEExpertMLPFwdOp",{"D":"float16"},P=16,H=8,F=4,E=4,layout={"contiguous":{"packing":"tight","metadata_kind":"physical_psum","alignment":1}}))
    if name == "mla_varlen":
        return MLAVarlenCall(manifest_call("MLAVarlenFwdOp",{"T":"float16"},T_q=64,H=2,DN=8,PE=4,DV=8,seq_lens=[32,32]))
    if name == "topk_select":
        return TopKSelectCall(manifest_call("TopKSelectFwdOp",{},B=1,S=4,S_kv=16,G=1,topk=4))
    if name == "dsa_decode":
        return DSADecodeCall(manifest_call("DSADecodeWithKVCacheFwdOp",{"T":"float16"},B=1,S=8,S_kv=16,H=4,H_kv=1,D=8,K=4,dim_tail=0,stride_kv=1,q_start_index_s=8))
    if name == "kda":
        return KDAFwdCall(manifest_call("KDAFwdOp",{"T":"bfloat16"},B=1,S=32,H=2,HV=2,K=8,V=8,use_qk_l2norm_in_kernel=True))
    if name == "fused_moe":
        return FusedMoEWorkload(manifest_call("FusedMoEFwdOp",{"D":"float16"},T=4,E=4,H=8,F=4,top_k=2,scoring_func="softmax",renormalize=True,activation="silu_and_mul"))
    if name == "fused_shared":
        return FusedMoESharedExpertWorkload(manifest_call("FusedMoESharedExpertFwdOp",{"D":"float16"},T=4,E=4,H=8,F=4,S=8,top_k=2,scoring_func="softmax",renormalize=True,tp_size=1,tp_rank=0,some=["shared_w_gate_up"]))
    if name == "fused_experts":
        return MoEExpertsWorkload(manifest_call("FusedMoEExpertsFwdOp",{"D":"float16"},T=4,E=4,K=2,H=8,F=4,routed_scaling_factor=1.0,activation="silu_and_mul"))
    if name == "gqa_paged":
        return GQAPagedCall(manifest_call("GQAPagedFwdOp",{"T":"float16","KV":"float16"},T_q=32,NP=16,PS=4,W=4,H=4,H_kv=2,D=8,q_lens=[8,8,8,8],cache_lens=[16,16,16,16]))
    if name == "gqa_varlen":
        return GQAVarlenScaledCall(manifest_call("GQAVarlenFwdOp",{"T":"float16"},T_q=16,T_kv=16,H=4,H_kv=2,D=8,q_lens=[8,8],kv_lens=[8,8],is_causal=True))
    if name == "chain_spec":
        return ChainSpeculativeSamplingWorkload(manifest_call("ChainSpeculativeSamplingFwdOp",{},B=4,N=2,V=16))
    if name == "conv2d":
        return Conv2dWorkload.from_call(manifest_call("Conv2dFwdOp",{"T":"float16"},N=1,C_in=4,H=8,W=8,C_out=4,kH=3,kW=3,stride=[1,1],padding=[1,1],dilation=[1,1],groups=1))
    if name == "fft":
        return FFTManifestWorkload(manifest_call("FFTC2CFwdOp",{"T":"complex64"},n=64,B=[2]))
    if name == "gdn":
        return GDNFwdCall(manifest_call("GDNFwdOp",{"T":"bfloat16"},B=1,S=32,H=2,HV=2,K=8,V=8,use_qk_l2norm_in_kernel=True))
    if name == "mla_dense_bwd":
        return MLADenseBwdWorkload(batch=1, seqlen_q=32, seqlen_kv=32, heads=2, dim_qk=16, dim_v=8, dtype=torch.float16, is_causal=True)
    if name == "mla_varlen_bwd":
        return MLAVarlenBwdWorkload(q_lens=[16, 16], kv_lens=[16, 16], heads=2, dim_qk=16, dim_v=8, dtype=torch.float16, is_causal=True)
    if name == "gla_fwd":
        return GLAFwdRefCall(manifest_call("GLAFwdOp",{"T":"bfloat16"},B=1,S=32,H=2,K=8,V=8))
    if name == "dn_fwd":
        return DeltaNetFwdRefCall(manifest_call("DeltaNetFwdOp",{"T":"bfloat16"},B=1,S=32,H=2,K=8,V=8,use_qk_l2norm_in_kernel=False))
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
        elif name in ("mla_write", "mla_paged", "kda") or (
                name in ("paged_write", "paged_gather", "gqa_paged") and any(
                isinstance(a, torch.Tensor) and a.dtype == torch.float8_e4m3fn for a in inputs)) or (
                name == "fft") or (
                name == "gdn" and inputs[0].shape[1] > 1):
            ref_inputs = [a.cpu() if isinstance(a, torch.Tensor) else a for a in inputs]
            expected = w.ref_program(*ref_inputs)
        elif name in MUTATED:
            ref_inputs = [a.clone() if isinstance(a, torch.Tensor) else a for a in inputs]
            expected = w.ref_program(*ref_inputs)
        else:
            expected = w.ref_program(*inputs)
    if not cpu:
        torch.npu.synchronize()
    kwargs = {}
    if name == "gqa":
        kwargs = {p:getattr(w,p) for p in ("is_causal","window_size_left","window_size_right","sm_scale","softcap")}
    elif name == "nsa":
        kwargs = {"block_size":w.bs,"scale":w.scale}
    elif name == "index":
        kwargs = {"clean_logits":w.clean_logits}
    elif name == "conv2d":
        kwargs = {"stride": w.stride, "padding": w.padding, "dilation": w.dilation,
                  "groups": w.groups}
    elif name == "topk_select":
        kwargs = {"topk": _cget(w.call, "topk")}
    elif name in ("grouped_gemm", "expert_mlp"):
        kwargs = {"layout": _cget(w.call, "layout"),
                  "activation": _cget(w.call, "activation",
                                      None if name == "grouped_gemm" else "silu_and_mul")}
        if name == "grouped_gemm":
            kwargs["out_dtype"] = _cget(w.call, "out_dtype")
    elif name == "pre_permute":
        kwargs = {"num_local_experts": _cget(w.call, "num_local_experts"),
                  "layout": _cget(w.call, "layout")}
    elif name == "post_permute":
        kwargs = {"layout": _cget(w.call, "layout"),
                  "epilogue": _cget(w.call, "epilogue"),
                  "out_dtype": _cget(w.call, "out_dtype")}
    elif name in NEW:
        kwargs = w.arguments()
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
    for i,(a,b) in enumerate(zip(inputs,snapshots)):
        if b is not None and not (name in MUTATED and i in MUTATED[name]):
            assert torch.equal(a.contiguous().view(torch.uint8),b.contiguous().view(torch.uint8)), "input modified"
    if name == "moe":
        verdict = compare_outputs(got.cpu(),expected,w.verification(*inputs[:-1],counts))
    elif name in ("mla_write", "mla_paged", "kda") or (
            name in ("paged_write", "paged_gather", "gqa_paged") and any(
            isinstance(a, torch.Tensor) and a.dtype == torch.float8_e4m3fn for a in inputs)) or (
            name == "fft") or (
            name == "gdn" and inputs[0].shape[1] > 1):
        if isinstance(got, (tuple, list)):
            got_c = tuple(g.cpu() if isinstance(g, torch.Tensor) else g for g in got)
        else:
            got_c = got.cpu()
        verdict = compare_outputs(got_c, expected, w.verification(*ref_inputs))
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
    if name in ("mla_dense_bwd", "mla_varlen_bwd"):
        for label, w in mla_bwd_cases(name):
            yield label, w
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
    joined = "_".join(names)
    if len(joined) > 180:
        import hashlib
        joined = f"{len(names)}-{hashlib.md5(joined.encode()).hexdigest()[:8]}"
    path = output / f"{device}-{mode}-{joined}.json"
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
            if mode == "manifest" and not cpu:
                torch.npu.empty_cache()
            if row["status"]=="FAIL" and mode=="manifest":
                break
    sys.exit(int(not results or any(r["status"]!="PASS" for r in results)))
