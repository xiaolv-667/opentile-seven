"""Compile representative signatures without creating a device context."""
import traceback
import triton
from triton.compiler import ASTSource
from triton.backends.compiler import GPUTarget
from attention import _normalize
from minp import _row_max, _mask
from linear import _weight, _bmm, _bmm_dyn
from fp8 import _expert, _index_reduce, _unpack
from gqa import _delta, _grad_scores
from elementwise import _add_flat
from reduction import _amax_rows
from masks import _kth_value, _apply_ge, _row_softmax, _topp_threshold, _topp_apply
from rope import _rope_kernel
from merge import _merge_states
from conv1d import _conv_update, _conv_fwd
from ssd_ops import _chunk_cumsum, _tril_mask, _state_passing, _ssd_recurrent
from router_ops import (_topk_scores, _topk_select, _topk_weights,
                        _align_counts, _align_plan, _align_fill, _align_scatter)
from mhc import _mhc_proj, _mhc_pre_mix, _mhc_apply, _mhc_post
from moe_extra import (_silu_mul, _preperm_ends, _preperm_order, _preperm_gather, _postpermute,
                       _route_store, _route_reduce)
from hadamard import _had_cast, _had_stage, _had_scale, _had_base
from scan import _selective_scan
from paged_mha import _paged_attn
from fp8_quant import _fp8_quant
from engram import _engram_step, _engram_ns, _engram_gf_step, _engram_gf_out, _egb_fwd, _egb_gc, _egb_dvn, _egb_grads, _egb_weights, _egb_dconvw
from rmsnorm import _rms_norm
from sampling_ops import _sample_prep, _sample_pick
from chunk_ops import _gla_cumsum, _dn_solve, _dn_inv
from gqa_dense import _gqa_softmax, _dequant_rows
from mla_paged import _mla_paged_softmax
from mla_varlen import _mla_vlen_softmax
from nsa_ops import _nsa_varlen
from dsa_ops import _dsa_dequant, _dsa_softmax, _dsa_decode_softmax
from kda_ops import _kda_solve
from gqa_paged_varlen import _gqa_fp8_decode, _gqa_sink_softmax
from chain_sampling import _chain_uniform, _pick_u_prep, _pick_u
from conv2d import _im2col
from gla_dn_ops import _dn_recurrent_scaled
from fft_ops import _fft_dif_stage, _fft_bitrev
from kv_cache_ops import _write_copy, _write_fp8, _gather_rows, _mla_write
from recurrent_ops import _gla_recurrent, _deltanet_recurrent

CASES = [
    (_row_max, "*fp16 *fp32 *fp32", [513,1024]),
    (_mask, "*fp16 *i16 *fp32 *i16", [513,-1024,1024]),
    (_bmm, "*fp16 *fp16 *fp32", [64,128,128,1,32,32,32]),
    (_bmm, "*bf16 *bf16 *bf16", [73,24,73,2,32,32,32]),
    (_bmm, "*fp32 *fp32 *fp32", [64,128,128,1,32,32,32]),
    (_bmm_dyn, "*fp16 *fp16 *fp32 i32 i32 i32 i32", []),
    (_weight, "*fp16 *fp32 *fp32 *i32 *fp16", [2,4,64,64,True]),
    (_unpack, "*u8 *fp16 i32", [1024]),
    (_expert, "*fp16 *fp32 *fp16 *fp32 *i32 *bf16", [65,256,256]),
    (_index_reduce, "*fp32 *fp32 *fp32 *i32 *i32 *fp32 i32", [32,1,137,4,4,True,True,32]),
    (_normalize, "*fp32 *fp16 *fp16 fp32", [32,1024,32,32]),
    (_normalize, "*fp32 *bf16 *bf16 fp32", [4096,128,0,1024]),
    (_delta, "*fp16 *fp16 *fp32", [128,128]),
    (_grad_scores, "*fp32 *fp32 *fp32 *fp32 *fp16 *fp16 fp32", [73,11,-1,2.0,256]),
    (_add_flat, "*fp16 *fp16 *fp16 i32 fp32", [1024]),
    (_amax_rows, "*fp16 *fp16 i32", [1024]),
    (_kth_value, "*i32 *i32 *i32 i32", [1024]),
    (_apply_ge, "*fp32 *i32 *i32 *fp16 i32", [1024]),
    (_row_softmax, "*fp16 *fp32 i32", [1024]),
    (_topp_threshold, "*fp32 *i32 *fp32 *i32 i32", [1024]),
    (_topp_apply, "*fp32 *i32 *i32 *fp16 i32", [1024]),
    (_rope_kernel, "*fp16 *fp16 *fp16 *fp16 i32 i32 i32 i32", [False, True, 64]),
    (_merge_states, "*fp16 *fp32 *fp16 *fp32 *fp16 *fp32 i32 i32", [8, 128]),
    (_conv_update, "*fp16 *fp16 *fp16 *fp16 *fp16 i32", [4, True, True, 1024]),
    (_conv_fwd, "*fp16 *fp16 *fp16 *i32 *fp16 *i8 *fp16 i32", [4, True, True, True, 256]),
    (_chunk_cumsum, "*fp32 *fp32 *fp32 *fp16 *fp32 i32 i32 i32 fp32 fp32", [True, True]),
    (_tril_mask, "*fp16 i32", [256]),
    (_state_passing, "*fp16 *fp32 *fp32 *fp32 *fp32 i32 i32 i32", [True, 128]),
    (_ssd_recurrent, "*fp32 *fp32 *fp16 *fp16 *fp16 *fp32 *fp32 i32 i32 i32 i32", [128]),
    (_topk_scores, "*fp16 *fp32 *fp32 *fp32 *fp32 i32", [128, 1, True, False]),
    (_topk_select, "*fp32 *fp32 *i32 i32", [128, 1, 8, 1, 1]),
    (_topk_weights, "*fp32 *i32 *fp32 i32 fp32", [128, 8, True]),
    (_align_counts, "*i32 *i32 i32 i32", [1024]),
    (_align_plan, "*i32 *i32 *i32 *i32 i32 i32 i32", []),
    (_align_fill, "*i32 i32 i32", [1024]),
    (_align_scatter, "*i32 *i32 *i32 i32", []),
    (_mhc_proj, "*fp16 *fp32 *fp32 i32 i32", []),
    (_mhc_pre_mix, "*fp16 *fp32 *fp32 *fp32 *fp32 *fp32 i32 i32 fp32 fp32 fp32 fp32 i32", [2]),
    (_mhc_apply, "*fp16 *fp32 *fp32 *fp16 *fp16 i32 i32", [2, 256]),
    (_mhc_post, "*fp16 *fp32 *fp16 *fp16 i32 i32", [256]),
    (_silu_mul, "*fp32 *fp16 i32", [1024]),
    (_preperm_ends, "*i32 *i32 *i32 i32", []),
    (_preperm_order, "*i32 *i32 *i32 *i32 i32", []),
    (_preperm_gather, "*fp16 *i32 *fp16 i32 i32", [1024]),
    (_postpermute, "*fp16 *fp32 *i32 *fp16 i32 i32 fp32", [1024]),
    (_had_cast, "*fp16 *fp32 i32", [1024]),
    (_had_stage, "*fp32 *fp32 i32 i32", [128]),
    (_had_scale, "*fp32 *fp16 i32 fp32", [128]),
    (_had_base, "*fp32 *fp32 *fp16 i32 fp32", [20, 128]),
    (_selective_scan, "*fp16 *fp16 *fp32 *fp16 *fp16 *fp32 *fp16 *fp32 *i32 *fp32 *fp16 *fp32 i32 i32 i32 i32",
     [32, True, True, True, True, True, True]),
    (_paged_attn, "*fp16 *fp16 *fp16 *i32 *i32 *fp16 i32 i32 i32 i32 i32 fp32", [True, 64]),
    (_fp8_quant, "*fp16 *fp32 *u8 i32", [64]),
    (_engram_step, "*fp16 *fp32 *fp16 *fp16 *fp16 *fp16 *fp16 *fp16 *fp16 i32 i32 i32 i32 fp32",
     [4, True, 256]),
    (_engram_ns, "*fp16 *fp16 *fp16 i32 i32 i32", [True, 256]),
    (_write_copy, "*fp16 *fp16 *i32 i32", [1024]),
    (_write_fp8, "*u8 *fp16 *i32 *fp32 i32", [1024, True]),
    (_gather_rows, "*fp16 *u8 *i32 *i32 *i32 *fp32 i32 i32 i32 i32", [1024, True, True, True]),
    (_gla_recurrent, "*fp16 *fp16 *fp16 *fp16 *fp16 *fp16 *fp16 i32 i32 i32 fp32", [128]),
    (_gla_recurrent, "*fp16 *fp16 *fp16 *fp16 *fp32 *fp16 *fp32 i32 i32 i32 fp32", [128]),
    (_dn_recurrent_scaled, "*fp16 *fp16 *fp16 *fp16 *fp32 *fp16 *fp32 i32 i32 i32 fp32",
     [128]),
    (_deltanet_recurrent, "*fp16 *fp16 *fp16 *fp16 *fp16 *fp16 *fp16 i32 i32 i32", [128]),
    (_mla_write, "*u8 *fp16 *fp16 *i32 *fp32 *i32 *fp32 i32 i32 i32",
     [512, 64, True, True, True, True, False]),
    (_engram_gf_step, "*fp16 *fp16 *fp16 *fp16 *fp16 *fp16 *fp32 *fp32 *fp32 *fp32 *fp32 i32 i32 fp32",
     [False, 1024]),
    (_engram_gf_out, "*fp16 *fp32 *fp16 *fp16 i32 i32", [1024]),
    (_rms_norm, "*fp16 *fp16 *fp16 i32 fp32", [1024, True]),
    (_sample_prep, "*fp32 *fp32 *fp32 i32 i32", [1024]),
    (_sample_pick, "*fp32 *fp32 *fp32 *i32 *i32 *i32 i32 i32", [1024]),
    (_egb_fwd, "*fp16 *fp16 *fp16 *fp16 *fp16 *fp32 *fp32 *fp32 *fp32 *fp32 *fp32 *fp32 *fp32 i32 fp32", [1024]),
    (_egb_gc, "*fp32 *fp16 *fp16 *fp32 i32 i32", [1024]),
    (_egb_dvn, "*fp32 *fp16 *fp32 i32 i32", [1024]),
    (_egb_grads, "*fp16 *fp16 *fp16 *fp16 *fp16 *fp16 *fp16 *fp16 *fp16 *fp32 *fp32 *fp32 *fp32 *fp32 *fp32 *fp32 *fp32 *fp32 i32", [1024]),
    (_egb_weights, "*fp16 *fp16 *fp32 *fp32 *fp32 *fp32 *fp32 *fp32 *fp32 *fp32 *fp32 *fp32 i32 i32", [1024]),
    (_egb_dconvw, "*fp32 *fp32 *fp32 i32 i32 i32", [1024]),
    (_route_store, "*fp32 *fp32 *i32 *i32 i32 i32", [1024]),
    (_route_reduce, "*fp32 *fp32 *fp16 i32 i32 fp32", [1024]),
    (_gla_cumsum, "*fp32 *fp32 i32 i32 i32 i32", [128]),
    (_dn_solve, "*fp32 *fp32 *fp32 *fp32 i32 i32", [128]),
    (_gqa_softmax, "*fp32 *fp32 *fp32 i32 i32 i32 i32 i32 fp32 fp32 i32 i32",
     [True, False, False, False, 1024]),
    (_dequant_rows, "*u8 *fp32 *fp16 i32 i32 i32 i32", [128]),
    (_mla_paged_softmax, "*fp32 *fp32 i32 i32 i32 fp32 i32", [True, 1024]),
    (_mla_vlen_softmax, "*fp32 *fp16 *fp32 i32 i32 i32 i32 i32 fp32", [True, 1024]),
    (_dsa_decode_softmax, "*fp32 *i32 i32 i32 fp32", [1024]),
    (_kda_solve, "*fp32 *fp32 *fp32 i32 i32", [128]),
    (_gqa_fp8_decode, "*u8 *fp32 i32", [128]),
    (_gqa_sink_softmax, "*fp32 *fp32 *fp32 i32 i32 i32 i32 i32 fp32 fp32 i32 i32",
     [True, False, False, False, False, 1024]),
    (_chain_uniform, "*i32 *i32 *fp32 i32", []),
    (_pick_u_prep, "*fp32 *fp32 *fp32 i32 i32", [1024]),
    (_pick_u, "*fp32 *fp32 *fp32 *fp32 *i32 i32 i32", [1024]),
    (_im2col, "*fp16 *fp16 i32 i32 i32 i32 i32 i32 i32 i32 i32 i32 i32 i32 i32 i32 i32",
     [128]),
    (_fft_dif_stage, "*fp32 *fp32 *fp32 *fp32 i32 i32 i32 i32", [256]),
    (_fft_bitrev, "*fp32 *fp32 *i32 *fp32 i32", [256]),
]
if __name__ == "__main__":
    import sys
    failures = []
    for fn,types,values in CASES:
        if len(sys.argv)>1 and fn.__name__ not in sys.argv[1:]:
            continue
        name = fn.__name__
        print("BEGIN",name,values,flush=True)
        try:
            sig = dict(zip(fn.arg_names,types.split()+["constexpr"]*len(values),strict=True))
            attrs = {(i,):[["tt.divisibility",16]] for i,x in enumerate(types.split()) if x.startswith("*")}
            src = ASTSource(fn,signature=sig, constexprs=dict(zip(fn.arg_names[-len(values):],values)),attrs=attrs)
            kernel = triton.compile(src,target=GPUTarget("opentile_ascend","Ascend950PR_9579",32),
                                    options={"autoblockify":False})
            assert all(kernel.asm.get(k) for k in ("ttir","opentile","opentileir","npubin"))
            print("COMPILED", name,len(kernel.asm["npubin"]),flush=True)
        except Exception:
            traceback.print_exc()
            failures.append(name)
    print("FAILED", failures)
    sys.exit(bool(failures))
