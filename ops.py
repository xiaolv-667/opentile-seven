"""Standalone callable adapters for the seven original operator signatures."""
import torch
import triton

from minp import min_p
from linear import ssd
from fp8 import moe, indexer
from attention import mla, nsa
from gqa import gqa
from elementwise import add
from reduction import amax
from masks import top_k_mask, top_p_mask, top_k_top_p_mask
from rope import rope
from merge import merge_states
from gemm import gemm
from conv1d import causal_conv1d_fwd, causal_conv1d_update
from ssd_ops import chunk_cumsum, chunk_coupling, state_passing, ssd_recurrent
from router_ops import fused_topk, permute_align
from mhc import mhc_pre, mhc_post
from moe_extra import shared_expert_mlp, pre_permute, post_permute, indexed_expert_mlp
from moe_grouped import grouped_gemm, expert_mlp
from hadamard import hadamard_transform
from scan import selective_scan
from paged_mha import mha_decode_paged
from fp8_quant import fp8_quant
from engram import engram_decode, engram_gate_conv_fwd, engram_gate_conv_bwd
from rmsnorm import rms_norm
from sampling_ops import sampling_from_probs
from chunk_ops import gla_chunk_fwd, deltanet_chunk_fwd, deltanet_chunk_bwd, gla_chunk_bwd
from gqa_dense import gqa_dense_with_lse, gqa_dense_fwd
from mla_paged import mla_paged_fwd
from mla_varlen import mla_varlen_fwd
from nsa_ops import nsa_topk, nsa_varlen
from dsa_ops import dsa_paged_fwd, dsa_decode_fwd
from topk_select_ops import topk_select
from kda_ops import kda_fwd
from fused_moe import fused_moe, fused_moe_shared_expert, fused_moe_experts
from gqa_paged_varlen import gqa_paged_fwd, gqa_varlen_fwd
from chain_sampling import chain_speculative_sampling
from conv2d import conv2d_fwd
from fft_ops import fft_c2c
from gdn_ops import gdn_fwd
from mla_bwd_ops import mla_dense_bwd, mla_varlen_bwd
from gla_dn_ops import gla_fwd, deltanet_fwd
from ssd_scan import ssd_chunk_scan, mamba2_fwd
from kv_cache_ops import paged_kv_write, paged_kv_gather, mla_kv_write
from recurrent_ops import glar_recurrent, deltanet_recurrent


class _OpenTileOp:
    def __init__(self, *, target=None):
        if target not in (None, "opentile", "opentile_ascend"):
            raise ValueError("Only the OpenTile Ascend target is supported")

    def __call__(self, *args, **kwargs):
        if triton.runtime.driver.active.get_current_target().backend != "opentile_ascend":
            raise RuntimeError("Expected TRITON_BACKEND=opentile on Ascend")
        devices = {t.device for t in (*args, *kwargs.values())
                   if isinstance(t, torch.Tensor) and t.device.type != "cpu"}
        if devices != {torch.device("npu", torch.npu.current_device())}:
            raise ValueError("Inputs and output must be on the current NPU")
        return self.forward(*args, **kwargs)


class MinPMaskFwdOp(_OpenTileOp):
    forward = staticmethod(min_p)


class SSDChunkStateFwdOp(_OpenTileOp):
    forward = staticmethod(ssd)


class MLADecodeWithKVCacheFwdOp(_OpenTileOp):
    forward = staticmethod(mla)


class MoEGroupedGemmFP8FwdOp(_OpenTileOp):
    def __init__(self, layout, *, target=None):
        super().__init__(target=target)
        self.max_m = layout["masked"]["max_m"] if isinstance(layout, dict) else layout.max_m

    def forward(self, a, a_scale, b, b_scale, layout_metadata, out=None):
        if a.size(1) != self.max_m:
            raise ValueError("Masked expert capacity does not match layout")
        return moe(a, a_scale, b, b_scale, layout_metadata, out)


class FP8LightningIndexerFwdOp(_OpenTileOp):
    def __init__(self, clean_logits=True, *, target=None):
        super().__init__(target=target)
        self.clean_logits = clean_logits

    def forward(self, index_q, index_k, weights, cu_seqlen_ks, cu_seqlen_ke, index_k_scale=None):
        return indexer(index_q, index_k, weights, cu_seqlen_ks, cu_seqlen_ke,
                       index_k_scale, self.clean_logits)


class NSACompressedVarlenFwdOp(_OpenTileOp):
    def __init__(self, scale, bs, *, target=None):
        super().__init__(target=target)
        self.scale, self.bs = scale, bs

    def forward(self, q, k_cmp, v_cmp, offsets, chunk_offsets, token_indices):
        return nsa(q, k_cmp, v_cmp, offsets, chunk_offsets, token_indices, self.bs, self.scale)


class GQADenseBwdOp(_OpenTileOp):
    def __init__(self, is_causal=False, window_size_left=-1, window_size_right=-1,
                 sm_scale=None, softcap=None, *, target=None):
        super().__init__(target=target)
        self.config = (is_causal, window_size_left, window_size_right, sm_scale, softcap)

    def forward(self, do, q, k, v, o, lse):
        return gqa(do, q, k, v, o, lse, *self.config)


class AddFwdOp(_OpenTileOp):
    def __init__(self, alpha=1, *, target=None):
        super().__init__(target=target)
        self.alpha = alpha

    def forward(self, input, other):
        return add(input, other, self.alpha)


class AmaxFwdOp(_OpenTileOp):
    def __init__(self, dim=None, keepdim=False, *, target=None):
        super().__init__(target=target)
        self.dim, self.keepdim = dim, keepdim

    def forward(self, x):
        return amax(x, self.dim, self.keepdim)


class TopKMaskFwdOp(_OpenTileOp):
    forward = staticmethod(top_k_mask)


class TopPMaskFwdOp(_OpenTileOp):
    forward = staticmethod(top_p_mask)


class TopKTopPMaskFwdOp(_OpenTileOp):
    forward = staticmethod(top_k_top_p_mask)


class RoPEFwdOp(_OpenTileOp):
    def __init__(self, rope_layout="neox", input_layout="1d", base=10000.0, *, target=None):
        super().__init__(target=target)
        self.rope_layout, self.input_layout, self.base = rope_layout, input_layout, base

    def forward(self, x):
        return rope(x, self.rope_layout, self.input_layout, self.base)


class MergeAttentionStatesFwdOp(_OpenTileOp):
    forward = staticmethod(merge_states)


class GemmFwdOp(_OpenTileOp):
    def __init__(self, trans_a=False, trans_b=True, *, target=None):
        super().__init__(target=target)
        self.trans_a, self.trans_b = trans_a, trans_b

    def forward(self, a, b):
        return gemm(a, b, self.trans_a, self.trans_b)


class CausalConv1dFwdOp(_OpenTileOp):
    def __init__(self, activation="silu", *, target=None):
        super().__init__(target=target)
        self.activation = activation

    def forward(self, x, weight, conv_state, cu_seqlens, bias, has_initial_state):
        return causal_conv1d_fwd(x, weight, conv_state, cu_seqlens, bias,
                                 has_initial_state, self.activation)


class CausalConv1dUpdateFwdOp(_OpenTileOp):
    def __init__(self, activation="silu", *, target=None):
        super().__init__(target=target)
        self.activation = activation

    def forward(self, x, weight, conv_state, bias):
        return causal_conv1d_update(x, weight, conv_state, bias, self.activation)


class SSDChunkCumsumFwdOp(_OpenTileOp):
    def __init__(self, chunk_len=256, out_dtype=torch.float32, dt_softplus=False,
                 dt_min=0.0, dt_max=float("inf"), *, target=None):
        super().__init__(target=target)
        self.config = (chunk_len, out_dtype, dt_softplus, dt_min, dt_max)

    def forward(self, dt, A, dt_bias):
        return chunk_cumsum(dt, A, dt_bias, *self.config)


class SSDChunkCouplingFwdOp(_OpenTileOp):
    def __init__(self, chunk_len, *, target=None):
        super().__init__(target=target)
        self.chunk_len = chunk_len

    def forward(self, C_mat, B_mat):
        return chunk_coupling(C_mat, B_mat, self.chunk_len)


class SSDStatePassingFwdOp(_OpenTileOp):
    forward = staticmethod(state_passing)


class SSDRecurrentFwdOp(_OpenTileOp):
    forward = staticmethod(ssd_recurrent)


class FusedTopKFwdOp(_OpenTileOp):
    def __init__(self, top_k=8, scoring_func="softmax", renormalize=False,
                 num_expert_group=1, topk_group=1, routed_scaling_factor=1.0, *, target=None):
        super().__init__(target=target)
        self.config = (top_k, scoring_func, renormalize, num_expert_group,
                       topk_group, routed_scaling_factor)

    def forward(self, gating_output, correction_bias):
        return fused_topk(gating_output, correction_bias, *self.config)


class MoEPermuteAlignFwdOp(_OpenTileOp):
    def __init__(self, num_experts, block_size=64, *, target=None):
        super().__init__(target=target)
        self.num_experts, self.block_size = num_experts, block_size

    def forward(self, topk_ids):
        return permute_align(topk_ids, self.num_experts, self.block_size)


class MHCPostFwdOp(_OpenTileOp):
    forward = staticmethod(mhc_post)


class MHCPreFwdOp(_OpenTileOp):
    def __init__(self, alpha_pre=1.0, alpha_post=1.0, alpha_res=1.0,
                 sinkhorn_repeat=20, sinkhorn_eps=0.02, *, target=None):
        super().__init__(target=target)
        self.config = (alpha_pre, alpha_post, alpha_res, sinkhorn_repeat, sinkhorn_eps)

    def forward(self, phi, x, b):
        return mhc_pre(phi, x, b, *self.config)


class SharedExpertMLPFwdOp(_OpenTileOp):
    forward = staticmethod(shared_expert_mlp)


class MoEPrePermuteFwdOp(_OpenTileOp):
    def __init__(self, num_local_experts, layout=None, *, target=None):
        super().__init__(target=target)
        self.num_local_experts = num_local_experts

    def forward(self, hidden_states, local_expert_ids):
        return pre_permute(hidden_states, local_expert_ids, self.num_local_experts)


class MoEPostPermuteFwdOp(_OpenTileOp):
    def __init__(self, layout=None, epilogue=None, out_dtype=None, *, target=None):
        super().__init__(target=target)
        self.epilogue, self.out_dtype = epilogue, out_dtype

    def forward(self, expert_output, topk_weights, inverse_indices):
        return post_permute(expert_output, topk_weights, inverse_indices,
                            self.epilogue, self.out_dtype)


class HadamardTransformFwdOp(_OpenTileOp):
    def __init__(self, base_order=1, *, target=None):
        super().__init__(target=target)
        self.base_order = base_order

    def forward(self, x):
        return hadamard_transform(x, self.base_order)


class SelectiveScanFwdOp(_OpenTileOp):
    def __init__(self, delta_softplus=True, *, target=None):
        super().__init__(target=target)
        self.delta_softplus = delta_softplus

    def forward(self, u, delta, A, B_in, C_in, D_in, z, delta_bias, seq_idx, initial_states):
        return selective_scan(u, delta, A, B_in, C_in, D_in, z, delta_bias,
                              seq_idx, initial_states, self.delta_softplus)


class MHADecodePagedWithKVCacheFwdOp(_OpenTileOp):
    def __init__(self, page_size, is_causal=False, *, target=None):
        super().__init__(target=target)
        self.page_size, self.is_causal = page_size, is_causal

    def forward(self, q, k, v, real_seqlen_kv, block_table):
        return mha_decode_paged(q, k, v, real_seqlen_kv, block_table,
                                self.page_size, self.is_causal)


class FP8QuantFwdOp(_OpenTileOp):
    forward = staticmethod(fp8_quant)


class EngramDecodeFwdOp(_OpenTileOp):
    def __init__(self, batch=None, d_mem=None, d=None, max_conv_len=1,
                 conv_kernel_size=None, dilation=1, eps=1e-6, *, target=None):
        super().__init__(target=target)
        self.max_conv_len, self.dilation, self.eps = max_conv_len, dilation, eps

    def forward(self, e_t, h_t, conv_state, W_K, W_V, rms_w_h, rms_w_v, conv_w):
        return engram_decode(e_t, h_t, conv_state, W_K, W_V, rms_w_h, rms_w_v,
                             conv_w, self.max_conv_len, self.dilation, self.eps)


class PagedKVCacheWriteFwdOp(_OpenTileOp):
    forward = staticmethod(paged_kv_write)


class PagedKVCacheGatherFwdOp(_OpenTileOp):
    def __init__(self, out_dtype=None, *, target=None):
        super().__init__(target=target)
        self.out_dtype = out_dtype

    def forward(self, dst, cache, block_table, cu_seq_lens, seq_starts, scale):
        return paged_kv_gather(dst, cache, block_table, cu_seq_lens, seq_starts, scale,
                               self.out_dtype)


class GLARecurrentFwdOp(_OpenTileOp):
    def __init__(self, scale=-1.0, *, target=None):
        super().__init__(target=target)
        self.scale = scale

    def forward(self, q, k, v, gk, state):
        return glar_recurrent(q, k, v, gk, state, self.scale)


class DeltaNetRecurrentFwdOp(_OpenTileOp):
    forward = staticmethod(deltanet_recurrent)


class MLAKVCacheWriteFwdOp(_OpenTileOp):
    def __init__(self, fuse_rope=False, rope_layout="neox", *, target=None):
        super().__init__(target=target)
        self.fuse_rope, self.rope_layout = fuse_rope, rope_layout

    def forward(self, kv_c, k_pe, kv_cache, slot_mapping, scale, positions, cos_sin_cache):
        return mla_kv_write(kv_c, k_pe, kv_cache, slot_mapping, scale, positions,
                            cos_sin_cache, self.fuse_rope, self.rope_layout)


class EngramGateConvFwdOp(_OpenTileOp):
    def __init__(self, M=None, seq_len=None, d=None, eps=1e-6, *, target=None):
        super().__init__(target=target)
        self.eps = eps

    def forward(self, H, k, v, rms_w_h, rms_w_v, conv_w):
        return engram_gate_conv_fwd(H, k, v, rms_w_h, rms_w_v, conv_w, self.eps)


class RMSNormFwdOp(_OpenTileOp):
    def __init__(self, normalized_shape=None, eps=None, *, target=None):
        super().__init__(target=target)
        self.normalized_shape, self.eps = normalized_shape, eps

    def forward(self, x, weight=None):
        return rms_norm(x, weight, self.normalized_shape, self.eps)


class SamplingFromProbsFwdOp(_OpenTileOp):
    forward = staticmethod(sampling_from_probs)


class EngramGateConvBwdOp(_OpenTileOp):
    def __init__(self, M=None, seq_len=None, d=None, eps=1e-6, *, target=None):
        super().__init__(target=target)
        self.eps = eps

    def forward(self, dY, H, k, v, rms_w_h, rms_w_v, conv_w, vhat, alpha,
                rrms_h, rrms_k, rrms_v):
        return engram_gate_conv_bwd(dY, H, k, v, rms_w_h, rms_w_v, conv_w, vhat,
                                    alpha, rrms_h, rrms_k, rrms_v, self.eps)


class IndexedExpertMLPFwdOp(_OpenTileOp):
    def __init__(self, routed_scaling_factor=1.0, activation="silu_and_mul", *, target=None):
        super().__init__(target=target)
        self.routed_scaling_factor = routed_scaling_factor
        self.activation = activation

    def forward(self, output, hidden_states, w_gate_up, w_down, topk_weights, topk_ids):
        return indexed_expert_mlp(output, hidden_states, w_gate_up, w_down, topk_weights,
                                  topk_ids, self.routed_scaling_factor, self.activation)


class GLAChunkFwdOp(_OpenTileOp):
    def __init__(self, chunk_size=64, scale=None, *, target=None):
        super().__init__(target=target)
        self.chunk_size, self.scale = chunk_size, scale

    def forward(self, q, k, v, g, initial_state):
        return gla_chunk_fwd(q, k, v, g, initial_state, self.chunk_size, self.scale)


class DeltaNetChunkFwdOp(_OpenTileOp):
    def __init__(self, chunk_size=64, *, target=None):
        super().__init__(target=target)
        self.chunk_size = chunk_size

    def forward(self, q, k, v, beta):
        return deltanet_chunk_fwd(q, k, v, beta, self.chunk_size)


class GQADenseWithLSEFwdOp(_OpenTileOp):
    def __init__(self, is_causal=False, sm_scale=None, softcap=None,
                 window_size_left=-1, window_size_right=-1, *, target=None):
        super().__init__(target=target)
        self.is_causal = is_causal
        self.sm_scale = sm_scale
        self.softcap = softcap
        self.window_size_left = window_size_left
        self.window_size_right = window_size_right

    def forward(self, q, k, v):
        return gqa_dense_with_lse(q, k, v, self.is_causal, self.sm_scale, self.softcap,
                                  self.window_size_left, self.window_size_right)


class MLAPagedFwdOp(_OpenTileOp):
    def __init__(self, kv_lora_rank=512, is_causal=True, sm_scale=None, *, target=None):
        super().__init__(target=target)
        self.kv_lora_rank, self.is_causal, self.sm_scale = kv_lora_rank, is_causal, sm_scale

    def forward(self, q, kv_cache, block_table, cache_seqlens, kv_scale):
        return mla_paged_fwd(q, kv_cache, block_table, cache_seqlens, kv_scale,
                             self.kv_lora_rank, self.is_causal, self.sm_scale)


class SSDChunkScanFwdOp(_OpenTileOp):
    def forward(self, x, cb, dA_cumsum, C, prev_states, dt):
        return ssd_chunk_scan(x, cb, dA_cumsum, C, prev_states, dt)


class Mamba2FwdOp(_OpenTileOp):
    def __init__(self, chunk_size=256, dt_softplus=True, *, target=None):
        super().__init__(target=target)
        self.chunk_size, self.dt_softplus = chunk_size, dt_softplus

    def forward(self, x, dt, A, B, C, dt_bias, initial_states):
        return mamba2_fwd(x, dt, A, B, C, dt_bias, initial_states,
                          self.chunk_size, self.dt_softplus)


class GQADenseFwdOp(_OpenTileOp):
    def __init__(self, is_causal=True, window_size_left=-1, window_size_right=-1,
                 sm_scale=None, softcap=None, pos_encoding_mode="none",
                 rotary_dim=None, rope_layout="neox", out_dtype=None, *, target=None):
        super().__init__(target=target)
        self.is_causal = is_causal
        self.window_size_left = window_size_left
        self.window_size_right = window_size_right
        self.sm_scale = sm_scale
        self.softcap = softcap
        self.pos_encoding_mode = pos_encoding_mode
        self.rotary_dim = rotary_dim
        self.rope_layout = rope_layout
        self.out_dtype = out_dtype

    def forward(self, q, k, v, q_scale=None, k_scale=None, v_scale=None,
                rope_cos=None, rope_sin=None):
        return gqa_dense_fwd(q, k, v, q_scale, k_scale, v_scale, rope_cos, rope_sin,
                             self.is_causal, self.window_size_left, self.window_size_right,
                             self.sm_scale, self.softcap, self.pos_encoding_mode,
                             self.rotary_dim, self.rope_layout, self.out_dtype)


class NSATopKVarlenFwdOp(_OpenTileOp):
    def __init__(self, scale=1.0, selected_block_num=16, bs=32, *, target=None):
        super().__init__(target=target)
        self.scale, self.selected_block_num, self.bs = scale, selected_block_num, bs

    def forward(self, q, k_cmp, offsets, chunk_offsets, token_indices):
        return nsa_topk(q, k_cmp, offsets, chunk_offsets, token_indices,
                        self.scale, self.selected_block_num, self.bs)


class NSAVarlenFwdOp(_OpenTileOp):
    def __init__(self, is_causal=True, scale=None, block_size=32, *, target=None):
        super().__init__(target=target)
        self.is_causal, self.scale, self.block_size = is_causal, scale, block_size

    def forward(self, q, k, v, block_indices, block_counts, offsets, token_indices):
        return nsa_varlen(q, k, v, block_indices, block_counts, offsets, token_indices,
                          self.is_causal, self.scale, self.block_size)


class DeltaNetChunkBwdOp(_OpenTileOp):
    def __init__(self, chunk_size=64, *, target=None):
        super().__init__(target=target)
        self.chunk_size = chunk_size

    def forward(self, do, q, k, v, beta, S, Aw, Au, w, u):
        return deltanet_chunk_bwd(do, q, k, v, beta, S, Aw, Au, w, u, self.chunk_size)


class GLAChunkBwdOp(_OpenTileOp):
    def __init__(self, chunk_size=64, scale=-1.0, has_initial_state=False, *, target=None):
        super().__init__(target=target)
        self.chunk_size, self.scale, self.has_initial_state = chunk_size, scale, has_initial_state

    def forward(self, q, k, v, g, h, do, dht):
        return gla_chunk_bwd(q, k, v, g, h, do, dht, self.chunk_size, self.scale,
                             self.has_initial_state)


class DSAPagedFwdOp(_OpenTileOp):
    def __init__(self, sm_scale=None, *, target=None):
        super().__init__(target=target)
        self.sm_scale = sm_scale

    def forward(self, q, kv_cache, block_table, cache_seqlens, indices):
        return dsa_paged_fwd(q, kv_cache, block_table, cache_seqlens, indices, self.sm_scale)


class MoEGroupedGemmFwdOp(_OpenTileOp):
    def __init__(self, layout=None, activation=None, out_dtype=None, *, target=None):
        super().__init__(target=target)
        self.layout, self.activation, self.out_dtype = layout, activation, out_dtype

    def forward(self, a, b, layout_metadata, bias=None):
        return grouped_gemm(a, b, layout_metadata, bias, self.layout, self.out_dtype,
                            self.activation)


class MoEExpertMLPFwdOp(_OpenTileOp):
    def __init__(self, layout=None, activation="silu_and_mul", *, target=None):
        super().__init__(target=target)
        self.layout, self.activation = layout, activation

    def forward(self, expert_input, w_gate_up, w_down, layout_metadata,
                b_gate_up=None, b_down=None):
        return expert_mlp(expert_input, w_gate_up, w_down, layout_metadata,
                          b_gate_up, b_down, self.layout, self.activation)


class MLAVarlenFwdOp(_OpenTileOp):
    def __init__(self, is_causal=True, sm_scale=None, *, target=None):
        super().__init__(target=target)
        self.is_causal, self.sm_scale = is_causal, sm_scale

    def forward(self, q, k_nope, k_pe, v, cu_seqlens):
        return mla_varlen_fwd(q, k_nope, k_pe, v, cu_seqlens, self.is_causal, self.sm_scale)


class TopKSelectFwdOp(_OpenTileOp):
    def __init__(self, topk=1024, *, target=None):
        super().__init__(target=target)
        self.topk = topk

    def forward(self, index_score, starts, ends):
        return topk_select(index_score, starts, ends, self.topk)


class DSADecodeWithKVCacheFwdOp(_OpenTileOp):
    def __init__(self, dim_tail=64, stride_kv=1, q_start_index_s=None, sm_scale=None,
                 is_causal=True, *, target=None):
        super().__init__(target=target)
        self.dim_tail = dim_tail
        self.stride_kv = stride_kv
        self.q_start_index_s = q_start_index_s
        self.sm_scale = sm_scale
        self.is_causal = is_causal

    def forward(self, q, kv, indices):
        return dsa_decode_fwd(q, kv, indices, self.dim_tail, self.stride_kv,
                              self.q_start_index_s, self.sm_scale, self.is_causal)


class KDAFwdOp(_OpenTileOp):
    def __init__(self, scale=None, use_qk_l2norm_in_kernel=False,
                 use_beta_sigmoid_in_kernel=False, allow_neg_eigval=False,
                 state_v_first=False, use_gate_in_kernel=False, lower_bound=None, *, target=None):
        super().__init__(target=target)
        self.cfg = dict(
            scale=scale,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            use_beta_sigmoid_in_kernel=use_beta_sigmoid_in_kernel,
            allow_neg_eigval=allow_neg_eigval,
            state_v_first=state_v_first,
            use_gate_in_kernel=use_gate_in_kernel,
            lower_bound=lower_bound,
        )

    def forward(self, q, k, v, g, beta, initial_state=None, cu_seqlens=None,
                cu_seqlens_cpu=None, A_log=None, dt_bias=None):
        return kda_fwd(q, k, v, g, beta, initial_state, cu_seqlens, cu_seqlens_cpu,
                       A_log, dt_bias, **self.cfg)


class FusedMoEFwdOp(_OpenTileOp):
    def __init__(self, top_k=8, scoring_func="softmax", renormalize=False,
                 routed_scaling_factor=1.0, num_expert_group=1, topk_group=1,
                 activation="silu_and_mul", *, target=None):
        super().__init__(target=target)
        self.cfg = dict(top_k=top_k, scoring_func=scoring_func, renormalize=renormalize,
                        routed_scaling_factor=routed_scaling_factor,
                        num_expert_group=num_expert_group, topk_group=topk_group,
                        activation=activation)

    def forward(self, hidden_states, gating_output, w_gate_up, w_down, correction_bias=None,
                b_gate_up=None, b_down=None):
        return fused_moe(hidden_states, gating_output, w_gate_up, w_down, correction_bias,
                         b_gate_up, b_down, **self.cfg)


class FusedMoESharedExpertFwdOp(_OpenTileOp):
    def __init__(self, top_k=8, scoring_func="softmax", renormalize=False,
                 routed_scaling_factor=1.0, num_expert_group=1, topk_group=1,
                 tp_size=1, tp_rank=0, activation="silu_and_mul", *, target=None):
        super().__init__(target=target)
        self.cfg = dict(top_k=top_k, scoring_func=scoring_func, renormalize=renormalize,
                        routed_scaling_factor=routed_scaling_factor,
                        num_expert_group=num_expert_group, topk_group=topk_group,
                        tp_size=tp_size, tp_rank=tp_rank, activation=activation)

    def forward(self, hidden_states, gating_output, w_gate_up, w_down, correction_bias=None,
                shared_w_gate_up=None, shared_w_down=None):
        return fused_moe_shared_expert(hidden_states, gating_output, w_gate_up, w_down,
                                       correction_bias, shared_w_gate_up, shared_w_down,
                                       **self.cfg)


class FusedMoEExpertsFwdOp(_OpenTileOp):
    def __init__(self, routed_scaling_factor=1.0, activation="silu_and_mul", *, target=None):
        super().__init__(target=target)
        self.routed_scaling_factor = routed_scaling_factor
        self.activation = activation

    def forward(self, output, hidden_states, w_gate_up, w_down, topk_weights, topk_ids,
                b_gate_up=None, b_down=None):
        return fused_moe_experts(output, hidden_states, w_gate_up, w_down, topk_weights,
                                 topk_ids, b_gate_up, b_down, self.routed_scaling_factor,
                                 self.activation)


class GQAPagedFwdOp(_OpenTileOp):
    def __init__(self, is_causal=True, window_size_left=-1, window_size_right=-1,
                 sm_scale=None, softcap=None, out_dtype=None, pos_encoding_mode="none",
                 rotary_dim=None, rope_layout="neox", *, target=None):
        super().__init__(target=target)
        self.cfg = dict(is_causal=is_causal, window_size_left=window_size_left,
                        window_size_right=window_size_right, sm_scale=sm_scale,
                        softcap=softcap, out_dtype=out_dtype,
                        pos_encoding_mode=pos_encoding_mode, rotary_dim=rotary_dim,
                        rope_layout=rope_layout)

    def forward(self, q, k_pages, v_pages, page_table, cache_seqlens, cu_seqlens_q,
                q_scale=None, k_scale=None, v_scale=None, rope_cos=None, rope_sin=None,
                sinks=None):
        return gqa_paged_fwd(q, k_pages, v_pages, page_table, cache_seqlens, cu_seqlens_q,
                             q_scale, k_scale, v_scale, rope_cos, rope_sin, sinks, **self.cfg)


class GQAVarlenFwdOp(_OpenTileOp):
    def __init__(self, is_causal=True, window_size_left=-1, window_size_right=-1,
                 sm_scale=None, softcap=None, out_dtype=None, pos_encoding_mode="none",
                 rotary_dim=None, rope_layout="neox", validate_inputs=False, *, target=None):
        super().__init__(target=target)
        self.cfg = dict(is_causal=is_causal, window_size_left=window_size_left,
                        window_size_right=window_size_right, sm_scale=sm_scale,
                        softcap=softcap, out_dtype=out_dtype,
                        pos_encoding_mode=pos_encoding_mode, rotary_dim=rotary_dim,
                        rope_layout=rope_layout, validate_inputs=validate_inputs)

    def forward(self, q, k, v, cu_seqlens_q, cu_seqlens_kv, q_scale=None, k_scale=None,
                v_scale=None, rope_cos=None, rope_sin=None, sinks=None):
        return gqa_varlen_fwd(q, k, v, cu_seqlens_q, cu_seqlens_kv, q_scale, k_scale,
                              v_scale, rope_cos, rope_sin, sinks, **self.cfg)


class ChainSpeculativeSamplingFwdOp(_OpenTileOp):
    forward = staticmethod(chain_speculative_sampling)


class Conv2dFwdOp(_OpenTileOp):
    def __init__(self, stride=1, padding=0, dilation=1, groups=1, *, target=None):
        super().__init__(target=target)
        self.stride, self.padding, self.dilation, self.groups = stride, padding, dilation, groups

    def forward(self, x, weight, bias=None):
        return conv2d_fwd(x, weight, bias, self.stride, self.padding, self.dilation,
                          self.groups)


class FFTC2CFwdOp(_OpenTileOp):
    forward = staticmethod(fft_c2c)


class GDNFwdOp(_OpenTileOp):
    def __init__(self, scale=None, use_qk_l2norm_in_kernel=False,
                 use_beta_sigmoid_in_kernel=False, allow_neg_eigval=False,
                 state_v_first=False, use_gate_in_kernel=False, *, target=None):
        super().__init__(target=target)
        self.cfg = dict(
            scale=scale,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            use_beta_sigmoid_in_kernel=use_beta_sigmoid_in_kernel,
            allow_neg_eigval=allow_neg_eigval,
            state_v_first=state_v_first,
            use_gate_in_kernel=use_gate_in_kernel,
        )

    def forward(self, q, k, v, g, beta, initial_state=None, cu_seqlens=None,
                cu_seqlens_cpu=None, A_log=None, dt_bias=None):
        return gdn_fwd(q, k, v, g, beta, initial_state, cu_seqlens, cu_seqlens_cpu,
                       A_log, dt_bias, **self.cfg)


class MLADenseBwdOp(_OpenTileOp):
    def __init__(self, is_causal=False, sm_scale=None, *, target=None):
        super().__init__(target=target)
        self.is_causal, self.sm_scale = is_causal, sm_scale

    def forward(self, do, q, k, v, o, lse):
        return mla_dense_bwd(do, q, k, v, o, lse, self.is_causal, self.sm_scale)


class MLAVarlenBwdOp(_OpenTileOp):
    def __init__(self, is_causal=False, sm_scale=None, validate_inputs=False, *, target=None):
        super().__init__(target=target)
        self.is_causal, self.sm_scale = is_causal, sm_scale

    def forward(self, do, q, k, v, o, lse, cu_seqlens_q, cu_seqlens_kv):
        return mla_varlen_bwd(do, q, k, v, o, lse, cu_seqlens_q, cu_seqlens_kv,
                              self.is_causal, self.sm_scale)


class GLAFwdOp(_OpenTileOp):
    def __init__(self, scale=None, *, target=None):
        super().__init__(target=target)
        self.scale = scale

    def forward(self, q, k, v, g, initial_state=None, cu_seqlens=None,
                cu_seqlens_cpu=None):
        return gla_fwd(q, k, v, g, initial_state, cu_seqlens, cu_seqlens_cpu,
                       self.scale)


class DeltaNetFwdOp(_OpenTileOp):
    def __init__(self, scale=None, use_qk_l2norm_in_kernel=False, *, target=None):
        super().__init__(target=target)
        self.scale = scale
        self.use_qk_l2norm_in_kernel = use_qk_l2norm_in_kernel

    def forward(self, q, k, v, beta, initial_state=None, cu_seqlens=None,
                cu_seqlens_cpu=None):
        return deltanet_fwd(q, k, v, beta, initial_state, cu_seqlens, cu_seqlens_cpu,
                            self.scale, self.use_qk_l2norm_in_kernel)
