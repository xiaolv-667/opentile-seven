"""Standalone callable adapters for the seven original operator signatures."""
import torch
import triton

from minp import min_p
from linear import ssd
from fp8 import moe, indexer
from attention import mla, nsa
from gqa import gqa


class _OpenTileOp:
    def __init__(self, *, target=None):
        if target not in (None, "opentile", "opentile_ascend"):
            raise ValueError("Only the OpenTile Ascend target is supported")

    def __call__(self, *args, **kwargs):
        if triton.runtime.driver.active.get_current_target().backend != "opentile_ascend":
            raise RuntimeError("Expected TRITON_BACKEND=opentile on Ascend")
        devices = {t.device for t in (*args, *kwargs.values()) if isinstance(t, torch.Tensor)}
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
