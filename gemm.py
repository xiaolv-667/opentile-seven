"""Matrix multiply with optional transposed operands, accumulated in fp32."""
import torch
from linear import bmm


def gemm(a, b, trans_a=False, trans_b=False):
    if a.dtype not in (torch.float16, torch.bfloat16) or b.dtype != a.dtype:
        raise ValueError(f"unsupported dtype {a.dtype}")
    a2 = a.T.contiguous() if trans_a else a.contiguous()
    b2 = b.contiguous() if trans_b else b.T.contiguous()
    return bmm(a2.unsqueeze(0), b2.unsqueeze(0), a.dtype).squeeze(0)
