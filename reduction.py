"""Reduction over selected dims: amax."""
import torch
import triton
import triton.language as tl


@triton.jit
def _amax_rows(X, Out, COLS, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    acc = tl.full((BLOCK,), -float("inf"), tl.float32)
    for j in range(tl.cdiv(COLS, BLOCK)):
        c = j * BLOCK + tl.arange(0, BLOCK)
        v = tl.load(X + row * COLS + c, c < COLS, -float("inf")).to(tl.float32)
        acc = tl.maximum(acc, v)
    tl.store(Out + row, tl.max(acc, 0))


def amax(x, dim=None, keepdim=False):
    if x.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError(f"unsupported dtype {x.dtype}")
    nd = x.ndim
    if nd == 0:
        return x.clone()
    if dim is None:
        reduced = tuple(range(nd))
    elif isinstance(dim, int):
        reduced = (dim % nd,)
    else:
        reduced = tuple(sorted({int(d) % nd for d in dim}))
    kept = [d for d in range(nd) if d not in reduced]
    perm = kept + list(reduced)
    shape_kept = [x.shape[d] for d in kept]
    num_kept = 1
    for s in shape_kept:
        num_kept *= s
    num_red = 1
    for d in reduced:
        num_red *= x.shape[d]
    xp = x.permute(perm) if perm != list(range(nd)) else x
    xp = xp.contiguous().reshape(num_kept, num_red)
    out_rows = torch.empty(num_kept, dtype=x.dtype, device=x.device)
    if num_kept and num_red:
        _amax_rows[(num_kept,)](xp, out_rows, num_red, 1024)
    elif num_kept:
        # empty reduction axis is not a valid contract; keep deterministic
        out_rows.zero_()
    if keepdim:
        shape_out = [1 if d in reduced else x.shape[d] for d in range(nd)]
    else:
        shape_out = shape_kept
    return out_rows.reshape(shape_out) if len(shape_out) else out_rows.reshape(())
