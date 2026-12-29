"""Per-token-group FP8 (E4M3FN) quantization of the index dimension."""
import torch
import triton
import triton.language as tl


@triton.jit
def _fp8_quant(X, Scale, OutBits, N, BLOCK: tl.constexpr):
    r = tl.program_id(0)
    d = tl.arange(0, BLOCK)
    m = d < N
    x = tl.load(X + r * N + d, m, 0.0).to(tl.float32)
    amax = tl.max(tl.where(m, tl.abs(x), 0.0), 0)
    scale = tl.maximum(amax, 1e-4) / 448.0
    tl.store(Scale + r, scale)
    y = x / scale
    a = tl.minimum(tl.abs(y), 448.0)
    cnt = tl.zeros((BLOCK,), tl.int32)
    thr = 0.015625
    for _ in tl.static_range(15):
        cnt += (a >= thr).to(tl.int32)
        thr = thr * 2.0
    e = cnt - 7
    p = tl.exp2(e.to(tl.float32))
    mi = ((a / p - 1.0) * 8.0 + 0.5).to(tl.int32)
    e = e + (mi >= 8).to(tl.int32)
    mi = tl.where(mi >= 8, 0, mi)
    bits_norm = (e + 7) * 8 + mi
    ms = (a * 512.0 + 0.5).to(tl.int32)
    bits_sub = tl.where(ms >= 8, 8, ms)
    bits = tl.where(a < 0.015625, bits_sub, bits_norm)
    bits = tl.where(a == 0.0, 0, bits)
    code = bits + tl.where(y < 0.0, 128, 0)
    tl.store(OutBits + r * N + d, code.to(tl.uint8), m)


def fp8_quant(input_tensor):
    x = input_tensor.contiguous()
    shape = x.shape
    d = shape[-1]
    rows = x.numel() // d
    scale = torch.empty(shape[:-1], dtype=torch.float32, device=x.device)
    out = torch.empty(shape, dtype=torch.float8_e4m3fn, device=x.device)
    bits = out.view(torch.uint8)
    block = triton.next_power_of_2(d)
    _fp8_quant[(rows,)](x, scale, bits, d, block)
    return scale, out
