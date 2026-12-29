"""Pure-torch reference workloads for GLAFwdOp/DeltaNetFwdOp (FLA-free oracle)."""
import torch
from workloads.linear_attention.gla import GLAFwdCall, gla_fwd_chunked_torch
from workloads.linear_attention.deltanet import DeltaNetFwdCall


def _bounds(cu_seqlens, cu_seqlens_cpu):
    if cu_seqlens is None and cu_seqlens_cpu is None:
        return None
    t = cu_seqlens_cpu if cu_seqlens_cpu is not None else cu_seqlens
    return [int(x) for x in t.cpu().tolist()]


def _gla_decode_torch(q, k, v, g, state, scale):
    state = state * g.float().exp().unsqueeze(-1) + \
        k.float().unsqueeze(-1) * v.float().unsqueeze(-2)
    o = torch.einsum("bhk,bhkv->bhv", q.float() * scale, state)
    return o.to(q.dtype), state


def gla_infer_ref_torch(q, k, v, g, initial_state=None, cu_seqlens=None,
                        cu_seqlens_cpu=None, scale=None):
    b, s_len, h, dk = q.shape
    dv = v.shape[-1]
    sc = float(dk) ** -0.5 if scale is None else float(scale)
    bounds = _bounds(cu_seqlens, cu_seqlens_cpu)
    if bounds is None:
        st = (initial_state.float().contiguous() if initial_state is not None
              else torch.zeros((b, h, dk, dv), dtype=torch.float32, device=q.device))
        if s_len == 1:
            o0, ns = _gla_decode_torch(q[:, 0], k[:, 0], v[:, 0], g[:, 0], st, sc)
            return o0.unsqueeze(1), ns
        pad = (-s_len) % 64
        if pad:
            qp = torch.cat([q, q.new_zeros((b, pad, h, dk))], dim=1)
            kp = torch.cat([k, k.new_zeros((b, pad, h, dk))], dim=1)
            gp = torch.cat([g, g.new_zeros((b, pad, h, dk))], dim=1)
            vp = torch.cat([v, v.new_zeros((b, pad, h, dv))], dim=1)
        else:
            qp, kp, vp, gp = q, k, v, g
        o, hst = gla_fwd_chunked_torch(qp, kp, vp, gp, 64, scale=sc,
                                       initial_state=(initial_state.float() if initial_state is not None else None))
        return o[:, :s_len].to(q.dtype), hst.float()
    n = len(bounds) - 1
    out = torch.empty_like(v)
    fs = torch.empty((n, h, dk, dv), dtype=torch.float32, device=q.device)
    for i in range(n):
        qs, qe = bounds[i], bounds[i + 1]
        length = qe - qs
        init = (initial_state.float()[i:i + 1].contiguous() if initial_state is not None
                else torch.zeros((1, h, dk, dv), dtype=torch.float32, device=q.device))
        if length <= 0:
            fs[i] = init[0]
            continue
        if length == 1:
            o0, ns = _gla_decode_torch(q[0, qs:qe], k[0, qs:qe], v[0, qs:qe], g[0, qs:qe],
                                       init, sc)
            out[0, qs:qe] = o0[0]
            fs[i] = ns[0]
            continue
        pad = (-length) % 64
        qs_ = q[0, qs:qe].unsqueeze(0)
        ks_ = k[0, qs:qe].unsqueeze(0)
        vs_ = v[0, qs:qe].unsqueeze(0)
        gs_ = g[0, qs:qe].unsqueeze(0)
        if pad:
            qs_ = torch.cat([qs_, qs_.new_zeros((1, pad, h, dk))], dim=1)
            ks_ = torch.cat([ks_, ks_.new_zeros((1, pad, h, dk))], dim=1)
            gs_ = torch.cat([gs_, gs_.new_zeros((1, pad, h, dk))], dim=1)
            vs_ = torch.cat([vs_, vs_.new_zeros((1, pad, h, dv))], dim=1)
        o, hst = gla_fwd_chunked_torch(qs_, ks_, vs_, gs_, 64, scale=sc, initial_state=init)
        out[0, qs:qe] = o[0, :length].to(q.dtype)
        fs[i] = hst[0].float()
    return out.contiguous(), fs


def _dn_l2norm_torch(x):
    xf = x.float()
    return (xf * torch.rsqrt(xf.square().sum(-1, keepdim=True) + 1e-6)).to(x.dtype)


def _dn_decode_torch(q, k, v, beta, state, scale):
    old = torch.einsum("bhkv,bhk->bhv", state, k.float())
    vnew = beta.float().unsqueeze(-1) * (v.float() - old)
    ns = state + k.float().unsqueeze(-1) * vnew.unsqueeze(-2)
    o = torch.einsum("bhk,bhkv->bhv", q.float() * scale, ns)
    return o.to(q.dtype), ns


def _dn_chunk_torch(q, k, v, beta, initial_state, scale, bc=64):
    b, s_len, h, dk = q.shape
    dv = v.shape[-1]
    pad = (-s_len) % bc
    if pad:
        q = torch.cat([q, q.new_zeros((b, pad, h, dk))], dim=1)
        k = torch.cat([k, k.new_zeros((b, pad, h, dk))], dim=1)
        v = torch.cat([v, v.new_zeros((b, pad, h, dv))], dim=1)
        beta = torch.cat([beta, beta.new_zeros((b, pad, h))], dim=1)
        s_len += pad
    nc = s_len // bc
    qf = q.float().permute(0, 2, 1, 3) * scale
    kf = k.float().permute(0, 2, 1, 3)
    vf = v.float().permute(0, 2, 1, 3)
    bf = beta.float().permute(0, 2, 1)
    state = (initial_state.float().contiguous().clone() if initial_state is not None
             else torch.zeros((b, h, dk, dv), dtype=torch.float32, device=q.device))
    mask = torch.tril(torch.ones(bc, bc, device=q.device, dtype=torch.float32))
    eye = torch.eye(bc, device=q.device, dtype=torch.float32)
    outs = []
    for ci in range(nc):
        sl = slice(ci * bc, (ci + 1) * bc)
        qc = qf[:, :, sl, :]
        kc = kf[:, :, sl, :]
        vc = vf[:, :, sl, :]
        bc_ = bf[:, :, sl]
        gram = torch.einsum("bhik,bhjk->bhij", kc, kc)
        M = bc_.unsqueeze(-1) * gram
        A = eye + torch.tril(M, diagonal=-1)
        A_inv = torch.linalg.inv(A)
        wc = A_inv @ (kc * bc_.unsqueeze(-1))
        uc = A_inv @ (vc * bc_.unsqueeze(-1))
        vnew = uc - wc @ state
        o_part = qc @ state
        attn = (qc @ kc.transpose(-2, -1)) * mask
        outs.append(o_part + attn @ vnew)
        state = state + kc.transpose(-2, -1) @ vnew
    o = torch.cat(outs, dim=2).permute(0, 2, 1, 3).contiguous()
    return o.to(q.dtype), state


def deltanet_infer_ref_torch(q, k, v, beta, initial_state=None, cu_seqlens=None,
                             cu_seqlens_cpu=None, scale=None,
                             use_qk_l2norm_in_kernel=False):
    b, s_len, h, dk = q.shape
    dv = v.shape[-1]
    sc = float(dk) ** -0.5 if scale is None else float(scale)
    if use_qk_l2norm_in_kernel:
        q = _dn_l2norm_torch(q)
        k = _dn_l2norm_torch(k)
    bounds = _bounds(cu_seqlens, cu_seqlens_cpu)
    if bounds is None:
        st = (initial_state.float().contiguous() if initial_state is not None
              else torch.zeros((b, h, dk, dv), dtype=torch.float32, device=q.device))
        if s_len == 1:
            o0, ns = _dn_decode_torch(q[:, 0], k[:, 0], v[:, 0], beta[:, 0], st, sc)
            return o0.unsqueeze(1), ns
        o, hst = _dn_chunk_torch(q, k, v, beta, initial_state, sc)
        return o[:, :s_len].contiguous(), hst
    n = len(bounds) - 1
    out = torch.empty_like(v)
    fs = torch.empty((n, h, dk, dv), dtype=torch.float32, device=q.device)
    for i in range(n):
        qs, qe = bounds[i], bounds[i + 1]
        length = qe - qs
        init = (initial_state.float()[i:i + 1].contiguous() if initial_state is not None
                else torch.zeros((1, h, dk, dv), dtype=torch.float32, device=q.device))
        if length <= 0:
            fs[i] = init[0]
            continue
        if length == 1:
            o0, ns = _dn_decode_torch(q[0, qs:qe], k[0, qs:qe], v[0, qs:qe], beta[0, qs:qe],
                                      init, sc)
            out[0, qs:qe] = o0[0]
            fs[i] = ns[0]
            continue
        o, hst = _dn_chunk_torch(q[0, qs:qe].unsqueeze(0), k[0, qs:qe].unsqueeze(0),
                                 v[0, qs:qe].unsqueeze(0), beta[0, qs:qe].unsqueeze(0),
                                 init, sc)
        out[0, qs:qe] = o[0, :length]
        fs[i] = hst[0]
    return out.contiguous(), fs


class GLAFwdRefCall(GLAFwdCall):
    def ref_program(self, q, k, v, g, initial_state, cu_seqlens, cu_seqlens_cpu):
        return gla_infer_ref_torch(q, k, v, g, initial_state, cu_seqlens, cu_seqlens_cpu,
                                   scale=self.call.indices["scale"])


class DeltaNetFwdRefCall(DeltaNetFwdCall):
    def ref_program(self, q, k, v, beta, initial_state, cu_seqlens, cu_seqlens_cpu):
        p = self.call.indices
        return deltanet_infer_ref_torch(
            q, k, v, beta, initial_state, cu_seqlens, cu_seqlens_cpu,
            scale=p["scale"], use_qk_l2norm_in_kernel=p["use_qk_l2norm_in_kernel"])
