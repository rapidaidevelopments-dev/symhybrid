"""Mamba-2 (SSD) block in plain PyTorch, as trained (no custom kernels).

    in_proj -> [z, x, B, C, dt]; short causal depthwise conv1d on (x, B, C); SiLU;
    chunked state-space-duality scan (scalar A per head); gated RMSNorm (z gate); out_proj.

Unchanged from the training code except that one intermediate einsum whose result was never used is removed
(outputs are identical).
"""
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNormGated(nn.Module):
    """Mamba-2 output norm: RMSNorm with a SiLU(z) gate applied before the norm."""
    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x, z):
        x = x * F.silu(z)
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return (x * self.weight.float()).to(z.dtype)


def segsum(x):
    """Stable segment sum for the SSD scan. x: (..., T) -> (..., T, T) lower-triangular cumulative sums of log-decays."""
    T = x.size(-1)
    x = x[..., None].expand(*x.shape, T)
    mask = torch.tril(torch.ones(T, T, device=x.device, dtype=bool), -1)
    x = x.masked_fill(~mask, 0)
    x = x.cumsum(-2)
    mask = torch.tril(torch.ones(T, T, device=x.device, dtype=bool), 0)
    return x.masked_fill(~mask, float("-inf"))


def ssd_chunk_scan(x, dt, A, B, C, chunk=64, return_state=False):
    """Chunked state-space-duality scan. x: (b, l, h, p), dt: (b, l, h), A: (h,), B / C: (b, l, h, n) -> y: (b, l, h, p)."""
    b, l, h, p = x.shape
    n = B.size(-1)
    pad = (chunk - l % chunk) % chunk
    if pad:
        x = F.pad(x, (0, 0, 0, 0, 0, pad))
        dt = F.pad(dt, (0, 0, 0, pad))
        B = F.pad(B, (0, 0, 0, 0, 0, pad))
        C = F.pad(C, (0, 0, 0, 0, 0, pad))
    L = x.size(1)
    c = L // chunk
    x, dt, B, C = (t.reshape(b, c, chunk, *t.shape[2:]) for t in (x, dt, B, C))

    dA = dt * A                                   # (b, c, chunk, h)
    dA = dA.permute(0, 3, 1, 2)                   # (b, h, c, chunk)
    dA_cum = dA.cumsum(-1)

    # 1) intra-chunk (diagonal) outputs
    Lmat = torch.exp(segsum(dA))                  # (b, h, c, chunk, chunk)
    CB = torch.einsum("bclhn,bcshn->bhcls", C, B)
    xdt = x * dt[..., None]
    Y_diag = torch.einsum("bhcls,bcshp->bclhp", CB * Lmat, xdt)

    # 2) chunk states
    decay_states = torch.exp(dA_cum[..., -1:] - dA_cum)
    states = torch.einsum("bclhn,bhcl,bclhp->bchpn", B, decay_states, xdt)
    # 3) inter-chunk recurrence over chunk states
    chunk_decay = torch.exp(dA_cum[..., -1])
    outs = []
    prev = torch.zeros(b, h, p, n, device=x.device, dtype=x.dtype)
    for i in range(c):
        outs.append(prev)
        prev = prev * chunk_decay[:, :, i, None, None] + states[:, i]
    state_in = torch.stack(outs, dim=1)

    # 4) inter-chunk (off-diagonal) outputs
    state_decay = torch.exp(dA_cum)
    Y_off = torch.einsum("bclhn,bchpn,bhcl->bclhp", C, state_in, state_decay)

    Y = (Y_diag + Y_off).reshape(b, L, h, p)
    if return_state:
        return Y[:, :l], prev                     # prev = state after the final chunk
    return Y[:, :l]


class Mamba2Portable(nn.Module):
    def __init__(self, d_model, d_state=128, d_conv=4, expand=2, headdim=64, chunk=64):
        super().__init__()
        self.d_model = d_model
        self.d_inner = expand * d_model
        self.headdim = headdim
        assert self.d_inner % headdim == 0
        self.nheads = self.d_inner // headdim
        self.d_state = d_state
        self.d_conv = d_conv
        self.chunk = chunk

        d_in_proj = 2 * self.d_inner + 2 * d_state + self.nheads
        self.in_proj = nn.Linear(d_model, d_in_proj, bias=False)
        conv_dim = self.d_inner + 2 * d_state
        self.conv1d = nn.Conv1d(conv_dim, conv_dim, d_conv, groups=conv_dim, padding=d_conv - 1, bias=True)
        self.dt_bias = nn.Parameter(torch.zeros(self.nheads))
        A = torch.arange(1, self.nheads + 1, dtype=torch.float32)
        self.A_log = nn.Parameter(torch.log(A))
        self.D = nn.Parameter(torch.ones(self.nheads))
        self.norm = RMSNormGated(self.d_inner)
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)

    def forward(self, u, return_state=False):
        b, l, _ = u.shape
        zxbcdt = self.in_proj(u)
        z, xBC, dt = torch.split(zxbcdt, [self.d_inner, self.d_inner + 2 * self.d_state, self.nheads], dim=-1)

        conv_in = xBC.transpose(1, 2)                                   # (b, cd, l)
        conv_tail = F.pad(conv_in, (self.d_conv - 1, 0))[..., -(self.d_conv - 1):]
        xBC = self.conv1d(conv_in)[..., :l].transpose(1, 2)
        xBC = F.silu(xBC)
        x, B, C = torch.split(xBC, [self.d_inner, self.d_state, self.d_state], dim=-1)

        dt = F.softplus(dt + self.dt_bias)                              # (b, l, h)
        A = -torch.exp(self.A_log)                                      # (h,)
        x = x.reshape(b, l, self.nheads, self.headdim)
        Bx = B[:, :, None, :].expand(b, l, self.nheads, self.d_state)
        Cx = C[:, :, None, :].expand(b, l, self.nheads, self.d_state)

        if return_state:
            y, ssm_state = ssd_chunk_scan(x, dt, A, Bx, Cx, chunk=self.chunk, return_state=True)
        else:
            y = ssd_chunk_scan(x, dt, A, Bx, Cx, chunk=self.chunk)
        y = y + x * self.D[None, None, :, None]
        y = y.reshape(b, l, self.d_inner)
        y = self.norm(y, z)
        out = self.out_proj(y)
        if return_state:
            return out, conv_tail, ssm_state.float()
        return out

    @torch.no_grad()
    def step(self, u, conv_state, ssm_state):
        """One token. u: (b, 1, d_model); conv_state: (b, conv_dim, d_conv - 1); ssm_state: (b, nheads, headdim, d_state) fp32."""
        b = u.shape[0]
        zxbcdt = self.in_proj(u.squeeze(1))
        z, xBC, dt = torch.split(zxbcdt, [self.d_inner, self.d_inner + 2 * self.d_state, self.nheads], dim=-1)

        buf = torch.cat([conv_state, xBC.unsqueeze(-1)], dim=-1)       # (b, cd, d_conv)
        w = self.conv1d.weight.squeeze(1)
        xBC = (buf * w).sum(-1)
        if self.conv1d.bias is not None:
            xBC = xBC + self.conv1d.bias
        xBC = F.silu(xBC)
        conv_state = buf[..., 1:]
        x, B, C = torch.split(xBC, [self.d_inner, self.d_state, self.d_state], dim=-1)

        dt = F.softplus(dt + self.dt_bias)                              # (b, h)
        A = -torch.exp(self.A_log)
        x = x.reshape(b, self.nheads, self.headdim)
        decay = torch.exp(A[None, :] * dt).float()
        dBx = dt[..., None, None].float() * B[:, None, None, :].float() * x[..., None].float()
        ssm_state = ssm_state * decay[..., None, None] + dBx
        y = (ssm_state * C[:, None, None, :].float()).sum(-1)
        y = y.to(x.dtype) + x * self.D[None, :, None]
        y = y.reshape(b, self.d_inner)
        y = self.norm(y.unsqueeze(1), z.unsqueeze(1))
        return self.out_proj(y), conv_state, ssm_state

    @torch.no_grad()
    def step_(self, u, conv_state, ssm_state):
        """As step(), but writes the new states into the buffers passed in (constant addresses for CUDA graphs)."""
        out, c_new, s_new = self.step(u, conv_state, ssm_state)
        conv_state.copy_(c_new)
        ssm_state.copy_(s_new)
        return out

    def init_state(self, b, device, dtype):
        conv_dim = self.d_inner + 2 * self.d_state
        # The SSM state stays fp32: the state handed over from the chunked-scan prefill carries more precision than a bf16 step.
        return (torch.zeros(b, conv_dim, self.d_conv - 1, device=device, dtype=dtype),
                torch.zeros(b, self.nheads, self.headdim, self.d_state, device=device, dtype=torch.float32))
