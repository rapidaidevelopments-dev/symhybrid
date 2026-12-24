"""SymHybrid in MLX (Apple silicon): a line-for-line port of symhybrid/model.py + mamba2.py.

front = 20 Mamba-2 blocks + GND, core = 28 Qwen3 layers (mlx-lm), back = GND + 20 Mamba-2 blocks, final RMSNorm, head
tied to the embedding. Casts follow the PyTorch code: activations bf16, every RMSNorm in fp32, SSM state fp32. Where
PyTorch's bf16 rounding order cannot be copied (chunked scan, cumsum, einsum) the work is done in fp32 and rounded
where PyTorch rounds its result.
"""
import json
import os
import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.qwen3 import ModelArgs, TransformerBlock

F32, BF16 = mx.float32, mx.bfloat16
def f32(t): return t.astype(F32)
def silu_bf(t): t = f32(t); return (t * mx.sigmoid(t)).astype(BF16)            # torch F.silu on bf16: one rounding
def exp_bf(t): return mx.exp(f32(t)).astype(BF16)

class RMSNormF(nn.Module):                     # model.RMSNorm: fp32, weight multiplied in fp32, then cast
    def __init__(self, dim, eps=1e-6):
        super().__init__(); self.weight = mx.ones((dim,)); self.eps = eps
    def __call__(self, x):
        h = f32(x); h = h * mx.rsqrt((h * h).mean(-1, keepdims=True) + self.eps)
        return (h * f32(self.weight)).astype(x.dtype)

class QwenFinalNorm(nn.Module):                # HF Qwen3RMSNorm: normalise in fp32, cast, then multiply weight in bf16
    def __init__(self, dim, eps=1e-6):
        super().__init__(); self.weight = mx.ones((dim,)); self.eps = eps
    def __call__(self, x):
        h = f32(x); h = h * mx.rsqrt((h * h).mean(-1, keepdims=True) + self.eps)
        return self.weight * h.astype(x.dtype)

class GatedNorm(nn.Module):                    # mamba2.RMSNormGated (eps 1e-5): x * silu(z) in bf16 first
    def __init__(self, dim, eps=1e-5):
        super().__init__(); self.weight = mx.ones((dim,)); self.eps = eps
    def __call__(self, x, z):
        h = f32(x * silu_bf(z)); h = h * mx.rsqrt((h * h).mean(-1, keepdims=True) + self.eps)
        return (h * f32(self.weight)).astype(z.dtype)

class GND(nn.Module):
    def __init__(self, dim=1024):
        super().__init__(); self.norm = RMSNormF(dim); self.proj = nn.Linear(dim, dim, bias=False); self.gate = nn.Linear(dim, dim, bias=False)
    def __call__(self, x):
        h = self.norm(x); return x + self.proj(h) * silu_bf(self.gate(h))

class Conv(nn.Module):                         # holds torch's depthwise Conv1d parameters: weight (C, 1, K), bias (C,)
    def __init__(self, c, k):
        super().__init__(); self.weight = mx.zeros((c, 1, k)); self.bias = mx.zeros((c,))

def segsum(x):                                 # (..., T) -> (..., T, T)
    T = x.shape[-1]
    xe = mx.broadcast_to(x[..., None], (*x.shape, T))
    xe = mx.where(mx.tril(mx.ones((T, T), dtype=mx.bool_), k=-1), xe, 0.0)
    xe = mx.cumsum(xe, axis=-2)
    return mx.where(mx.tril(mx.ones((T, T), dtype=mx.bool_), k=0), xe, -mx.inf)

def ssd_chunk_scan(x, dt, A, B, C, chunk=64):  # fp32 in, fp32 out; returns (y, final state)
    b, l, h, p = x.shape; n = B.shape[-1]; pad = (chunk - l % chunk) % chunk
    if pad:
        x = mx.pad(x, [(0, 0), (0, pad), (0, 0), (0, 0)]); dt = mx.pad(dt, [(0, 0), (0, pad), (0, 0)])
        B = mx.pad(B, [(0, 0), (0, pad), (0, 0), (0, 0)]); C = mx.pad(C, [(0, 0), (0, pad), (0, 0), (0, 0)])
    c = (l + pad) // chunk
    x, B, C = (t.reshape(b, c, chunk, h, -1) for t in (x, B, C)); dt = dt.reshape(b, c, chunk, h)
    dA = (dt * A).transpose(0, 3, 1, 2); dA_cum = mx.cumsum(dA, axis=-1)               # (b,h,c,chunk)
    CB = mx.einsum("bclhn,bcshn->bhcls", C, B); xdt = x * dt[..., None]
    Y_diag = mx.einsum("bhcls,bcshp->bclhp", CB * mx.exp(segsum(dA)), xdt)
    states = mx.einsum("bclhn,bhcl,bclhp->bchpn", B, mx.exp(dA_cum[..., -1:] - dA_cum), xdt)
    chunk_decay = mx.exp(dA_cum[..., -1]); prev = mx.zeros((b, h, p, n), dtype=F32); outs = []
    for i in range(c):
        outs.append(prev); prev = prev * chunk_decay[:, :, i, None, None] + states[:, i]
    Y_off = mx.einsum("bclhn,bchpn,bhcl->bclhp", C, mx.stack(outs, axis=1), mx.exp(dA_cum))
    return (Y_diag + Y_off).reshape(b, c * chunk, h, p)[:, :l], prev

class Mixer(nn.Module):                        # Mamba2Portable (d 1024, expand 2, 32 heads x 64, d_state 128)
    def __init__(self, d=1024, n=128, k=4, expand=2, hd=64):
        super().__init__()
        self.di, self.n, self.k, self.hd = expand * d, n, k, hd; self.h = self.di // hd; cd = self.di + 2 * n
        self.in_proj = nn.Linear(d, 2 * self.di + 2 * n + self.h, bias=False); self.conv1d = Conv(cd, k)
        self.dt_bias = mx.zeros((self.h,)); self.A_log = mx.zeros((self.h,)); self.D = mx.ones((self.h,))
        self.norm = GatedNorm(self.di); self.out_proj = nn.Linear(self.di, d, bias=False)
    def _split(self, zxbcdt):
        return mx.split(zxbcdt, [self.di, 2 * self.di + 2 * self.n], axis=-1)
    def __call__(self, u):                     # whole sequence -> (out, conv_state (b, k-1, cd), ssm_state fp32)
        b, l, _ = u.shape
        z, xBC, dt = self._split(self.in_proj(u))
        w = f32(self.conv1d.weight[:, 0, :]); xp = mx.pad(xBC, [(0, 0), (self.k - 1, 0), (0, 0)])
        acc = sum(f32(xp[:, j:j + l, :]) * w[:, j] for j in range(self.k))                  # cuDNN: fp32 accumulate, bias inside
        xBC = silu_bf((acc + f32(self.conv1d.bias)).astype(BF16))
        x, B, C = mx.split(xBC, [self.di, self.di + self.n], axis=-1)
        dt = nn.softplus(f32(dt + self.dt_bias)).astype(BF16); A = (-mx.exp(f32(self.A_log))).astype(BF16)
        xh = x.reshape(b, l, self.h, self.hd)
        Bx = mx.broadcast_to(f32(B)[:, :, None, :], (b, l, self.h, self.n)); Cx = mx.broadcast_to(f32(C)[:, :, None, :], (b, l, self.h, self.n))
        y, state = ssd_chunk_scan(f32(xh), f32(dt), f32(A), Bx, Cx)
        y = y.astype(BF16) + xh * self.D[None, None, :, None]
        out = self.out_proj(self.norm(y.reshape(b, l, self.di), z))
        return out, xp[:, -(self.k - 1):, :], state
    def step(self, u, conv_state, ssm_state):  # u (b, 1, d) -> (out (b, 1, d), conv_state, ssm_state)
        b = u.shape[0]
        z, xBC, dt = self._split(self.in_proj(u[:, 0]))
        buf = mx.concatenate([conv_state, xBC[:, None, :]], axis=1)                         # (b, k, cd)
        xBC = f32(buf * self.conv1d.weight[:, 0, :].T[None]).sum(1).astype(BF16) + self.conv1d.bias
        xBC = silu_bf(xBC); conv_state = buf[:, 1:, :]
        x, B, C = mx.split(xBC, [self.di, self.di + self.n], axis=-1)
        dt = nn.softplus(f32(dt + self.dt_bias)).astype(BF16); A = (-mx.exp(f32(self.A_log))).astype(BF16)
        x = x.reshape(b, self.h, self.hd)
        decay = f32(exp_bf(A[None, :] * dt))                                                  # (b, h)
        dBx = f32(dt)[..., None, None] * f32(B)[:, None, None, :] * f32(x)[..., None]      # (b, h, p, n)
        ssm_state = ssm_state * decay[..., None, None] + dBx
        y = (ssm_state * f32(C)[:, None, None, :]).sum(-1).astype(BF16) + x * self.D[None, :, None]
        out = self.out_proj(self.norm(y.reshape(b, 1, self.di), z[:, None, :]))
        return out, conv_state, ssm_state

class MambaBlock(nn.Module):
    def __init__(self, d=1024):
        super().__init__(); self.norm = RMSNormF(d); self.mixer = Mixer(d)

class SymHybridMLX(nn.Module):
    def __init__(self, args, vocab, n_back_mamba):
        super().__init__()
        self.embed = nn.Embedding(vocab, args.hidden_size)
        self.front = [MambaBlock() for _ in range(20)] + [GND()]
        self.core = [TransformerBlock(args) for _ in range(args.num_hidden_layers)]
        self.back = [GND()] + [MambaBlock() for _ in range(n_back_mamba)]
        self.final_norm = QwenFinalNorm(args.hidden_size, args.rms_norm_eps)
    def _wings(self, mods, x, cache, tag, mode):
        for i, blk in enumerate(mods):
            if isinstance(blk, GND): x = blk(x); continue
            if mode == "step":
                cs, ss = cache["wing"][(tag, i)]; out, cs, ss = blk.mixer.step(blk.norm(x), cs, ss)
            else:
                out, cs, ss = blk.mixer(blk.norm(x))
            if cache is not None: cache["wing"][(tag, i)] = (cs, ss)
            x = x + out
        return x
    def _run(self, ids, cache, mode):
        x = self.embed(ids); T = x.shape[1]
        mask = None if mode == "step" else nn.MultiHeadAttention.create_additive_causal_mask(T).astype(x.dtype)
        x = self._wings(self.front, x, cache, "front", mode)
        for j, layer in enumerate(self.core): x = layer(x, mask, None if cache is None else cache["kv"][j])
        x = self._wings(self.back, x, cache, "back", mode)
        return self.embed.as_linear(self.final_norm(x))
    def __call__(self, ids): return self._run(ids, None, "full")           # whole sequence, no cache
    def prefill(self, ids, cache): return self._run(ids, cache, "prefill")  # fills the key / value cache + wing states
    def step(self, ids, cache): return self._run(ids, cache, "step")        # one token per row

def new_cache(model):
    from mlx_lm.models.cache import KVCache
    try: kv = [KVCache() for _ in model.core]
    except TypeError: kv = [KVCache(128, 8) for _ in model.core]
    return {"kv": kv, "wing": {}}

def load_dir(d, fmt="mlx8"):
    """fmt "mlx8": model.mlx8.safetensors (8-bit, affine, group 64) | "mlx-bf16": model.safetensors."""
    with open(os.path.join(d, "qwen3_config.json")) as f: args = ModelArgs.from_dict(json.load(f))
    if fmt == "mlx8":
        with open(os.path.join(d, "config.mlx8.json")) as f: cfg = json.load(f)
        q = cfg["quantization"]
        m = SymHybridMLX(args, cfg["vocab_size"], cfg["back_layers"] - 1)
        nn.quantize(m, group_size=q["group_size"], bits=q["bits"])
        W = mx.load(os.path.join(d, "model.mlx8.safetensors"))
    elif fmt == "mlx-bf16":
        W = mx.load(os.path.join(d, "model.safetensors"))
        nb = len({k.split(".")[1] for k in W if k.startswith("back.") and ".mixer." in k})
        m = SymHybridMLX(args, W["embed.weight"].shape[0], nb)
    else:
        raise ValueError(f"unknown format {fmt!r} (mlx8, mlx-bf16)")
    m.load_weights(list(W.items()), strict=True); mx.eval(m.parameters())
    return m
