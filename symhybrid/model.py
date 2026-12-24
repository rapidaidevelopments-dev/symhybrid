"""SymHybrid: Mamba-2 wings around a Qwen3 attention core.

front = 20 Mamba-2 blocks + GND | core = 28 Qwen3 decoder layers (transformers) | back = GND + 20 Mamba-2 blocks,
then the final norm and a head tied to the token embedding. The arithmetic is the training code's; only the training
helpers, activation checkpointing and an unused looped variant are left out.
"""
from __future__ import annotations
import torch
import torch.nn as nn
from .mamba2 import Mamba2Portable as Mamba2

WING_EXPAND = 2


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        dtype = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return (x * self.weight.float()).to(dtype)


class GND(nn.Module):
    """Gated bridge between a Mamba wing and the attention core: x + proj(RMSNorm(x)) * SiLU(gate(RMSNorm(x)))."""
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.norm = RMSNorm(dim, eps)
        self.proj = nn.Linear(dim, dim, bias=False)
        self.gate = nn.Linear(dim, dim, bias=False)

    def forward(self, x):
        h = self.norm(x)
        return x + self.proj(h) * torch.nn.functional.silu(self.gate(h))


class Mamba2Block(nn.Module):
    def __init__(self, dim, d_state=128, d_conv=4, expand=WING_EXPAND, headdim=64, eps=1e-6):
        super().__init__()
        self.norm = RMSNorm(dim, eps)
        self.mixer = Mamba2(d_model=dim, d_state=d_state, d_conv=d_conv, expand=expand, headdim=headdim)

    def forward(self, x):
        return x + self.mixer(self.norm(x))


class SymHybrid(nn.Module):
    def __init__(self, qwen_core, embed, final_norm, lm_head, dim=1024, wing_mamba=20, rotary_emb=None):
        super().__init__()
        assert len(qwen_core) == 28, f"core must be 28 layers, got {len(qwen_core)}"
        self.embed = embed
        self.rotary_emb = rotary_emb
        self.front = nn.ModuleList([Mamba2Block(dim) for _ in range(wing_mamba)] + [GND(dim)])
        self.core = qwen_core
        self.back = nn.ModuleList([GND(dim)] + [Mamba2Block(dim) for _ in range(wing_mamba)])
        self.final_norm = final_norm
        self.lm_head = lm_head

    def forward(self, input_ids, attention_mask=None, position_ids=None):
        """Whole sequence, no cache. Returns logits (b, T, vocab)."""
        x = self.embed(input_ids)
        B, T, _ = x.shape
        if position_ids is None:
            position_ids = torch.arange(T, device=x.device).unsqueeze(0).expand(B, -1)
        pos_emb = self.rotary_emb(x, position_ids)
        min_val = torch.finfo(x.dtype).min                       # additive causal mask [B, 1, T, T], as the stock Qwen3 model
        causal = torch.full((T, T), min_val, device=x.device, dtype=x.dtype)
        causal = torch.triu(causal, diagonal=1)
        causal = causal[None, None, :, :].expand(B, 1, T, T)
        for blk in self.front:
            x = blk(x)
        for layer in self.core:
            out = layer(x, attention_mask=causal, position_ids=position_ids, position_embeddings=pos_emb)
            x = out[0] if isinstance(out, tuple) else out
        for blk in self.back:
            x = blk(x)
        x = self.final_norm(x)
        return self.lm_head(x)


# ---- cached decoding: the Mamba wings carry (conv, ssm) state, the core a key / value cache ----

def _block_step(block, x, conv_state, ssm_state):
    h = block.norm(x)
    out, conv_state, ssm_state = block.mixer.step(h, conv_state, ssm_state)
    return x + out, conv_state, ssm_state


@torch.no_grad()
def symhybrid_step(self, input_ids, cache):
    """One token through the whole stack. input_ids: (b, 1)."""
    x = self.embed(input_ids)
    pos = cache["pos"]
    B = x.shape[0]
    inplace = cache.get("static", False)
    for i, blk in enumerate(self.front):
        if hasattr(blk, "mixer"):
            cs, ss = cache["wings"][("front", i)]
            if inplace:
                x = x + blk.mixer.step_(blk.norm(x), cs, ss)
            else:
                x, c, s = _block_step(blk, x, cs, ss)
                cache["wings"][("front", i)] = (c, s)
        else:
            x = blk(x)
    kv = cache["kv"]
    if cache.get("static", False):
        pid = kv.pos.view(1, 1).expand(B, 1)
        ar = torch.arange(kv.max_len, device=x.device).view(1, 1, 1, -1)
        mv = torch.finfo(x.dtype).min
        amask = torch.where(ar <= kv.pos.view(1, 1, 1, 1),
                            torch.zeros((), device=x.device, dtype=x.dtype),
                            torch.full((), mv, device=x.device, dtype=x.dtype))
    else:
        pid = torch.full((B, 1), pos, device=x.device, dtype=torch.long)
        amask = None
    pe = self.rotary_emb(x, pid)
    for layer in self.core:
        o = layer(x, attention_mask=amask, position_ids=pid, position_embeddings=pe, past_key_values=cache["kv"], use_cache=True)
        x = o[0] if isinstance(o, tuple) else o
    if cache.get("static", False):
        kv.pos.add_(1)
    for i, blk in enumerate(self.back):
        if hasattr(blk, "mixer"):
            cs, ss = cache["wings"][("back", i)]
            if inplace:
                x = x + blk.mixer.step_(blk.norm(x), cs, ss)
            else:
                x, c, s = _block_step(blk, x, cs, ss)
                cache["wings"][("back", i)] = (c, s)
        else:
            x = blk(x)
    cache["pos"] = pos + 1
    return self.lm_head(self.final_norm(x))


@torch.no_grad()
def symhybrid_prefill(self, input_ids, cache):
    """Read a prompt with the batch path, capturing the wing states and filling the key / value cache. Returns logits for the prompt."""
    x = self.embed(input_ids)
    B, T, _ = x.shape
    for i, blk in enumerate(self.front):
        if hasattr(blk, "mixer"):
            h = blk.norm(x)
            out, cs, ss = blk.mixer(h, return_state=True)
            x = x + out
            c0, s0 = cache["wings"][("front", i)]
            c0.copy_(cs); s0.copy_(ss)                            # in place: a captured CUDA graph holds these tensors
        else:
            x = blk(x)
    pid = torch.arange(T, device=x.device).unsqueeze(0).expand(B, -1)
    pe = self.rotary_emb(x, pid)
    mv = torch.finfo(x.dtype).min
    causal = torch.triu(torch.full((T, T), mv, device=x.device, dtype=x.dtype), 1)
    causal = causal[None, None].expand(B, 1, T, T)
    for layer in self.core:
        o = layer(x, attention_mask=causal, position_ids=pid, position_embeddings=pe, past_key_values=cache["kv"], use_cache=True)
        x = o[0] if isinstance(o, tuple) else o
    for i, blk in enumerate(self.back):
        if hasattr(blk, "mixer"):
            h = blk.norm(x)
            out, cs, ss = blk.mixer(h, return_state=True)
            x = x + out
            c0, s0 = cache["wings"][("back", i)]
            c0.copy_(cs); s0.copy_(ss)
        else:
            x = blk(x)
    cache["pos"] = T
    if hasattr(cache["kv"], "pos"):
        cache["kv"].pos.fill_(T)
    return self.lm_head(self.final_norm(x))


class StaticKV:
    """Fixed-shape key / value storage (written by index), so one decode step can be captured as a CUDA graph."""
    def __init__(self, n_layers, b, n_kv_heads, head_dim, max_len, device, dtype):
        self.k = [torch.zeros(b, n_kv_heads, max_len, head_dim, device=device, dtype=dtype) for _ in range(n_layers)]
        self.v = [torch.zeros(b, n_kv_heads, max_len, head_dim, device=device, dtype=dtype) for _ in range(n_layers)]
        self.pos = torch.zeros(1, device=device, dtype=torch.long)
        self.max_len = max_len

    def update(self, key, value, layer_idx, cache_kwargs=None):
        n = key.shape[2]
        if n > 1:                                                # prefill
            p = int(self.pos.item())
            self.k[layer_idx][:, :, p:p + n] = key
            self.v[layer_idx][:, :, p:p + n] = value
            return self.k[layer_idx][:, :, :p + n], self.v[layer_idx][:, :, :p + n]
        idx = self.pos.view(1)                                   # decode: tensor index, graph-recordable
        self.k[layer_idx].index_copy_(2, idx, key)
        self.v[layer_idx].index_copy_(2, idx, value)
        return self.k[layer_idx], self.v[layer_idx]

    def get_seq_length(self, layer_idx=0):
        return int(self.pos.item())


def symhybrid_init_static_cache(self, b=1, max_len=2048, device="cuda", dtype=None):
    dtype = dtype or next(self.parameters()).dtype
    cfg = self.core[0].self_attn
    n_kv = getattr(cfg, "num_key_value_heads", None) or cfg.config.num_key_value_heads
    hd = getattr(cfg, "head_dim", None) or cfg.config.head_dim
    wings = {}
    for tag, mods in (("front", self.front), ("back", self.back)):
        for i, blk in enumerate(mods):
            if hasattr(blk, "mixer"):
                wings[(tag, i)] = blk.mixer.init_state(b, device, dtype)
    return {"wings": wings, "kv": StaticKV(len(self.core), b, n_kv, hd, max_len, device, dtype), "pos": 0, "static": True}


def symhybrid_reset_cache(self, cache):
    """Zero a static cache in place (addresses kept); stale keys / values are unreachable through the decode mask."""
    cache["kv"].pos.zero_()
    for cs, ss in cache["wings"].values():
        cs.zero_(); ss.zero_()
    cache["pos"] = 0
    return cache


SymHybrid.step = symhybrid_step
SymHybrid.prefill = symhybrid_prefill
SymHybrid.init_static_cache = symhybrid_init_static_cache
SymHybrid.reset_cache = symhybrid_reset_cache
