"""The decode attention the model was evaluated with ("hyb_mm32"), registered with transformers.

Prompt reading (more than one query position) uses exact scaled-dot-product attention; one-token decode steps compute
the attention scores in fp32 with shared key / value heads. fp32 guard: PyTorch's fp32 memory-efficient attention
kernel gave wrong results for this model on an RTX 5080 (torch 2.7.0), so in fp32 the math kernel is forced. The
released model runs in bf16; fp32 is not a supported mode.
"""
import torch
import torch.nn.functional as F
from transformers import AttentionInterface

try:
    from torch.nn.attention import sdpa_kernel, SDPBackend
except Exception:                                    # older torch: no guard available
    sdpa_kernel = SDPBackend = None


def _sdpa(q, k, v, **kw):
    if q.dtype == torch.float32 and sdpa_kernel is not None:
        with sdpa_kernel(SDPBackend.MATH):
            return F.scaled_dot_product_attention(q, k, v, **kw)
    return F.scaled_dot_product_attention(q, k, v, **kw)


def _prep(msk, key, r):
    if msk is None:
        return None
    if msk.ndim == 4:
        msk = msk[:, :, :, : key.shape[-2]]
    if msk.shape[-2] > 1:
        msk = msk.repeat(1, 1, r, 1)
    return msk


def gqa_sdpa(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kw):
    b, hq, T, d = query.shape
    hkv = key.shape[1]
    r = hq // hkv
    if attention_mask is None:
        o = _sdpa(query, key, value, scale=scaling, is_causal=T > 1, enable_gqa=True)
        return o.transpose(1, 2).contiguous(), None
    o = _sdpa(query.reshape(b, hkv, r * T, d), key, value, attn_mask=_prep(attention_mask, key, r), scale=scaling)
    return o.reshape(b, hq, T, d).transpose(1, 2).contiguous(), None


def gqa_mm32(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kw):
    b, hq, T, d = query.shape
    hkv = key.shape[1]
    r = hq // hkv
    sc = scaling if scaling is not None else d ** -0.5
    s = torch.matmul(query.reshape(b, hkv, r * T, d).float(), key.float().transpose(-1, -2)) * sc
    msk = _prep(attention_mask, key, r)
    s = s.masked_fill(~msk, torch.finfo(s.dtype).min) if msk.dtype == torch.bool else s + msk.to(s.dtype)
    p = torch.softmax(s, dim=-1, dtype=torch.float32).to(value.dtype)
    return torch.matmul(p, value).reshape(b, hq, T, d).transpose(1, 2).contiguous(), None


def hyb_mm32(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kw):
    if query.shape[2] == 1 and attention_mask is not None:
        return gqa_mm32(module, query, key, value, attention_mask, scaling=scaling)
    return gqa_sdpa(module, query, key, value, attention_mask, scaling=scaling)


AttentionInterface.register("hyb_mm32", hyb_mm32)
IMPL = "hyb_mm32"
