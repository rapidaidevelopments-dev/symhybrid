"""8-bit weights: per-output-row symmetric FP8 (E4M3) with fp32 scales, as stored in model.fp8.safetensors.

Two ways to use the file:
- "fp8-dequant": every 8-bit matrix is turned back into bf16 at load (W = q * scale). These are the numbers the FP8
  format was evaluated with (GSM8K, equivalence checks); memory use is the same as bf16.
- "fp8": weight-only 8-bit modules keep the 8-bit matrices in GPU memory and rescale each output row. Fast with
  torch.compile; its results differ from "fp8-dequant" only by rounding order.
"""
import torch
import torch.nn.functional as F


class WO8(torch.nn.Module):
    def __init__(self, q, s, bias):
        super().__init__()
        self.register_buffer("q", q)
        self.register_buffer("s", s)
        self.bias = bias

    def forward(self, x):
        y = (F.linear(x, self.q.to(x.dtype)).float() * self.s).to(x.dtype)
        return y if self.bias is None else y + self.bias


class Q8Emb(torch.nn.Module):
    """Embedding rows dequantised on lookup."""
    def __init__(self, q, s):
        super().__init__()
        self.register_buffer("q", q)
        self.register_buffer("s", s)

    def forward(self, ids):
        return (self.q.view(torch.uint8)[ids].view(self.q.dtype).float() * self.s[ids][..., None]).to(torch.bfloat16)


def quantised_names(sd):
    return [k for k in sd if not k.endswith(".scale") and k + ".scale" in sd]


def dequantised(sd, dtype=torch.bfloat16):
    """State dict with every 8-bit matrix turned back into `dtype` (and the .scale entries dropped)."""
    out = {}
    for k, v in sd.items():
        if k.endswith(".scale") and k[:-6] in sd:
            continue
        out[k] = (v.float() * sd[k + ".scale"][:, None]).to(dtype) if k + ".scale" in sd else v
    return out


def plain_part(sd):
    """The tensors stored without quantisation (norms, Mamba A / D / dt, convolutions)."""
    q = set(quantised_names(sd))
    return {k: v for k, v in sd.items() if k not in q and not (k.endswith(".scale") and k[:-6] in q)}


def swap_in(model, sd):
    """Replace every quantised Linear (and the tied embedding / head) by its weight-only 8-bit module. Returns the names
    swapped and any quantised tensor that is not a Linear weight (copied in dequantised)."""
    swapped, other = [], []
    for k in quantised_names(sd):
        q, s, path = sd[k], sd[k + ".scale"], k.rsplit(".", 1)[0]
        if k == "embed.weight":
            model.embed, model.lm_head = Q8Emb(q, s), WO8(q, s, None)
            swapped.append(k)
            continue
        mod = model.get_submodule(path)
        if isinstance(mod, torch.nn.Linear) and k.endswith(".weight"):
            parent, _, child = path.rpartition(".")
            setattr(model.get_submodule(parent) if parent else model, child, WO8(q, s, mod.bias))
            swapped.append(k)
        else:
            with torch.no_grad():
                model.get_parameter(k).copy_((q.float() * s[:, None]).to(torch.bfloat16))
            other.append(k)
    return swapped, other
