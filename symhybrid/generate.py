"""SymHybrid on CUDA (PyTorch): load the released files and generate text.

    from symhybrid import SymHybridLM
    lm = SymHybridLM()                                   # downloads rapidaidevelopments/SymHybrid-0.8B-Reasoner
    print(lm.ask("A shop sells pens at 3 for $2. How much do 12 pens cost?", calculator=True))

Formats: "bf16" (default), "fp8" (8-bit weights kept in memory; use compile=True for speed) and "fp8-dequant"
(8-bit file turned back into bf16 at load - the numbers the FP8 format was evaluated with).
"""
import os
import random
import torch
import torch.nn as nn
from . import attention                                   # registers the "hyb_mm32" attention with transformers
from . import quant8
from .hub import model_dir, read_json, keep_ids, tokenizer, stop_ids, DEFAULT_REPO
from .model import SymHybrid
from .text import decode_loop, cut_answer, qa_prompt, RECOMMENDED


def load_model(d, fmt="bf16", device="cuda"):
    """Build the network from qwen3_config.json (no Qwen weights are downloaded) and load the released weights."""
    from safetensors.torch import load_file
    from transformers import AutoModelForCausalLM, Qwen3Config
    cfg = read_json(d, "config.json")
    qcfg = Qwen3Config.from_json_file(os.path.join(d, "qwen3_config.json"))
    assert qcfg.hidden_size == cfg["d_model"] == 1024 and qcfg.num_hidden_layers == 28, "unexpected Qwen3 core configuration"
    qwen = AutoModelForCausalLM.from_config(qcfg)         # randomly initialised layers; every weight is replaced below
    V, D = cfg["vocab_size"], qcfg.hidden_size
    emb = nn.Embedding(V, D)
    head = nn.Linear(D, V, bias=False)
    head.weight = emb.weight
    m = SymHybrid(qwen_core=qwen.model.layers, embed=emb, final_norm=qwen.model.norm, lm_head=head, dim=D, wing_mamba=20,
                  rotary_emb=qwen.model.rotary_emb)
    del qwen
    m = m.to(device=device, dtype=torch.bfloat16)
    m.back = nn.ModuleList(list(m.back)[:cfg["back_layers"]])
    assert len(m.front) == cfg["front_layers"] and len(m.core) == cfg["core_layers"] and len(m.back) == cfg["back_layers"]
    if fmt == "bf16":
        sd = load_file(os.path.join(d, "model.safetensors"), device=device)
    elif fmt in ("fp8", "fp8-dequant"):
        q8 = load_file(os.path.join(d, "model.fp8.safetensors"), device=device)
        sd = quant8.dequantised(q8) if fmt == "fp8-dequant" else quant8.plain_part(q8)
    else:
        raise ValueError(f"unknown format {fmt!r} (bf16, fp8, fp8-dequant)")
    missing, unexpected = m.load_state_dict(sd, strict=False)
    del sd
    if unexpected:
        raise RuntimeError(f"unexpected tensors in the weights file: {unexpected[:5]}")
    if fmt == "fp8":
        swapped, other = quant8.swap_in(m, q8)
        del q8
        missing = [k for k in missing if k not in swapped and k not in other]
    if set(missing) - {"lm_head.weight"}:
        raise RuntimeError(f"tensors missing from the weights file: {sorted(set(missing) - {'lm_head.weight'})[:5]}")
    for c in {id(l.self_attn.config): l.self_attn.config for l in m.core}.values():
        try:
            c._attn_implementation = attention.IMPL
        except Exception:
            c._attn_implementation_internal = attention.IMPL
    m.requires_grad_(False)
    return m.eval()


class SymHybridLM:
    def __init__(self, path_or_repo=DEFAULT_REPO, fmt="bf16", device="cuda", max_len=2048, compile=False, revision=None):
        if not torch.cuda.is_available():
            raise RuntimeError("SymHybrid's PyTorch runner needs a CUDA GPU (fp32 / CPU is not supported). On Apple silicon use "
                               "symhybrid.mlx.SymHybridMLXLM.")
        self.dir = model_dir(path_or_repo, fmt, revision)
        self.cfg = read_json(self.dir, "config.json")
        self.K = keep_ids(self.dir)
        self.NEW = {o: i for i, o in enumerate(self.K)}
        self.KT = torch.tensor(self.K, device=device)
        self.tok = tokenizer(self.dir)
        self.stop = stop_ids(self.tok)
        self.fmt, self.device, self.max_len, self.compile = fmt, device, max_len, compile
        self.model = load_model(self.dir, fmt, device)
        self._g = None

    # ---- tokens ----
    def encode(self, text):
        ids = self.tok(text).input_ids
        bad = [t for t in ids if t not in self.NEW]
        if bad:
            raise ValueError(f"the prompt contains {len(bad)} token(s) outside the model's English vocabulary: "
                             f"{self.tok.convert_ids_to_tokens(bad[:5])}")
        return ids

    def _insert(self, text):
        ids = self.tok(text, add_special_tokens=False).input_ids
        return ids if all(t in self.NEW for t in ids) else None

    def decode(self, ids):
        return self.tok.decode(ids, skip_special_tokens=True)

    # ---- one decode step captured as a CUDA graph ----
    @torch.no_grad()
    def _setup(self):
        if self._g is not None:
            return
        m = self.model
        self.cache = c = m.init_static_cache(1, self.max_len, self.device)
        self.ts = torch.zeros(1, 1, dtype=torch.long, device=self.device)
        fn = m.step
        if self.compile:
            if self.fmt == "fp8":
                import torch._inductor.config as icfg
                icfg.coordinate_descent_tuning = True     # lets the compiler fuse the 8-bit rescaling into the matmuls
            fn = torch.compile(m.step, dynamic=False)
        warm = [self.NEW[t] for t in self.encode(qa_prompt("What is 2 + 3?"))]
        m.reset_cache(c)
        self.ts.copy_(m.prefill(torch.tensor([warm], device=self.device), c)[:, -1:].argmax(-1))
        st = torch.cuda.Stream()
        st.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(st):
            for _ in range(3):
                c["pos"] = 0
                fn(self.ts, c)
        torch.cuda.current_stream().wait_stream(st)
        torch.cuda.synchronize()
        self._g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self._g):
            c["pos"] = 0
            self._out = fn(self.ts, c)
        kv = c["kv"]
        self._state = [kv.pos] + [t for cs_ss in c["wings"].values() for t in cs_ss]
        self._snap = [t.clone() for t in self._state]

    def _feed(self, t):
        self.ts.fill_(self.NEW[t])
        self._g.replay()
        return self._out[:, -1]

    def _snapshot(self):
        for a, b in zip(self._snap, self._state):
            a.copy_(b)
        return True

    def _restore(self, _):
        for a, b in zip(self._snap, self._state):
            b.copy_(a)

    def _picker(self, temperature, top_k, top_p, seed):
        if temperature <= 0:
            return lambda lg: self.K[int(lg.argmax(-1))]
        gen = torch.Generator(device=self.device).manual_seed(random.randrange(2 ** 31) if seed is None else seed)

        def pick(lg):
            z = lg.float().view(-1) / max(temperature, 1e-4)
            v, i = z.topk(min(top_k, z.numel())) if top_k and top_k > 0 else z.sort(descending=True)
            p = torch.softmax(v, -1)
            p = p.masked_fill(p.cumsum(-1) - p > top_p, 0)
            return self.K[int(i[torch.multinomial(p / p.sum(), 1, generator=gen)])]
        return pick

    @torch.no_grad()
    def generate(self, prompt, max_new_tokens=400, temperature=None, top_k=RECOMMENDED["top_k"], top_p=RECOMMENDED["top_p"],
                 seed=None, calculator=False, stop_strings=("\nQ:", "\nQuestion:"), hash_rule=False):
        """Continue `prompt` (raw text, e.g. "Q: ...\\nA:"). temperature None = greedy with the calculator, 0.8 without.
        Returns {"text": everything generated, "answer": text cut by the stop rule, "tokens": n, "calculator": log}."""
        if temperature is None:
            temperature = 0.0 if calculator else RECOMMENDED["temperature"]
        ids = self.encode(prompt)
        if len(ids) + max_new_tokens > self.max_len:
            raise ValueError(f"prompt ({len(ids)} tokens) + max_new_tokens ({max_new_tokens}) exceeds max_len {self.max_len}")
        self._setup()
        m, c = self.model, self.cache
        pick = self._picker(temperature, top_k, top_p, seed)
        m.reset_cache(c)
        first = pick(m.prefill(torch.tensor([[self.NEW[t] for t in ids]], device=self.device), c)[:, -1])
        out, log = decode_loop(first, self._feed, pick, self.decode, self._insert, self._snapshot, self._restore,
                               max_new_tokens=max_new_tokens, calculator=calculator, stop_ids=self.stop,
                               stop_strings=stop_strings, hash_rule=hash_rule)
        text = self.decode(out)
        return {"text": text, "answer": cut_answer(text), "tokens": len(out), "calculator": log}

    def ask(self, question, **kw):
        """Question in, answer out, in the model's "Q: ... A:" format with the stop rule applied."""
        return self.generate(qa_prompt(question), **kw)["answer"]
