"""SymHybrid on Apple silicon (MLX): load the released files and generate text.

    from symhybrid.mlx import SymHybridMLXLM
    lm = SymHybridMLXLM()                                # MLX 8-bit by default
    print(lm.ask("A shop sells pens at 3 for $2. How much do 12 pens cost?", calculator=True))
"""
import random
import numpy as np
import mlx.core as mx
from ..hub import model_dir, read_json, keep_ids, tokenizer, stop_ids, DEFAULT_REPO
from ..text import decode_loop, cut_answer, qa_prompt, sample_numpy, RECOMMENDED
from .model import load_dir, new_cache


class SymHybridMLXLM:
    def __init__(self, path_or_repo=DEFAULT_REPO, fmt="mlx8", revision=None):
        self.dir = model_dir(path_or_repo, fmt, revision)
        self.cfg = read_json(self.dir, "config.json")
        self.K = keep_ids(self.dir)
        self.NEW = {o: i for i, o in enumerate(self.K)}
        self.tok = tokenizer(self.dir)
        self.stop = stop_ids(self.tok)
        self.fmt = fmt
        self.model = load_dir(self.dir, fmt)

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

    def _picker(self, temperature, top_k, top_p, seed):
        if temperature <= 0:
            return lambda lg: self.K[mx.argmax(lg).item()]
        rng = np.random.default_rng(random.randrange(2 ** 31) if seed is None else seed)
        return lambda lg: self.K[sample_numpy(np.array(lg.astype(mx.float32)), temperature, top_k, top_p, rng)]

    def generate(self, prompt, max_new_tokens=400, temperature=None, top_k=RECOMMENDED["top_k"], top_p=RECOMMENDED["top_p"],
                 seed=None, calculator=False, stop_strings=("\nQ:", "\nQuestion:"), hash_rule=False):
        """As symhybrid.SymHybridLM.generate."""
        if temperature is None:
            temperature = 0.0 if calculator else RECOMMENDED["temperature"]
        ids = self.encode(prompt)
        m = self.model
        state = {"cache": new_cache(m)}
        pick = self._picker(temperature, top_k, top_p, seed)

        def feed(t):
            return m.step(mx.array([[self.NEW[t]]]), state["cache"])[0, -1]

        def snapshot():                                        # MLX arrays never change in place
            c = state["cache"]
            return [k.offset for k in c["kv"]], dict(c["wing"])

        def restore(s):
            c = state["cache"]
            for k, off in zip(c["kv"], s[0]):
                k.offset = off
            c["wing"] = dict(s[1])

        first = pick(m.prefill(mx.array([[self.NEW[t] for t in ids]]), state["cache"])[0, -1])
        out, log = decode_loop(first, feed, pick, self.decode, self._insert, snapshot, restore, max_new_tokens=max_new_tokens,
                               calculator=calculator, stop_ids=self.stop, stop_strings=stop_strings, hash_rule=hash_rule)
        text = self.decode(out)
        return {"text": text, "answer": cut_answer(text), "tokens": len(out), "calculator": log}

    def ask(self, question, **kw):
        return self.generate(qa_prompt(question), **kw)["answer"]
