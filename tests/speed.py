"""Decode speed, CUDA, batch 1: one decode step replayed as a CUDA graph (eager or torch.compile), and an end-to-end
generate() including sampling and text decoding.

    python tests/speed.py [--model DIR_OR_REPO] [--configs bf16,bf16+compile,fp8+compile] [--out r.json]
"""
import argparse, json, time
import torch
from symhybrid import SymHybridLM
from symhybrid.text import qa_prompt
from symhybrid.hub import DEFAULT_REPO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_REPO)
    ap.add_argument("--configs", default="bf16,bf16+compile,fp8+compile")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = {"torch": torch.__version__, "gpu": torch.cuda.get_device_name(0), "configs": {}}
    prompt = qa_prompt("Why do leaves change colour in autumn?")
    for conf in a.configs.split(","):
        fmt, comp = conf.split("+")[0], conf.endswith("+compile")
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        lm = SymHybridLM(a.model, fmt=fmt, compile=comp, max_len=2048)
        lm._setup()
        setup = time.time() - t0
        ids = [lm.NEW[t] for t in lm.encode(prompt)]
        x = torch.tensor([ids], device="cuda")
        with torch.no_grad():
            lm.model.reset_cache(lm.cache)
            torch.cuda.synchronize(); t1 = time.perf_counter()
            lm.model.prefill(x, lm.cache)
            torch.cuda.synchronize(); prefill_ms = (time.perf_counter() - t1) * 1000
            times = []
            for _ in range(3):
                lm.model.reset_cache(lm.cache)
                lm.model.prefill(x, lm.cache)
                for _ in range(16):
                    lm._g.replay()
                torch.cuda.synchronize(); t1 = time.perf_counter()
                for _ in range(256):
                    lm._g.replay()
                torch.cuda.synchronize(); times.append((time.perf_counter() - t1) * 1000 / 256)
        step_ms = sorted(times)[1]
        t1 = time.perf_counter()
        r = lm.generate(prompt, max_new_tokens=256, temperature=0.8, seed=0)
        e2e = (time.perf_counter() - t1) / r["tokens"] * 1000
        res = {"setup_s": setup, "prefill_ms": prefill_ms, "prompt_tokens": len(ids), "step_ms": step_ms, "tok_s": 1000 / step_ms,
               "generate_ms_per_token": e2e, "generate_tokens": r["tokens"], "peak_gb": torch.cuda.max_memory_allocated() / 1e9}
        out["configs"][conf] = res
        print(f"{conf:14s} decode step {step_ms:.2f} ms ({1000 / step_ms:.0f} tok/s) | generate() {e2e:.2f} ms/token incl. sampling "
              f"and text decoding | prefill {len(ids)} tokens {prefill_ms:.0f} ms | setup {setup:.0f}s | peak {res['peak_gb']:.2f} GB", flush=True)
        del lm
        torch.cuda.empty_cache()
        torch._dynamo.reset()
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
