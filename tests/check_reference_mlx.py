"""Install check, Apple silicon (MLX): the 8-bit model reproduces mlx8_reference.safetensors; both MLX formats are compared
with the CUDA bf16 reference.

    python tests/check_reference_mlx.py [--model DIR_OR_REPO] [--out result.json]
"""
import argparse, json, time
import mlx.core as mx
from symhybrid.mlx.model import load_dir, new_cache
from symhybrid.hub import model_dir, read_json, DEFAULT_REPO

REF = ("reference_logits.safetensors", "reference_prompts.json", "mlx8_reference.safetensors", "model.safetensors")


def vs_bf16(lc, R):
    lse = mx.logsumexp(lc, axis=-1)
    ids50 = R["top50_ids"].astype(mx.int32)
    lp50 = mx.take_along_axis(lc, ids50, axis=-1) - lse[..., None]
    pr = R["top50_logits"] - R["logsumexp"][..., None]
    return {"kl50": (mx.exp(pr) * (pr - lp50)).sum(-1).mean().item(), "top1": (mx.argmax(lc, -1) == ids50[..., 0]).astype(mx.float32).mean().item()}


def greedy(m, P, n_ref):
    G = []
    for ids, ref in zip(P["greedy_prompt_ids"], n_ref):
        c = new_cache(m)
        t = mx.argmax(m.prefill(mx.array([ids]), c)[:, -1], axis=-1)
        toks = []
        for _ in ref:
            toks.append(t.item())
            t = mx.argmax(m.step(mx.array([[toks[-1]]]), c)[:, -1], axis=-1)
        G.append(toks)
    return G


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_REPO)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = {"mlx": mx.__version__}
    d = model_dir(a.model, "mlx8", extra=REF)
    R = mx.load(f"{d}/reference_logits.safetensors")
    P = read_json(d, "reference_prompts.json")
    x = R["input_ids"].astype(mx.int32)
    # MLX 8-bit: exact reproduction of mlx8_reference.safetensors + comparison with the CUDA bf16 reference
    t0 = time.time()
    m = load_dir(d, "mlx8")
    Q = mx.load(f"{d}/mlx8_reference.safetensors")
    lc = m(x).astype(mx.float32)
    mx.eval(lc)
    top = mx.take_along_axis(lc, Q["top50_ids"].astype(mx.int32), axis=-1)
    r = {"argmax_equal": (mx.argmax(lc, -1) == Q["argmax"]).astype(mx.float32).mean().item(),
         "max_abs_top50": mx.abs(top - Q["top50_logits"]).max().item(),
         "max_abs_logsumexp": mx.abs(mx.logsumexp(lc, axis=-1) - Q["logsumexp"]).max().item(), **vs_bf16(lc, R)}
    G = greedy(m, P, Q["greedy_ids"].tolist())
    r["greedy_vs_mlx8_reference"] = [sum(a == b for g, h in zip(G, Q["greedy_ids"].tolist()) for a, b in zip(g, h)), sum(map(len, G))]
    exact = r["argmax_equal"] == 1.0 and r["max_abs_top50"] == 0 and r["max_abs_logsumexp"] == 0 and r["greedy_vs_mlx8_reference"][0] == r["greedy_vs_mlx8_reference"][1]
    r["verdict"] = "PASS (exact)" if exact else ("PASS (close)" if r["argmax_equal"] >= 0.99 else "FAIL")
    r["s"] = time.time() - t0
    out["mlx8"] = r
    print(f"mlx8      {r['verdict']:13s} | vs mlx8_reference: argmax {100 * r['argmax_equal']:.2f}%, max |diff| top-50 {r['max_abs_top50']:.4g}, "
          f"logsumexp {r['max_abs_logsumexp']:.4g}, greedy {r['greedy_vs_mlx8_reference'][0]}/{r['greedy_vs_mlx8_reference'][1]} | "
          f"vs CUDA bf16: KL50 {r['kl50']:.5f}, top-1 {100 * r['top1']:.2f}%", flush=True)
    del m
    # MLX bf16 vs the CUDA bf16 reference
    t0 = time.time()
    m = load_dir(d, "mlx-bf16")
    lc = m(x).astype(mx.float32)
    mx.eval(lc)
    r = vs_bf16(lc, R)
    G = greedy(m, P, R["greedy_ids"].tolist())
    r["greedy_vs_cuda_reference"] = [sum(a == b for g, h in zip(G, R["greedy_ids"].tolist()) for a, b in zip(g, h)), sum(map(len, G))]
    r["verdict"] = "PASS" if r["kl50"] <= 0.003 and r["top1"] >= 0.975 else "FAIL"
    r["s"] = time.time() - t0
    out["mlx-bf16"] = r
    print(f"mlx-bf16  {r['verdict']:13s} | vs CUDA bf16: KL50 {r['kl50']:.5f}, top-1 {100 * r['top1']:.2f}%, greedy {r['greedy_vs_cuda_reference'][0]}/"
          f"{r['greedy_vs_cuda_reference'][1]}", flush=True)
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
