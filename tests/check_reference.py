"""Install check, CUDA: reproduce the reference outputs shipped with the model (8 x 128-token windows, 4 x 48 greedy tokens).

    python tests/check_reference.py [--model DIR_OR_REPO] [--formats bf16,fp8,fp8-dequant] [--out result.json]

bf16 on an RTX 5080 with the tested versions reproduces the reference exactly; other GPUs / versions give tiny differences
(pass: KL over the reference top-50 <= 0.003 and top-1 agreement >= 97.5%). The 8-bit formats are compared with the same
bf16 reference (pass: KL <= 0.05, top-1 >= 90%).
"""
import argparse, json, time
import torch
from safetensors.torch import load_file
from symhybrid.generate import load_model
from symhybrid.hub import model_dir, read_json, DEFAULT_REPO

REF = ("reference_logits.safetensors", "reference_prompts.json")


@torch.no_grad()
def check(m, R, P):
    x = R["input_ids"].long()
    lc = m(x).float()
    lse = torch.logsumexp(lc, -1)
    ids50 = R["top50_ids"].long()
    g50 = lc.gather(-1, ids50)
    lp50, pr = g50 - lse[..., None], R["top50_logits"] - R["logsumexp"][..., None]
    res = {"kl50": float((pr.exp() * (pr - lp50)).sum(-1).mean()), "top1": float((lc.argmax(-1) == ids50[..., 0]).float().mean()),
           "max_abs_top50": float((g50 - R["top50_logits"]).abs().max()), "max_abs_logsumexp": float((lse - R["logsumexp"]).abs().max()),
           "max_abs_last_position": float((lc[:, -1] - R["last_logits_full"]).abs().max()),
           "nll": float(-(lc[:, :-1].gather(-1, x[:, 1:, None])[..., 0] - lse[:, :-1]).mean()), "nll_reference": float(-R["target_logprob"].mean())}
    del lc
    c = m.init_static_cache(1, 512, "cuda")                # as the reference: static cache 512, eager step, 48 tokens
    same = tot = 0
    first = []
    for ids, ref in zip(P["greedy_prompt_ids"], R["greedy_ids"].tolist()):
        m.reset_cache(c)
        t = m.prefill(torch.tensor([ids], device="cuda"), c)[:, -1].argmax(-1, keepdim=True)
        out = []
        for _ in ref:
            out.append(int(t))
            c["pos"] = 0
            t = m.step(t, c)[:, -1].argmax(-1, keepdim=True)
        same += sum(a == b for a, b in zip(out, ref))
        tot += len(ref)
        first.append(next((i for i, (a, b) in enumerate(zip(out, ref)) if a != b), len(ref)))
    res.update(greedy=[same, tot], first_divergence=first)
    return res


def verdict(fmt, r):
    if fmt == "bf16":
        if r["max_abs_top50"] == 0 and r["max_abs_logsumexp"] == 0 and r["max_abs_last_position"] == 0 and r["greedy"][0] == r["greedy"][1]:
            return "PASS (exact)"
        return "PASS (close)" if r["kl50"] <= 0.003 and r["top1"] >= 0.975 else "FAIL"
    return "PASS" if r["kl50"] <= 0.05 and r["top1"] >= 0.90 else "FAIL"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_REPO)
    ap.add_argument("--formats", default="bf16,fp8,fp8-dequant")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = {"torch": torch.__version__, "gpu": torch.cuda.get_device_name(0), "formats": {}}
    for fmt in a.formats.split(","):
        d = model_dir(a.model, fmt, extra=REF)
        R = load_file(f"{d}/reference_logits.safetensors", device="cuda")
        P = read_json(d, "reference_prompts.json")
        t0 = time.time()
        m = load_model(d, fmt)
        r = check(m, R, P)
        r["load_and_check_s"] = time.time() - t0
        r["verdict"] = verdict(fmt, r)
        out["formats"][fmt] = r
        print(f"{fmt:12s} {r['verdict']:13s} | KL50 {r['kl50']:.6f} | top-1 {100 * r['top1']:.2f}% | max |diff| top-50 {r['max_abs_top50']:.4g}, "
              f"logsumexp {r['max_abs_logsumexp']:.4g}, last position {r['max_abs_last_position']:.4g} | NLL {r['nll']:.4f} "
              f"(reference {r['nll_reference']:.4f}) | greedy {r['greedy'][0]}/{r['greedy'][1]} (first divergence {r['first_divergence']})", flush=True)
        del m
        torch.cuda.empty_cache()
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
