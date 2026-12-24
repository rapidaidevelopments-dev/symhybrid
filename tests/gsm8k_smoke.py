"""GSM8K smoke test: the first N test problems, 8-shot, greedy, calculator v3 (the protocol behind the card's numbers).

    python tests/gsm8k_smoke.py [--backend cuda|mlx] [--model DIR_OR_REPO] [--format bf16] [--n 20] [--compare works.json] [--out r.json]

Needs: pip install pandas pyarrow. The full 1,319-problem run gives ~52% (robust estimate); 20 problems only show that
the install works, not the model's accuracy.
"""
import argparse, json, time
import pandas as pd
from huggingface_hub import hf_hub_download
from symhybrid.text import gsm8k_prompt, gsm8k_gold, last_number, cut_at_next_question
from symhybrid.hub import DEFAULT_REPO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="cuda", choices=["cuda", "mlx"])
    ap.add_argument("--model", default=DEFAULT_REPO)
    ap.add_argument("--format", default=None)
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--compare", default=None, help="json or json.gz with a 'works' list (texts of a previous run) to compare with")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    tr = pd.read_parquet(hf_hub_download("openai/gsm8k", "main/train-00000-of-00001.parquet", repo_type="dataset"))
    te = pd.read_parquet(hf_hub_download("openai/gsm8k", "main/test-00000-of-00001.parquet", repo_type="dataset"))
    shots = [(tr.question[i], tr.answer[i]) for i in range(8)]
    if a.backend == "mlx":
        from symhybrid.mlx import SymHybridMLXLM
        lm = SymHybridMLXLM(a.model, fmt=a.format or "mlx8")
    else:
        from symhybrid import SymHybridLM
        lm = SymHybridLM(a.model, fmt=a.format or "bf16")
    ref = None
    if a.compare:
        import gzip
        ref = json.load(gzip.open(a.compare, "rt") if a.compare.endswith(".gz") else open(a.compare))["works"]
    works, ok, fixes, same_text, same_answer = [], 0, 0, 0, 0
    t0 = time.time()
    for i in range(a.n):
        r = lm.generate(gsm8k_prompt(shots, te.question[i]), max_new_tokens=400, temperature=0, calculator=True,
                        stop_strings=("\nQuestion:",), hash_rule=True)
        txt = r["text"]
        works.append(txt)
        p, g = last_number(cut_at_next_question(txt)), gsm8k_gold(te.answer[i])
        ok += p is not None and g is not None and abs(p - g) < 1e-6
        fixes += sum(e["action"] == "corrected" for e in r["calculator"])
        if ref:
            same_text += txt == ref[i]
            q = last_number(cut_at_next_question(ref[i]))
            same_answer += (p is None and q is None) or (p is not None and q is not None and abs(p - q) < 1e-6)
    wall = time.time() - t0
    res = {"backend": a.backend, "format": lm.fmt, "n": a.n, "correct": ok, "calculator_corrections": fixes, "wall_s": wall, "works": works}
    line = f"GSM8K first {a.n}: {ok}/{a.n} correct | calculator corrections {fixes} | {wall:.0f}s"
    if ref:
        res.update(same_text=same_text, same_answer=same_answer)
        line += f" | vs --compare: identical text {same_text}/{a.n}, same answer {same_answer}/{a.n}"
    print(line, flush=True)
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
