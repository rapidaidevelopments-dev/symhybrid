"""Command line: python -m symhybrid "question" [options]"""
import argparse


def main():
    ap = argparse.ArgumentParser(prog="symhybrid", description="Ask SymHybrid-0.8B-Reasoner a question (\"Q: ... A:\" format).")
    ap.add_argument("question")
    ap.add_argument("--model", default=None, help="local folder or Hugging Face repo (default: rapidaidevelopments/SymHybrid-0.8B-Reasoner)")
    ap.add_argument("--format", default=None, help="CUDA: bf16 (default), fp8, fp8-dequant | MLX: mlx8 (default), mlx-bf16")
    ap.add_argument("--mlx", action="store_true", help="run on Apple silicon with MLX")
    ap.add_argument("--calculator", action="store_true", help="check arithmetic with calculator v3 (greedy unless --temperature)")
    ap.add_argument("--temperature", type=float, default=None, help="default 0.8 (greedy with --calculator)")
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--top-p", type=float, default=0.8)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--max-new-tokens", type=int, default=400)
    ap.add_argument("--compile", action="store_true", help="CUDA: torch.compile the decode step (slow start, faster decoding)")
    ap.add_argument("--raw", action="store_true", help="print everything generated, not only the answer")
    a = ap.parse_args()
    kw = {} if a.model is None else {"path_or_repo": a.model}
    if a.mlx:
        from .mlx import SymHybridMLXLM
        lm = SymHybridMLXLM(fmt=a.format or "mlx8", **kw)
    else:
        from .generate import SymHybridLM
        lm = SymHybridLM(fmt=a.format or "bf16", compile=a.compile, **kw)
    from .text import qa_prompt
    r = lm.generate(qa_prompt(a.question), max_new_tokens=a.max_new_tokens, temperature=a.temperature, top_k=a.top_k,
                    top_p=a.top_p, seed=a.seed, calculator=a.calculator)
    print(r["text"] if a.raw else r["answer"])


if __name__ == "__main__":
    main()
