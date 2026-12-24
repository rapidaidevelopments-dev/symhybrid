# SymHybrid

Code for **SymHybrid-0.8B-Reasoner**, a small research model for step-by-step arithmetic word problems: two wings of
Mamba-2 layers around the 28-layer attention core of Qwen3-0.6B, distilled from Qwen3-1.7B. The weights, the model card
(results, limitations, safety) and the reference files are on Hugging Face:
**https://huggingface.co/rapidaidevelopments/SymHybrid-0.8B-Reasoner**

Read the model card before use. In short: about 52% on GSM8K with the calculator check; weak outside maths; it rarely
refuses harmful requests; it needs the stop rule below. Non-commercial licence.

## Install

CUDA GPU (PyTorch, bf16 or FP8):

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch==2.7.0 --index-url https://download.pytorch.org/whl/cu128   # or the PyTorch build for your CUDA
pip install "symhybrid[cuda] @ git+https://github.com/rapidaidevelopments-dev/symhybrid"
```

Apple silicon (MLX, 8-bit or bf16):

```bash
pip install "symhybrid[mlx] @ git+https://github.com/rapidaidevelopments-dev/symhybrid"
```

The first run downloads the model files (bf16 1.64 GB, FP8 0.82 GB or MLX 8-bit 0.87 GB) into the Hugging Face cache.
No Qwen weights are downloaded: the network is built from the shipped `qwen3_config.json`.

## Use

```python
from symhybrid import SymHybridLM               # CUDA
lm = SymHybridLM()                              # fmt="bf16" | "fp8" | "fp8-dequant"; compile=True for faster decoding
print(lm.ask("Tom has 3 boxes of 12 eggs and uses 7 eggs. How many eggs are left?", calculator=True))

from symhybrid.mlx import SymHybridMLXLM        # Apple silicon
lm = SymHybridMLXLM()                           # fmt="mlx8" | "mlx-bf16"
print(lm.ask("Tom has 3 boxes of 12 eggs and uses 7 eggs. How many eggs are left?", calculator=True))
```

Command line: `python -m symhybrid "your question" [--calculator] [--mlx] [--format fp8] [--compile] [--raw]`.

- **Prompt format:** `Q: {question}\nA:` (no chat template). `lm.ask()` builds it; `lm.generate(prompt)` takes raw text.
- **Stop rule (applied by `ask()` / `generate()["answer"]`):** the answer is cut at a new line that opens `Q:`, `A:`–`E:`,
  `Question:` or `Answer:`. The model almost never emits end-of-text and otherwise invents follow-on questions.
- **Sampling:** temperature 0.8, top-k 20, top-p 0.8, no repetition penalty (the only setting that kept number accuracy
  without a significant loss in prose quality). With `calculator=True` the default is greedy, as in the GSM8K evaluation.
  Greedy answers often keep "checking" after the result ("Wait, let me check again...") until the token limit; the answer
  comes first. Lower `max_new_tokens` for short answers.
- **Calculator v3:** inference-time verify-and-correct. When the model writes an expression such as `204 + 160 + 330 =`,
  the runtime computes it; if the number the model then writes is wrong, the state is rolled back and the right number is
  inserted. The model was not trained to call it.

## Formats

| format | runner | memory | notes |
|---|---|---|---|
| `bf16` | CUDA | 1.64 GB weights | reference |
| `fp8` | CUDA | 0.82 GB weights | 8-bit matrices kept in memory; use `compile=True` for speed |
| `fp8-dequant` | CUDA | 1.64 GB | the FP8 file turned back into bf16 at load: the numbers the FP8 format was evaluated with |
| `mlx8` | Apple silicon | 0.87 GB | MLX affine 8-bit, group 64 |
| `mlx-bf16` | Apple silicon | 1.64 GB | |

fp32 and CPU inference are not supported. The attention module forces PyTorch's math kernel whenever it sees fp32,
because the fp32 memory-efficient kernel gave wrong results for this model on an RTX 5080 with torch 2.7.0.

## Checks

```bash
pip install pandas pyarrow
python tests/check_reference.py        # CUDA: reproduces the shipped reference logits and greedy tokens
python tests/check_reference_mlx.py    # MLX
python tests/gsm8k_smoke.py --n 20     # first 20 GSM8K problems with the calculator (add --backend mlx on a Mac)
python tests/speed.py                  # CUDA decode speed
```

Tested with (fresh environments, December 2026):

- **CUDA:** Python 3.12.3, torch 2.7.0+cu128, transformers 5.14.1, NVIDIA RTX 5080. `check_reference.py`: bf16 reproduces the
  reference exactly (logit differences 0, greedy 192/192); FP8 KL 0.010 / top-1 93.1%, FP8-dequant KL 0.009 / top-1 94.2%.
  Decode speed at batch 1 (2,048-token cache): bf16 8.9 ms/token with a CUDA graph, 3.8 ms with `compile=True`; FP8 2.7 ms
  with `compile=True` (first call compiles for about a minute).
- **Apple silicon (MLX):** Python 3.11.15, mlx 0.32.5, mlx-lm 0.32.2, transformers 5.14.1, Apple M5 Pro (macOS 27.2.1).
  `check_reference_mlx.py`: MLX 8-bit reproduces its reference exactly (greedy 192/192); MLX bf16 vs the CUDA bf16 reference
  KL 0.00097 / top-1 98.05%. The GSM8K smoke test reproduces the evaluation runs' texts (20/20 per format). Decode speed at
  batch 1: 8-bit 8.4 ms/token, bf16 10.4 ms; `generate()` adds about 1.5-2 ms per token for its text checks.

The tokenizer is Qwen3-0.6B's, unchanged (token ids identical to `Qwen/Qwen3-0.6B` on 10,139 test texts). Recent
transformers versions warn about a "Mistral regex" when such a tokenizer is loaded from a local folder; the package loads it
with `fix_mistral_regex=False`. Do not set that flag to True: it changes the tokenization.

## Licence

Code: PolyForm Noncommercial 1.0.0 (`LICENSE-CODE.md`). Model weights: CC BY-NC 4.0 (on Hugging Face). Parts derived
from Qwen3 are also under the Apache License 2.0 (`LICENSE-APACHE-2.0.txt`); see `NOTICE` for the changes made and the
training data. Commercial use needs a separate licence from RapidAi Developments Ltd. SymHybrid is not affiliated with
or endorsed by the Qwen team or Alibaba Cloud.
