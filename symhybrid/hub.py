"""Model files: a local folder or a Hugging Face repository (downloaded once into the Hugging Face cache)."""
import os
import json

DEFAULT_REPO = "rapidaidevelopments/SymHybrid-0.8B-Reasoner"
COMMON = ["config.json", "keep_old_ids.json", "qwen3_config.json", "tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt"]
WEIGHTS = {"bf16": ["model.safetensors"], "fp8": ["model.fp8.safetensors"], "fp8-dequant": ["model.fp8.safetensors"],
           "mlx-bf16": ["model.safetensors"], "mlx8": ["model.mlx8.safetensors", "config.mlx8.json"]}


def model_dir(path_or_repo=DEFAULT_REPO, fmt="bf16", revision=None, extra=()):
    if os.path.isdir(path_or_repo):
        return path_or_repo
    from huggingface_hub import snapshot_download
    return snapshot_download(path_or_repo, revision=revision, allow_patterns=COMMON + WEIGHTS[fmt] + list(extra))


def read_json(d, name):
    with open(os.path.join(d, name), encoding="utf-8") as f:
        return json.load(f)


def keep_ids(d):
    """Model vocabulary -> tokenizer ids: model id i is tokenizer id keep_old_ids[i]."""
    K = read_json(d, "keep_old_ids.json")
    K = K["keep_old_ids"] if isinstance(K, dict) else K
    return [int(k) for k in K]


def tokenizer(d):
    """Qwen3-0.6B's tokenizer from the model folder. fix_mistral_regex=False: transformers 5.x warns about a possibly incorrect
    pre-tokenizer pattern for local folders whose config.json names no known model type; for these files the warning does not
    apply (token ids identical to Qwen/Qwen3-0.6B on 10,139 test texts) and setting the flag to True would change tokenization."""
    from transformers import AutoTokenizer
    try:
        return AutoTokenizer.from_pretrained(d, fix_mistral_regex=False)
    except TypeError:                                     # transformers without the option
        return AutoTokenizer.from_pretrained(d)


def stop_ids(tok):
    ids = (tok.eos_token_id, tok.convert_tokens_to_ids("<|endoftext|>"), tok.convert_tokens_to_ids("<|im_end|>"))
    return {i for i in ids if isinstance(i, int) and i >= 0}
