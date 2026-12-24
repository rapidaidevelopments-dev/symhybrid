"""SymHybrid-0.8B-Reasoner: Mamba-2 wings around a Qwen3 attention core.

CUDA (PyTorch):        from symhybrid import SymHybridLM
Apple silicon (MLX):   from symhybrid.mlx import SymHybridMLXLM
"""
__version__ = "0.1.1"


def __getattr__(name):                                    # lazy: importing symhybrid does not import torch
    if name in ("SymHybridLM", "load_model"):
        from . import generate
        return getattr(generate, name)
    raise AttributeError(name)
