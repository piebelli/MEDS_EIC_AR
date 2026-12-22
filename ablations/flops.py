"""Training FLOPs and optimizer steps, counted the same way for the three models.

One convention for all (the one ``meds-algorithm``'s scaling interface and Curiosity use): training = 3 x forward,
a matrix multiplication costs 2 FLOPs per weight, and attention costs 4 x context x width per layer. The output
projection counts, the embedding lookup does not. Padding counts, because it is computed.

The earlier MEDS-EIC-AR / ETHOS comparison counted half the attention term (``6 (16 L h^2 + V h + L h T)``). The
difference is small at context 512 and large at long contexts, so budgets are only comparable under one formula.

>>> round(flops_per_token("meicar", 64, 4, 512, 11958) / 1e6, 2)
7.74
>>> round(flops_per_token("meicar", 64, 4, 512, 11958, attention=0.5) / 1e6, 2)
6.95
"""

from __future__ import annotations

# Weights of one block's matrix multiplications, in units of h^2: 4 for attention, plus the MLP.
BLOCK = {
    "meicar": 16,  # Llama: gated MLP, 3 x 4h
    "curiosity": 16,  # Qwen2: gated MLP, 3 x 4h
    "ethos": 12,  # GPT-2: plain MLP, 2 x 4h
}


def flops_per_token(model: str, hidden: int, layers: int, context: int, vocab: int, attention: float = 1.0) -> float:
    """Training FLOPs per token.

    ``attention`` scales the attention term (0.5: the earlier comparison's count).
    """
    matmul = layers * BLOCK[model] * hidden**2 + vocab * hidden
    return 6.0 * (matmul + attention * 2 * layers * context * hidden)


def padded_vocab(model: str, vocab: int) -> int:
    """ETHOS rounds its vocabulary up to a multiple of 64; the others use it as is.

    >>> padded_vocab("ethos", 1415), padded_vocab("meicar", 1415)
    (1472, 1415)
    """
    return -(-vocab // 64) * 64 if model == "ethos" else vocab


def budget_steps(
    budget: float, model: str, hidden: int, layers: int, context: int, vocab: int, tokens_per_step: int
) -> int:
    """Optimizer steps that spend ``budget`` (at least one).

    >>> budget_steps(1e14, "meicar", 64, 4, 512, 11958, 32768)
    394
    """
    per_token = flops_per_token(model, hidden, layers, context, padded_vocab(model, vocab))
    return max(1, round(budget / (per_token * tokens_per_step)))
