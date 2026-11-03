import math


def compute_bpc_from_nll(total_nll_nats: float, total_original_chars: int) -> float:
    """
    Compute exact Bits-Per-Character (BPC) from total negative log-likelihood (in nats)
    normalized by the exact number of original held-out characters:

        BPC = (total_nll_nats / ln(2)) / total_original_chars

    Because all three tokenizers evaluate on the exact same held-out stories,
    `total_original_chars` is identical across Character, Word, and BPE runs.
    """
    if total_original_chars <= 0:
        return 0.0
    total_bits = float(total_nll_nats) / math.log(2.0)
    return total_bits / float(total_original_chars)

