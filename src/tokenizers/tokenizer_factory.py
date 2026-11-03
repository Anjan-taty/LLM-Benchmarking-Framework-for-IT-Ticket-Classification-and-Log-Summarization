from typing import Optional

from src.tokenizers.base_tokenizer import BaseTokenizer
from src.tokenizers.bpe_tokenizer import BPETokenizer
from src.tokenizers.character_tokenizer import CharacterTokenizer
from src.tokenizers.word_tokenizer import WordTokenizer


def get_tokenizer(
    tokenizer_type: str,
    vocab_size: Optional[int] = None,
    **kwargs,
) -> BaseTokenizer:
    """Instantiate Character, Word, or BPE tokenizer via a unified factory interface."""
    key = tokenizer_type.strip().lower()
    if key in ("char", "character"):
        return CharacterTokenizer(max_vocab_size=vocab_size)
    if key == "word":
        target = vocab_size if vocab_size is not None else 10000
        return WordTokenizer(target_vocab_size=target, **kwargs)
    if key == "bpe":
        target = vocab_size if vocab_size is not None else 8000
        return BPETokenizer(target_vocab_size=target)
    raise ValueError(f"Unsupported tokenizer_type '{tokenizer_type}'. Choose from: character, word, bpe.")

