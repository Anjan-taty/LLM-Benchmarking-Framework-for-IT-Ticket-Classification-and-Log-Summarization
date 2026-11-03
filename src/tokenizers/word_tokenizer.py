import json
import re
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Sequence

from src.tokenizers.base_tokenizer import BaseTokenizer

# Splits words (including contractions like don't), newlines, and individual punctuation marks
WORD_REGEX = re.compile(r"\n|[A-Za-z]+(?:'[A-Za-z]+)?|[0-9]+|[^\w\s]")


class WordTokenizer(BaseTokenizer):
    """
    Word-level tokenizer with punctuation/newline preservation and fixed top-K vocabulary
    (default 10,000 tokens including <pad>, <unk>, <bos>, <eos>).
    """

    def __init__(self, target_vocab_size: int = 10000, lowercase: bool = False) -> None:
        super().__init__(name="word")
        self.target_vocab_size = target_vocab_size
        self.lowercase = lowercase
        self.stoi: Dict[str, int] = {}
        self.itos: Dict[int, str] = {}
        self._init_special_tokens()

    def _init_special_tokens(self) -> None:
        self.stoi = {tok: idx for idx, tok in enumerate(self.SPECIAL_TOKENS)}
        self.itos = {idx: tok for idx, tok in enumerate(self.SPECIAL_TOKENS)}

    @property
    def vocab_size(self) -> int:
        return len(self.stoi)

    @property
    def pad_id(self) -> int:
        return self.stoi[self.pad_token]

    @property
    def unk_id(self) -> int:
        return self.stoi[self.unk_token]

    @property
    def bos_id(self) -> int:
        return self.stoi[self.bos_token]

    @property
    def eos_id(self) -> int:
        return self.stoi[self.eos_token]

    def tokenize_str(self, text: str) -> List[str]:
        if self.lowercase:
            text = text.lower()
        return WORD_REGEX.findall(text)

    def train(self, texts: Iterable[str]) -> None:
        counter: Counter = Counter()
        for text in texts:
            counter.update(self.tokenize_str(text))

        max_words = max(0, self.target_vocab_size - len(self.SPECIAL_TOKENS))
        # Deterministic tie-breaking by frequency descending, then lexicographical order
        most_common = sorted(counter.items(), key=lambda kv: (-kv[1], kv[0]))[:max_words]

        self._init_special_tokens()
        for word, _ in most_common:
            if word not in self.stoi:
                idx = len(self.stoi)
                self.stoi[word] = idx
                self.itos[idx] = word

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> List[int]:
        ids: List[int] = []
        if add_bos:
            ids.append(self.bos_id)
        unk = self.unk_id
        for tok in self.tokenize_str(text):
            ids.append(self.stoi.get(tok, unk))
        if add_eos:
            ids.append(self.eos_id)
        return ids

    def decode(self, token_ids: Sequence[int], skip_special_tokens: bool = True) -> str:
        special_ids = {self.pad_id, self.bos_id, self.eos_id}
        tokens: List[str] = []
        for tid in token_ids:
            t_int = int(tid)
            if skip_special_tokens and t_int in special_ids:
                continue
            if skip_special_tokens and t_int == self.unk_id:
                tokens.append("<unk>")
                continue
            tokens.append(self.itos.get(t_int, "<unk>"))

        # Reconstruct readable English spacing around punctuation and newlines
        out = ""
        no_space_before = {".", ",", "!", "?", ";", ":", "'", "\"", ")", "]", "}", "\n"}
        no_space_after = {"(", "[", "{", "\n", "\""}
        prev_tok = ""
        for tok in tokens:
            if not out:
                out = tok
            elif tok in no_space_before or prev_tok in no_space_after:
                out += tok
            else:
                out += " " + tok
            prev_tok = tok
        return out

    def save(self, directory: str) -> None:
        out_dir = Path(directory)
        out_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "name": self.name,
            "target_vocab_size": self.target_vocab_size,
            "vocab_size": self.vocab_size,
            "lowercase": self.lowercase,
            "stoi": self.stoi,
        }
        with open(out_dir / "word_vocab.json", "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)

    def load(self, directory: str) -> "WordTokenizer":
        vocab_file = Path(directory) / "word_vocab.json"
        if not vocab_file.exists():
            raise FileNotFoundError(f"Word tokenizer file not found: {vocab_file}")
        with open(vocab_file, "r", encoding="utf-8") as f:
            payload = json.load(f)
        self.target_vocab_size = int(payload["target_vocab_size"])
        self.lowercase = bool(payload.get("lowercase", False))
        self.stoi = {str(k): int(v) for k, v in payload["stoi"].items()}
        self.itos = {int(v): str(k) for k, v in self.stoi.items()}
        return self

