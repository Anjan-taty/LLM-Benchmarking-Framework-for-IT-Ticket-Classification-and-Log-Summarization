import json
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

from src.tokenizers.base_tokenizer import BaseTokenizer


class CharacterTokenizer(BaseTokenizer):
    """Character-level tokenizer with deterministic sorting and safe <unk> handling."""

    def __init__(self, max_vocab_size: Optional[int] = None) -> None:
        super().__init__(name="character")
        self.max_vocab_size = max_vocab_size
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

    def train(self, texts: Iterable[str]) -> None:
        char_counts: Dict[str, int] = {}
        for text in texts:
            for ch in text:
                char_counts[ch] = char_counts.get(ch, 0) + 1

        if self.max_vocab_size is not None and self.max_vocab_size > len(self.SPECIAL_TOKENS):
            # Keep most frequent characters if a cap is explicitly enforced, else keep all unique chars
            sorted_chars = sorted(char_counts.keys(), key=lambda c: (-char_counts[c], c))
            allowed = sorted_chars[: self.max_vocab_size - len(self.SPECIAL_TOKENS)]
            unique_chars = sorted(allowed)
        else:
            unique_chars = sorted(char_counts.keys())

        self._init_special_tokens()
        for ch in unique_chars:
            if ch not in self.stoi:
                idx = len(self.stoi)
                self.stoi[ch] = idx
                self.itos[idx] = ch

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> List[int]:
        ids: List[int] = []
        if add_bos:
            ids.append(self.bos_id)
        unk = self.unk_id
        ids.extend(self.stoi.get(ch, unk) for ch in text)
        if add_eos:
            ids.append(self.eos_id)
        return ids

    def decode(self, token_ids: Sequence[int], skip_special_tokens: bool = True) -> str:
        special_ids = {self.pad_id, self.unk_id, self.bos_id, self.eos_id}
        chars: List[str] = []
        for tid in token_ids:
            t_int = int(tid)
            if skip_special_tokens and t_int in special_ids:
                continue
            chars.append(self.itos.get(t_int, ""))
        return "".join(chars)

    def save(self, directory: str) -> None:
        out_dir = Path(directory)
        out_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "name": self.name,
            "max_vocab_size": self.max_vocab_size,
            "vocab_size": self.vocab_size,
            "stoi": self.stoi,
        }
        with open(out_dir / "char_vocab.json", "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)

    def load(self, directory: str) -> "CharacterTokenizer":
        vocab_file = Path(directory) / "char_vocab.json"
        if not vocab_file.exists():
            raise FileNotFoundError(f"Character tokenizer file not found: {vocab_file}")
        with open(vocab_file, "r", encoding="utf-8") as f:
            payload = json.load(f)
        self.max_vocab_size = payload.get("max_vocab_size")
        self.stoi = {str(k): int(v) for k, v in payload["stoi"].items()}
        self.itos = {int(v): str(k) for k, v in self.stoi.items()}
        return self

