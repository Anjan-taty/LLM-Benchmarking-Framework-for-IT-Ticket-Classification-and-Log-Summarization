from pathlib import Path
from typing import Iterable, List, Sequence

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from src.tokenizers.base_tokenizer import BaseTokenizer


class BPETokenizer(BaseTokenizer):
    """
    Byte-Level BPE tokenizer trained from scratch on the TinyStories training split
    (default vocab_size = 8,000) using HuggingFace `tokenizers`.
    """

    def __init__(self, target_vocab_size: int = 8000) -> None:
        super().__init__(name="bpe")
        self.target_vocab_size = target_vocab_size
        self.tokenizer = Tokenizer(models.BPE(unk_token=self.unk_token))
        self.tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        self.tokenizer.decoder = decoders.ByteLevel()

    @property
    def vocab_size(self) -> int:
        return self.tokenizer.get_vocab_size()

    @property
    def pad_id(self) -> int:
        tid = self.tokenizer.token_to_id(self.pad_token)
        return 0 if tid is None else int(tid)

    @property
    def unk_id(self) -> int:
        tid = self.tokenizer.token_to_id(self.unk_token)
        return 1 if tid is None else int(tid)

    @property
    def bos_id(self) -> int:
        tid = self.tokenizer.token_to_id(self.bos_token)
        return 2 if tid is None else int(tid)

    @property
    def eos_id(self) -> int:
        tid = self.tokenizer.token_to_id(self.eos_token)
        return 3 if tid is None else int(tid)

    def train(self, texts: Iterable[str]) -> None:
        trainer = trainers.BpeTrainer(
            vocab_size=self.target_vocab_size,
            min_frequency=2,
            special_tokens=self.SPECIAL_TOKENS,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            show_progress=False,
        )
        self.tokenizer.train_from_iterator(texts, trainer=trainer)

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> List[int]:
        ids: List[int] = []
        if add_bos:
            ids.append(self.bos_id)
        ids.extend(self.tokenizer.encode(text).ids)
        if add_eos:
            ids.append(self.eos_id)
        return ids

    def decode(self, token_ids: Sequence[int], skip_special_tokens: bool = True) -> str:
        clean_ids = [int(t) for t in token_ids]
        if skip_special_tokens:
            special = {self.pad_id, self.unk_id, self.bos_id, self.eos_id}
            clean_ids = [t for t in clean_ids if t not in special]
        return self.tokenizer.decode(clean_ids, skip_special_tokens=skip_special_tokens)

    def save(self, directory: str) -> None:
        out_dir = Path(directory)
        out_dir.mkdir(parents=True, exist_ok=True)
        self.tokenizer.save(str(out_dir / "bpe_tokenizer.json"))

    def load(self, directory: str) -> "BPETokenizer":
        tok_file = Path(directory) / "bpe_tokenizer.json"
        if not tok_file.exists():
            raise FileNotFoundError(f"BPE tokenizer file not found: {tok_file}")
        self.tokenizer = Tokenizer.from_file(str(tok_file))
        self.target_vocab_size = self.tokenizer.get_vocab_size()
        return self

