from abc import ABC, abstractmethod
from typing import Iterable, List, Sequence


class BaseTokenizer(ABC):
    """Abstract base class for Character, Word, and BPE tokenizers."""

    SPECIAL_TOKENS = ["<pad>", "<unk>", "<bos>", "<eos>"]

    def __init__(self, name: str) -> None:
        self.name = name
        self.pad_token = "<pad>"
        self.unk_token = "<unk>"
        self.bos_token = "<bos>"
        self.eos_token = "<eos>"

    @property
    @abstractmethod
    def vocab_size(self) -> int:
        pass

    @property
    @abstractmethod
    def pad_id(self) -> int:
        pass

    @property
    @abstractmethod
    def unk_id(self) -> int:
        pass

    @property
    @abstractmethod
    def bos_id(self) -> int:
        pass

    @property
    @abstractmethod
    def eos_id(self) -> int:
        pass

    @abstractmethod
    def train(self, texts: Iterable[str]) -> None:
        """Build vocabulary strictly from training texts."""
        pass

    @abstractmethod
    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> List[int]:
        """Convert raw text string into a list of integer token IDs."""
        pass

    @abstractmethod
    def decode(self, token_ids: Sequence[int], skip_special_tokens: bool = True) -> str:
        """Convert a sequence of integer token IDs back into a string."""
        pass

    @abstractmethod
    def save(self, directory: str) -> None:
        """Persist vocabulary/tokenizer artifacts to directory."""
        pass

    @abstractmethod
    def load(self, directory: str) -> "BaseTokenizer":
        """Load vocabulary/tokenizer artifacts from directory."""
        pass

