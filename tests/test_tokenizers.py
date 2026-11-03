from pathlib import Path

from src.tokenizers.tokenizer_factory import get_tokenizer


SAMPLE_CORPUS = [
    "Once upon a time, there was a little girl named Lily.",
    "Lily loved to play in the park with her red ball!",
    "One sunny day, she saw a friendly puppy near the big tree.\nShe smiled happily.",
]


def test_character_tokenizer_roundtrip_and_persistence(tmp_path: Path) -> None:
    tok = get_tokenizer("character")
    tok.train(SAMPLE_CORPUS)

    sample = "Lily saw a puppy!"
    ids = tok.encode(sample, add_bos=True, add_eos=True)
    assert ids[0] == tok.bos_id
    assert ids[-1] == tok.eos_id
    assert tok.decode(ids, skip_special_tokens=True) == sample

    # Unknown characters map safely to unk_id
    unk_ids = tok.encode("⚡")
    assert unk_ids == [tok.unk_id]

    tok.save(str(tmp_path))
    reloaded = get_tokenizer("character").load(str(tmp_path))
    assert reloaded.vocab_size == tok.vocab_size
    assert reloaded.encode(sample) == tok.encode(sample)


def test_word_tokenizer_roundtrip_and_persistence(tmp_path: Path) -> None:
    tok = get_tokenizer("word", vocab_size=50)
    tok.train(SAMPLE_CORPUS)

    sample = "Once upon a time, Lily smiled!"
    ids = tok.encode(sample, add_bos=True, add_eos=True)
    assert ids[0] == tok.bos_id
    assert ids[-1] == tok.eos_id
    decoded = tok.decode(ids, skip_special_tokens=True)
    assert "Once upon a time" in decoded

    # Unknown words map safely to unk_id
    unk_encoded = tok.encode("supercalifragilistic")
    assert unk_encoded == [tok.unk_id]

    tok.save(str(tmp_path))
    reloaded = get_tokenizer("word").load(str(tmp_path))
    assert reloaded.vocab_size == tok.vocab_size
    assert reloaded.encode(sample) == tok.encode(sample)


def test_bpe_tokenizer_roundtrip_and_persistence(tmp_path: Path) -> None:
    tok = get_tokenizer("bpe", vocab_size=300)
    tok.train(SAMPLE_CORPUS)

    sample = "Once upon a time, there was a little puppy."
    ids = tok.encode(sample, add_bos=True, add_eos=True)
    assert ids[0] == tok.bos_id
    assert ids[-1] == tok.eos_id
    assert tok.decode(ids, skip_special_tokens=True) == sample

    tok.save(str(tmp_path))
    reloaded = get_tokenizer("bpe").load(str(tmp_path))
    assert reloaded.vocab_size == tok.vocab_size
    assert reloaded.encode(sample) == tok.encode(sample)

