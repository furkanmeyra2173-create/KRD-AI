import numpy as np
import pytest
import torch
import sentencepiece as spm

from krd_ai.data import TokenBatcher, encode_text_file
from krd_ai.tokenizer import KRDTokenizer


def _train_test_tokenizer(path):
    prefix = path / "krd"
    training = path / "tokenizer_training.txt"
    training.write_text("x = 1\n    y = 2\n", encoding="utf-8")
    spm.SentencePieceTrainer.train(
        input=str(training),
        model_prefix=str(prefix),
        vocab_size=512,
        model_type="bpe",
        character_coverage=1.0,
        byte_fallback=True,
        pad_id=0,
        unk_id=1,
        bos_id=2,
        eos_id=3,
        hard_vocab_limit=False,
        normalization_rule_name="identity",
        remove_extra_whitespaces=False,
        user_defined_symbols=["<|krd_nl|>", "<|krd_tab|>"],
        minloglevel=2,
    )
    return prefix.with_suffix(".model")


def test_encode_text_file_preserves_blank_lines_and_indentation(tmp_path):
    source = tmp_path / "corpus.txt"
    original = "def first():\n    return 1\n\ndef second():\n\treturn 2\n"
    source.write_text(original, encoding="utf-8")
    model_path = _train_test_tokenizer(tmp_path)

    output = tmp_path / "tokens.npy"
    count = encode_text_file(source, model_path, output)
    token_ids = np.load(output).astype(int).tolist()
    tokenizer = KRDTokenizer(model_path)

    assert count == len(token_ids)
    assert tokenizer.decode(token_ids) == original
    assert tokenizer.eos_id == token_ids[-1]


def test_encode_text_file_rejects_empty_corpus(tmp_path):
    source = tmp_path / "empty.txt"
    source.write_text(" \n\n", encoding="utf-8")
    model_path = _train_test_tokenizer(tmp_path)

    with pytest.raises(ValueError, match="no non-empty text"):
        encode_text_file(source, model_path, tmp_path / "tokens.npy")


def test_token_batcher_samples_complete_shifted_blocks():
    blocks = np.array([
        [1, 2, 3, 4],
        [10, 11, 12, 13],
    ], dtype=np.uint16)
    batcher = TokenBatcher(blocks, context_length=3, batch_size=8, device=torch.device("cpu"))
    x, y = batcher.get_batch()
    assert x.shape == (8, 3)
    assert y.shape == (8, 3)
    assert torch.equal(x[:, 1:], y[:, :-1])
    assert set(x[:, 0].tolist()).issubset({1, 10})


def test_token_batcher_rejects_flat_tokens():
    with pytest.raises(ValueError, match="two-dimensional"):
        TokenBatcher(np.arange(20), context_length=4, batch_size=2, device=torch.device("cpu"))
