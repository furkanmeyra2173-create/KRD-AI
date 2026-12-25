from krd_ai.tokenizer import KRDTokenizer
import sentencepiece as spm


def test_tokenizer_preserves_code_whitespace_and_unicode(tmp_path):
    source = tmp_path / "tokenizer_training.txt"
    source.write_text(
        "def square(x):\n    if x > 0:\n        return x * x\n    return 0\n"
        "class Example:\n\tpass\n\n"
        "name = 'Éléonore'\n",
        encoding="utf-8",
    )
    prefix = tmp_path / "krd"
    spm.SentencePieceTrainer.train(
        input=str(source),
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
    tokenizer = KRDTokenizer(prefix.with_suffix(".model"))
    samples = [
        "def square(x):\n    if x > 0:\n        return x * x\n    return 0\n",
        "  value  =  1\n\n\tpass\n",
        "name = 'Éléonore'\n",
        "print('no final newline')",
        "",
    ]
    for sample in samples:
        assert tokenizer.decode(tokenizer.encode(sample)) == sample


def test_tokenizer_bos_eos_do_not_change_decoded_text(tmp_path):
    source = tmp_path / "tokenizer_training.txt"
    source.write_text("x = 1\n    y = 2\n", encoding="utf-8")
    prefix = tmp_path / "krd"
    spm.SentencePieceTrainer.train(
        input=str(source),
        model_prefix=str(prefix),
        vocab_size=512,
        model_type="bpe",
        character_coverage=1.0,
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
    tokenizer = KRDTokenizer(prefix.with_suffix(".model"))
    text = "x = 1\n    y = 2\n"
    assert tokenizer.decode(tokenizer.encode(text, add_bos=True, add_eos=True)) == text
