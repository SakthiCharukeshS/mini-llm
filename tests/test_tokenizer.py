from src.tokenizer.char import CharTokenizer


def test_roundtrip():
    t = CharTokenizer("hello world")
    assert t.decode(t.encode("hello")) == "hello"


def test_vocab_size():
    assert CharTokenizer("aabbcc").vocab_size == 3