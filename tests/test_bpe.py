from src.tokenizer.bpe import BPETokenizer

TEXT = "the cat sat on the mat. the cat ate the rat. " * 20


def test_roundtrip():
    t = BPETokenizer()
    t.train(TEXT, 280)
    s = "the cat sat on the mat"
    assert t.decode(t.encode(s)) == s


def test_compression():
    t = BPETokenizer()
    t.train(TEXT, 280)
    assert len(t.encode(TEXT)) < len(TEXT.encode("utf-8"))


def test_unicode_roundtrip():
    t = BPETokenizer()
    t.train(TEXT, 270)
    s = "héllo wörld ✓"
    assert t.decode(t.encode(s)) == s
