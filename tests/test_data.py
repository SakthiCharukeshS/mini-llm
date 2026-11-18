from src.data.dataset import TextData


def test_split_has_no_overlap():
    d = TextData(list(range(1000)), block_size=8, batch_size=4, val_frac=0.1, device="cpu")
    assert d.splits["train"].max() < d.splits["val"].min()


def test_batch_shapes_and_shift():
    d = TextData(list(range(1000)), block_size=8, batch_size=4, val_frac=0.1, device="cpu")
    x, y = d.get_batch("train")
    assert x.shape == (4, 8) and y.shape == (4, 8)
    assert (y[:, :-1] == x[:, 1:]).all()
