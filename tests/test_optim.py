from src.train.optim import get_lr


def test_warmup_starts_small_and_peaks():
    assert get_lr(0, 1000, 1e-3, 100) < 2e-5
    assert abs(get_lr(99, 1000, 1e-3, 100) - 1e-3) < 1e-9


def test_cosine_decays_to_min():
    assert abs(get_lr(1000, 1000, 1e-3, 100) - 1e-4) < 1e-9
    assert get_lr(500, 1000, 1e-3, 100) < 1e-3
