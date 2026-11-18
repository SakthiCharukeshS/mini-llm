import torch


class TextData:
    """Holds the encoded text and serves random batches.

    The split is contiguous: first 90% is train, last 10% is val.
    No random chunk mixing, so val never overlaps with train.
    """

    def __init__(self, ids, block_size, batch_size, val_frac, device):
        data = torch.tensor(ids, dtype=torch.long)
        n = int(len(data) * (1 - val_frac))
        self.splits = {"train": data[:n], "val": data[n:]}
        self.block_size = block_size
        self.batch_size = batch_size
        self.device = device

    def get_batch(self, split):
        d = self.splits[split]
        ix = torch.randint(len(d) - self.block_size - 1, (self.batch_size,))
        x = torch.stack([d[i : i + self.block_size] for i in ix])
        y = torch.stack([d[i + 1 : i + self.block_size + 1] for i in ix])  # targets = inputs shifted by 1
        return x.to(self.device), y.to(self.device)
