import torch

PROMPT = "### Instruction:\n{instruction}\n\n### Response:\n"


def build_example(tok, instruction, response, max_len=256):
    """Returns token ids and labels. Prompt tokens get label -100, so loss is computed ONLY on the response."""
    p = tok.encode(PROMPT.format(instruction=instruction))
    r = tok.encode(response) + [tok.eos_token_id]
    ids = (p + r)[:max_len]
    labels = ([-100] * len(p) + r)[:max_len]
    return ids, labels


def collate(batch, pad_id):
    n = max(len(ids) for ids, _ in batch)
    ids = torch.full((len(batch), n), pad_id, dtype=torch.long)
    labels = torch.full((len(batch), n), -100, dtype=torch.long)
    mask = torch.zeros((len(batch), n), dtype=torch.long)
    for i, (a, b) in enumerate(batch):
        ids[i, : len(a)] = torch.tensor(a)
        labels[i, : len(b)] = torch.tensor(b)
        mask[i, : len(a)] = 1
    return ids, labels, mask
