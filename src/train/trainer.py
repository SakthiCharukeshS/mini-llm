import torch


@torch.no_grad()
def estimate_loss(model, data, iters):
    model.eval()
    out = {}
    for split in ("train", "val"):
        losses = torch.zeros(iters)
        for k in range(iters):
            x, y = data.get_batch(split)
            _, loss = model(x, y)
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out


def train(model, data, cfg, logger=None):
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr)
    for step in range(cfg.max_steps + 1):
        if step % cfg.eval_interval == 0:
            m = estimate_loss(model, data, cfg.eval_iters)
            print(f"step {step}: train {m['train']:.4f} | val {m['val']:.4f}")
            if logger:
                logger.log(step=step, **m)
        x, y = data.get_batch("train")
        _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)  # clear old gradients
        loss.backward()                  # compute new gradients
        opt.step()                       # update weights
    return model