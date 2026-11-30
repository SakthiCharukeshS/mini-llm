import os
import torch
from src.train.optim import get_lr, build_optimizer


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


def save_checkpoint(path, model, opt, step):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step}, path)


def train(model, data, cfg, logger=None, ckpt_path=None, resume=False):
    opt = build_optimizer(model, cfg.lr, cfg.weight_decay)
    start = 0
    if resume and ckpt_path and os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location=cfg.device if cfg.device != "auto" else "cpu")
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        start = ck["step"] + 1
        print(f"resumed from step {ck['step']}")

    for step in range(start, cfg.max_steps + 1):
        lr = get_lr(step, cfg.max_steps, cfg.lr, cfg.warmup_steps)
        for g in opt.param_groups:
            g["lr"] = lr

        if step % cfg.eval_interval == 0:
            m = estimate_loss(model, data, cfg.eval_iters)
            print(f"step {step}: train {m['train']:.4f} | val {m['val']:.4f} | lr {lr:.2e}")
            if logger:
                logger.log(step=step, lr=lr, **m)
            if ckpt_path:
                save_checkpoint(ckpt_path, model, opt, step)

        x, y = data.get_batch("train")
        _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)  # stop rare gradient spikes
        opt.step()
    return model
