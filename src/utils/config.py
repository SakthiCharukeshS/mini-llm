from dataclasses import dataclass, asdict
import yaml


@dataclass
class Config:
    data_path: str = "data/input.txt"
    block_size: int = 8      # how many characters the model sees at once
    batch_size: int = 32     # how many examples per step
    val_frac: float = 0.1    # last 10% of the text is held out for validation
    lr: float = 1e-2
    max_steps: int = 3000
    eval_interval: int = 300
    eval_iters: int = 50
    seed: int = 1337
    device: str = "auto"
    run_name: str = "bigram"
    weight_decay: float = 0.1
    warmup_steps: int = 100
    grad_clip: float = 1.0


def load_config(path: str) -> Config:
    with open(path) as f:
        raw = yaml.safe_load(f) or {}
    return Config(**raw)


def to_dict(cfg: Config) -> dict:
    return asdict(cfg)
