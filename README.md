# mini-llm: a GPT built from scratch, then fine-tuned and deployed

**Live demo:** https://huggingface.co/spaces/sakthicharukesh/gpt2-alpaca-demo  
**Fine-tuned model:** https://huggingface.co/sakthicharukesh/gpt2-alpaca-sft

![demo](docs/demo.png)

## What this project is
I built a GPT layer by layer (data, tokenizer, attention, training loop), broke each part on purpose, logged every experiment, then fine-tuned GPT-2 and deployed it as a public demo. The goal was not just to finish a model, but to learn which lever fixes which problem.

## Pipeline
1. **Data:** TinyShakespeare, contiguous train/val split (no leakage), with tests
2. **Tokenizers:** character-level, then my own byte-level BPE (vocab 512)
3. **Models:** bigram baseline, MLP, then GPT (causal attention, pre-norm blocks, residuals, weight tying)
4. **Training:** AdamW with weight-decay groups, warmup + cosine LR, gradient clipping, checkpoint and resume
5. **Fine-tuning:** GPT-2 (124M) with SFT on 1,900 Alpaca examples (prompt loss masking), and LoRA
6. **Deployment:** Gradio app on Hugging Face Spaces

## Results: training from scratch (TinyShakespeare)
| Model | Val metric | Note |
|---|---|---|
| Bigram | 2.47 nats/char | baseline |
| MLP | 0.39 | fake: future leak, caught and explained |
| Char GPT (0.81M) | 2.42 bits/char | causal mask fixed the leak |
| BPE GPT (0.87M), 3000 steps | 2.32 bits/char | own BPE, 1.96 chars/token |
| BPE GPT, 8000 steps | **2.157 bits/char** | best; val plateaus after step ~5700 |

## Results: fine-tuning GPT-2 (1,900 Alpaca examples)
| | Val loss | Trainable params |
|---|---|---|
| Base GPT-2 | 2.738 | n/a |
| Full SFT | 2.165 (epoch 1), 2.183 (epoch 2) | 124M |
| LoRA (r=8) | 2.223 | 295K (0.24%) |

Base GPT-2 rambles; after SFT it follows the instruction format. SFT taught format, not facts, so answers are fluent but often wrong.

## Which lever fixed which problem
| Symptom | Diagnosis | What I did | Exp |
|---|---|---|---|
| Loss suspiciously low (0.39) | Each position could see the answer (future leak) | Causal mask + leak test | 002, 003 |
| Slow improvement at 3000 steps | Short training, not weak regularization | Trained 8000 steps: 2.32 to 2.157 bpc | 005, 007 |
| Train-val gap | Small dataset (~0.5M tokens) | Dropout 0.2 shrank the gap but hurt val (underfitting) | 006 |
| Val plateau, train still falling | Overfitting on small data | Identified; fix is more data or a pretrained model | 007 |
| Base model rambles | No instruction format | SFT with prompt loss masking | 008 |
| LoRA vs full | Capacity vs memory | LoRA: 0.24% of params, val 2.22 vs 2.18 | 009 |
| Output style and coherence | Decoding settings | Temp 0 coherent but list format breaks; 0.7 keeps list but drifts; 1.2 hallucinates | 010 |

### Decoding contrast (exp 010)
| temp 0.71 | temp 1.21 |
|---|---|
| ![](docs/demo.png) | ![](docs/demo_high_temp.png) |

## Honest notes
- Regularization (weight decay, schedule, clipping) gave no measurable gain in a 3000-step run on tiny data. Logged as a negative result.
- Most runs use a single seed, so differences of ~0.03 are within noise.
- The demo is a 124M model: expect factual errors.

## Repo structure
```
mini-llm/
├── README.md              this file
├── requirements.txt       local training dependencies
├── requirements-space.txt dependencies for the Hugging Face Space
├── pyproject.toml         pytest configuration
├── app.py                 Gradio demo (runs on Hugging Face Spaces)
├── configs/
│   └── base.yaml          hyperparameters for a run
├── docs/                  demo screenshots
├── experiments/           logs 001 to 010: hypothesis, change, result, diagnosis
├── scripts/
│   ├── download_data.py   fetch TinyShakespeare
│   ├── prepare_bpe.py     train BPE and encode the dataset
│   ├── train.py           train the char-level model
│   ├── train_bpe.py       train the GPT on BPE tokens (with resume)
│   └── sft.py             fine-tune GPT-2 (full or --lora)
├── src/
│   ├── utils/             config, seed/device, CSV logger
│   ├── tokenizer/         char.py, bpe.py
│   ├── data/              dataset.py (split + batching)
│   ├── model/             bigram, mlp_lm, attention, ffn, block, gpt
│   ├── train/             optim.py (AdamW, LR schedule), trainer.py (loop, clipping, checkpoints)
│   └── posttrain/         chat_format.py (prompt format + loss masking)
└── tests/                 shape, causality (leak), overfit-one-batch,
                           tokenizer, optimizer and chat-format tests
```

## Run locally
```bash
pip install -r requirements.txt
python scripts/download_data.py
pytest -q
python -m scripts.prepare_bpe
python -m scripts.train_bpe configs/base.yaml
```
Fine-tuning needs a GPU (I used a free Colab T4): `python -m scripts.sft` or `python -m scripts.sft --lora`.

## Resources
Andrej Karpathy's Neural Networks: Zero to Hero, and Sebastian Raschka's *Build a Large Language Model (From Scratch)*.
