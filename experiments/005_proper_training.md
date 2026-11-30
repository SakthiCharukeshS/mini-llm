# Experiment 005: proper training (AdamW wd 0.1, warmup 100, cosine, clip 1.0)
- **Hypothesis:** weight decay + LR schedule + clipping shrink the train-val gap below 0.45 and lower val loss.
- **Change:** trainer upgraded (param-group weight decay, warmup + cosine LR, grad clipping, checkpoint/resume).
- **Config / seed:** configs/base.yaml, BPE 512, lr 1e-3, 3000 steps, seed 1337
- **Result:** train 2.740 / val 3.173 at step 3000 (final estimate 3.157 nats/token, 2.320 bits/char). Gap 0.43. Exp 004 was val 3.128, gap 0.45, 2.299 bpc.
- **Resume test:** stopped at step 900, resumed, continued at step 1200 with lr 7.17e-04. Works. Known gap: batch sampling stream is not restored.
- **Diagnosis:** no meaningful gain. Differences of ~0.03 are likely within seed noise. The gap is data-limited (~0.5M tokens for 0.87M params); these tools matter more at scale. Also, cosine ends at lr 1e-4, so fewer high-LR steps.
- **Next:** dropout 0.2 (Karpathy's TinyShakespeare value), then a second seed to measure the noise floor.
