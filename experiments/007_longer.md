# Experiment 007: longer training (8000 steps)
- **Hypothesis:** val was still falling at 3000 steps, so 8000 steps lowers val below 3.1.
- **Change:** max_steps 3000 -> 8000 (dropout back to 0.1).
- **Config / seed:** same as 005, seed 1337
- **Result:** final val 2.935 nats/token = 2.157 bits/char (best so far; char GPT 2.42, exp 005 2.32). Train ~2.40 / val ~2.95 at step 7800. Gap ~0.55.
- **Diagnosis:** hypothesis confirmed, short training was the bottleneck. Val plateaus after step ~5700 while train keeps falling, so overfitting is now real. Data-limited (~0.5M tokens).
- **Next:** Stage 6: fine-tune a pretrained model (GPT-2) instead of squeezing this tiny one.
