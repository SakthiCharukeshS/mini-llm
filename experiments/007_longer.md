# Experiment 007: longer training (8000 steps)
- **Hypothesis:** val was still falling at 3000 steps, so 8000 steps lowers val below 3.1.
- **Change:** max_steps 3000 -> 8000 (dropout back to 0.1).
- **Config / seed:** same as 005, seed 1337
- **Result:** step 8000 train (fill in) / val (fill in). bpc (fill in). Gap (fill in).
- **Diagnosis:** (did val improve? did the gap grow, which would mean real overfitting now?)
- **Next:** Stage 6 fine-tuning.
