# Experiment 006: dropout 0.2
- **Hypothesis:** more dropout shrinks the train-val gap (0.43) and lowers val loss.
- **Change:** dropout 0.1 -> 0.2 (only this).
- **Config / seed:** same as 005, seed 1337
- **Result:** step 3000 train 2.937 / val 3.318. Final val 3.311 nats/token = 2.433 bits/char. Gap 0.38.
- **Diagnosis:** gap shrank (0.43 -> 0.38) but val worsened (3.17 -> 3.32) and train rose by 0.2. The model is underfitting at 3000 steps; dropout slows learning. Val was still falling, so more steps would help more than more regularization.
- **Next:** restore dropout 0.1, run longer (max_steps 8000) and compare.
