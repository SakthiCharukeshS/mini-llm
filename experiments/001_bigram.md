# Experiment 001: bigram baseline on TinyShakespeare
- **Hypothesis:** loss starts near ln(65)=4.17 and plateaus around 2.5.
- **Change:** none (baseline)
- **Config / seed:** configs/base.yaml, seed 1337, lr 0.01, 3000 steps
- **Result:** step 0 train 4.728 / val 4.716. Step 3000 train 2.454 / val 2.469.
- **Sample quality:** letter pairs and spacing are plausible, no real words.
- **Diagnosis:** train is about equal to val, so no overfitting. Plateau at 2.45 means the model only sees 1 character of context. Capacity is the limit, not training time.
- **Next:** MLP with a longer context (makemore part 2), expect val loss to drop below 2.3.