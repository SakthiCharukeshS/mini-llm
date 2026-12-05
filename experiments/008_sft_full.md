# Experiment 008: full SFT of GPT-2 (124M) on 1900 Alpaca examples
- **Hypothesis:** SFT with prompt loss masking makes the base model follow instructions.
- **Change:** base GPT-2 -> full fine-tune, 2 epochs, lr 5e-5, bs 8.
- **Result:** val loss 2.738 -> 2.165 (epoch 1) -> 2.183 (epoch 2). Answers France question correctly, numbered list for tips.
- **Diagnosis:** format learned. Val rose slightly in epoch 2, so overfitting began; 1 epoch is enough.
- **Next:** LoRA comparison.
