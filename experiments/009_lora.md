# Experiment 009: LoRA SFT (r=8, c_attn)
- **Hypothesis:** LoRA reaches similar quality while training far fewer parameters.
- **Change:** same setup as 008, LoRA r=8, alpha 16, lr 2e-4.
- **Result:** 294,912 trainable params (0.24%). Val 2.738 -> 2.257 -> 2.223. Format learned, but answers drifted: "France is the capital of France."
- **Diagnosis:** close on val loss, slightly worse on samples. Single seed, two prompts, so not conclusive. Val still improving at epoch 2.
- **Next:** try r=16 and more target modules, or move on to deployment.
