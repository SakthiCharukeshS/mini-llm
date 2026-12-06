# Experiment 010: decoding settings (temperature, max new tokens)
- **Hypothesis:** lower temperature gives more coherent output; a larger token limit fixes the broken numbering at temp 0.
- **Change:** temperature (0.71, 0, 1.21) and max new tokens (70, 100, 150), one at a time. Same prompt "Give three tips for staying healthy.", repetition penalty fixed at 1.2.
- **Result:**
  - temp 0.71, 100 tokens: clean 3-item list, but contradictory content.
  - temp 0, 70 tokens: one coherent sentence, numbering mashed ("2-3 )", stray "4").
  - temp 0, 150 tokens: identical to the 70-token output.
  - temp 1.21, 100 tokens: rambling, invented specifics, cut off mid-sentence.
- **Diagnosis:** the token-limit hypothesis was wrong. The temp-0 output is identical at 70 and 150 tokens, so the model ended on its own and the numbering flaw comes from greedy decoding on this fine-tuned model. Temp 0 is also deterministic (confirmed by identical outputs). Higher temperature increases randomness and hallucinated detail. Decoding changes style and coherence, not knowledge.
- **Next:** README, then Stage 8 (Kaggle-style project).
