import gradio as gr
import spaces
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL = "sakthicharukesh/gpt2-alpaca-sft"
PROMPT = "### Instruction:\n{instruction}\n\n### Response:\n"

tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL).eval()


@spaces.GPU

def respond(instruction, temperature, max_tokens):
    x = tok(PROMPT.format(instruction=instruction), return_tensors="pt")
    with torch.no_grad():
        out = model.generate(
            **x,
            max_new_tokens=int(max_tokens),
            do_sample=temperature > 0,
            temperature=max(temperature, 0.01),
            top_k=40,
            repetition_penalty=1.2,
            pad_token_id=tok.eos_token_id,
        )
    return tok.decode(out[0][x["input_ids"].shape[1]:], skip_special_tokens=True)


gr.Interface(
    fn=respond,
    inputs=[
        gr.Textbox(label="Instruction", lines=3),
        gr.Slider(0, 1.5, value=0.7, label="Temperature"),
        gr.Slider(20, 200, value=100, step=10, label="Max new tokens"),
    ],
    outputs=gr.Textbox(label="Response"),
    title="Mini GPT-2 instruction follower",
    description="GPT-2 (124M) fine-tuned on 1,900 Alpaca examples. Small model: expect errors.",
).launch()