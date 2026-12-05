import sys, random, torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
from src.posttrain.chat_format import build_example, collate, PROMPT
from src.utils.seed import set_seed, get_device

use_lora = "--lora" in sys.argv
epochs, bs = 2, 8
lr = 2e-4 if use_lora else 5e-5
set_seed(1337)
device = get_device("auto")

tok = AutoTokenizer.from_pretrained("gpt2")
tok.pad_token = tok.eos_token
model = AutoModelForCausalLM.from_pretrained("gpt2").to(device)

if use_lora:
    from peft import LoraConfig, get_peft_model
    cfg = LoraConfig(r=8, lora_alpha=16, lora_dropout=0.05, target_modules=["c_attn"],
                     fan_in_fan_out=True, task_type="CAUSAL_LM")
    model = get_peft_model(model, cfg)
    model.print_trainable_parameters()

ds = load_dataset("tatsu-lab/alpaca", split="train")
ds = [d for d in ds if d["input"] == ""][:2000]          # simple instructions only
random.shuffle(ds)
val, train_ds = ds[:100], ds[100:]
enc = lambda rows: [build_example(tok, d["instruction"], d["output"]) for d in rows]
train_ex, val_ex = enc(train_ds), enc(val)


def batches(ex, shuffle):
    idx = list(range(len(ex)))
    if shuffle:
        random.shuffle(idx)
    for i in range(0, len(idx), bs):
        yield collate([ex[j] for j in idx[i:i + bs]], tok.pad_token_id)


@torch.no_grad()
def val_loss():
    model.eval()
    ls = []
    for ids, lab, m in batches(val_ex, False):
        ls.append(model(input_ids=ids.to(device), attention_mask=m.to(device), labels=lab.to(device)).loss.item())
    model.train()
    return sum(ls) / len(ls)


def sample(prompt):
    x = tok(PROMPT.format(instruction=prompt), return_tensors="pt").to(device)
    out = model.generate(**x, max_new_tokens=60, do_sample=True, top_k=40, temperature=0.7,
                         pad_token_id=tok.eos_token_id)
    return tok.decode(out[0][x["input_ids"].shape[1]:], skip_special_tokens=True)


tests = ["Give three tips for staying healthy.", "What is the capital of France?"]
print("val loss BEFORE:", round(val_loss(), 3))
for t in tests:
    print("BEFORE>", t, "->", sample(t))

opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)
model.train()
for ep in range(epochs):
    for step, (ids, lab, m) in enumerate(batches(train_ex, True)):
        loss = model(input_ids=ids.to(device), attention_mask=m.to(device), labels=lab.to(device)).loss
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 50 == 0:
            print(f"epoch {ep} step {step} loss {loss.item():.3f}")
    print(f"epoch {ep} val loss: {val_loss():.3f}")

for t in tests:
    print("AFTER>", t, "->", sample(t))

model = model.merge_and_unload() if use_lora else model
model.save_pretrained("outputs/gpt2-sft")
tok.save_pretrained("outputs/gpt2-sft")
print("saved to outputs/gpt2-sft")
