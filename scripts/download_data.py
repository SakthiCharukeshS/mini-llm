import os
import requests

URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"

os.makedirs("data", exist_ok=True)
text = requests.get(URL, timeout=30).text
with open("data/input.txt", "w", encoding="utf-8") as f:
    f.write(text)
print(f"saved data/input.txt ({len(text):,} characters)")
