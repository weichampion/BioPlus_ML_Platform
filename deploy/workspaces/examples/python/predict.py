"""用训练好的模型生成：python predict.py --run 名字 --file 文章.txt（或 --text "..."）。默认用 CPU，不占显卡。"""
import argparse, os, torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
ROOT = os.path.dirname(os.path.abspath(__file__))
p = argparse.ArgumentParser(); p.add_argument("--run", required=True); g = p.add_mutually_exclusive_group(required=True)
g.add_argument("--text"); g.add_argument("--file"); a = p.parse_args()
d = f"{ROOT}/runs/{a.run}/best"; tok = AutoTokenizer.from_pretrained(d); m = AutoModelForSeq2SeqLM.from_pretrained(d).eval()
text = a.text or open(a.file, encoding="utf-8").read()
with torch.no_grad():
    o = m.generate(**tok(text, return_tensors="pt", truncation=True, max_length=1024), num_beams=4, max_length=128, no_repeat_ngram_size=3)
print(tok.decode(o[0], skip_special_tokens=True))
