"""用训练好的模型生成：python predict.py --run 名字 --file 文章.txt（或 --text "..."）。默认用 CPU，不占显卡。
在平台上点“推理”时不用传参数：模型来自 MODEL_DIR，文章来自上传的文件 INPUT_FILE。"""
import argparse, os, torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
ROOT = os.path.dirname(os.path.abspath(__file__))
p = argparse.ArgumentParser(); p.add_argument("--run"); p.add_argument("--text"); p.add_argument("--file", default=os.environ.get("INPUT_FILE")); a = p.parse_args()
if not (a.text or a.file): p.error("请用 --file / --text 指定文章，或在页面上传输入文件")
d = f"{ROOT}/runs/{a.run}/best" if a.run else os.environ.get("MODEL_DIR") or p.error("请用 --run 指定训练的名字")
tok = AutoTokenizer.from_pretrained(d); m = AutoModelForSeq2SeqLM.from_pretrained(d).eval()
text = a.text or open(a.file, encoding="utf-8").read()
with torch.no_grad():
    o = m.generate(**tok(text, return_tensors="pt", truncation=True, max_length=1024), num_beams=4, max_length=128, no_repeat_ngram_size=3)
out = tok.decode(o[0], skip_special_tokens=True); print(out)
os.makedirs("output", exist_ok=True); open("output/summary.txt", "w", encoding="utf-8").write(out + "\n")
