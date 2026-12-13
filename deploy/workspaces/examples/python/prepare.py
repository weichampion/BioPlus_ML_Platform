"""准备训练数据 → data/{train,val,test}.jsonl，每行 {"text": 原文, "summary": 目标文本}

公开数据：  python prepare.py --cnn --train 20000 --val 500 --test 500
自己的数据：python prepare.py --input my.csv --text-col 原文列 --summary-col 摘要列     （支持 csv / jsonl，自动去重并切分）
"""
import argparse, json, os, random, urllib.request
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
p = argparse.ArgumentParser()
p.add_argument("--cnn", action="store_true"); p.add_argument("--input")
p.add_argument("--text-col", default="text"); p.add_argument("--summary-col", default="summary")
p.add_argument("--train", type=int, default=20000); p.add_argument("--val", type=int, default=500)
p.add_argument("--test", type=int, default=500); p.add_argument("--out", default=f"{ROOT}/data")
a = p.parse_args()


def clean(df):
    df = df[["text", "summary"]].dropna().astype(str).apply(lambda s: s.str.strip())
    df = df[(df.text.str.len() >= 30) & (df.summary.str.len() >= 5)]
    return df.drop_duplicates("text")          # 同一原文不能同时出现在训练集和测试集


if a.cnn:
    def fetch(name):
        f = f"{ROOT}/raw/{name}"; os.makedirs(os.path.dirname(f), exist_ok=True)
        if not os.path.exists(f):
            print("下载", name, flush=True)
            url = f"https://hf-mirror.com/datasets/abisee/cnn_dailymail/resolve/main/3.0.0/{name}"
            req = urllib.request.Request(url, headers={"User-Agent": "curl/8"})
            with urllib.request.urlopen(req, timeout=60) as r, open(f + ".part", "wb") as w:
                while b := r.read(1 << 20): w.write(b)
            os.rename(f + ".part", f)
        return clean(pd.read_parquet(f).rename(columns={"article": "text", "highlights": "summary"}))
    parts, n, i = [], 0, 0
    while n < a.train and i < 3:
        parts.append(fetch(f"train-{i:05d}-of-00003.parquet")); n += len(parts[-1]); i += 1
    sets = {"train": pd.concat(parts).head(a.train) if parts else pd.DataFrame(columns=["text", "summary"]),
            "val": fetch("validation-00000-of-00001.parquet").head(a.val),
            "test": fetch("test-00000-of-00001.parquet").head(a.test)}
else:
    if not a.input: p.error("需要 --cnn 或 --input")
    df = pd.read_csv(a.input) if a.input.endswith(".csv") else pd.read_json(a.input, lines=True)
    df = clean(df.rename(columns={a.text_col: "text", a.summary_col: "summary"})).sample(frac=1, random_state=42)
    k = max(1, len(df) // 10)                  # 8 : 1 : 1
    sets = {"val": df[:k], "test": df[k:2 * k], "train": df[2 * k:]}

os.makedirs(a.out, exist_ok=True)
for name, d in sets.items():
    with open(f"{a.out}/{name}.jsonl", "w", encoding="utf-8") as w:
        for r in d.to_dict("records"): w.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(name, len(d), "条")
