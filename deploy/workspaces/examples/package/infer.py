"""示例：加载模型库里的模型做推理。平台用环境变量告诉代码模型和输入文件在哪里。"""
import csv
import os

import torch
from torch import nn

model_dir = os.environ["MODEL_DIR"]                                  # 页面上选的模型
data = os.environ.get("INPUT_FILE") or "sample_input.csv"            # 页面上传的输入文件；没传就用包里自带的
dev = "cuda" if torch.cuda.is_available() else "cpu"
net = nn.Sequential(nn.Linear(20, 128), nn.ReLU(), nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 2)).to(dev)
net.load_state_dict(torch.load(f"{model_dir}/model.pt", map_location=dev, weights_only=True))
net.eval()

with open(data, encoding="utf-8-sig") as f:
    rows = [[float(v) for v in r] for r in list(csv.reader(f))[1:] if r]
with torch.no_grad():
    prob = net(torch.tensor(rows, device=dev)).softmax(1)[:, 1].tolist()

os.makedirs("output", exist_ok=True)
with open("output/predictions.csv", "w", newline="") as f:           # 新写出的文件可在页面下载
    w = csv.writer(f)
    w.writerow(["row", "probability", "label"])
    w.writerows([i, round(p, 4), int(p > 0.5)] for i, p in enumerate(prob, 1))
print(f"模型 {model_dir}，输入 {os.path.basename(data)}，共 {len(rows)} 行，预测为 1 的有 {sum(p > 0.5 for p in prob)} 行")
