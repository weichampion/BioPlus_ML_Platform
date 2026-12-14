"""示例：用合成数据训练一个小网络，产出模型文件。演示代码包的写法，不是真实任务。"""
import argparse
import json
import os

import torch
from torch import nn

p = argparse.ArgumentParser()
p.add_argument("--steps", type=int, default=600)
steps = p.parse_args().steps
torch.manual_seed(0)
dev = "cuda" if torch.cuda.is_available() else "cpu"
print("设备：", torch.cuda.get_device_name(0) if dev == "cuda" else "CPU")

x = torch.randn(8000, 20, device=dev)                                # 合成数据：标签由两个特征的乘积决定
y = (x[:, 0] * x[:, 1] > 0).long()
train, test = slice(0, 6000), slice(6000, None)
net = nn.Sequential(nn.Linear(20, 128), nn.ReLU(), nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 2)).to(dev)
opt = torch.optim.Adam(net.parameters(), lr=1e-3)

for step in range(1, steps + 1):
    i = torch.randint(0, 6000, (256,), device=dev)
    loss = nn.functional.cross_entropy(net(x[train][i]), y[train][i])
    opt.zero_grad()
    loss.backward()
    opt.step()
    if step % 20 == 0 or step == steps:
        with torch.no_grad():
            acc = (net(x[test]).argmax(1) == y[test]).float().mean().item()
        print(json.dumps({"step": step, "loss": loss.item(), "test_accuracy": acc}))   # 打印字典，平台自动画曲线

os.makedirs("output", exist_ok=True)                                 # 写到代码目录里的新文件就是结果，可在页面下载
torch.save(net.state_dict(), "output/model.pt")
