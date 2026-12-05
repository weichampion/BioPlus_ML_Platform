# Runbook: GPU XID / 掉卡（2080 Ti 魔改卡重点）

**症状**：DCGM `XID_ERRORS` > 0；Triton 报 `CUDA error: unknown error`；`nvidia-smi` 异常；推理全挂。

## 1. 判定

```bash
nvidia-smi -q | grep -A5 'Xid\|Retired Pages\|ECC'
dmesg -T | grep -i -E 'xid|nvrm|fallen off the bus' | tail -50
```

| XID | 含义 | 处理 |
| :--- | :--- | :--- |
| 13/31 | 非法内存访问 | 重启进程；复现则降 batch |
| 48 | ECC 错误 | 观察；频繁则换卡 |
| 62 | 页退休 | 显存永久损坏，换卡 |
| 79 | GPU 掉卡 | 断电重启；频繁则换卡 |
| 94 | 容器内非法访问 | 检查越界/驱动 |

## 2. 止血

```bash
# 1) 停止调度到该节点
kubectl cordon ubuntu-2080ti
# 2) 驱逐 Triton（会短暂不可用，API 返回 503 + Retry-After）
kubectl -n bp-online delete pod -l app=triton-ocsr
# 3) 观察重启是否恢复
kubectl -n bp-online get pods -l app=triton-ocsr -w
```

## 3. 恢复

- 能恢复：`kubectl uncordon`，观察 30 分钟 XID 是否复现；临时降功耗 `nvidia-smi -pl 200`。
- 不能恢复：切换到备卡（同型号），恢复 PVC 与 engine；更新节点标签 `gpu-model`。
- 记录：XID 码、时间、负载、温度、驱动版本。

## 4. 预防

- 固定驱动版本，禁止自动升级；
- 温度告警 > 80°C，功耗上限 200–250W；
- 每周 `nvidia-smi -q` + DCGM 巡检；
- 备卡冷备（魔改卡返修周期长）。
