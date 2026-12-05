# Runbook: Triton 不可用（P1）

**症状**：`/v1/ocr/structure` 大量 503；`triton-ocsr` Pod 非 Ready；`nv_inference_count` 归零。

## 1. 30 秒判断

```bash
kubectl -n bp-online get pods -l app=triton-ocsr
kubectl -n bp-online logs deploy/triton-ocsr --tail=200 | grep -Ei 'error|fail|oom|xid'
kubectl -n bp-online describe pod -l app=triton-ocsr | tail -40
curl -s localhost:8000/v2/health/ready -o /dev/null -w '%{http_code}\n'
```

| 现象 | 可能原因 | 下一步 |
| :--- | :--- | :--- |
| `CrashLoopBackOff` + OOMKilled | 显存超限 | §2 |
| 启动日志 `no engine for sm_XX` | engine 架构不匹配 | §3 |
| `unable to load model` / hash mismatch | 制品损坏/签名失败 | §4 |
| Pod Ready 但 503 | 上游熔断/网络策略 | §5 |
| GPU XID | 硬件/驱动 | 见 `gpu-xid.md` |

## 2. 显存 OOM

```bash
kubectl -n bp-online exec deploy/triton-ocsr -- nvidia-smi
# 临时降载：卸载病理模型（如已加载）
curl -X POST localhost:8000/v2/repository/models/pathology_vit/unload
# 降低 batch：改 config.pbtxt 的 max_batch_size 后滚动重启
kubectl -n bp-online rollout restart deploy/triton-ocsr
```

> 不要用 `kubectl delete pod` 反复重启；先确认是不是 canary 版本未卸载导致双份显存。

## 3. 架构不匹配

```bash
nvidia-smi --query-gpu=compute_cap --format=csv,noheader   # 7.5 => sm_75
ls /models/ocsr_encoder/arch/
```

修复：用 `build_trt.sh --arch sm_75` 重建，更新 PVC 中的制品，再滚动重启。
**禁止**把 sm_86 的 plan 软链到 sm_75 节点。

## 4. 制品校验失败

```bash
cosign verify-blob --signature /models/manifest.sig /models/manifest.yaml
sha256sum /models/ocsr_encoder/1/model.plan
grep -A3 engine_sha256 /models/manifest.yaml
```

修复：回滚到上一版制品（`mc cp` 到 PVC），或重新发布。

## 5. Ready 但请求失败

```bash
# 直连 Triton，绕过 API
curl -s -X POST localhost:8000/v2/models/ocsr_encoder/infer \
  -H 'Content-Type: application/json' \
  -d '{"inputs":[{"name":"image","shape":[1,3,384,384],"datatype":"FP16","data":"..."}]}'
# 检查 NetworkPolicy / Service endpoints
kubectl -n bp-online get endpointslice | grep triton
```

## 6. 恢复后

- [ ] 确认 `ocsr_rdkit_valid_total` 回到基线
- [ ] 确认无 canary 残留（`/v2/repository/index`）
- [ ] 检查队列是否已清空、是否有 429 堆积
- [ ] 记录事故时间线与根因（48h 内复盘）
