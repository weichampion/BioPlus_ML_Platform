# Overlay 示例（P0-7 / §10）

```bash
cp -r deploy/k8s/overlays/example deploy/k8s/overlays/<env>
# 修改 kustomization.yaml：镜像仓库、tag、Airflow namespace/SA、StorageClass、GPU 资源
kubectl kustomize deploy/k8s/overlays/<env> >/tmp/render.yaml
kubectl apply -k deploy/k8s/overlays/<env>
```

- 镜像 tag MUST 用 git sha，禁止 `latest`。
- **P0-7**：base 的 `airflow-pod-launcher` / `spark-driver` RoleBinding 默认使用
  `bp-orchestration/airflow-worker`（与仓库自带 Airflow 镜像一致）。你现有 Airflow 的
  namespace / ServiceAccount 不同时，改 overlay 里 `patches` 的 `subjects` 即可，
  不必修改 `deploy/k8s/base/14-training.yaml`、`15-spark.yaml`。
- Airflow namespace 不是 `bp-orchestration` 时，还要把 `NetworkPolicy/release-controller`
  的入站 `namespaceSelector` 改成实际 namespace（overlay 已给出示例）。
- release-controller 默认 `GATE_RUNNER=subprocess`（P0-1）。若改为 `k8s`，确认：
  1. 控制器与 Gate Job 挂同一个 `release-artifacts` PVC（默认 `/artifacts`）；
  2. `GATE_NODE_SELECTOR` 与 `GATE_TOLERATIONS` 让 Job 落到同一节点（`local-path` RWO）；
  3. 控制器 ServiceAccount 有创建 Job / 读 Pod 日志的权限（base 已包含）。
