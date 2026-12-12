# 当前双节点 K8s 集群融合 Overlay（`llmsever` + `llm1`）

## 1. 环境与集群服务映射表（DEVELOPMENT §2）

| 平台依赖 | 当前集群服务 | 地址 / 配置 |
| :--- | :--- | :--- |
| K8s Control-Plane + 训练卡 | `llmsever`（192.168.1.17） | NVIDIA GeForce RTX 3090 24GB (`sm_86`)，HAMi 10 槽位 |
| K8s Worker + 在线推理卡 | `llm1`（192.168.1.13） | NVIDIA GeForce RTX 2080 Ti 22GB (`sm_75`)，HAMi 10 槽位 |
| PostgreSQL | `ptp/postgres` | `postgres.ptp.svc.cluster.local:5432`（`10.107.20.225:5432`），独立库/账号 `biopulse` |
| Redis & 事件总线 | `imp/redis` | `redis://redis.imp.svc.cluster.local:6379/6`（`10.107.179.163:6379/6`），`EVENT_BUS=redis` |
| S3 对象存储 | `ptp/minio` | 集群内 `http://minio.ptp.svc.cluster.local:9000`（`10.107.70.205:9000`）；外部预签名 `http://192.168.1.17:30900`；桶前缀 `bp-` |
| 私有镜像仓库 | `ptp/registry` | `192.168.1.17:30500`（`10.99.144.165:5000`） |
| 批调度 / 队列调度 | `volcano-system` | Volcano v1.15.3，队列 `bp-online` / `bp-training` / `bp-batch` |
| vGPU 调度 | `kube-system/hami` | HAMi v2.10.0（`hami-core`） |
| 协同标注平台 | `ptp/label-studio` | `http://label-studio.ptp.svc.cluster.local:8080`（NodePort `:30080`） |
| 真实 OCSR 推理引擎 | `decimer-ocsr` / `ocsr-demo` | `192.168.1.17:30500/ocsr/backend`（DECIMER-V2 + RDKit） |
| 监控指标 | `metrics-server` + Prometheus | `metrics.k8s.io` + `http://192.168.1.13:9090` |
| 工作流编排 | Airflow | `http://192.168.1.17:18083` |

## 2. 渲染与部署验证

```bash
# 校验 Kustomize 渲染
kubectl kustomize deploy/k8s/overlays/cluster >/tmp/biopulse-cluster.yaml

# 标记节点推理/训练 GPU 型号并应用 Volcano 队列与命名空间配额
kubectl label node llm1 gpu-model=rtx-2080ti gpu.product=rtx-2080ti --overwrite
kubectl label node llmsever gpu-model=rtx-3090 gpu.product=rtx-3090 --overwrite
kubectl apply -f deploy/k8s/overlays/cluster/volcano-queues.yaml
```
