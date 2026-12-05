# Bootstrap：从裸 Ubuntu 到可开发环境

> 目标：让两台机器在 **1–2 天**内达到"GPU 可调度、Triton 能推理、平台骨架能启动"的状态。
> 不追求一次装完全部组件；按 Gate 逐步验证，任何一步失败都停下来修。

---

## 0. 先做事实采集（30 分钟）

在 **两台机器** 上分别执行：

```bash
cd biopulse_platform
bash bootstrap/preflight.sh
```

输出 `preflight-<hostname>-<时间>.md`。重点核对：

- GPU 显存是否真是 24GB / 22GB；
- compute capability 是否 8.6 / 7.5；
- 驱动、CUDA、`nvidia-container-toolkit` 是否就绪；
- K8s 是否已装、`nvidia.com/gpu` 是否可分配；
- 磁盘可用空间、网卡速率（1GbE 还是 10GbE）；
- swap、时间同步、防火墙、Secure Boot。

**把两份 preflight 结果对照 SPEC §1.6 / §10.5 / §15 的估算**，不一致的地方先改 SPEC 再开发。

---

## 1. 拓扑与变量（先填好）

| 变量 | Node-A | Node-B |
| :--- | :--- | :--- |
| 主机名 | `ubuntu-3090` | `ubuntu-2080ti` |
| IP | `<NODE_A_IP>` | `<NODE_B_IP>` |
| GPU | RTX 3090 24GB (sm_86) | RTX 2080 Ti 22GB (sm_75) |
| 角色 | control-plane + 训练 + 存储 | worker + 在线推理 |
| 数据盘 | `/data`（≥ 500GB） | `/data`（≥ 200GB） |
| 模型盘 | — | `/models`（PVC，≥ 50GB） |

建议：

- control-plane 放 Node-A（3090），Node-B 只做推理/流处理；
- 两机静态 IP，`/etc/hosts` 互配；
- 时间同步用 chrony；
- 内网带宽 ≥ 2.5GbE；1GbE 也能跑，但 MinIO 读会成为训练瓶颈。

---

## 2. Phase 0：OS 基线（两机都做）

```bash
# 2.1 关闭 swap（kubelet 要求）
sudo swapoff -a
sudo sed -i '/ swap / s/^/#/' /etc/fstab

# 2.2 内核模块
cat <<'EOF' | sudo tee /etc/modules-load.d/k8s.conf
overlay
br_netfilter
EOF
sudo modprobe overlay
sudo modprobe br_netfilter

# 2.3 sysctl
cat <<'EOF' | sudo tee /etc/sysctl.d/99-k8s.conf
net.bridge.bridge-nf-call-iptables  = 1
net.bridge.bridge-nf-call-ip6tables = 1
net.ipv4.ip_forward                 = 1
fs.inotify.max_user_watches         = 524288
vm.max_map_count                    = 262144
EOF
sudo sysctl --system

# 2.4 文件描述符
cat <<'EOF' | sudo tee /etc/security/limits.d/99-biopulse.conf
* soft nofile 65536
* hard nofile 65536
EOF

# 2.5 时间同步
sudo apt-get update && sudo apt-get install -y chrony
sudo systemctl enable --now chrony
chronyc tracking

# 2.6 /dev/shm 检查（容器默认 64MB 会坑 PyTorch/Triton）
df -h /dev/shm
```

**Gate 0**：`swapon --show` 为空；`sysctl net.ipv4.ip_forward` = 1；`chronyc tracking` 正常；`df -h /dev/shm` 记录大小。

---

## 3. Phase 1：容器运行时 + NVIDIA Toolkit（两机）

```bash
# 3.1 containerd（K8s 用）
sudo apt-get install -y containerd
sudo mkdir -p /etc/containerd
containerd config default | sudo tee /etc/containerd/config.toml
sudo sed -i 's/SystemdCgroup = false/SystemdCgroup = true/' /etc/containerd/config.toml
sudo systemctl restart containerd

# 3.2 Docker（仅用于本地 smoke/调试；K8s 仍用 containerd）
sudo apt-get install -y docker.io
sudo systemctl enable --now docker

# 3.3 NVIDIA container toolkit（复用宿主驱动，不要重装驱动）
sudo apt-get install -y nvidia-container-toolkit
sudo nvidia-ctk runtime configure --runtime=containerd
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart containerd docker

# 3.4 验证 GPU 容器
sudo docker run --rm --gpus all nvcr.io/nvidia/cuda:12.2.0-base-ubuntu22.04 nvidia-smi
```

**Gate 1**：`docker run --gpus all ... nvidia-smi` 能看到两张卡（各自机器上 1 张）；`nvidia-smi` 显存与预期一致。

> 2080 Ti 魔改卡：**不要**让 GPU Operator 或 apt 自动升级驱动；固定版本，记录到 SPEC。Secure Boot 可能阻止未签名驱动，必要时关闭或 enroll MOK。

---

## 4. Phase 2：Kubernetes（Node-A 初始化，Node-B 加入）

```bash
# 4.1 安装 kubelet/kubeadm/kubectl（版本按需固定，示例 1.29）
sudo apt-get install -y apt-transport-https ca-certificates curl gpg
# 按官方文档添加 pkgs.k8s.io 源后：
sudo apt-get install -y kubelet=1.29.* kubeadm=1.29.* kubectl=1.29.*
sudo apt-mark hold kubelet kubeadm kubectl

# 4.2 初始化（Node-A）
sudo kubeadm init \
  --apiserver-advertise-address=<NODE_A_IP> \
  --control-plane-endpoint=<NODE_A_IP>:6443 \
  --pod-network-cidr=10.244.0.0/16 \
  --service-cidr=10.96.0.0/12 \
  --cri-socket=unix:///run/containerd/containerd.sock

# 4.3 kubeconfig
mkdir -p $HOME/.kube
sudo cp /etc/kubernetes/admin.conf $HOME/.kube/config
sudo chown $(id -u):$(id -g) $HOME/.kube/config

# 4.4 Node-B 加入（在 Node-B 执行 kubeadm init 输出的 join 命令）
```

**Gate 2**：`kubectl get nodes` 两台 Ready；`kubectl get pods -A` 无 CrashLoop。

---

## 5. Phase 3：CNI / MetalLB / Ingress / Storage

```bash
# 5.1 Calico（按网络环境选择版本/镜像源）
kubectl apply -f https://raw.githubusercontent.com/projectcalico/calico/v3.28.0/manifests/calico.yaml

# 5.2 MetalLB
kubectl apply -f https://raw.githubusercontent.com/metallb/metallb/v0.14.8/config/manifests/metallb-native.yaml
```

MetalLB 地址池（按你的网段改）：

```yaml
apiVersion: metallb.io/v1beta1
kind: IPAddressPool
metadata: {name: default, namespace: metallb-system}
spec: {addresses: ["192.168.1.240-192.168.1.250"]}
---
apiVersion: metallb.io/v1beta1
kind: L2Advertisement
metadata: {name: default, namespace: metallb-system}
spec: {ipAddressPools: [default]}
```

```bash
# 5.3 ingress-nginx
helm repo add ingress-nginx https://kubernetes.github.io/ingress-nginx
helm upgrade --install ingress-nginx ingress-nginx/ingress-nginx -n ingress-nginx --create-namespace

# 5.4 local-path
kubectl apply -f https://raw.githubusercontent.com/rancher/local-path-provisioner/v0.0.28/deploy/local-path-storage.yaml
kubectl patch storageclass local-path -p '{"metadata":{"annotations":{"storageclass.kubernetes.io/is-default-class":"true"}}}'
```

**Gate 3**：`kubectl get sc` 有默认 StorageClass；创建一个 PVC 能 Bound；MetalLB 能分配 IP。

> `local-path` 是节点绑定：Pod 漂移后数据不可用。MinIO/PG 必须固定节点 + 备份。

---

## 6. Phase 4：GPU 设备插件（关键）

**不要装 GPU Operator 的驱动**。只装 device plugin，复用宿主驱动：

```bash
helm repo add nvdp https://nvidia.github.io/k8s-device-plugin
helm upgrade --install nvidia-device-plugin nvdp/nvidia-device-plugin \
  -n kube-system \
  --set nfd.enabled=true \
  --set gfd.enabled=true \
  --set driver.enabled=false
```

验证：

```bash
kubectl get nodes -o jsonpath='{range .items[*]}{.metadata.name}{" "}{.status.allocatable.nvidia\.com/gpu}{"\n"}{end}'
kubectl run gpu-test --rm -i --restart=Never \
  --image=nvcr.io/nvidia/cuda:12.2.0-base-ubuntu22.04 \
  --overrides='{"spec":{"containers":[{"name":"gpu-test","image":"nvcr.io/nvidia/cuda:12.2.0-base-ubuntu22.04","command":["nvidia-smi"],"resources":{"limits":{"nvidia.com/gpu":"1"}}}]}}' 
```

**Gate 4**：节点显示 `nvidia.com/gpu: 1`；GPU Pod 能跑 `nvidia-smi`。

---

## 7. Phase 5：命名空间、配额、优先级、taint

```bash
kubectl apply -f reference/k8s/tenancy/00-namespaces-quotas.yaml
kubectl apply -f reference/k8s/tenancy/10-priorityclasses.yaml
kubectl taint nodes ubuntu-2080ti dedicated=inference:NoSchedule
```

**Gate 5**：`kubectl get resourcequota -A`；在线 namespace 只能 Triton/API 申请 GPU；训练 Pod 不能调度到 2080Ti。

---

## 8. Phase 6：数据服务

按团队习惯用 Helm 或清单部署：

| 组件 | 关键要求 |
| :--- | :--- |
| MinIO | 单实例 + PVC + 备份；桶 `bronze/silver/gold/models` |
| PostgreSQL | PVC + WAL 归档；库 `biopulse`、`mlflow` |
| Redis | 单实例 + 密码；持久化可选 |
| Redpanda | 单实例 + PVC；topic 按 SPEC §7.4 |
| MLflow | PG backend + MinIO artifact |

**Gate 6**：`mc mb`/`mc cp` 成功；`psql -c 'select 1'`；`redis-cli ping`；`rpk cluster health`。

> 不要在这一步追求 HA；先跑通，再按 SPEC §13 做备份与恢复演练。

---

## 9. Phase 7：可观测性

```bash
helm repo add prometheus-community https://prometheus-community.github.io/helm-charts
helm upgrade --install kube-prometheus-stack prometheus-community/kube-prometheus-stack \
  -n bp-observability --create-namespace

# DCGM exporter（GPU 指标）
helm repo add gpu-helm-charts https://nvidia.github.io/dcgm-exporter/helm-charts
helm upgrade --install dcgm-exporter gpu-helm-charts/dcgm-exporter -n bp-observability
```

**Gate 7**：Grafana 能查到 `DCGM_FI_DEV_GPU_UTIL`、`DCGM_FI_DEV_FB_USED`、`nvidia-smi` 温度/功耗。

---

## 10. Phase 8：Triton hello world（先不接真模型）

先用一个最小 ONNX（Add）验证 GPU → Triton → HTTP：

```bash
cd bootstrap/triton-hello
bash run.sh
```

预期：`/v2/health/ready` 200；`a+b` 返回 `[11,22,33,44]`。

**Gate 8**：Triton 在 GPU 上推理成功；记录 Triton 镜像 tag、TRT 版本、启动耗时。

然后把同一个模型放进 K8s：

```bash
kubectl create configmap triton-hello-config --from-file=config.pbtxt -n bp-online
# 用一个临时 PVC/ConfigMap 挂载 model_repository，Deployment 参考 reference/k8s/triton-deployment.yaml
```

> 真模型（OCSR）等数据/训练就绪后再接；不要用真模型做环境验证。

---

## 11. Phase 9：第一条垂直切片（第 1 周目标）

```
浏览器上传 → ocsr-api（mock 推理）→ 结果页 → 反馈
```

- `ocsr-api` 用 `MOCK_INFERENCE=1`，不依赖 Triton；
- `web` 起 Workspace + Jobs + Review；
- 数据走 MinIO/PG；
- 这条链路通了，再替换成真 Triton。

**Gate 9**：上传 1 张图 → 3 秒内看到结果 → 复核 → 反馈写入 PG/Redpanda。

---

## 12. Phase 10：HAMi（可选，最后做）

- 只在 `bp-dev` / 离线批使用；
- 不要在 `bp-online` 开 HAMi；
- 不要与 MPS 同节点；
- 先验证 `gpumem/gpucores` 隔离与 TRT/CUDA Graph 兼容性。

```bash
helm repo add hami-charts https://project-hami.github.io/HAMi/
helm upgrade --install hami hami-charts/hami -n kube-system \
  --set devicePlugin.deviceSplitCount=10 \
  --set devicePlugin.deviceMemoryScaling=1.0 \
  --set devicePlugin.deviceCoreScaling=1.0
```

**Gate 10**：两个 dev Pod 各 6GB 切片共存；OOM 只杀自己；在线 Triton 不受影响。

---

## 13. 总验收

```bash
bash bootstrap/smoke.sh --gpu-test
```

期望：

- 节点 Ready；
- GPU 可分配；
- GPU Pod 可跑；
- Triton ready；
- MinIO/PG/Redis/Redpanda 可连；
- 至少一条垂直切片可演示。

---

## 14. 真机常见坑

| 坑 | 现象 | 处理 |
| :--- | :--- | :--- |
| Secure Boot | 魔改驱动加载失败 | 关闭 Secure Boot 或 enroll MOK |
| GPU Operator 装驱动 | 覆盖 22G 魔改驱动 | `driver.enabled=false`，只用 device plugin |
| containerd cgroup | kubelet 起不来 | `SystemdCgroup = true` |
| swap 未关 | kubelet 拒绝启动 | `swapoff -a` + fstab |
| `br_netfilter` 未加载 | Pod 网络不通 | modprobe + sysctl |
| local-path | Pod 漂移后数据丢 | 固定节点 + 备份 |
| `/dev/shm` 64MB | PyTorch/Triton 崩 | Pod 挂 `emptyDir: medium: Memory, sizeLimit: 2Gi` |
| 防火墙 | join/跨节点失败 | 放行 6443/2379/10250/30000-32767 |
| 时间不同步 | TLS/JWT 失败 | chrony |
| HAMi + MPS | CUDA 冲突 | 二选一 |
| `nvidia.com/gpu` 小数 | 调度失败 | 只能整数；切片用 `gpumem/gpucores` |
| 2080Ti 温度/功耗 | 降频、XID | 功耗上限、风道、DCGM 告警 |

---

## 15. 把实测结果写回 SPEC

采到这些数字后，更新 `SPEC.md` 的【估算】：

- GPU 显存 / compute cap / 驱动 / CUDA；
- 磁盘可用空间、网卡速率；
- `bench_train_step.py` 的 img/s 与显存；
- Triton 启动耗时、`perf_analyzer` 的 P99；
- 单页处理时间、GPU 利用率。

**不要**在实测前把估算当承诺写进对外文档。
