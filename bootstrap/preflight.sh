#!/usr/bin/env bash
# preflight.sh —— 真机环境事实采集（只读，不安装/不修改）
#
# 用法（每台机器都跑一遍）：
#   bash bootstrap/preflight.sh
#   bash bootstrap/preflight.sh /tmp/preflight-node-a.md
#
# 目的：把 SPEC 里的【估算】换成【实测】；发现"驱动/显存/网卡/K8s"与假设不符。
set -u

OUT="${1:-preflight-$(hostname)-$(date +%Y%m%d-%H%M).md}"
exec > >(tee "$OUT") 2>&1

section() { printf '\n\n## %s\n\n' "$1"; }
kv()      { printf '| %s | %s |\n' "$1" "$2"; }
run()     { printf '\n```\n$ %s\n' "$*"; eval "$*" 2>&1 || printf '\n(exit %s)\n' "$?"; printf '```\n'; }
have()    { command -v "$1" >/dev/null 2>&1; }

printf '# Preflight: %s\n\n' "$(hostname)"
printf '| 项 | 值 |\n| :--- | :--- |\n'
kv "时间" "$(date -Is)"
kv "用户" "$(whoami)"
kv "主机名" "$(hostname)"
kv "内核" "$(uname -r)"
kv "架构" "$(uname -m)"
kv "sudo" "$(sudo -n true 2>/dev/null && echo yes || echo 'no/interactive')"

section "1. 操作系统"
run "cat /etc/os-release 2>/dev/null | head -20"
run "uname -a"
run "timedatectl 2>/dev/null | head -20"
run "systemctl --version 2>/dev/null | head -2"

section "2. CPU / 内存 / 磁盘"
run "lscpu | sed -n '1,30p'"
run "free -h"
run "lsblk -o NAME,SIZE,TYPE,MOUNTPOINT,MODEL"
run "df -hT | grep -vE 'tmpfs|overlay'"
run "cat /proc/meminfo | head -5"

section "3. GPU / 驱动"
if have nvidia-smi; then
  run "nvidia-smi"
  run "nvidia-smi --query-gpu=index,name,memory.total,memory.used,compute_cap,driver_version,pstate,temperature.gpu,power.draw,power.limit --format=csv"
  run "nvidia-smi topo -m 2>/dev/null || true"
  run "nvidia-smi -q -d MEMORY,ECC,POWER,TEMPERATURE 2>/dev/null | sed -n '1,120p'"
  run "nvidia-smi --query-gpu=clocks.sm,clocks.mem,clocks.max.sm --format=csv"
else
  echo "**nvidia-smi 不存在：GPU 驱动未安装或不在 PATH。**"
fi
run "lspci -nn | grep -i -E 'nvidia|3d|vga' || true"
run "lsmod | grep -i nvidia || true"
run "cat /proc/driver/nvidia/version 2>/dev/null || true"

section "4. 容器运行时 / NVIDIA Container Toolkit"
if have nvidia-container-toolkit; then nvidia-container-toolkit --version; fi
if have nvidia-ctk; then nvidia-ctk --version 2>/dev/null | head -3; fi
if have docker; then
  run "docker version --format '{{.Server.Version}}' 2>/dev/null || true"
  run "docker info 2>/dev/null | grep -iE 'runtimes|nvidia|cgroup|storage' || true"
fi
if have containerd; then
  run "containerd --version"
  run "systemctl is-active containerd 2>/dev/null || true"
  run "containerd config dump 2>/dev/null | grep -A6 -i 'nvidia' | head -40 || true"
fi
if have crictl; then
  run "crictl version 2>/dev/null || true"
  run "crictl info 2>/dev/null | head -30 || true"
fi
run "ls -l /etc/containerd/config.toml /etc/docker/daemon.json 2>/dev/null || true"

section "5. Kubernetes 现状"
if have kubectl; then
  run "kubectl version --client 2>/dev/null | head -5 || true"
  run "kubectl cluster-info 2>/dev/null || true"
  run "kubectl get nodes -o wide 2>/dev/null || true"
  run "kubectl get pods -A 2>/dev/null | head -40 || true"
  run "kubectl get nodes -o jsonpath='{range .items[*]}{.metadata.name}{\"\\t\"}{.status.allocatable.nvidia\\.com/gpu}{\"\\n\"}{end}' 2>/dev/null || true"
  run "kubectl describe node 2>/dev/null | grep -E 'nvidia.com/gpu|Capacity|Allocatable|Taints' | head -30 || true"
  run "kubectl get storageclass 2>/dev/null || true"
  run "kubectl get runtimeclass 2>/dev/null || true"
else
  echo "**kubectl 不存在：K8s 未安装或未配置。**"
fi
if have kubeadm; then kubeadm version -o short 2>/dev/null || true; fi
if have kubelet; then kubelet --version 2>/dev/null || true; fi

section "6. 网络"
run "ip -br address"
run "ip route"
for i in $(ls /sys/class/net | grep -v lo); do
  echo "- $i speed: $(cat /sys/class/net/$i/speed 2>/dev/null || echo n/a) Mb/s, mtu: $(cat /sys/class/net/$i/mtu 2>/dev/null || echo n/a)"
done
run "cat /etc/resolv.conf 2>/dev/null | head -10"
run "ss -lntp 2>/dev/null | head -40 || true"
run "command -v ufw >/dev/null && ufw status 2>/dev/null || true"
run "command -v firewall-cmd >/dev/null && firewall-cmd --state 2>/dev/null || true"
run "iptables -S 2>/dev/null | head -20 || true"
run "chronyc tracking 2>/dev/null || true"

section "7. 存储与挂载"
run "mount | grep -E ' / | /data | /models | /var/lib' | head -20"
run "cat /etc/fstab"
run "ls -ld /data /models /var/lib/rancher /var/lib/kubelet 2>/dev/null || true"
run "cat /proc/sys/fs/inotify/max_user_watches 2>/dev/null || true"
run "cat /proc/sys/vm/max_map_count 2>/dev/null || true"
run "df -h /dev/shm 2>/dev/null || true"

section "8. 安全 / 内核参数"
run "mokutil --sb-state 2>/dev/null || true"
run "getenforce 2>/dev/null || true"
run "aa-status 2>/dev/null | head -5 || true"
run "swapon --show 2>/dev/null || true"
run "ulimit -n; ulimit -u"
run "sysctl net.bridge.bridge-nf-call-iptables net.ipv4.ip_forward net.ipv6.conf.all.forwarding 2>/dev/null || true"
run "lsmod | grep -E 'br_netfilter|overlay|nvidia' || true"

section "9. 工具版本"
for c in helm argocd mc rpk psql redis-cli curl jq yq iperf3 fio nvtop; do
  if have "$c"; then printf -- '- `%s`: %s\n' "$c" "$(command -v "$c")"; else printf -- '- `%s`: **missing**\n' "$c"; fi
done

section "10. 镜像"
if have docker; then run "docker images --format '{{.Repository}}:{{.Tag}} {{.Size}}' 2>/dev/null | head -30"; fi
if have crictl; then run "crictl images 2>/dev/null | head -30"; fi

section "11. 结论 / 待确认"
cat <<'EOF'
请重点核对：

- [ ] GPU 显存是否真的是 22GB（2080 Ti 魔改）/ 24GB（3090）
- [ ] compute capability 是否为 7.5 / 8.6
- [ ] 驱动版本、CUDA 版本是否与 Triton/TRT 镜像匹配
- [ ] `nvidia-container-toolkit` 是否安装、containerd 是否配置 nvidia runtime
- [ ] K8s 是否已装、节点是否 Ready、`nvidia.com/gpu` 是否可分配
- [ ] 磁盘可用空间是否 ≥ 500GB（数据/模型/镜像）
- [ ] 双机网卡速率是 1GbE 还是 10GbE
- [ ] swap 是否关闭、时间同步是否正常
- [ ] 防火墙是否放行 6443/2379/10250/30000-32767
- [ ] 是否有 Secure Boot（可能阻止魔改驱动）
EOF

printf '\n报告已写入：%s\n' "$OUT"
