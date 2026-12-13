# 开发环境镜像（SPEC §17.7 C-32）

- `Dockerfile.python` / `Dockerfile.java`：平台提供的两种环境；在 17 号机构建并推到 `192.168.1.17:30500/notebook/`。
  Java 镜像另需把 [JJava](https://github.com/dflib/jjava/releases) 的 `jjava-1.0a8-py3-none-any.whl` 放到同目录。
- `nbserve.py`：Pod 入口，启动带密码的 JupyterLab，空闲后自动退出。部署在 17 的 `/data/workspaces/service/`，以只读卷挂进 Pod。
- `examples/<kind>/`：首次启动时复制到用户的 `~/examples`。BART 示例的数据不进仓库，用 `python prepare.py --cnn` 生成。

要预装组件：新增一个 `FROM` 现有镜像的 Dockerfile，推到同一仓库，再到“资源与调度 → 开发环境与镜像”添加。镜像必须能以 uid 10001 运行，且有 `python3` 和 `jupyter-lab`。
