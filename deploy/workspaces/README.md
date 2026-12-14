# 开发环境镜像（SPEC §17.7 C-32）

- `Dockerfile.python` / `Dockerfile.java`：平台提供的两种环境；在 17 号机构建并推到 `192.168.1.17:30500/notebook/`。
  Java 镜像另需把 [JJava](https://github.com/dflib/jjava/releases) 的 `jjava-1.0a8-py3-none-any.whl` 放到同目录。
- `nbserve.py`：Pod 入口，启动带密码的 JupyterLab，空闲后自动退出。部署在 17 的 `/data/workspaces/service/`，以只读卷挂进 Pod。
- `runstore.py` / `runjob.py`（C-35 正式运行）：前者是 bp-dev 里的常驻小服务，保存代码快照、日志和结果（17 的 `/data/workspaces/runs`）；后者是训练 Pod 的入口。改动后复制到 `/data/workspaces/service/`，前者还要重启 `deployment/run-store`。
  代码目录里可放 `biopulse.yaml` 写默认设置：`command`、`smoke`、`gpumem_gb`、`cpu`、`memory_gb`、`max_hours`、`model`（`name` / `path`，成功后存入模型库）、`infer`（用模型推理的命令，从 `MODEL_DIR`、`INPUT_FILE` 取模型和输入）、`serve`（部署为在线接口时的启动命令，或 `command` / `port` / `health`；监听 `PORT`，从 `MODEL_FILE` 读模型）、`build`（预装依赖，写法同 `ptp.yaml`）。
- 本地上传的代码包（C-36）由 `run-store` 解压、检查和构建；`examples/package/` 是页面上“下载示例代码包”的内容，改动后重新打包到 `web/public/samples/code-package-example.zip`。
- 镜像构建（`overlays/node13/buildkit.yaml`）：`/data/workspaces/service/` 里还要有 `buildctl`（取自 BuildKit 镜像）和 `py/`（自带的 musl 版 Python，让任何镜像都能执行 `runjob.py`）：
  `docker run --rm -v /data/workspaces/service/py:/o python:3.13-alpine sh -c 'mkdir -p /o/lib /o/usr/local/bin /o/usr/local/lib; cp /lib/ld-musl-x86_64.so.1 /o/lib/; cp -L /usr/lib/lib{ffi,z,bz2,lzma,ssl,crypto,expat}.so* /usr/local/lib/libpython3.13.so.1.0 /o/lib/; cp /usr/local/bin/python3.13 /o/usr/local/bin/; cp -r /usr/local/lib/python3.13 /o/usr/local/lib/'`
- `Dockerfile.package-base` → `192.168.1.17:30500/notebook/python:1.0-build`：给代码包自己的 `Dockerfile` 用的基础镜像（带 PyTorch / CUDA）。不要直接 `FROM notebook/python:1.0`：它把 pip 包装到个人目录，运行时换了用户就看不到。
- `examples/<kind>/`：首次启动时复制到用户的 `~/examples`。BART 示例的数据不进仓库，用 `python prepare.py --cnn` 生成。

要预装组件：新增一个 `FROM` 现有镜像的 Dockerfile，推到同一仓库，再到“资源与调度 → 开发环境与镜像”添加。镜像必须能以 uid 10001 运行，且有 `python3` 和 `jupyter-lab`。
