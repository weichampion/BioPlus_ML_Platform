# Triton 模型仓库种子

- `model_repository/*/config.pbtxt`：模型级配置（SPEC §10.2 / §17.4），**只放 config，不放版本目录**。
  版本目录由 release-controller 的 sync 步骤（`release_controller.sync` / K8s sync Job）写入共享 PVC。
- `ocsr_decoder_model.py`：Python backend 批量 beam 解码骨架（来自 `reference/`，需接入真实 decoder；
  发布时作为 `decoder/model.py` 随制品打包）。
- 优先级约定：`priority 1` = 交互，`priority 2` = 批处理（`ocsr-api` 的 `X-Request-Priority` 映射）。
- `--strict-model-config=true`，`--model-control-mode=explicit`（FR-SERVE-05 / SPEC §9.5）。
