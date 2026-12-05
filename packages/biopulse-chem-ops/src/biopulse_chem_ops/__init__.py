"""biopulse-chem-ops：训练与在线共用的预处理/后处理（SPEC §10.3）。

一致性约束：
- 图像解码、色彩、缩放、归一化参数全部来自 `preprocess.yaml`，其 hash 进入缓存 key 与 manifest；
- RDKit 版本钉死，并在独立进程池执行（FR-SERVE-07）。
"""

__version__ = "1.4.2"
