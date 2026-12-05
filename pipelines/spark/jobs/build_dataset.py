"""spark-submit 入口（SPEC §2.6 pipelines/spark/jobs）。

    spark-submit --master k8s://https://<apiserver>:6443 --deploy-mode cluster \
      --conf spark.kubernetes.container.image=harbor.local/biopulse/spark:0.1.0 \
      pipelines/spark/jobs/build_dataset.py --task ocsr --version ocsr-v1.3 --sources s3://bronze/manifests/ocsr.jsonl

阶段逻辑在 biopulse_pipelines（镜像内已安装）；这里只把引擎固定为 Spark。
"""

import sys

from biopulse_pipelines.dataset.cli import main

if __name__ == "__main__":
    argv = sys.argv[1:]
    if "--engine" not in argv:
        argv = [*argv, "--engine", "spark"]
    sys.exit(main(argv))
