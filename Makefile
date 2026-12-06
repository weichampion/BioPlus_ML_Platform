# BioPulse 开发入口（SPEC §16.2 M0：make up 起环境）
PY        ?= python3
VENV      ?= .venv
PIP        = $(VENV)/bin/pip
PYTHON     = $(VENV)/bin/python
PYTHONPATH := packages/biopulse-core/src:packages/biopulse-tasks/src:packages/biopulse-chem-ops/src:services/ocsr-api/src:services/job-worker/src:services/release-controller/src:ml/src:pipelines/src
export PYTHONPATH

.PHONY: help venv test lint openapi openapi-check check migrate up down logs dev-api dev-controller demo-artifact demo-pipeline real-case pipelines-up web-dev web-types

help:
	@grep -E '^[a-z-]+:.*?## ' $(MAKEFILE_LIST) | awk -F':.*?## ' '{printf "  %-16s %s\n", $$1, $$2}'

venv: ## 创建虚拟环境并安装开发依赖
	$(PY) -m venv $(VENV)
	$(PIP) install -U pip
	$(PIP) install -r requirements-dev.txt

test: ## 运行全部测试（单元 + 服务 + 端到端）
	$(PYTHON) -m pytest

lint: ## ruff 静态检查
	$(VENV)/bin/ruff check packages services ml scripts tests

openapi: ## 从代码导出 services/ocsr-api/openapi.yaml
	$(PYTHON) scripts/export_openapi.py

openapi-check: ## CI：OpenAPI 与代码一致
	$(PYTHON) scripts/export_openapi.py --check

migrate: ## 应用数据库迁移（PG_DSN=... make migrate；新库会自动建表）
	$(PYTHON) -m alembic upgrade head

check: test openapi-check ## CI 门禁

up: ## docker compose 起全栈（MOCK 推理，无需 GPU）
	docker compose up -d --build

down: ## 停止全栈
	docker compose down

logs: ## 查看服务日志
	docker compose logs -f ocsr-api release-controller job-worker

dev-api: ## 本地单进程 API（SQLite + 内存 Redis + MOCK 推理）
	MOCK_INFERENCE=1 OCSR_CHEM_INLINE=1 PG_DSN=sqlite:///./.data/dev.db REDIS_URL=fakeredis://dev EVENT_BUS=redis \
	  $(PYTHON) -m uvicorn ocsr_api.app:create_app --factory --port 8080

dev-controller: ## 本地发布控制器（Fake Triton；门禁以子进程运行；需真实 Redis 与 API 共享路由）
	MOCK_INFERENCE=1 PG_DSN=sqlite:///./.data/dev.db REDIS_URL=redis://localhost:6379/0 GATE_RUNNER=subprocess \
	  $(PYTHON) -m uvicorn release_controller.app:create_app --factory --port 8090

demo-artifact: ## 生成一份可通过 G1–G4 的演示训练产物
	$(PYTHON) -m biopulse_ml.demo make-artifact --task ocsr --out .data/train-out/demo

DEV_ENV = PG_DSN=sqlite:///./.data/dev.db OBJECT_STORE=local OBJECT_STORE_ROOT=./.data/objects TASKSPEC_DIR=./tasks \
          ARTIFACT_ROOT=./.data/runs

demo-pipeline: ## 本地一条龙：合成数据 → 数据集（LocalEngine）→ 训练 → 评估 → 导出（CPU，无需 Spark/GPU）
	$(PYTHON) -c "from pathlib import Path; from biopulse_pipelines.dataset.synthetic import classification_sources as c; \
	  print(c(Path('.data/raw/path'), ['tumor','normal','stroma','necrosis'], per_class=60))"
	$(DEV_ENV) $(PYTHON) -m biopulse_pipelines.dataset.cli --task pathology-classification --version path-demo \
	  --sources .data/raw/path/sources.jsonl --min-per-split 10 --min-per-class 10
	printf 'recipe: linear_softmax\nseed: 42\n' > .data/linear.yaml
	$(DEV_ENV) $(PYTHON) -m biopulse_ml.cli train --task pathology-classification --dataset-version path-demo \
	  --run-id demo-1 --config .data/linear.yaml --gpu none
	$(DEV_ENV) $(PYTHON) -m biopulse_ml.cli evaluate --task pathology-classification --dataset-version path-demo --run-id demo-1
	$(DEV_ENV) $(PYTHON) -m biopulse_ml.cli export --task pathology-classification --dataset-version path-demo --run-id demo-1

REAL_CASE_DIR ?= /data/biopulse/real-case/cifar10
REAL_CASE_SOURCES ?= /data/biopulse/raw/cifar10/sources.jsonl

real-case: ## 真实案例：CIFAR-10 60k → 训练 → 发布 → 推理/压测（需先设置 PG_DSN/OBJECT_STORE_ROOT/REDIS_URL）
	$(PYTHON) scripts/run_real_case.py --workdir $(REAL_CASE_DIR) --build-sources $(REAL_CASE_SOURCES) \
	  --dataset-version cifar10-v1 --run-id cifar10-run-$(shell date +%s) --semantic-version 1.0.0 \
	  --accuracy-samples 300 --load-requests 300 --concurrency 8

pipelines-up: ## docker compose 起 Airflow + Spark local（--profile pipelines）
	docker compose --profile pipelines up -d --build airflow

web-dev: ## 前端开发服务器（代理 /v1 → :8080）
	cd web && npm install && npm run dev

web-types: ## 从 OpenAPI 生成前端类型（FR-WEB-07）
	cd web && npm run gen:api
