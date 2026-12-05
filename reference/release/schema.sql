-- Release Controller 数据库（SPEC §9.2 / §17.3）
-- PostgreSQL 14+

CREATE TABLE IF NOT EXISTS releases (
  release_id          TEXT PRIMARY KEY,
  model               TEXT NOT NULL,
  task_type           TEXT NOT NULL,
  semantic_version    TEXT NOT NULL,
  training_run_id     TEXT NOT NULL UNIQUE,
  mlflow_run_id       TEXT NOT NULL,
  dataset_version     TEXT NOT NULL,
  dataset_snapshot    BIGINT NOT NULL DEFAULT 0,
  git_sha             TEXT NOT NULL,
  image_digest        TEXT NOT NULL DEFAULT '',
  source_dir          TEXT NOT NULL,
  engine_dir          TEXT,
  runtime             TEXT NOT NULL DEFAULT 'onnx',   -- onnx | trt
  models              JSONB NOT NULL,                 -- [{stage,triton_name,triton_version}]
  artifact_uri        TEXT,
  manifest_sha256     TEXT,
  state               TEXT NOT NULL,
  canary_weight       INT NOT NULL DEFAULT 5,
  previous_release_id TEXT,
  error_code          TEXT,
  error_detail        TEXT,
  attempt             INT NOT NULL DEFAULT 0,
  locked_by           TEXT,
  locked_until        TIMESTAMPTZ,
  created_at          TIMESTAMPTZ NOT NULL DEFAULT now(),
  updated_at          TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_releases_state_created
  ON releases (state, created_at);

CREATE TABLE IF NOT EXISTS release_steps (
  release_id  TEXT NOT NULL REFERENCES releases(release_id) ON DELETE CASCADE,
  step        TEXT NOT NULL,
  status      TEXT NOT NULL,          -- RUNNING | SUCCEEDED | FAILED
  attempt     INT NOT NULL DEFAULT 0,
  output      JSONB,
  error       TEXT,
  started_at  TIMESTAMPTZ,
  finished_at TIMESTAMPTZ,
  PRIMARY KEY (release_id, step)
);

CREATE TABLE IF NOT EXISTS release_events (
  id         BIGSERIAL PRIMARY KEY,
  release_id TEXT NOT NULL REFERENCES releases(release_id) ON DELETE CASCADE,
  event      TEXT NOT NULL,
  payload    JSONB,
  created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_release_events_release
  ON release_events (release_id, id);

-- 路由的持久化副本；Redis 是在线读取源，PG 用于审计/恢复
CREATE TABLE IF NOT EXISTS model_routes (
  model       TEXT PRIMARY KEY,
  generation  BIGINT NOT NULL,
  config      JSONB NOT NULL,
  updated_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS training_runs (
  training_run_id TEXT PRIMARY KEY,
  task_type       TEXT NOT NULL,
  mlflow_run_id   TEXT NOT NULL,
  status          TEXT NOT NULL,
  metrics         JSONB,
  artifact_uri    TEXT,
  created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
  finished_at     TIMESTAMPTZ
);
