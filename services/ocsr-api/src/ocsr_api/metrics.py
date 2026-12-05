"""在线指标（SPEC §12.1）。FR-OBS-01：禁止 request_id/item_id/user_id 作为 label。"""

from prometheus_client import Counter, Gauge, Histogram

LABELS = ["route", "status", "task_type", "model", "model_version", "tenant", "arm"]
REQUESTS = Counter("ocsr_requests_total", "API requests", LABELS)
LATENCY = Histogram("ocsr_request_duration_seconds", "End-to-end latency",
                    ["route", "task_type", "model", "model_version", "arm"],
                    buckets=(0.01, 0.025, 0.05, 0.1, 0.2, 0.35, 0.5, 0.9, 1.5, 2.5, 4.5, 8))
INFLIGHT = Gauge("ocsr_inflight_requests", "In-flight inference requests", ["priority"])
QUEUE_WAIT = Histogram("ocsr_queue_wait_seconds", "Admission wait", ["priority"],
                       buckets=(0.001, 0.005, 0.01, 0.03, 0.1, 0.3, 1))
RDKIT_VALID = Counter("ocsr_rdkit_valid_total", "RDKit validity of outputs", ["model", "arm", "result"])
CONFIDENCE = Histogram("ocsr_confidence", "Prediction confidence", ["task_type", "model", "arm"],
                       buckets=(0.1, 0.3, 0.5, 0.7, 0.8, 0.85, 0.9, 0.95, 0.98, 1.0))
DEGRADED = Counter("ocsr_degraded_total", "Degradations", ["model", "arm", "level"])
STAGE = Histogram("ocsr_stage_duration_seconds", "Per stage latency", ["task_type", "stage"],
                  buckets=(0.001, 0.003, 0.01, 0.02, 0.045, 0.1, 0.3, 1))
EVENTS_DROPPED = Gauge("ocsr_events_dropped", "Events dropped by the async publisher")
