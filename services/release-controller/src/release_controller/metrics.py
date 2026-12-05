"""发布指标（SPEC §12.1 发布类）。"""

from prometheus_client import Counter, Gauge, Histogram

RELEASE_TOTAL = Counter("release_total", "Release state transitions", ["state"])
STAGE_DURATION = Histogram("release_stage_duration_seconds", "Time spent in each release state", ["state"],
                           buckets=(1, 5, 15, 30, 60, 120, 300, 600, 1800, 3600))
TIME_TO_SERVE = Histogram("time_to_serve_seconds", "Release request to promoted",
                          buckets=(60, 300, 900, 1800, 2700, 3600, 7200, 14400))
CANARY_WEIGHT = Gauge("canary_weight", "Current canary weight", ["model"])
ROLLBACK_SECONDS = Histogram("release_rollback_seconds", "Route rollback latency",
                             buckets=(0.01, 0.05, 0.1, 0.5, 1, 2, 5, 10, 30))
RELEASE_INCIDENTS = Counter("release_incidents_total", "Release incidents (timeouts in must-complete states)",
                            ["kind"])
