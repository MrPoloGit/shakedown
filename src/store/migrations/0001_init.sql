-- Run state lives in `runs`, keyed by the stable run ID, so re-planning the
-- same config reuses existing state. `plan_runs` records each plan's order.
CREATE TABLE plans (
    id INTEGER PRIMARY KEY,
    created_at TEXT NOT NULL DEFAULT (STRFTIME('%Y-%m-%dT%H:%M:%SZ', 'now')),
    resolved_config TEXT NOT NULL
);

CREATE TABLE runs (
    id TEXT PRIMARY KEY,
    spec TEXT NOT NULL,
    status TEXT NOT NULL,
    status_json TEXT NOT NULL,
    updated_at TEXT NOT NULL DEFAULT (STRFTIME('%Y-%m-%dT%H:%M:%SZ', 'now'))
);

CREATE TABLE plan_runs (
    plan_id INTEGER NOT NULL REFERENCES plans (id),
    run_id TEXT NOT NULL REFERENCES runs (id),
    position INTEGER NOT NULL,
    PRIMARY KEY (plan_id, run_id)
);

CREATE INDEX plan_runs_by_position ON plan_runs (plan_id, position);

CREATE TABLE transitions (
    id INTEGER PRIMARY KEY,
    run_id TEXT NOT NULL REFERENCES runs (id),
    from_status TEXT NOT NULL,
    to_status TEXT NOT NULL,
    to_status_json TEXT NOT NULL,
    at TEXT NOT NULL DEFAULT (STRFTIME('%Y-%m-%dT%H:%M:%SZ', 'now'))
);

CREATE INDEX transitions_by_run ON transitions (run_id, id);

CREATE TABLE metrics (
    run_id TEXT PRIMARY KEY REFERENCES runs (id),
    data TEXT NOT NULL,
    recorded_at TEXT NOT NULL DEFAULT (STRFTIME('%Y-%m-%dT%H:%M:%SZ', 'now'))
);

CREATE TABLE logs (
    id INTEGER PRIMARY KEY,
    run_id TEXT NOT NULL REFERENCES runs (id),
    stream TEXT NOT NULL,
    path TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT (STRFTIME('%Y-%m-%dT%H:%M:%SZ', 'now'))
);

CREATE TABLE probes (
    id INTEGER PRIMARY KEY,
    node TEXT NOT NULL,
    kind TEXT NOT NULL,
    cache_key TEXT NOT NULL,
    data TEXT NOT NULL,
    measured_at TEXT NOT NULL DEFAULT (STRFTIME('%Y-%m-%dT%H:%M:%SZ', 'now'))
);

CREATE INDEX probes_by_key ON probes (node, kind, cache_key, id);
