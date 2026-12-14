-- Phase 1: predictions per run, files shakedown downloaded (so it only ever
-- deletes its own), engine processes (to clean up after a crash) and nodes.
CREATE TABLE predictions (
    run_id TEXT PRIMARY KEY REFERENCES runs (id),
    data TEXT NOT NULL,
    predicted_at TEXT NOT NULL DEFAULT (STRFTIME('%Y-%m-%dT%H:%M:%SZ', 'now'))
);

CREATE TABLE owned_files (
    path TEXT PRIMARY KEY,
    kind TEXT NOT NULL,
    sha256 TEXT NOT NULL,
    size_bytes INTEGER NOT NULL,
    created_at TEXT NOT NULL DEFAULT (STRFTIME('%Y-%m-%dT%H:%M:%SZ', 'now'))
);

CREATE TABLE engine_processes (
    run_id TEXT PRIMARY KEY REFERENCES runs (id),
    pid INTEGER NOT NULL,
    program TEXT NOT NULL,
    started_at TEXT NOT NULL DEFAULT (STRFTIME('%Y-%m-%dT%H:%M:%SZ', 'now'))
);

CREATE TABLE nodes (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    data TEXT NOT NULL,
    discovered_at TEXT NOT NULL DEFAULT (STRFTIME('%Y-%m-%dT%H:%M:%SZ', 'now'))
);
