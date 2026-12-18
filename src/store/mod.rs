//! SQLite results store: plans, run state, transitions, metrics, logs and probes.
//! Every state change is committed before the caller acts on it, so a crash at
//! any point leaves a record saying what to resume or clean up.

use std::path::Path;

use crate::core::{CoreError, FailureReason, Metrics, RunId, RunSpec, RunStatus};
use rusqlite::{Connection, OptionalExtension, Transaction, params};
use thiserror::Error;

/// Migrations in order. Never edit one after merge; add a new file instead.
const MIGRATIONS: [&str; 2] = [
    include_str!("migrations/0001_init.sql"),
    include_str!("migrations/0002_phase1.sql"),
];

/// Errors from the store.
#[derive(Debug, Error)]
pub enum StoreError {
    /// SQLite failed.
    #[error("results database error: {0}")]
    Sqlite(#[from] rusqlite::Error),
    /// A stored value didn't decode.
    #[error("results database holds a value this version can't read: {0}")]
    Decode(#[from] serde_json::Error),
    /// The database is from a newer shakedown.
    #[error("results database is schema v{found}, newer than this build's v{supported}; upgrade")]
    TooNew {
        /// Version in the file.
        found: usize,
        /// Newest version this build knows.
        supported: usize,
    },
    /// A run ID isn't in the database.
    #[error("no run with ID {0}")]
    UnknownRun(RunId),
    /// The requested status change isn't allowed.
    #[error("run {run}: {source}")]
    Transition {
        /// Run being changed.
        run: RunId,
        /// The state machine's complaint.
        source: CoreError,
    },
}

/// Row ID of a saved plan.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PlanId(pub i64);

/// A run that still needs work, with where it got to.
#[derive(Debug, Clone, PartialEq)]
pub struct PendingRun {
    /// The run.
    pub spec: RunSpec,
    /// Its last recorded status. Active or failed states need cleanup first.
    pub status: RunStatus,
}

/// Handle to one results database.
pub struct Store {
    conn: Connection,
}

impl Store {
    /// Opens or creates the database at `path` and applies pending migrations.
    pub fn open(path: &Path) -> Result<Self, StoreError> {
        Store::init(Connection::open(path)?)
    }

    /// An in-memory database, for tests and dry runs.
    pub fn open_in_memory() -> Result<Self, StoreError> {
        Store::init(Connection::open_in_memory()?)
    }

    fn init(mut conn: Connection) -> Result<Self, StoreError> {
        conn.pragma_update(None, "foreign_keys", "ON")?;
        conn.pragma_update(None, "journal_mode", "WAL")?;
        migrate(&mut conn)?;
        Ok(Store { conn })
    }

    /// Schema version (number of applied migrations).
    pub fn schema_version(&self) -> Result<usize, StoreError> {
        Ok(self
            .conn
            .pragma_query_value(None, "user_version", |row| row.get::<_, i64>(0))?
            as usize)
    }

    /// Saves a plan. Runs already known keep their status, so re-planning resumes.
    pub fn save_plan(
        &mut self,
        resolved_config: &str,
        runs: &[RunSpec],
    ) -> Result<PlanId, StoreError> {
        let tx = self.conn.transaction()?;
        tx.execute(
            "INSERT INTO plans (resolved_config) VALUES (?1)",
            params![resolved_config],
        )?;
        let plan_id = tx.last_insert_rowid();
        let planned = serde_json::to_string(&RunStatus::Planned)?;
        for (position, run) in runs.iter().enumerate() {
            tx.execute(
                "INSERT INTO runs (id, spec, status, status_json) VALUES (?1, ?2, ?3, ?4) \
                 ON CONFLICT (id) DO NOTHING",
                params![
                    run.id.0,
                    serde_json::to_string(run)?,
                    RunStatus::Planned.code(),
                    planned
                ],
            )?;
            tx.execute(
                "INSERT INTO plan_runs (plan_id, run_id, position) VALUES (?1, ?2, ?3)",
                params![plan_id, run.id.0, position as i64],
            )?;
        }
        tx.commit()?;
        Ok(PlanId(plan_id))
    }

    /// Current status of a run.
    pub fn status(&self, run: &RunId) -> Result<RunStatus, StoreError> {
        let json: Option<String> = self
            .conn
            .query_row(
                "SELECT status_json FROM runs WHERE id = ?1",
                params![run.0],
                |r| r.get(0),
            )
            .optional()?;
        let json = json.ok_or_else(|| StoreError::UnknownRun(run.clone()))?;
        Ok(serde_json::from_str(&json)?)
    }

    /// Records a status change. Call this before acting, so a crash mid-action
    /// leaves the new state on disk. Rejects changes the state machine forbids.
    pub fn transition(&mut self, run: &RunId, next: &RunStatus) -> Result<(), StoreError> {
        let tx = self.conn.transaction()?;
        let current = status_in(&tx, run)?;
        current
            .check_transition(next)
            .map_err(|source| StoreError::Transition {
                run: run.clone(),
                source,
            })?;
        let json = serde_json::to_string(next)?;
        tx.execute(
            "UPDATE runs SET status = ?2, status_json = ?3, \
             updated_at = STRFTIME('%Y-%m-%dT%H:%M:%SZ', 'now') WHERE id = ?1",
            params![run.0, next.code(), json],
        )?;
        tx.execute(
            "INSERT INTO transitions (run_id, from_status, to_status, to_status_json) \
             VALUES (?1, ?2, ?3, ?4)",
            params![run.0, current.code(), next.code(), json],
        )?;
        tx.commit()?;
        Ok(())
    }

    /// Status history of a run, oldest first, not counting the initial `planned`.
    pub fn history(&self, run: &RunId) -> Result<Vec<RunStatus>, StoreError> {
        let mut stmt = self
            .conn
            .prepare("SELECT to_status_json FROM transitions WHERE run_id = ?1 ORDER BY id")?;
        let rows = stmt.query_map(params![run.0], |r| r.get::<_, String>(0))?;
        rows.map(|json| Ok(serde_json::from_str(&json?)?)).collect()
    }

    /// The first run in plan order that isn't finished, or `None` when the plan is done.
    pub fn next_unfinished(&self, plan: PlanId) -> Result<Option<PendingRun>, StoreError> {
        let row: Option<(String, String)> = self
            .conn
            .query_row(
                "SELECT r.spec, r.status_json FROM plan_runs p JOIN runs r ON r.id = p.run_id \
                 WHERE p.plan_id = ?1 AND r.status NOT IN ('done', 'cleaned', 'skipped') \
                 ORDER BY p.position LIMIT 1",
                params![plan.0],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .optional()?;
        row.map(|(spec, status)| {
            Ok(PendingRun {
                spec: serde_json::from_str(&spec)?,
                status: serde_json::from_str(&status)?,
            })
        })
        .transpose()
    }

    /// The most recently saved plan, if any.
    pub fn latest_plan(&self) -> Result<Option<PlanId>, StoreError> {
        let id = self
            .conn
            .query_row("SELECT id FROM plans ORDER BY id DESC LIMIT 1", [], |r| {
                r.get(0)
            })
            .optional()?;
        Ok(id.map(PlanId))
    }

    /// Stores a run's metrics, replacing earlier ones.
    pub fn record_metrics(&mut self, run: &RunId, metrics: &Metrics) -> Result<(), StoreError> {
        self.conn.execute(
            "INSERT INTO metrics (run_id, data) VALUES (?1, ?2) \
             ON CONFLICT (run_id) DO UPDATE SET data = excluded.data, \
             recorded_at = STRFTIME('%Y-%m-%dT%H:%M:%SZ', 'now')",
            params![run.0, serde_json::to_string(metrics)?],
        )?;
        Ok(())
    }

    /// A run's metrics, if recorded.
    pub fn metrics(&self, run: &RunId) -> Result<Option<Metrics>, StoreError> {
        let json: Option<String> = self
            .conn
            .query_row(
                "SELECT data FROM metrics WHERE run_id = ?1",
                params![run.0],
                |r| r.get(0),
            )
            .optional()?;
        json.map(|j| Ok(serde_json::from_str(&j)?)).transpose()
    }

    /// Records where a run's log file for one stream (e.g. `engine-stderr`) lives.
    pub fn add_log(&mut self, run: &RunId, stream: &str, path: &Path) -> Result<(), StoreError> {
        self.conn.execute(
            "INSERT INTO logs (run_id, stream, path) VALUES (?1, ?2, ?3)",
            params![run.0, stream, path.to_string_lossy()],
        )?;
        Ok(())
    }

    /// Log files recorded for a run, as `(stream, path)`.
    pub fn logs(&self, run: &RunId) -> Result<Vec<(String, String)>, StoreError> {
        let mut stmt = self
            .conn
            .prepare("SELECT stream, path FROM logs WHERE run_id = ?1 ORDER BY id")?;
        let rows = stmt.query_map(params![run.0], |r| Ok((r.get(0)?, r.get(1)?)))?;
        Ok(rows.collect::<Result<_, _>>()?)
    }

    /// Caches a probe result as JSON under `(node, kind, cache_key)`.
    pub fn save_probe(
        &mut self,
        node: &str,
        kind: &str,
        cache_key: &str,
        data: &serde_json::Value,
    ) -> Result<(), StoreError> {
        self.conn.execute(
            "INSERT INTO probes (node, kind, cache_key, data) VALUES (?1, ?2, ?3, ?4)",
            params![node, kind, cache_key, data.to_string()],
        )?;
        Ok(())
    }

    /// Newest cached probe for `(node, kind, cache_key)`.
    pub fn latest_probe(
        &self,
        node: &str,
        kind: &str,
        cache_key: &str,
    ) -> Result<Option<serde_json::Value>, StoreError> {
        let json: Option<String> = self
            .conn
            .query_row(
                "SELECT data FROM probes WHERE node = ?1 AND kind = ?2 AND cache_key = ?3 \
                 ORDER BY id DESC LIMIT 1",
                params![node, kind, cache_key],
                |r| r.get(0),
            )
            .optional()?;
        json.map(|j| Ok(serde_json::from_str(&j)?)).transpose()
    }
}

/// A file shakedown downloaded and may therefore delete.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OwnedFile {
    /// Absolute path.
    pub path: String,
    /// What it is, e.g. `model` or `engine`.
    pub kind: String,
    /// SHA-256 checked at download.
    pub sha256: String,
    /// Size in bytes.
    pub size_bytes: u64,
}

/// One run in a plan with everything recorded about it, for reports.
#[derive(Debug, Clone, PartialEq)]
pub struct RunRecord {
    /// The run.
    pub spec: RunSpec,
    /// Current status.
    pub status: RunStatus,
    /// Last status change, RFC 3339 UTC.
    pub updated_at: String,
}

impl Store {
    /// Runs of a plan in plan order.
    pub fn plan_runs(&self, plan: PlanId) -> Result<Vec<RunRecord>, StoreError> {
        let mut stmt = self.conn.prepare(
            "SELECT r.spec, r.status_json, r.updated_at FROM plan_runs p \
             JOIN runs r ON r.id = p.run_id WHERE p.plan_id = ?1 ORDER BY p.position",
        )?;
        let rows = stmt.query_map(params![plan.0], |r| {
            Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?, r.get(2)?))
        })?;
        rows.map(|row| {
            let (spec, status, updated_at) = row?;
            Ok(RunRecord {
                spec: serde_json::from_str(&spec)?,
                status: serde_json::from_str(&status)?,
                updated_at,
            })
        })
        .collect()
    }

    /// The resolved config a plan was saved with, and when.
    pub fn plan_info(&self, plan: PlanId) -> Result<(String, String), StoreError> {
        Ok(self.conn.query_row(
            "SELECT resolved_config, created_at FROM plans WHERE id = ?1",
            params![plan.0],
            |r| Ok((r.get(0)?, r.get(1)?)),
        )?)
    }

    /// Every run that has failed, with the reason, oldest first.
    pub fn failures(&self) -> Result<Vec<(RunSpec, FailureReason)>, StoreError> {
        let mut stmt = self.conn.prepare(
            "SELECT r.spec, t.to_status_json FROM transitions t JOIN runs r ON r.id = t.run_id \
             WHERE t.to_status = 'failed' ORDER BY t.id",
        )?;
        let rows = stmt.query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?)))?;
        let mut out = Vec::new();
        for row in rows {
            let (spec, status) = row?;
            if let RunStatus::Failed(reason) = serde_json::from_str(&status)? {
                out.push((serde_json::from_str(&spec)?, reason));
            }
        }
        Ok(out)
    }

    /// Stores a run's prediction (any JSON), replacing an earlier one.
    pub fn save_prediction(
        &mut self,
        run: &RunId,
        data: &serde_json::Value,
    ) -> Result<(), StoreError> {
        self.conn.execute(
            "INSERT INTO predictions (run_id, data) VALUES (?1, ?2) \
             ON CONFLICT (run_id) DO UPDATE SET data = excluded.data, \
             predicted_at = STRFTIME('%Y-%m-%dT%H:%M:%SZ', 'now')",
            params![run.0, data.to_string()],
        )?;
        Ok(())
    }

    /// A run's stored prediction.
    pub fn prediction(&self, run: &RunId) -> Result<Option<serde_json::Value>, StoreError> {
        let json: Option<String> = self
            .conn
            .query_row(
                "SELECT data FROM predictions WHERE run_id = ?1",
                params![run.0],
                |r| r.get(0),
            )
            .optional()?;
        json.map(|j| Ok(serde_json::from_str(&j)?)).transpose()
    }

    /// Records a file shakedown created, so it may later delete it.
    pub fn add_owned_file(&mut self, file: &OwnedFile) -> Result<(), StoreError> {
        self.conn.execute(
            "INSERT INTO owned_files (path, kind, sha256, size_bytes) VALUES (?1, ?2, ?3, ?4) \
             ON CONFLICT (path) DO UPDATE SET sha256 = excluded.sha256, \
             size_bytes = excluded.size_bytes",
            params![file.path, file.kind, file.sha256, file.size_bytes as i64],
        )?;
        Ok(())
    }

    /// The ownership record for a path, if shakedown created it.
    pub fn owned_file(&self, path: &Path) -> Result<Option<OwnedFile>, StoreError> {
        Ok(self
            .conn
            .query_row(
                "SELECT path, kind, sha256, size_bytes FROM owned_files WHERE path = ?1",
                params![path.to_string_lossy()],
                owned_from_row,
            )
            .optional()?)
    }

    /// Every file shakedown owns.
    pub fn owned_files(&self) -> Result<Vec<OwnedFile>, StoreError> {
        let mut stmt = self
            .conn
            .prepare("SELECT path, kind, sha256, size_bytes FROM owned_files ORDER BY path")?;
        let rows = stmt.query_map([], owned_from_row)?;
        Ok(rows.collect::<Result<_, _>>()?)
    }

    /// Forgets a file after it was deleted.
    pub fn remove_owned_file(&mut self, path: &Path) -> Result<(), StoreError> {
        self.conn.execute(
            "DELETE FROM owned_files WHERE path = ?1",
            params![path.to_string_lossy()],
        )?;
        Ok(())
    }

    /// Records the engine process serving a run, before it can do anything.
    pub fn set_engine_process(
        &mut self,
        run: &RunId,
        pid: u32,
        program: &str,
    ) -> Result<(), StoreError> {
        self.conn.execute(
            "INSERT INTO engine_processes (run_id, pid, program) VALUES (?1, ?2, ?3) \
             ON CONFLICT (run_id) DO UPDATE SET pid = excluded.pid, program = excluded.program, \
             started_at = STRFTIME('%Y-%m-%dT%H:%M:%SZ', 'now')",
            params![run.0, pid, program],
        )?;
        Ok(())
    }

    /// The engine process recorded for a run, as `(pid, program)`.
    pub fn engine_process(&self, run: &RunId) -> Result<Option<(u32, String)>, StoreError> {
        Ok(self
            .conn
            .query_row(
                "SELECT pid, program FROM engine_processes WHERE run_id = ?1",
                params![run.0],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .optional()?)
    }

    /// Forgets a run's engine process once it's confirmed gone.
    pub fn clear_engine_process(&mut self, run: &RunId) -> Result<(), StoreError> {
        self.conn.execute(
            "DELETE FROM engine_processes WHERE run_id = ?1",
            params![run.0],
        )?;
        Ok(())
    }

    /// Saves a discovered node (any JSON).
    pub fn save_node(&mut self, name: &str, data: &serde_json::Value) -> Result<(), StoreError> {
        self.conn.execute(
            "INSERT INTO nodes (name, data) VALUES (?1, ?2)",
            params![name, data.to_string()],
        )?;
        Ok(())
    }

    /// The most recently discovered node with this name.
    pub fn latest_node(&self, name: &str) -> Result<Option<serde_json::Value>, StoreError> {
        let json: Option<String> = self
            .conn
            .query_row(
                "SELECT data FROM nodes WHERE name = ?1 ORDER BY id DESC LIMIT 1",
                params![name],
                |r| r.get(0),
            )
            .optional()?;
        json.map(|j| Ok(serde_json::from_str(&j)?)).transpose()
    }
}

fn owned_from_row(r: &rusqlite::Row<'_>) -> rusqlite::Result<OwnedFile> {
    Ok(OwnedFile {
        path: r.get(0)?,
        kind: r.get(1)?,
        sha256: r.get(2)?,
        size_bytes: r.get::<_, i64>(3)? as u64,
    })
}

fn status_in(tx: &Transaction<'_>, run: &RunId) -> Result<RunStatus, StoreError> {
    let json: Option<String> = tx
        .query_row(
            "SELECT status_json FROM runs WHERE id = ?1",
            params![run.0],
            |r| r.get(0),
        )
        .optional()?;
    let json = json.ok_or_else(|| StoreError::UnknownRun(run.clone()))?;
    Ok(serde_json::from_str(&json)?)
}

fn migrate(conn: &mut Connection) -> Result<(), StoreError> {
    let applied =
        conn.pragma_query_value(None, "user_version", |row| row.get::<_, i64>(0))? as usize;
    if applied > MIGRATIONS.len() {
        return Err(StoreError::TooNew {
            found: applied,
            supported: MIGRATIONS.len(),
        });
    }
    for (index, sql) in MIGRATIONS.iter().enumerate().skip(applied) {
        let tx = conn.transaction()?;
        tx.execute_batch(sql)?;
        tx.pragma_update(None, "user_version", (index + 1) as i64)?;
        tx.commit()?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use crate::core::{
        ContextLen, EngineKind, FailureReason, Quant, RunAxes, RunRole, TokensPerSec, Topology,
    };

    use super::*;

    fn run(model: &str) -> RunSpec {
        let axes = RunAxes {
            engine: EngineKind::LlamaCpp,
            model: model.into(),
            quant: Quant::Bits4,
            context: ContextLen(4096),
            concurrency: 1,
            topology: Topology::SingleDevice,
        };
        RunSpec::new(axes, RunRole::Baseline)
    }

    fn walk(store: &mut Store, id: &RunId, states: &[RunStatus]) {
        for state in states {
            store.transition(id, state).unwrap();
        }
    }

    const TO_DONE: [RunStatus; 6] = [
        RunStatus::Fetching,
        RunStatus::Starting,
        RunStatus::Warming,
        RunStatus::Measuring,
        RunStatus::Checking,
        RunStatus::Done,
    ];

    #[test]
    fn migrations_apply_to_an_empty_database() {
        let store = Store::open_in_memory().unwrap();
        assert_eq!(store.schema_version().unwrap(), MIGRATIONS.len());
    }

    #[test]
    fn reopening_a_file_keeps_state_and_skips_applied_migrations() {
        let dir = std::env::temp_dir().join(format!("shakedown-store-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("results.db");
        let _ = std::fs::remove_file(&path);
        let a = run("a");
        {
            let mut store = Store::open(&path).unwrap();
            store.save_plan("{}", std::slice::from_ref(&a)).unwrap();
            store.transition(&a.id, &RunStatus::Fetching).unwrap();
        }
        let store = Store::open(&path).unwrap();
        assert_eq!(store.status(&a.id).unwrap(), RunStatus::Fetching);
        // Windows refuses to remove a directory while the db file inside it is open.
        drop(store);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn next_unfinished_follows_plan_order() {
        let mut store = Store::open_in_memory().unwrap();
        let (a, b) = (run("a"), run("b"));
        let plan = store.save_plan("{}", &[a.clone(), b.clone()]).unwrap();
        assert_eq!(store.next_unfinished(plan).unwrap().unwrap().spec, a);
        walk(&mut store, &a.id, &TO_DONE);
        assert_eq!(store.next_unfinished(plan).unwrap().unwrap().spec, b);
        store.transition(&b.id, &RunStatus::Fetching).unwrap();
        let pending = store.next_unfinished(plan).unwrap().unwrap();
        assert_eq!(
            pending.status,
            RunStatus::Fetching,
            "interrupted runs come back for cleanup"
        );
        let failed = RunStatus::Failed(FailureReason::Interrupted);
        walk(&mut store, &b.id, &[failed, RunStatus::Cleaned]);
        assert_eq!(store.next_unfinished(plan).unwrap(), None);
    }

    #[test]
    fn replanning_keeps_existing_run_state() {
        let mut store = Store::open_in_memory().unwrap();
        let (a, b) = (run("a"), run("b"));
        store.save_plan("{}", std::slice::from_ref(&a)).unwrap();
        walk(&mut store, &a.id, &TO_DONE);
        let plan = store.save_plan("{}", &[a.clone(), b.clone()]).unwrap();
        assert_eq!(store.status(&a.id).unwrap(), RunStatus::Done);
        assert_eq!(store.next_unfinished(plan).unwrap().unwrap().spec, b);
        assert_eq!(store.latest_plan().unwrap(), Some(plan));
    }

    #[test]
    fn forbidden_transitions_are_rejected_and_not_recorded() {
        let mut store = Store::open_in_memory().unwrap();
        let a = run("a");
        store.save_plan("{}", std::slice::from_ref(&a)).unwrap();
        let err = store.transition(&a.id, &RunStatus::Measuring).unwrap_err();
        assert!(
            err.to_string()
                .contains("can't move from planned to measuring"),
            "{err}"
        );
        assert_eq!(store.status(&a.id).unwrap(), RunStatus::Planned);
        assert!(store.history(&a.id).unwrap().is_empty());
    }

    #[test]
    fn every_transition_is_logged_in_order() {
        let mut store = Store::open_in_memory().unwrap();
        let a = run("a");
        store.save_plan("{}", std::slice::from_ref(&a)).unwrap();
        walk(&mut store, &a.id, &TO_DONE);
        assert_eq!(store.history(&a.id).unwrap(), TO_DONE);
    }

    #[test]
    fn failures_keep_their_reason_after_cleanup() {
        let mut store = Store::open_in_memory().unwrap();
        let a = run("a");
        store.save_plan("{}", std::slice::from_ref(&a)).unwrap();
        let failed = RunStatus::Failed(FailureReason::OutOfMemory);
        walk(
            &mut store,
            &a.id,
            &[RunStatus::Fetching, failed, RunStatus::Cleaned],
        );
        assert_eq!(store.failures().unwrap(), [(a, FailureReason::OutOfMemory)]);
    }

    #[test]
    fn owned_files_and_engine_processes_round_trip() {
        let mut store = Store::open_in_memory().unwrap();
        let file = OwnedFile {
            path: "/sd/models/x.gguf".into(),
            kind: "model".into(),
            sha256: "ab".into(),
            size_bytes: 12,
        };
        store.add_owned_file(&file).unwrap();
        assert_eq!(
            store.owned_file(Path::new("/sd/models/x.gguf")).unwrap(),
            Some(file)
        );
        assert_eq!(store.owned_file(Path::new("/elsewhere")).unwrap(), None);
        store
            .remove_owned_file(Path::new("/sd/models/x.gguf"))
            .unwrap();
        assert!(store.owned_files().unwrap().is_empty());

        let a = run("a");
        store.save_plan("{}", std::slice::from_ref(&a)).unwrap();
        store
            .set_engine_process(&a.id, 4242, "llama-server")
            .unwrap();
        assert_eq!(
            store.engine_process(&a.id).unwrap(),
            Some((4242, "llama-server".into()))
        );
        store.clear_engine_process(&a.id).unwrap();
        assert_eq!(store.engine_process(&a.id).unwrap(), None);
    }

    #[test]
    fn unknown_runs_are_reported() {
        let mut store = Store::open_in_memory().unwrap();
        let err = store
            .transition(&RunId("nope".into()), &RunStatus::Fetching)
            .unwrap_err();
        assert!(matches!(err, StoreError::UnknownRun(_)));
    }

    #[test]
    fn metrics_logs_and_probes_round_trip() {
        let mut store = Store::open_in_memory().unwrap();
        let a = run("a");
        store.save_plan("{}", std::slice::from_ref(&a)).unwrap();
        let metrics = Metrics {
            gen_tokens_per_s: Some(TokensPerSec(31.5)),
            ..Default::default()
        };
        store.record_metrics(&a.id, &metrics).unwrap();
        assert_eq!(store.metrics(&a.id).unwrap(), Some(metrics));
        store
            .add_log(&a.id, "engine-stderr", Path::new("logs/a.err"))
            .unwrap();
        assert_eq!(
            store.logs(&a.id).unwrap(),
            [("engine-stderr".into(), "logs/a.err".into())]
        );
        let probe = serde_json::json!({"bandwidth_gbps": 118.2});
        store
            .save_probe("local", "gpu-bandwidth", "m4-26.1", &probe)
            .unwrap();
        assert_eq!(
            store
                .latest_probe("local", "gpu-bandwidth", "m4-26.1")
                .unwrap(),
            Some(probe)
        );
        assert_eq!(
            store
                .latest_probe("local", "gpu-bandwidth", "other")
                .unwrap(),
            None
        );
    }
}
