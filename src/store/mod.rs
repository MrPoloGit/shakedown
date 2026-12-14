//! SQLite results store: plans, run state, transitions, metrics, logs and probes.
//! Every state change is committed before the caller acts on it, so a crash at
//! any point leaves a record saying what to resume or clean up.

use std::path::Path;

use crate::core::{CoreError, Metrics, RunId, RunSpec, RunStatus};
use rusqlite::{Connection, OptionalExtension, Transaction, params};
use thiserror::Error;

/// Migrations in order. Never edit one after merge; add a new file instead.
const MIGRATIONS: [&str; 1] = [include_str!("migrations/0001_init.sql")];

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
