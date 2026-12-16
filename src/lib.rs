//! shakedown: detects hardware and runs a suite of LLM inference tests.
//! Pure logic (config, models catalogue, plan, predict) does no I/O; side effects
//! stay in discover, probe, engines, load, telemetry, run and report.

pub mod config;
pub mod core;
pub mod discover;
pub mod engines;
pub mod load;
pub mod models;
pub mod paths;
pub mod plan;
pub mod predict;
pub mod prefix_cache;
pub mod probe;
pub mod report;
pub mod run;
pub mod soak;
pub mod store;
pub mod stress;
pub mod sweep;
pub mod sys;
pub mod telemetry;
