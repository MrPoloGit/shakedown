//! shakedown: detects hardware and runs a suite of LLM inference tests.
//! Pure logic (config, models, plan) does no I/O; side effects stay at the edges.

pub mod config;
pub mod core;
pub mod models;
pub mod plan;
pub mod store;
