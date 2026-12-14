//! Skips runs that can't work: if a run ran out of memory, a run of the same
//! family that needs at least as much memory will too. Pure.

use crate::core::{FailureReason, RunId, RunSpec};

/// The earlier out-of-memory failure that makes `spec` hopeless, if any.
/// Same engine, model, quant and topology, with no less context or concurrency.
pub fn likely_oom(spec: &RunSpec, failures: &[(RunSpec, FailureReason)]) -> Option<RunId> {
    let a = &spec.axes;
    failures
        .iter()
        .filter(|(_, reason)| *reason == FailureReason::OutOfMemory)
        .map(|(failed, _)| failed)
        .find(|f| {
            let b = &f.axes;
            f.id != spec.id
                && b.engine == a.engine
                && b.model == a.model
                && b.quant == a.quant
                && b.topology == a.topology
                && b.context <= a.context
                && b.concurrency <= a.concurrency
        })
        .map(|f| f.id.clone())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::{ContextLen, EngineKind, Quant, RunAxes, RunRole, Topology};

    fn spec(model: &str, context: u32, concurrency: u32) -> RunSpec {
        RunSpec::new(
            RunAxes {
                engine: EngineKind::LlamaCpp,
                model: model.into(),
                quant: Quant::Bits4,
                context: ContextLen(context),
                concurrency,
                topology: Topology::SingleDevice,
            },
            RunRole::Baseline,
        )
    }

    #[test]
    fn bigger_runs_of_an_oom_family_are_skipped() {
        let failed = spec("m", 8192, 1);
        let failures = vec![(failed.clone(), FailureReason::OutOfMemory)];
        assert_eq!(
            likely_oom(&spec("m", 16384, 1), &failures),
            Some(failed.id.clone())
        );
        assert_eq!(likely_oom(&spec("m", 8192, 4), &failures), Some(failed.id));
    }

    #[test]
    fn smaller_runs_other_models_and_other_failures_still_run() {
        let failures = vec![
            (spec("m", 8192, 1), FailureReason::OutOfMemory),
            (spec("n", 1024, 1), FailureReason::Crash { exit_code: None }),
        ];
        assert_eq!(likely_oom(&spec("m", 4096, 1), &failures), None);
        assert_eq!(likely_oom(&spec("other", 16384, 1), &failures), None);
        assert_eq!(likely_oom(&spec("n", 16384, 1), &failures), None);
        assert_eq!(
            likely_oom(&spec("m", 8192, 1), &failures),
            None,
            "a run never skips itself"
        );
    }
}
