//! Budget trimming. Disk first (whole downloads), then time (single runs).
//! Baselines are only dropped once no variation is left to drop.

use std::collections::{BTreeMap, BTreeSet};

use crate::core::{Bytes, Millis};

use crate::plan::estimate::{DownloadKey, Estimator};
use crate::plan::{Download, DropReason, DroppedRun, PlannedRun};

#[derive(Debug, Clone, Copy)]
pub(crate) struct Budget {
    pub time: Millis,
    pub disk: Bytes,
}

pub(crate) fn trim(
    mut runs: Vec<PlannedRun>,
    sizes: &BTreeMap<DownloadKey, Bytes>,
    estimator: &dyn Estimator,
    budget: Budget,
) -> (Vec<PlannedRun>, Vec<DroppedRun>) {
    let mut dropped = Vec::new();
    while total_size(&runs, sizes) > budget.disk {
        let Some(key) = download_to_drop(&runs, sizes) else {
            break;
        };
        let (gone, kept): (Vec<_>, Vec<_>) = runs.into_iter().partition(|r| r.download == key);
        runs = kept;
        dropped.extend(gone.into_iter().map(|run| DroppedRun {
            run,
            reason: DropReason::DiskBudget,
        }));
    }
    while total_time(&runs, sizes, estimator) > budget.time {
        // Runs are ordered baselines first, so the last variation is the cheapest to lose.
        let idx = runs
            .iter()
            .rposition(|r| !r.spec.role.is_baseline())
            .or_else(|| runs.len().checked_sub(1));
        let Some(idx) = idx else { break };
        let run = runs.remove(idx);
        dropped.push(DroppedRun {
            run,
            reason: DropReason::TimeBudget,
        });
    }
    (runs, dropped)
}

/// The downloads the runs need, in first-use order.
pub(crate) fn downloads_for(
    runs: &[PlannedRun],
    sizes: &BTreeMap<DownloadKey, Bytes>,
    estimator: &dyn Estimator,
) -> Vec<Download> {
    let mut seen = BTreeSet::new();
    runs.iter()
        .filter(|r| seen.insert(r.download.clone()))
        .map(|r| {
            let size = sizes.get(&r.download).copied().unwrap_or_default();
            Download {
                key: r.download.clone(),
                size,
                est_time: estimator.download_time(size),
            }
        })
        .collect()
}

fn used(runs: &[PlannedRun]) -> BTreeSet<&DownloadKey> {
    runs.iter().map(|r| &r.download).collect()
}

fn total_size(runs: &[PlannedRun], sizes: &BTreeMap<DownloadKey, Bytes>) -> Bytes {
    used(runs)
        .into_iter()
        .fold(Bytes(0), |acc, k| acc.saturating_add(size_of(sizes, k)))
}

fn total_time(
    runs: &[PlannedRun],
    sizes: &BTreeMap<DownloadKey, Bytes>,
    estimator: &dyn Estimator,
) -> Millis {
    let downloads: Millis = used(runs)
        .into_iter()
        .map(|k| estimator.download_time(size_of(sizes, k)))
        .sum();
    downloads + runs.iter().map(|r| r.est_time).sum()
}

/// Largest download that only variations use; failing that, the largest overall.
fn download_to_drop(
    runs: &[PlannedRun],
    sizes: &BTreeMap<DownloadKey, Bytes>,
) -> Option<DownloadKey> {
    let baseline_keys: BTreeSet<_> = runs
        .iter()
        .filter(|r| r.spec.role.is_baseline())
        .map(|r| &r.download)
        .collect();
    let largest = |keys: Vec<&DownloadKey>| {
        keys.into_iter()
            .max_by_key(|k| (size_of(sizes, k), (*k).clone()))
            .cloned()
    };
    let all: Vec<_> = used(runs).into_iter().collect();
    let variation_only: Vec<_> = all
        .iter()
        .copied()
        .filter(|k| !baseline_keys.contains(k))
        .collect();
    largest(variation_only).or_else(|| largest(all))
}

fn size_of(sizes: &BTreeMap<DownloadKey, Bytes>, key: &DownloadKey) -> Bytes {
    sizes.get(key).copied().unwrap_or_default()
}
