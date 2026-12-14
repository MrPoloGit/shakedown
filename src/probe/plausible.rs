//! Plausibility checks: compare probe results with what the hardware should do,
//! and flag outliers instead of silently using them.

/// Published memory bandwidth of Apple Silicon chips, GB/s. Longest names first
/// so `M4 Pro` matches before `M4`.
const APPLE_BANDWIDTH_GBPS: [(&str, f64); 16] = [
    ("M1 Ultra", 800.0),
    ("M2 Ultra", 800.0),
    ("M3 Ultra", 819.0),
    ("M1 Max", 400.0),
    ("M2 Max", 400.0),
    ("M3 Max", 400.0),
    ("M4 Max", 546.0),
    ("M1 Pro", 200.0),
    ("M2 Pro", 200.0),
    ("M3 Pro", 150.0),
    ("M4 Pro", 273.0),
    ("M1", 68.0),
    ("M2", 100.0),
    ("M3", 100.0),
    ("M4", 120.0),
    ("M5", 153.0),
];

/// Published bandwidth for a chip name like `Apple M4 Pro`, if known.
pub fn spec_bandwidth_gbps(chip: &str) -> Option<f64> {
    let name = chip.trim_start_matches("Apple ").trim();
    APPLE_BANDWIDTH_GBPS
        .iter()
        .find(|(known, _)| name == *known || name.starts_with(&format!("{known} ")))
        .map(|(_, gbps)| *gbps)
}

/// One flagged result, in words.
pub type Warning = String;

/// Checks a value against a range; returns a warning if outside.
pub fn check_range(what: &str, value: f64, low: f64, high: f64, unit: &str) -> Option<Warning> {
    (!(low..=high).contains(&value)).then(|| {
        format!(
            "{what} measured {value:.1} {unit}, outside the plausible {low:.0}–{high:.0} {unit}"
        )
    })
}

/// Checks a bandwidth against the chip's published figure. GPUs reach 60–100%
/// of spec; CPUs less, since a few cores can't saturate the bus.
pub fn check_bandwidth(what: &str, chip: &str, gbps: f64, min_fraction: f64) -> Option<Warning> {
    match spec_bandwidth_gbps(chip) {
        Some(spec) => check_range(
            &format!("{what} ({chip}, spec {spec:.0} GB/s)"),
            gbps,
            spec * min_fraction,
            spec * 1.1,
            "GB/s",
        ),
        None => check_range(what, gbps, 1.0, 10_000.0, "GB/s"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn longer_chip_names_match_first() {
        assert_eq!(spec_bandwidth_gbps("Apple M4 Pro"), Some(273.0));
        assert_eq!(spec_bandwidth_gbps("Apple M4"), Some(120.0));
        assert_eq!(spec_bandwidth_gbps("Apple M2"), Some(100.0));
        assert_eq!(spec_bandwidth_gbps("Apple M10"), None);
        assert_eq!(spec_bandwidth_gbps("Intel Xeon"), None);
    }

    #[test]
    fn flags_results_far_from_spec() {
        assert!(check_bandwidth("GPU bandwidth", "Apple M4", 105.0, 0.5).is_none());
        assert!(check_bandwidth("GPU bandwidth", "Apple M4", 20.0, 0.5).is_some());
        assert!(check_bandwidth("GPU bandwidth", "Apple M4", 400.0, 0.5).is_some());
        assert!(check_bandwidth("x", "Unknown", 50.0, 0.5).is_none());
    }
}
