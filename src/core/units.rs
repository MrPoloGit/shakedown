//! Unit newtypes that cross crate boundaries, with parsing from config strings.

use std::borrow::Cow;
use std::fmt;
use std::str::FromStr;

use schemars::{JsonSchema, Schema, SchemaGenerator, json_schema};
use serde::{Deserialize, Deserializer, Serialize, Serializer, de};

use crate::core::error::CoreError;

const DECIMAL_UNITS: [(&str, u64); 4] = [
    ("TB", 1_000_000_000_000),
    ("GB", 1_000_000_000),
    ("MB", 1_000_000),
    ("KB", 1_000),
];
const BINARY_UNITS: [(&str, u64); 4] = [
    ("TiB", 1 << 40),
    ("GiB", 1 << 30),
    ("MiB", 1 << 20),
    ("KiB", 1 << 10),
];

/// A size in bytes. Parses `400GB`, `1.5GiB`, `512MB` or a plain integer.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Bytes(pub u64);

impl Bytes {
    /// Creates a size from decimal gigabytes (10^9 bytes).
    pub fn from_gb(gb: f64) -> Self {
        Bytes((gb * 1e9).round().max(0.0) as u64)
    }

    /// Size in decimal gigabytes.
    pub fn as_gb(self) -> f64 {
        self.0 as f64 / 1e9
    }

    /// Rounded, human-readable form for estimates, e.g. `17.3 GB`.
    pub fn human(self) -> String {
        for (unit, factor) in DECIMAL_UNITS {
            if self.0 >= factor {
                return format!("{:.1} {unit}", self.0 as f64 / factor as f64);
            }
        }
        format!("{} B", self.0)
    }

    /// Adds two sizes, saturating at `u64::MAX`.
    pub fn saturating_add(self, other: Bytes) -> Bytes {
        Bytes(self.0.saturating_add(other.0))
    }
}

impl fmt::Display for Bytes {
    // Exact compact form so a resolved config round-trips: `400GB`, `3GiB`, `1234B`.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.0 == 0 {
            return f.write_str("0B");
        }
        for (unit, factor) in DECIMAL_UNITS.iter().chain(BINARY_UNITS.iter()) {
            if self.0.is_multiple_of(*factor) {
                return write!(f, "{}{unit}", self.0 / factor);
            }
        }
        write!(f, "{}B", self.0)
    }
}

impl FromStr for Bytes {
    type Err = CoreError;

    fn from_str(input: &str) -> Result<Self, Self::Err> {
        let err = |reason: &str| CoreError::parse("size", input, reason);
        let (number, unit) = split_number(input.trim());
        let factor: u64 = match unit.trim().to_ascii_lowercase().as_str() {
            "" | "b" => 1,
            "kb" => 1_000,
            "mb" => 1_000_000,
            "gb" => 1_000_000_000,
            "tb" => 1_000_000_000_000,
            "kib" => 1 << 10,
            "mib" => 1 << 20,
            "gib" => 1 << 30,
            "tib" => 1 << 40,
            _ => {
                return Err(err(
                    "unknown unit; use B, KB, MB, GB, TB or KiB, MiB, GiB, TiB",
                ));
            }
        };
        // Whole numbers go through integer maths so large sizes stay exact.
        if let Ok(whole) = number.parse::<u64>() {
            return whole
                .checked_mul(factor)
                .map(Bytes)
                .ok_or_else(|| err("size out of range"));
        }
        let value: f64 = number
            .parse()
            .map_err(|_| err("expected a number like 400GB"))?;
        let bytes = value * factor as f64;
        if !bytes.is_finite() || bytes < 0.0 || bytes > u64::MAX as f64 {
            return Err(err("size out of range"));
        }
        Ok(Bytes(bytes.round() as u64))
    }
}

/// A duration in milliseconds. Parses `20m`, `8h`, `1h30m`, `90s`, `250ms`.
/// Fractional so it can also carry measured latencies.
#[derive(Debug, Clone, Copy, Default, PartialEq, PartialOrd)]
pub struct Millis(pub f64);

impl Millis {
    /// Creates a duration from whole seconds.
    pub fn from_secs(secs: f64) -> Self {
        Millis(secs * 1000.0)
    }

    /// Duration in seconds.
    pub fn as_secs(self) -> f64 {
        self.0 / 1000.0
    }

    /// Converts to a `std::time::Duration`, clamping negatives to zero.
    pub fn to_duration(self) -> std::time::Duration {
        std::time::Duration::from_secs_f64(self.as_secs().max(0.0))
    }
}

impl std::ops::Add for Millis {
    type Output = Millis;
    fn add(self, other: Millis) -> Millis {
        Millis(self.0 + other.0)
    }
}

impl std::iter::Sum for Millis {
    fn sum<I: Iterator<Item = Millis>>(iter: I) -> Millis {
        iter.fold(Millis(0.0), |a, b| a + b)
    }
}

impl fmt::Display for Millis {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.0.fract() != 0.0 || self.0 < 0.0 {
            return write!(f, "{:.3}ms", self.0);
        }
        let mut rest = self.0 as u64;
        if rest == 0 {
            return f.write_str("0s");
        }
        for (unit, factor) in [("h", 3_600_000), ("m", 60_000), ("s", 1_000), ("ms", 1)] {
            if rest >= factor {
                write!(f, "{}{unit}", rest / factor)?;
                rest %= factor;
            }
        }
        Ok(())
    }
}

impl FromStr for Millis {
    type Err = CoreError;

    fn from_str(input: &str) -> Result<Self, Self::Err> {
        let err = |reason: &str| CoreError::parse("duration", input, reason);
        let mut rest = input.trim();
        if rest.is_empty() {
            return Err(err("empty duration"));
        }
        let mut total = 0.0;
        while !rest.is_empty() {
            let (number, after) = split_number(rest);
            let value: f64 = number
                .parse()
                .map_err(|_| err("expected e.g. 20m, 8h, 1h30m"))?;
            let unit_len = after
                .find(|c: char| !c.is_ascii_alphabetic())
                .unwrap_or(after.len());
            let factor = match &after[..unit_len] {
                "ms" => 1.0,
                "s" => 1_000.0,
                "m" => 60_000.0,
                "h" => 3_600_000.0,
                "d" => 86_400_000.0,
                "" => return Err(err("missing unit; write e.g. 90s, 20m or 8h")),
                _ => return Err(err("unknown unit; use ms, s, m, h or d")),
            };
            total += value * factor;
            rest = after[unit_len..].trim_start();
        }
        if !total.is_finite() || total < 0.0 {
            return Err(err("duration out of range"));
        }
        Ok(Millis(total))
    }
}

/// A token rate in tokens per second.
#[derive(Debug, Clone, Copy, Default, PartialEq, PartialOrd, Serialize, Deserialize)]
#[serde(transparent)]
pub struct TokensPerSec(pub f64);

impl TokensPerSec {
    /// Rate from a token count over a duration; zero when the duration is zero.
    pub fn from_count(tokens: u64, elapsed: Millis) -> Self {
        if elapsed.0 <= 0.0 {
            return TokensPerSec(0.0);
        }
        TokensPerSec(tokens as f64 / elapsed.as_secs())
    }

    /// Average time between tokens at this rate; `None` for a zero rate.
    pub fn time_per_token(self) -> Option<Millis> {
        (self.0 > 0.0).then(|| Millis(1000.0 / self.0))
    }
}

impl fmt::Display for TokensPerSec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:.1} tok/s", self.0)
    }
}

/// A context length in tokens. Parses `8k` (8192), `128k` or a plain integer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ContextLen(pub u32);

impl fmt::Display for ContextLen {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.0 != 0 && self.0.is_multiple_of(1024) {
            write!(f, "{}k", self.0 / 1024)
        } else {
            write!(f, "{}", self.0)
        }
    }
}

impl FromStr for ContextLen {
    type Err = CoreError;

    fn from_str(input: &str) -> Result<Self, Self::Err> {
        let err = |reason: &str| CoreError::parse("context length", input, reason);
        let (number, unit) = split_number(input.trim());
        let value: u32 = number
            .parse()
            .map_err(|_| err("expected e.g. 8k or 4096"))?;
        let tokens = match unit {
            "" => Some(value),
            "k" | "K" => value.checked_mul(1024),
            _ => return Err(err("unknown suffix; use k (1024 tokens) or a plain number")),
        };
        match tokens {
            Some(0) => Err(err("context length must be above zero")),
            Some(tokens) => Ok(ContextLen(tokens)),
            None => Err(err("context length out of range")),
        }
    }
}

fn split_number(input: &str) -> (&str, &str) {
    let end = input
        .find(|c: char| !(c.is_ascii_digit() || c == '.'))
        .unwrap_or(input.len());
    input.split_at(end)
}

macro_rules! string_serde {
    ($ty:ty, $expecting:literal, $schema:tt) => {
        impl Serialize for $ty {
            fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
                serializer.collect_str(self)
            }
        }

        impl<'de> Deserialize<'de> for $ty {
            fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
                struct Visit;
                impl de::Visitor<'_> for Visit {
                    type Value = $ty;
                    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                        f.write_str($expecting)
                    }
                    fn visit_str<E: de::Error>(self, v: &str) -> Result<$ty, E> {
                        v.parse().map_err(E::custom)
                    }
                    fn visit_u64<E: de::Error>(self, v: u64) -> Result<$ty, E> {
                        self.visit_str(&v.to_string())
                    }
                    fn visit_i64<E: de::Error>(self, v: i64) -> Result<$ty, E> {
                        self.visit_str(&v.to_string())
                    }
                }
                deserializer.deserialize_any(Visit)
            }
        }

        impl JsonSchema for $ty {
            fn schema_name() -> Cow<'static, str> {
                stringify!($ty).into()
            }
            fn json_schema(_: &mut SchemaGenerator) -> Schema {
                json_schema!($schema)
            }
        }
    };
}

string_serde!(Bytes, "a size such as 400GB or 1.5GiB", {
    "description": "Size with unit, e.g. 400GB, 1.5GiB, 512MB.",
    "type": ["string", "integer"],
    "pattern": "^\\s*[0-9.]+\\s*([KMGT]i?B|B)?\\s*$"
});
string_serde!(Millis, "a duration such as 20m, 8h or 1h30m", {
    "description": "Duration with unit, e.g. 90s, 20m, 8h, 1h30m.",
    "type": "string",
    "pattern": "^\\s*([0-9.]+\\s*(ms|s|m|h|d)\\s*)+$"
});
string_serde!(ContextLen, "a context length such as 8k or 4096", {
    "description": "Context length in tokens; k means 1024, e.g. 8k = 8192.",
    "type": ["string", "integer"],
    "pattern": "^[0-9]+[kK]?$"
});

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use super::*;

    #[test]
    fn parses_sizes_in_decimal_and_binary_units() {
        assert_eq!("400GB".parse::<Bytes>().unwrap(), Bytes(400_000_000_000));
        assert_eq!("1.5 GiB".parse::<Bytes>().unwrap(), Bytes(1_610_612_736));
        assert_eq!("512mb".parse::<Bytes>().unwrap(), Bytes(512_000_000));
        assert_eq!("1234".parse::<Bytes>().unwrap(), Bytes(1234));
        assert!("12XB".parse::<Bytes>().is_err());
        assert!("GB".parse::<Bytes>().is_err());
    }

    #[test]
    fn displays_sizes_compactly_and_humanly() {
        assert_eq!(Bytes(400_000_000_000).to_string(), "400GB");
        assert_eq!(Bytes(3 << 30).to_string(), "3GiB");
        assert_eq!(Bytes(1234).to_string(), "1234B");
        assert_eq!(Bytes(0).to_string(), "0B");
        assert_eq!(Bytes(17_300_000_000).human(), "17.3 GB");
        assert_eq!(Bytes(999).human(), "999 B");
    }

    #[test]
    fn parses_compound_durations() {
        assert_eq!("20m".parse::<Millis>().unwrap(), Millis(1_200_000.0));
        assert_eq!("1h30m".parse::<Millis>().unwrap(), Millis(5_400_000.0));
        assert_eq!("250ms".parse::<Millis>().unwrap(), Millis(250.0));
        assert_eq!("1.5h".parse::<Millis>().unwrap(), Millis(5_400_000.0));
        assert!(
            "20".parse::<Millis>().is_err(),
            "unitless durations are ambiguous"
        );
        assert!("5y".parse::<Millis>().is_err());
        assert!("".parse::<Millis>().is_err());
    }

    #[test]
    fn displays_durations_compactly() {
        assert_eq!(Millis(5_400_000.0).to_string(), "1h30m");
        assert_eq!(Millis(90_000.0).to_string(), "1m30s");
        assert_eq!(Millis(1_500.0).to_string(), "1s500ms");
        assert_eq!(Millis(12.25).to_string(), "12.250ms");
        assert_eq!(Millis(0.0).to_string(), "0s");
    }

    #[test]
    fn parses_and_displays_context_lengths() {
        assert_eq!("8k".parse::<ContextLen>().unwrap(), ContextLen(8192));
        assert_eq!("4096".parse::<ContextLen>().unwrap(), ContextLen(4096));
        assert_eq!(ContextLen(16384).to_string(), "16k");
        assert_eq!(ContextLen(1000).to_string(), "1000");
        assert!("0".parse::<ContextLen>().is_err());
        assert!("8m".parse::<ContextLen>().is_err());
    }

    #[test]
    fn computes_token_rates() {
        let rate = TokensPerSec::from_count(100, Millis(2_000.0));
        assert_eq!(rate, TokensPerSec(50.0));
        assert_eq!(rate.time_per_token(), Some(Millis(20.0)));
        assert_eq!(TokensPerSec::from_count(5, Millis(0.0)), TokensPerSec(0.0));
        assert_eq!(rate.to_string(), "50.0 tok/s");
    }

    #[test]
    fn units_deserialize_from_strings_and_integers() {
        let bytes: Bytes = serde_json::from_str("\"2GB\"").unwrap();
        assert_eq!(bytes, Bytes(2_000_000_000));
        let ctx: ContextLen = serde_json::from_str("4096").unwrap();
        assert_eq!(ctx, ContextLen(4096));
        assert_eq!(serde_json::to_string(&ContextLen(8192)).unwrap(), "\"8k\"");
    }

    proptest! {
        #[test]
        fn bytes_round_trip_through_display(n in any::<u64>()) {
            let parsed: Bytes = Bytes(n).to_string().parse().unwrap();
            prop_assert_eq!(parsed, Bytes(n));
        }

        #[test]
        fn whole_millis_round_trip_through_display(n in 0u64..1_000_000_000_000) {
            let parsed: Millis = Millis(n as f64).to_string().parse().unwrap();
            prop_assert_eq!(parsed, Millis(n as f64));
        }

        #[test]
        fn context_round_trips_through_display(n in 1u32..4_000_000) {
            let parsed: ContextLen = ContextLen(n).to_string().parse().unwrap();
            prop_assert_eq!(parsed, ContextLen(n));
        }
    }
}

/// Serde helpers that write units as plain JSON numbers, for machine output
/// where the unit lives in the key name (`est_time_ms`, `size_bytes`).
pub mod as_number {
    use serde::Serializer;

    use super::{Bytes, Millis};

    /// Writes a `Millis` as a number of milliseconds.
    pub fn millis<S: Serializer>(value: &Millis, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_f64((value.0 * 1000.0).round() / 1000.0)
    }

    /// Writes `Bytes` as an integer.
    pub fn bytes<S: Serializer>(value: &Bytes, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_u64(value.0)
    }
}
