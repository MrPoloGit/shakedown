//! Parsing `--vary`, `--only` and `--exclude` flag values into a config layer.

use std::str::FromStr;

use crate::core::CoreError;

use crate::config::error::ConfigError;
use crate::config::schema::{Filter, Vary};

const VARY_AXES: &str = "quant, context, concurrency, topology";
const FILTER_AXES: &str = "engine, model, quant, context, concurrency, topology";

/// Parses `--vary key=a,b,c` into the matching `vary` list.
pub fn parse_vary(flag: &str, vary: &mut Vary) -> Result<(), ConfigError> {
    let err = |msg: &str| ConfigError::invalid("cli", &format!("--vary {flag}"), msg);
    let (key, values) = flag
        .split_once('=')
        .ok_or_else(|| err("expected key=a,b,c"))?;
    let values: Vec<&str> = values
        .split(',')
        .map(str::trim)
        .filter(|v| !v.is_empty())
        .collect();
    match key.trim() {
        "quant" => vary.quant = Some(parse_all(&values).map_err(|e| err(&e.to_string()))?),
        "context" => vary.context = Some(parse_all(&values).map_err(|e| err(&e.to_string()))?),
        "topology" => vary.topology = Some(parse_all(&values).map_err(|e| err(&e.to_string()))?),
        "concurrency" => {
            let parsed = values
                .iter()
                .map(|v| v.parse::<u32>())
                .collect::<Result<_, _>>();
            vary.concurrency = Some(parsed.map_err(|_| err("concurrency must be whole numbers"))?);
        }
        other => {
            return Err(err(&format!(
                "can't vary `{other}`; use one of {VARY_AXES}"
            )));
        }
    }
    Ok(())
}

/// Parses `--only`/`--exclude` values: `key=value[,key=value...]`, all of which must match.
pub fn parse_filter(flag_name: &str, flag: &str) -> Result<Filter, ConfigError> {
    let err = |msg: &str| ConfigError::invalid("cli", &format!("{flag_name} {flag}"), msg);
    let mut filter = Filter::default();
    for pair in flag.split(',').map(str::trim).filter(|p| !p.is_empty()) {
        let (key, value) = pair
            .split_once('=')
            .ok_or_else(|| err("expected key=value"))?;
        let value = value.trim();
        let bad = |e: CoreError| err(&e.to_string());
        match key.trim() {
            "engine" => filter.engine = Some(value.parse().map_err(bad)?),
            "model" => filter.model = Some(value.to_owned()),
            "quant" => filter.quant = Some(value.parse().map_err(bad)?),
            "context" => filter.context = Some(value.parse().map_err(bad)?),
            "topology" => filter.topology = Some(value.parse().map_err(bad)?),
            "concurrency" => {
                filter.concurrency = Some(
                    value
                        .parse()
                        .map_err(|_| err("concurrency must be a whole number"))?,
                );
            }
            other => {
                return Err(err(&format!(
                    "unknown axis `{other}`; use one of {FILTER_AXES}"
                )));
            }
        }
    }
    if filter.is_empty() {
        return Err(err("name at least one axis, e.g. engine=mlx"));
    }
    Ok(filter)
}

fn parse_all<T: FromStr<Err = CoreError>>(values: &[&str]) -> Result<Vec<T>, CoreError> {
    values.iter().map(|v| v.parse()).collect()
}

#[cfg(test)]
mod tests {
    use crate::core::{ContextLen, EngineKind, Topology};

    use super::*;

    #[test]
    fn vary_flag_sets_one_axis() {
        let mut vary = Vary::default();
        parse_vary("context=4k,16k", &mut vary).unwrap();
        parse_vary("concurrency=1,4", &mut vary).unwrap();
        assert_eq!(
            vary.context,
            Some(vec![ContextLen(4096), ContextLen(16384)])
        );
        assert_eq!(vary.concurrency, Some(vec![1, 4]));
    }

    #[test]
    fn vary_flag_with_no_values_clears_the_axis() {
        let mut vary = Vary::default();
        parse_vary("context=", &mut vary).unwrap();
        assert_eq!(vary.context, Some(vec![]));
    }

    #[test]
    fn vary_flag_rejects_unknown_axes_and_values() {
        let mut vary = Vary::default();
        let err = parse_vary("engine=mlx", &mut vary).unwrap_err().to_string();
        assert!(err.contains("can't vary `engine`"), "{err}");
        assert!(parse_vary("quant=3bit", &mut vary).is_err());
        assert!(parse_vary("context", &mut vary).is_err());
    }

    #[test]
    fn filter_flag_combines_pairs() {
        let filter =
            parse_filter("--exclude", "engine=llama.cpp,topology=tensor-parallel-2").unwrap();
        assert_eq!(filter.engine, Some(EngineKind::LlamaCpp));
        assert_eq!(filter.topology, Some(Topology::TensorParallel(2)));
    }

    #[test]
    fn filter_flag_needs_a_pair() {
        assert!(parse_filter("--only", "").is_err());
        assert!(parse_filter("--only", "mlx").is_err());
        assert!(parse_filter("--only", "colour=red").is_err());
    }
}
