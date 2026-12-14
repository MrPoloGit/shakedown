//! The `shakedown` command.

mod render;

use std::path::PathBuf;
use std::process::ExitCode;

use anyhow::Context;
use clap::{Args, Parser, Subcommand, ValueEnum};
use shakedown::config::flags::{parse_filter, parse_vary};
use shakedown::config::{ConfigFile, Mode, PresetName, ResolveInput, ResolvedConfig};
use shakedown::models::Catalog;
use shakedown::plan::{DummyEstimator, build_plan};

/// Point it at your hardware, pick a suite, come back to a full report.
#[derive(Debug, Parser)]
#[command(name = "shakedown", version, about)]
struct Cli {
    #[command(subcommand)]
    command: Option<Command>,
}

#[derive(Debug, Subcommand)]
enum Command {
    /// Resolve the config into runs and show count, downloads and time.
    Plan {
        #[command(flatten)]
        config: ConfigArgs,
        /// Output format.
        #[arg(long, value_enum, default_value_t = Format::Text)]
        format: Format,
        /// Hide the run list; show only totals.
        #[arg(long)]
        summary: bool,
    },
    /// Inspect configuration.
    Config {
        #[command(subcommand)]
        command: ConfigCommand,
    },
    /// Find machines, GPUs, memory, SSDs and links (phase 1).
    Discover,
    /// Measure bandwidth, compute, SSD and interconnect (phase 1).
    Probe,
    /// Download, launch, measure and clean up; resumable (phase 1).
    Run,
    /// Compare setups and export HTML, JSON or CSV (phase 1).
    Report,
    /// Upload a signed result bundle, opt-in (phase 6).
    Share,
}

#[derive(Debug, Subcommand)]
enum ConfigCommand {
    /// Print the JSON schema for config files.
    Schema,
    /// Print the resolved config with every value filled in.
    Resolve {
        #[command(flatten)]
        config: ConfigArgs,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum Format {
    Text,
    Json,
}

#[derive(Debug, Args)]
struct ConfigArgs {
    /// Config file (YAML).
    #[arg(long, short)]
    config: Option<PathBuf>,
    /// Preset: quick, standard or exhaustive.
    #[arg(long, value_parser = parse_preset)]
    preset: Option<PresetName>,
    /// Hardware profile, e.g. apple-silicon-32gb.
    #[arg(long)]
    profile: Option<String>,
    /// How varied values combine: defaults, one-at-a-time or grid.
    #[arg(long, value_parser = parse_mode)]
    mode: Option<Mode>,
    /// Values to try for one axis, e.g. `context=4k,16k`. Repeatable.
    #[arg(long, value_name = "AXIS=V1,V2")]
    vary: Vec<String>,
    /// Keep only runs matching all pairs, e.g. `engine=mlx,context=4k`. Repeatable (OR).
    #[arg(long, value_name = "AXIS=V,...")]
    only: Vec<String>,
    /// Drop runs matching all pairs, e.g. `engine=ollama`. Repeatable.
    #[arg(long, value_name = "AXIS=V,...")]
    exclude: Vec<String>,
}

fn parse_preset(text: &str) -> Result<PresetName, String> {
    PresetName::ALL
        .into_iter()
        .find(|p| p.as_str() == text)
        .ok_or_else(|| "expected quick, standard or exhaustive".to_owned())
}

fn parse_mode(text: &str) -> Result<Mode, String> {
    Mode::ALL
        .into_iter()
        .find(|m| m.as_str() == text)
        .ok_or_else(|| "expected defaults, one-at-a-time or grid".to_owned())
}

fn main() -> ExitCode {
    match run(Cli::parse()) {
        Ok(code) => code,
        Err(err) => {
            eprintln!("error: {err:#}");
            ExitCode::FAILURE
        }
    }
}

fn run(cli: Cli) -> anyhow::Result<ExitCode> {
    let Some(command) = cli.command else {
        eprintln!("The full pipeline (discover → probe → plan → run → report) arrives in phase 1.");
        eprintln!("For now, try `shakedown plan` or `shakedown --help`.");
        return Ok(ExitCode::from(2));
    };
    match command {
        Command::Plan {
            config,
            format,
            summary,
        } => plan(&config, format, summary)?,
        Command::Config {
            command: ConfigCommand::Schema,
        } => {
            print!("{}", shakedown::config::json_schema());
        }
        Command::Config {
            command: ConfigCommand::Resolve { config },
        } => {
            let resolved = resolve(&config)?.config;
            print!("{}", resolved.to_yaml().context("writing resolved config")?);
        }
        Command::Discover | Command::Probe | Command::Run | Command::Report | Command::Share => {
            eprintln!("Not available yet; the help text says which phase brings it.");
            return Ok(ExitCode::from(2));
        }
    }
    Ok(ExitCode::SUCCESS)
}

fn plan(args: &ConfigArgs, format: Format, summary: bool) -> anyhow::Result<()> {
    let Resolved {
        config,
        catalog,
        is_profile_auto,
    } = resolve(args)?;
    let plan = build_plan(&config, &catalog, &DummyEstimator::default())?;
    match format {
        Format::Text => print!(
            "{}",
            render::plan_text(&config, &plan, summary, is_profile_auto)
        ),
        Format::Json => println!("{}", render::plan_json(&config, &plan)?),
    }
    Ok(())
}

struct Resolved {
    config: ResolvedConfig,
    catalog: Catalog,
    /// True when the profile came from hardware detection, not the user.
    is_profile_auto: bool,
}

fn resolve(args: &ConfigArgs) -> anyhow::Result<Resolved> {
    let catalog = Catalog::builtin().context("loading built-in model catalogue")?;
    let file = args
        .config
        .as_deref()
        .map(shakedown::config::file_layer)
        .transpose()?;
    let mut cli = ConfigFile {
        preset: args.preset,
        profile: args.profile.clone(),
        mode: args.mode,
        ..ConfigFile::default()
    };
    for flag in &args.vary {
        parse_vary(flag, &mut cli.vary)?;
    }
    let only: Vec<_> = args
        .only
        .iter()
        .map(|f| parse_filter("--only", f))
        .collect::<Result<_, _>>()?;
    let exclude: Vec<_> = args
        .exclude
        .iter()
        .map(|f| parse_filter("--exclude", f))
        .collect::<Result<_, _>>()?;
    cli.only = (!only.is_empty()).then_some(only);
    cli.exclude = (!exclude.is_empty()).then_some(exclude);
    let is_user_profile =
        cli.profile.is_some() || file.as_ref().is_some_and(|f| f.config.profile.is_some());
    let detected_profile = detected_profile();
    let is_profile_auto = !is_user_profile && detected_profile.is_some();
    let input = ResolveInput {
        file,
        cli,
        detected_profile,
    };
    let config = shakedown::config::resolve(&input, &catalog)?;
    Ok(Resolved {
        config,
        catalog,
        is_profile_auto,
    })
}

/// Stand-in for discovery: Apple Silicon gets the Mac profile. Phase 1 reads
/// real memory size and picks among profiles.
fn detected_profile() -> Option<String> {
    let apple_silicon = cfg!(all(target_os = "macos", target_arch = "aarch64"));
    let disabled = std::env::var_os("SHAKEDOWN_NO_AUTO_PROFILE").is_some();
    (apple_silicon && !disabled).then(|| "apple-silicon-32gb".to_owned())
}
