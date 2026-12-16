//! The `shakedown` command.

mod commands;
mod render;

use std::path::PathBuf;
use std::process::ExitCode;

use anyhow::Context;
use clap::{Args, Parser, Subcommand, ValueEnum};
use shakedown::config::flags::{parse_filter, parse_vary};
use shakedown::config::{ConfigFile, Mode, PresetName, ResolveInput, ResolvedConfig};
use shakedown::models::Catalog;
use shakedown::plan::build_plan;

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
    /// Show this machine: chip, memory, GPU memory limit, drive.
    Discover {
        /// Output format.
        #[arg(long, value_enum, default_value_t = Format::Text)]
        format: Format,
    },
    /// Measure memory bandwidth, GPU compute and SSD speed (cached per machine).
    Probe {
        /// Bigger buffers and more repeats; takes a few minutes.
        #[arg(long)]
        thorough: bool,
        /// Measure again even if results are cached.
        #[arg(long)]
        force: bool,
        /// Output format.
        #[arg(long, value_enum, default_value_t = Format::Text)]
        format: Format,
    },
    /// Download, launch, measure and clean up every run; resumes where it stopped.
    Run {
        #[command(flatten)]
        config: ConfigArgs,
        /// Run finished runs again too.
        #[arg(long)]
        force: bool,
        /// Don't write the report at the end.
        #[arg(long)]
        no_report: bool,
    },
    /// Write the HTML report and JSON/CSV exports for the latest plan.
    Report {
        /// Plan number (default: latest).
        #[arg(long)]
        plan: Option<i64>,
    },
    /// Show a run's prediction, inputs, status history and results.
    Explain {
        /// Run ID, as shown by `plan` and `run`.
        run_id: String,
    },
    /// Upload a signed result bundle, opt-in (phase 6).
    Share,
    /// Escalate concurrency on one engine/model until it fails or stops helping.
    Stress {
        /// Engine to test, e.g. llama.cpp, mlx, ollama.
        #[arg(long)]
        engine: String,
        /// Logical model name from the catalogue, e.g. qwen3-8b.
        #[arg(long)]
        model: String,
        /// Weight quantization: 4bit, 8bit or 16bit.
        #[arg(long, default_value = "4bit")]
        quant: String,
        /// Context length, e.g. 8k or 4096.
        #[arg(long, default_value = "8k")]
        context: String,
    },
    /// Test whether the engine reuses a shared prompt prefix across requests —
    /// the thing agentic/tool-calling workloads depend on for speed.
    PrefixCache {
        /// Engine to test, e.g. llama.cpp, mlx, ollama.
        #[arg(long)]
        engine: String,
        /// Logical model name from the catalogue, e.g. qwen3-8b.
        #[arg(long)]
        model: String,
        /// Weight quantization: 4bit, 8bit or 16bit.
        #[arg(long, default_value = "4bit")]
        quant: String,
        /// Context length, e.g. 8k or 4096.
        #[arg(long, default_value = "16k")]
        context: String,
    },
    /// Repeat a measurement until it fails, a budget runs out, or memory
    /// grows too far past the first iteration's — a likely leak signal.
    Soak {
        /// Engine to test, e.g. llama.cpp, mlx, ollama.
        #[arg(long)]
        engine: String,
        /// Logical model name from the catalogue, e.g. qwen3-8b.
        #[arg(long)]
        model: String,
        /// Weight quantization: 4bit, 8bit or 16bit.
        #[arg(long, default_value = "4bit")]
        quant: String,
        /// Context length, e.g. 8k or 4096.
        #[arg(long, default_value = "8k")]
        context: String,
        /// Concurrent requests per iteration.
        #[arg(long, default_value = "1")]
        concurrency: u32,
        /// Most iterations to run.
        #[arg(long, default_value = "20")]
        iterations: u32,
        /// Most wall-clock time to spend, e.g. 30m or 1h30m.
        #[arg(long, default_value = "30m")]
        duration: String,
    },
    /// Try every quant the catalogue has for this model, and (llama.cpp only)
    /// every KV-cache quantization, comparing speed and memory.
    Sweep {
        /// Engine to test, e.g. llama.cpp, mlx, ollama.
        #[arg(long)]
        engine: String,
        /// Logical model name from the catalogue, e.g. qwen3-8b.
        #[arg(long)]
        model: String,
        /// Context length, e.g. 8k or 4096.
        #[arg(long, default_value = "8k")]
        context: String,
        /// Concurrent requests per run.
        #[arg(long, default_value = "1")]
        concurrency: u32,
    },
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
pub(crate) enum Format {
    Text,
    Json,
}

#[derive(Debug, Default, Args)]
pub(crate) struct ConfigArgs {
    /// Config file (YAML).
    #[arg(long, short)]
    pub(crate) config: Option<PathBuf>,
    /// Preset: quick, standard or exhaustive.
    #[arg(long, value_parser = parse_preset)]
    pub(crate) preset: Option<PresetName>,
    /// Hardware profile, e.g. apple-silicon-32gb.
    #[arg(long)]
    pub(crate) profile: Option<String>,
    /// How varied values combine: defaults, one-at-a-time or grid.
    #[arg(long, value_parser = parse_mode)]
    pub(crate) mode: Option<Mode>,
    /// Values to try for one axis, e.g. `context=4k,16k`. Repeatable.
    #[arg(long, value_name = "AXIS=V1,V2")]
    pub(crate) vary: Vec<String>,
    /// Keep only runs matching all pairs, e.g. `engine=mlx,context=4k`. Repeatable (OR).
    #[arg(long, value_name = "AXIS=V,...")]
    pub(crate) only: Vec<String>,
    /// Drop runs matching all pairs, e.g. `engine=ollama`. Repeatable.
    #[arg(long, value_name = "AXIS=V,...")]
    pub(crate) exclude: Vec<String>,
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

#[tokio::main]
async fn main() -> ExitCode {
    match run(Cli::parse()).await {
        Ok(code) => code,
        Err(err) => {
            eprintln!("error: {err:#}");
            ExitCode::FAILURE
        }
    }
}

async fn run(cli: Cli) -> anyhow::Result<ExitCode> {
    let Some(command) = cli.command else {
        // Bare `shakedown`: discover, probe if needed, plan, run, report.
        commands::run(&ConfigArgs::default(), false, false).await?;
        return Ok(ExitCode::SUCCESS);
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
            let resolved = resolve(&config, detected_profile())?.config;
            print!("{}", resolved.to_yaml().context("writing resolved config")?);
        }
        Command::Discover { format } => commands::discover(format)?,
        Command::Probe {
            thorough,
            force,
            format,
        } => commands::probe(thorough, force, format).await?,
        Command::Run {
            config,
            force,
            no_report,
        } => commands::run(&config, force, no_report).await?,
        Command::Report { plan } => commands::report(plan)?,
        Command::Explain { run_id } => commands::explain(&run_id)?,
        Command::Share => {
            eprintln!("Sharing result bundles arrives in phase 6.");
            return Ok(ExitCode::from(2));
        }
        Command::Stress {
            engine,
            model,
            quant,
            context,
        } => commands::stress(&engine, &model, &quant, &context).await?,
        Command::PrefixCache {
            engine,
            model,
            quant,
            context,
        } => commands::prefix_cache(&engine, &model, &quant, &context).await?,
        Command::Soak {
            engine,
            model,
            quant,
            context,
            concurrency,
            iterations,
            duration,
        } => {
            commands::soak(
                &engine,
                &model,
                &quant,
                &context,
                concurrency,
                iterations,
                &duration,
            )
            .await?
        }
        Command::Sweep {
            engine,
            model,
            context,
            concurrency,
        } => commands::sweep(&engine, &model, &context, concurrency).await?,
    }
    Ok(ExitCode::SUCCESS)
}

fn plan(args: &ConfigArgs, format: Format, summary: bool) -> anyhow::Result<()> {
    let discovery = commands::discovery_unless_disabled();
    let profile = discovery.as_ref().and_then(|d| d.profile.clone());
    let Resolved {
        config,
        catalog,
        is_profile_auto,
    } = resolve(args, profile)?;
    let estimator = commands::estimator(discovery.as_ref());
    let plan = build_plan(&config, &catalog, estimator.as_ref())?;
    match format {
        Format::Text => print!(
            "{}",
            render::plan_text(
                &config,
                &plan,
                summary,
                is_profile_auto,
                estimator.is_measured()
            )
        ),
        Format::Json => println!("{}", render::plan_json(&config, &plan)?),
    }
    Ok(())
}

pub(crate) struct Resolved {
    pub(crate) config: ResolvedConfig,
    pub(crate) catalog: Catalog,
    /// True when the profile came from hardware detection, not the user.
    pub(crate) is_profile_auto: bool,
}

pub(crate) fn resolve(
    args: &ConfigArgs,
    detected_profile: Option<String>,
) -> anyhow::Result<Resolved> {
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
    let detected_profile = detected_profile.filter(|_| !auto_profile_disabled());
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

/// Set in tests so output doesn't depend on the machine running them.
pub(crate) fn auto_profile_disabled() -> bool {
    std::env::var_os("SHAKEDOWN_NO_AUTO_PROFILE").is_some()
}

/// The profile discovery picks for this machine, if discovery works here.
fn detected_profile() -> Option<String> {
    commands::discovery_unless_disabled().and_then(|d| d.profile)
}
