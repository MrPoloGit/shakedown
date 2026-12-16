//! Fake engine as a real process, for tests of process handling (launch,
//! readiness, crash detection, kill). `--fault crash` exits the process.
//!
//! Accepts and ignores the flags shakedown passes to `llama-server`, so the
//! llama.cpp adapter can launch it in place of the real binary.

use std::net::SocketAddr;
use std::time::Duration;

use anyhow::Context;
use clap::{Parser, ValueEnum};
use shakedown_testkit::{FakeConfig, FakeServer, Fault};

#[derive(Debug, Clone, Copy, ValueEnum)]
enum FaultArg {
    None,
    Crash,
    Hang,
    Oom,
    Garbage,
    /// Print an allocation failure like llama.cpp's and exit before serving.
    OomExit,
}

/// Fake OpenAI-compatible engine server.
#[derive(Debug, Parser)]
struct Args {
    /// Port to listen on (0 picks a free one; the chosen address is printed).
    #[arg(long, default_value_t = 0)]
    port: u16,
    /// Seconds before /health reports ready.
    #[arg(long, default_value_t = 0.0)]
    startup_delay_s: f64,
    /// Milliseconds before the first token.
    #[arg(long, default_value_t = 20.0)]
    ttft_ms: f64,
    /// Generation speed.
    #[arg(long, default_value_t = 200.0)]
    tokens_per_s: f64,
    /// Tokens per streamed chunk.
    #[arg(long, default_value_t = 1)]
    chunk_tokens: usize,
    /// Fault to inject.
    #[arg(long, value_enum, default_value_t = FaultArg::None)]
    fault: FaultArg,
    /// Tokens sent before a crash or hang.
    #[arg(long, default_value_t = 4)]
    fault_after_tokens: usize,

    // llama-server flags, accepted and ignored.
    #[arg(long, hide = true)]
    model: Option<String>,
    #[arg(long, hide = true)]
    host: Option<String>,
    #[arg(long, hide = true)]
    ctx_size: Option<u64>,
    #[arg(long, hide = true)]
    parallel: Option<u32>,
    #[arg(long, hide = true)]
    n_gpu_layers: Option<i64>,
    #[arg(long, hide = true)]
    fit: Option<String>,
    #[arg(long, hide = true)]
    no_webui: bool,
    #[arg(long, hide = true)]
    lv: Option<u32>,
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    // clap has no multi-letter short flags, so `-lv` is spelled `--lv` before parsing.
    let args =
        Args::parse_from(std::env::args().map(|a| if a == "-lv" { "--lv".to_owned() } else { a }));
    let after_tokens = args.fault_after_tokens;
    let fault = match args.fault {
        FaultArg::None => Fault::None,
        FaultArg::Crash => Fault::Crash { after_tokens },
        FaultArg::Hang => Fault::Hang { after_tokens },
        FaultArg::Oom => Fault::OutOfMemory,
        FaultArg::Garbage => Fault::Garbage,
        FaultArg::OomExit => {
            eprintln!(
                "ggml_metal_buffer_init: error: failed to allocate buffer, size = 9216.00 MiB"
            );
            eprintln!("llama_init_from_model: failed to initialize the context: out of memory");
            std::process::exit(1);
        }
    };
    let config = FakeConfig {
        startup_delay: Duration::from_secs_f64(args.startup_delay_s),
        ttft: Duration::from_secs_f64(args.ttft_ms / 1000.0),
        tokens_per_s: args.tokens_per_s,
        chunk_tokens: args.chunk_tokens,
        fault,
        exit_process_on_crash: true,
        ..FakeConfig::default()
    };
    let addr = SocketAddr::from(([127, 0, 0, 1], args.port));
    let server = FakeServer::start_on(config, addr)
        .await
        .context("binding fake engine")?;
    println!("listening on {}", server.base_url());
    tokio::signal::ctrl_c()
        .await
        .context("waiting for ctrl-c")?;
    server.stop().await;
    Ok(())
}
