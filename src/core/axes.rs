//! The axes a run varies along, and the stable run ID derived from them.

use std::borrow::Cow;
use std::fmt;
use std::str::FromStr;

use schemars::{JsonSchema, Schema, SchemaGenerator, json_schema};
use serde::{Deserialize, Deserializer, Serialize, Serializer};

use crate::core::error::CoreError;
use crate::core::units::ContextLen;

/// An inference engine shakedown knows how to drive.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, JsonSchema,
)]
pub enum EngineKind {
    /// llama.cpp's `llama-server`.
    #[serde(rename = "llama.cpp")]
    LlamaCpp,
    /// mlx-lm's server (Apple Silicon only).
    #[serde(rename = "mlx")]
    Mlx,
    /// Ollama, run privately so the user's own install is untouched.
    #[serde(rename = "ollama")]
    Ollama,
    /// vLLM.
    #[serde(rename = "vllm")]
    Vllm,
    /// SGLang.
    #[serde(rename = "sglang")]
    Sglang,
    /// LM Studio in headless mode.
    #[serde(rename = "lm-studio")]
    LmStudio,
    /// NVIDIA TensorRT-LLM.
    #[serde(rename = "tensorrt-llm")]
    TensorrtLlm,
    /// NInfer.
    #[serde(rename = "ninfer")]
    Ninfer,
    /// MTPLX: native MTP speculative decoding on Apple Silicon.
    #[serde(rename = "mtplx")]
    Mtplx,
    /// vmlx: an OpenAI/Anthropic/Ollama-compatible MLX server.
    #[serde(rename = "vmlx")]
    Vmlx,
    /// vllm-mlx: an Apple Silicon MLX backend inspired by vLLM.
    #[serde(rename = "vllm-mlx")]
    VllmMlx,
    /// oMLX, run headless. Connect-only: the user installs and starts it.
    #[serde(rename = "omlx")]
    Omlx,
    /// Basalt, on an NVIDIA Blackwell host. Connect-only: the user installs and starts it.
    #[serde(rename = "basalt")]
    Basalt,
    /// Modular's MAX inference server: CPU or NVIDIA/AMD GPU, pip-installed into its own
    /// environment.
    #[serde(rename = "max")]
    Max,
    /// LMDeploy (TurboMind/PyTorch engines), on NVIDIA Linux/Windows. Connect-only: no
    /// macOS build exists to install.
    #[serde(rename = "lmdeploy")]
    Lmdeploy,
    /// TabbyAPI, the official server for ExLlamaV3, on NVIDIA/AMD Linux or NVIDIA Windows.
    /// Connect-only: its own install script picks GPU-specific builds at run time rather
    /// than a version shakedown can pin and hash itself.
    #[serde(rename = "tabbyapi")]
    TabbyApi,
    /// FreeToken, an edge-native MoE server offloading experts to host RAM, on NVIDIA
    /// Linux. Connect-only: PyPI ships no macOS wheel to install and verify here.
    #[serde(rename = "freetoken")]
    FreeToken,
    /// Magnitude, an SSD-streaming server (GPU/RAM/SSD tiered MoE experts).
    /// Connect-only: a self-updating background service driven by its own
    /// CLI, not a flags-launched binary shakedown can own the lifecycle of.
    #[serde(rename = "magnitude")]
    Magnitude,
    /// Strata's Terminal (`strata launch`), forked from the same-named
    /// upstream project: a custom C++/Metal engine for its own documented
    /// model families, plus a Python control layer. Installed, not
    /// connect-only: both its control tool and its engine component ship as
    /// pinned, checksummed, signed archives shakedown can download itself.
    #[serde(rename = "strata")]
    Strata,
}

impl EngineKind {
    /// Every engine, in declaration order.
    pub const ALL: [EngineKind; 19] = [
        EngineKind::LlamaCpp,
        EngineKind::Mlx,
        EngineKind::Ollama,
        EngineKind::Vllm,
        EngineKind::Sglang,
        EngineKind::LmStudio,
        EngineKind::TensorrtLlm,
        EngineKind::Ninfer,
        EngineKind::Mtplx,
        EngineKind::Vmlx,
        EngineKind::VllmMlx,
        EngineKind::Omlx,
        EngineKind::Basalt,
        EngineKind::Max,
        EngineKind::Lmdeploy,
        EngineKind::TabbyApi,
        EngineKind::FreeToken,
        EngineKind::Magnitude,
        EngineKind::Strata,
    ];

    /// The name used in config files and output.
    pub fn as_str(self) -> &'static str {
        match self {
            EngineKind::LlamaCpp => "llama.cpp",
            EngineKind::Mlx => "mlx",
            EngineKind::Ollama => "ollama",
            EngineKind::Vllm => "vllm",
            EngineKind::Sglang => "sglang",
            EngineKind::LmStudio => "lm-studio",
            EngineKind::TensorrtLlm => "tensorrt-llm",
            EngineKind::Ninfer => "ninfer",
            EngineKind::Mtplx => "mtplx",
            EngineKind::Vmlx => "vmlx",
            EngineKind::VllmMlx => "vllm-mlx",
            EngineKind::Omlx => "omlx",
            EngineKind::Basalt => "basalt",
            EngineKind::Max => "max",
            EngineKind::Lmdeploy => "lmdeploy",
            EngineKind::TabbyApi => "tabbyapi",
            EngineKind::FreeToken => "freetoken",
            EngineKind::Magnitude => "magnitude",
            EngineKind::Strata => "strata",
        }
    }

    /// The weight format this engine loads.
    pub fn format(self) -> ModelFormat {
        match self {
            EngineKind::LlamaCpp
            | EngineKind::Ollama
            | EngineKind::LmStudio
            | EngineKind::Basalt
            | EngineKind::Magnitude
            | EngineKind::Strata => ModelFormat::Gguf,
            EngineKind::Mlx
            | EngineKind::Mtplx
            | EngineKind::Vmlx
            | EngineKind::VllmMlx
            | EngineKind::Omlx => ModelFormat::Mlx,
            EngineKind::Vllm
            | EngineKind::Sglang
            | EngineKind::TensorrtLlm
            | EngineKind::Ninfer
            | EngineKind::Max
            | EngineKind::Lmdeploy
            | EngineKind::TabbyApi
            | EngineKind::FreeToken => ModelFormat::Safetensors,
        }
    }
}

impl fmt::Display for EngineKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for EngineKind {
    type Err = CoreError;

    fn from_str(input: &str) -> Result<Self, Self::Err> {
        EngineKind::ALL
            .into_iter()
            .find(|e| e.as_str() == input)
            .ok_or_else(|| {
                let names: Vec<_> = EngineKind::ALL.iter().map(|e| e.as_str()).collect();
                CoreError::parse(
                    "engine",
                    input,
                    &format!("expected one of {}", names.join(", ")),
                )
            })
    }
}

/// On-disk weight format. Several engines may share one download.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, JsonSchema,
)]
#[serde(rename_all = "kebab-case")]
pub enum ModelFormat {
    /// GGUF files (llama.cpp, Ollama, LM Studio).
    Gguf,
    /// MLX safetensors.
    Mlx,
    /// Hugging Face safetensors checkpoints (vLLM, SGLang, ...).
    Safetensors,
}

impl ModelFormat {
    /// The name used in output.
    pub fn as_str(self) -> &'static str {
        match self {
            ModelFormat::Gguf => "gguf",
            ModelFormat::Mlx => "mlx",
            ModelFormat::Safetensors => "safetensors",
        }
    }
}

impl fmt::Display for ModelFormat {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Weight quantization level, named by nominal bits (or, for `nvfp4`, by the
/// non-integer format itself; every distinct quant a catalog source names
/// needs its own variant here even when its bit width overlaps another one).
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, JsonSchema,
)]
pub enum Quant {
    /// About 2 bits per weight (IQ2, unsloth UD-Q2_K, ...).
    #[serde(rename = "2bit")]
    Bits2,
    /// About 4 bits per weight (Q4_K_M, MLX 4-bit, ...).
    #[serde(rename = "4bit")]
    Bits4,
    /// NVIDIA's 4-bit floating-point format (distinct from integer 4-bit).
    #[serde(rename = "nvfp4")]
    Nvfp4,
    /// About 8 bits per weight (Q8_0, MLX 8-bit, FP8).
    #[serde(rename = "8bit")]
    Bits8,
    /// Unquantized 16-bit weights (FP16/BF16).
    #[serde(rename = "16bit")]
    Bits16,
}

impl Quant {
    /// Every quantization level, smallest first.
    pub const ALL: [Quant; 5] = [
        Quant::Bits2,
        Quant::Bits4,
        Quant::Nvfp4,
        Quant::Bits8,
        Quant::Bits16,
    ];

    /// The name used in config files and output.
    pub fn as_str(self) -> &'static str {
        match self {
            Quant::Bits2 => "2bit",
            Quant::Bits4 => "4bit",
            Quant::Nvfp4 => "nvfp4",
            Quant::Bits8 => "8bit",
            Quant::Bits16 => "16bit",
        }
    }

    /// Typical bits per weight including scales; used for size estimates only.
    pub fn bits_per_weight(self) -> f64 {
        match self {
            Quant::Bits2 => 2.5,
            Quant::Bits4 => 4.5,
            Quant::Nvfp4 => 4.5,
            Quant::Bits8 => 8.5,
            Quant::Bits16 => 16.0,
        }
    }
}

impl fmt::Display for Quant {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for Quant {
    type Err = CoreError;

    fn from_str(input: &str) -> Result<Self, Self::Err> {
        Quant::ALL
            .into_iter()
            .find(|q| q.as_str() == input)
            .ok_or_else(|| {
                CoreError::parse(
                    "quant",
                    input,
                    "expected one of 2bit, 4bit, nvfp4, 8bit, 16bit",
                )
            })
    }
}

/// How a model is placed on the hardware.
/// `auto` is expanded into concrete setups once discovery exists.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Topology {
    /// Pick setups from discovered hardware.
    Auto,
    /// Fully resident on one device.
    SingleDevice,
    /// Part of the model offloaded to CPU memory.
    CpuOffload,
    /// Weights streamed from SSD.
    SsdStreaming,
    /// Split by layers across the devices of one machine.
    LayerSplit,
    /// Tensor parallel across this many devices or nodes.
    TensorParallel(u8),
    /// Pipeline parallel across this many devices or nodes.
    PipelineParallel(u8),
    /// One independent copy per device, measured in aggregate.
    OnePerDevice,
    /// Everything on one machine (all its devices).
    SingleNode,
    /// One independent copy per node, measured in aggregate.
    OnePerNode,
}

impl Topology {
    const FIXED: [(&'static str, Topology); 8] = [
        ("auto", Topology::Auto),
        ("single-device", Topology::SingleDevice),
        ("cpu-offload", Topology::CpuOffload),
        ("ssd-streaming", Topology::SsdStreaming),
        ("layer-split", Topology::LayerSplit),
        ("one-per-device", Topology::OnePerDevice),
        ("single-node", Topology::SingleNode),
        ("one-per-node", Topology::OnePerNode),
    ];
}

impl fmt::Display for Topology {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Topology::TensorParallel(n) => write!(f, "tensor-parallel-{n}"),
            Topology::PipelineParallel(n) => write!(f, "pipeline-parallel-{n}"),
            fixed => {
                let name = Topology::FIXED
                    .iter()
                    .find(|(_, t)| t == fixed)
                    .map(|(n, _)| *n);
                f.write_str(name.unwrap_or("unknown"))
            }
        }
    }
}

impl FromStr for Topology {
    type Err = CoreError;

    fn from_str(input: &str) -> Result<Self, Self::Err> {
        if let Some((_, t)) = Topology::FIXED.iter().find(|(name, _)| *name == input) {
            return Ok(*t);
        }
        let parallel = |prefix: &str| {
            let n: u8 = input.strip_prefix(prefix)?.parse().ok()?;
            (n >= 2).then_some(n)
        };
        if let Some(n) = parallel("tensor-parallel-") {
            return Ok(Topology::TensorParallel(n));
        }
        if let Some(n) = parallel("pipeline-parallel-") {
            return Ok(Topology::PipelineParallel(n));
        }
        let names: Vec<_> = Topology::FIXED.iter().map(|(n, _)| *n).collect();
        let reason = format!(
            "expected one of {}, tensor-parallel-N or pipeline-parallel-N (N >= 2)",
            names.join(", ")
        );
        Err(CoreError::parse("topology", input, &reason))
    }
}

impl Serialize for Topology {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_str(self)
    }
}

impl<'de> Deserialize<'de> for Topology {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let text = String::deserialize(deserializer)?;
        text.parse().map_err(serde::de::Error::custom)
    }
}

impl JsonSchema for Topology {
    fn schema_name() -> Cow<'static, str> {
        "Topology".into()
    }

    fn json_schema(_: &mut SchemaGenerator) -> Schema {
        json_schema!({
            "description": "Placement: auto, single-device, cpu-offload, ssd-streaming, \
                layer-split, one-per-device, single-node, one-per-node, tensor-parallel-N, \
                pipeline-parallel-N.",
            "type": "string",
            "pattern": "^(auto|single-device|cpu-offload|ssd-streaming|layer-split|\
                one-per-device|single-node|one-per-node|(tensor|pipeline)-parallel-[0-9]+)$"
        })
    }
}

/// The values that define one run. Two runs with equal axes are the same run.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct RunAxes {
    /// Engine serving the model.
    pub engine: EngineKind,
    /// Logical model name from the catalogue, e.g. `qwen3-8b`.
    pub model: String,
    /// Weight quantization.
    pub quant: Quant,
    /// Context length the engine is started with.
    pub context: ContextLen,
    /// Simultaneous requests during measurement.
    pub concurrency: u32,
    /// Placement on the hardware.
    pub topology: Topology,
}

impl RunAxes {
    /// Canonical text form; the run ID is a hash of this, so never reorder it.
    pub fn canonical(&self) -> String {
        format!(
            "v1|engine={}|model={}|quant={}|context={}|concurrency={}|topology={}",
            self.engine, self.model, self.quant, self.context.0, self.concurrency, self.topology
        )
    }
}

/// Stable run identifier: 16 hex digits of a 64-bit FNV-1a hash of the run's axes.
#[derive(
    Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, JsonSchema,
)]
#[serde(transparent)]
pub struct RunId(pub String);

impl RunId {
    /// Derives the ID from the axes. Same axes, same ID, on every platform and release.
    pub fn from_axes(axes: &RunAxes) -> Self {
        RunId(format!("{:016x}", fnv1a64(axes.canonical().as_bytes())))
    }
}

impl fmt::Display for RunId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

fn fnv1a64(bytes: &[u8]) -> u64 {
    const OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
    const PRIME: u64 = 0x0000_0100_0000_01b3;
    bytes
        .iter()
        .fold(OFFSET, |hash, b| (hash ^ u64::from(*b)).wrapping_mul(PRIME))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_axes() -> RunAxes {
        RunAxes {
            engine: EngineKind::LlamaCpp,
            model: "qwen3-8b".into(),
            quant: Quant::Bits4,
            context: ContextLen(8192),
            concurrency: 1,
            topology: Topology::SingleDevice,
        }
    }

    #[test]
    fn run_id_is_pinned_for_known_axes() {
        // If this changes, every stored plan loses its resume state. Don't.
        assert_eq!(RunId::from_axes(&sample_axes()).0, "365469bce530720b");
    }

    #[test]
    fn run_id_changes_with_any_axis() {
        let base = RunId::from_axes(&sample_axes());
        let mut other = sample_axes();
        other.concurrency = 4;
        assert_ne!(base, RunId::from_axes(&other));
    }

    #[test]
    fn fnv_matches_reference_vectors() {
        assert_eq!(fnv1a64(b""), 0xcbf29ce484222325);
        assert_eq!(fnv1a64(b"a"), 0xaf63dc4c8601ec8c);
    }

    #[test]
    fn topology_round_trips_through_text() {
        for text in [
            "auto",
            "single-device",
            "tensor-parallel-2",
            "pipeline-parallel-4",
        ] {
            assert_eq!(text.parse::<Topology>().unwrap().to_string(), text);
        }
        assert!("tensor-parallel-1".parse::<Topology>().is_err());
        assert!("sideways".parse::<Topology>().is_err());
    }

    #[test]
    fn engines_parse_by_config_name() {
        for engine in EngineKind::ALL {
            assert_eq!(engine.as_str().parse::<EngineKind>().unwrap(), engine);
        }
        assert!("llamacpp".parse::<EngineKind>().is_err());
    }

    #[test]
    fn engines_sharing_a_format_share_downloads() {
        assert_eq!(EngineKind::LlamaCpp.format(), EngineKind::Ollama.format());
        assert_ne!(EngineKind::LlamaCpp.format(), EngineKind::Mlx.format());
    }
}
