//! Metal compute probes: unified-memory bandwidth and FP16 matmul throughput.
//! FFI to Metal needs `unsafe` for buffer binding and reading results.
#![allow(unsafe_code)]

use std::ptr::NonNull;

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::{
    MTLBuffer, MTLCommandBuffer, MTLCommandBufferStatus, MTLCommandEncoder, MTLCommandQueue,
    MTLComputeCommandEncoder, MTLComputePipelineState, MTLCreateSystemDefaultDevice, MTLDevice,
    MTLLibrary, MTLResourceOptions, MTLSize,
};
use thiserror::Error;

// Without CoreGraphics linked, MTLCreateSystemDefaultDevice returns nil in command-line tools.
#[link(name = "CoreGraphics", kind = "framework")]
unsafe extern "C" {}

const COPY_SOURCE: &str = include_str!("kernels/copy_bandwidth.metal");
const MATMUL_SOURCE: &str = include_str!("kernels/matmul_fp16.metal");

/// Errors from Metal.
#[derive(Debug, Error)]
pub enum MetalError {
    /// Something Metal returned was missing or failed.
    #[error("Metal: {0}")]
    Failed(String),
}

fn failed(what: impl Into<String>) -> MetalError {
    MetalError::Failed(what.into())
}

type Pipeline = Retained<ProtocolObject<dyn MTLComputePipelineState>>;
type Buffer = Retained<ProtocolObject<dyn MTLBuffer>>;

/// The system GPU and a command queue on it.
pub struct Gpu {
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
}

impl Gpu {
    /// The default Metal device, or `None` when there is none.
    pub fn system_default() -> Option<Gpu> {
        let device = MTLCreateSystemDefaultDevice()?;
        let queue = device.newCommandQueue()?;
        Some(Gpu { device, queue })
    }

    /// Device name, e.g. `Apple M4`.
    pub fn name(&self) -> String {
        self.device.name().to_string()
    }

    /// Bytes the GPU may use before macOS starts paging, i.e. the wired limit.
    pub fn recommended_working_set(&self) -> u64 {
        self.device.recommendedMaxWorkingSetSize()
    }

    fn pipeline(&self, source: &str, function: &str) -> Result<Pipeline, MetalError> {
        let library = self
            .device
            .newLibraryWithSource_options_error(&NSString::from_str(source), None)
            .map_err(|e| {
                failed(format!(
                    "compiling {function}: {}",
                    e.localizedDescription()
                ))
            })?;
        let function_obj = library
            .newFunctionWithName(&NSString::from_str(function))
            .ok_or_else(|| failed(format!("no function {function}")))?;
        self.device
            .newComputePipelineStateWithFunction_error(&function_obj)
            .map_err(|e| failed(format!("pipeline {function}: {}", e.localizedDescription())))
    }

    fn buffer(&self, len: usize) -> Result<Buffer, MetalError> {
        self.device
            .newBufferWithLength_options(len, MTLResourceOptions::StorageModeShared)
            .ok_or_else(|| failed(format!("allocating {len} bytes")))
    }

    /// Runs one dispatch and returns GPU time in seconds.
    fn dispatch(
        &self,
        pipeline: &Pipeline,
        buffers: &[&Buffer],
        constant: Option<u32>,
        groups: MTLSize,
        threads: MTLSize,
    ) -> Result<f64, MetalError> {
        let command = self
            .queue
            .commandBuffer()
            .ok_or_else(|| failed("no command buffer"))?;
        let encoder = command
            .computeCommandEncoder()
            .ok_or_else(|| failed("no compute encoder"))?;
        encoder.setComputePipelineState(pipeline);
        for (index, buffer) in buffers.iter().enumerate() {
            // SAFETY: buffers outlive the command buffer, which we wait on below.
            unsafe { encoder.setBuffer_offset_atIndex(Some(buffer), 0, index) };
        }
        if let Some(value) = constant {
            let ptr = NonNull::from(&value).cast();
            // SAFETY: Metal copies the 4 bytes during this call.
            unsafe { encoder.setBytes_length_atIndex(ptr, 4, buffers.len()) };
        }
        encoder.dispatchThreadgroups_threadsPerThreadgroup(groups, threads);
        encoder.endEncoding();
        command.commit();
        command.waitUntilCompleted();
        if command.status() != MTLCommandBufferStatus::Completed {
            let detail = command.error().map_or_else(
                || "unknown error".to_owned(),
                |e| e.localizedDescription().to_string(),
            );
            return Err(failed(format!("command buffer failed: {detail}")));
        }
        Ok(command.GPUEndTime() - command.GPUStartTime())
    }
}

fn write_slice<T: Copy>(buffer: &Buffer, data: &[T]) {
    let ptr = buffer.contents().as_ptr().cast::<T>();
    // SAFETY: the buffer was allocated with at least `data.len()` elements of T,
    // is shared (CPU-visible) and no GPU work is in flight.
    unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), ptr, data.len()) };
}

fn read_slice<T: Copy + Default>(buffer: &Buffer, len: usize) -> Vec<T> {
    let mut out = vec![T::default(); len];
    let ptr = buffer.contents().as_ptr().cast::<T>();
    // SAFETY: as in write_slice; GPU work finished before we read.
    unsafe { std::ptr::copy_nonoverlapping(ptr, out.as_mut_ptr(), len) };
    out
}

fn size(width: usize, height: usize) -> MTLSize {
    MTLSize {
        width,
        height,
        depth: 1,
    }
}

/// Copies `data` (length a multiple of 4) through the GPU `iterations` times.
/// Returns the copy and the fastest GPU time in seconds.
pub fn copy(gpu: &Gpu, data: &[f32], iterations: u32) -> Result<(Vec<f32>, f64), MetalError> {
    if data.is_empty() || !data.len().is_multiple_of(4) {
        return Err(failed("copy needs a non-empty multiple of 4 floats"));
    }
    let pipeline = gpu.pipeline(COPY_SOURCE, "copy_bandwidth")?;
    let elements = data.len() / 4;
    let src = gpu.buffer(data.len() * 4)?;
    let dst = gpu.buffer(data.len() * 4)?;
    write_slice(&src, data);
    // The grid must be exact: the kernel has no bounds check.
    let width = (1..=pipeline.maxTotalThreadsPerThreadgroup().min(1024))
        .rev()
        .find(|w| elements.is_multiple_of(*w))
        .unwrap_or(1);
    let mut best = f64::INFINITY;
    for _ in 0..iterations.max(1) {
        let secs = gpu.dispatch(
            &pipeline,
            &[&src, &dst],
            None,
            size(elements / width, 1),
            size(width, 1),
        )?;
        best = best.min(secs);
    }
    Ok((read_slice(&dst, data.len()), best))
}

/// Best copy rate in GB/s over `iterations`, counting both the read and the write.
pub fn copy_bandwidth_gbps(gpu: &Gpu, bytes: usize, iterations: u32) -> Result<f64, MetalError> {
    let floats = (bytes / 16 * 4).max(4);
    let data = vec![1.0f32; floats];
    let (_, secs) = copy(gpu, &data, iterations)?;
    Ok(2.0 * (floats * 4) as f64 / secs / 1e9)
}

/// Multiplies two `n`×`n` half matrices on the GPU; returns C as f32. `n` must be
/// a multiple of 64. Inputs are IEEE half bit patterns.
pub fn matmul(gpu: &Gpu, a: &[u16], b: &[u16], n: usize) -> Result<(Vec<f32>, f64), MetalError> {
    if n == 0 || !n.is_multiple_of(64) || a.len() != n * n || b.len() != n * n {
        return Err(failed(format!(
            "matmul needs n a multiple of 64 and n*n inputs, got n={n}"
        )));
    }
    let pipeline = gpu.pipeline(MATMUL_SOURCE, "matmul_fp16")?;
    let (buf_a, buf_b, buf_c) = (
        gpu.buffer(n * n * 2)?,
        gpu.buffer(n * n * 2)?,
        gpu.buffer(n * n * 4)?,
    );
    write_slice(&buf_a, a);
    write_slice(&buf_b, b);
    let n32 = u32::try_from(n).map_err(|_| failed("n too large"))?;
    let secs = gpu.dispatch(
        &pipeline,
        &[&buf_a, &buf_b, &buf_c],
        Some(n32),
        size(n / 64, n / 64),
        size(128, 1),
    )?;
    Ok((read_slice(&buf_c, n * n), secs))
}

/// Best FP16 matmul throughput in TFLOPS over `iterations` runs at size `n`.
pub fn matmul_tflops(gpu: &Gpu, n: usize, iterations: u32) -> Result<f64, MetalError> {
    let a: Vec<u16> = (0..n * n)
        .map(|i| f16_bits((i % 7) as f32 * 0.125))
        .collect();
    let mut best = f64::INFINITY;
    for _ in 0..iterations.max(1) {
        let (_, secs) = matmul(gpu, &a, &a, n)?;
        best = best.min(secs);
    }
    Ok(2.0 * (n as f64).powi(3) / best / 1e12)
}

/// Converts a normal f32 (or zero) to IEEE half bits; enough for probe inputs.
pub fn f16_bits(value: f32) -> u16 {
    if value == 0.0 {
        return 0;
    }
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exponent = ((bits >> 23) & 0xff) as i32 - 127 + 15;
    let mantissa = ((bits >> 13) & 0x3ff) as u16;
    sign | ((exponent.clamp(0, 31) as u16) << 10) | mantissa
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f16_conversion_matches_known_values() {
        assert_eq!(f16_bits(1.0), 0x3c00);
        assert_eq!(f16_bits(-2.0), 0xc000);
        assert_eq!(f16_bits(0.125), 0x3000);
    }

    #[test]
    fn matmul_kernel_computes_the_right_product() {
        let Some(gpu) = Gpu::system_default() else {
            eprintln!("no Metal device; skipping");
            return;
        };
        let n = 128;
        // Small integers are exact in half and float, so results must match exactly.
        let av: Vec<f32> = (0..n * n).map(|i| ((i * 7) % 5) as f32 - 2.0).collect();
        let bv: Vec<f32> = (0..n * n).map(|i| ((i * 3) % 4) as f32 - 1.0).collect();
        let a: Vec<u16> = av.iter().map(|v| f16_bits(*v)).collect();
        let b: Vec<u16> = bv.iter().map(|v| f16_bits(*v)).collect();
        let (c, _) = matmul(&gpu, &a, &b, n).unwrap();
        for (row, col) in [(0, 0), (5, 77), (127, 127), (64, 3)] {
            let expected: f32 = (0..n).map(|k| av[row * n + k] * bv[k * n + col]).sum();
            assert_eq!(c[row * n + col], expected, "C[{row}][{col}]");
        }
    }

    #[test]
    fn copy_kernel_copies_every_element() {
        let Some(gpu) = Gpu::system_default() else {
            return;
        };
        let data: Vec<f32> = (0..1 << 16).map(|i| i as f32).collect();
        let (out, secs) = copy(&gpu, &data, 2).unwrap();
        assert_eq!(out, data);
        assert!(secs > 0.0);
    }
}
