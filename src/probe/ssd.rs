//! SSD read speed with the page cache off, at the block sizes model loading
//! (large sequential) and weight streaming (64 KiB random) use.

use std::fs::{File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::Path;
use std::time::{Duration, Instant};

use crate::sys;

/// Sequential read block size.
pub const SEQ_BLOCK: usize = 8 << 20;
/// Random read block size.
pub const RANDOM_BLOCK: usize = 64 << 10;

/// Measured read speeds.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SsdResult {
    /// Sequential read, GB/s.
    pub seq_read_gbps: f64,
    /// Random 64 KiB reads at queue depth 1, GB/s.
    pub random_read_gbps: f64,
}

/// Writes a `size`-byte test file at `path`, reads it back uncached, then deletes it.
pub fn measure(path: &Path, size: u64, random_time: Duration) -> std::io::Result<SsdResult> {
    let result = write_then_read(path, size, random_time);
    // Best effort: the file is ours and only exists for this probe.
    let _ = std::fs::remove_file(path);
    result
}

fn write_then_read(path: &Path, size: u64, random_time: Duration) -> std::io::Result<SsdResult> {
    let blocks = (size / SEQ_BLOCK as u64).max(1);
    {
        let mut file = OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .open(path)?;
        sys::disable_page_cache(&file)?;
        let mut block = vec![0u8; SEQ_BLOCK];
        for i in 0..blocks {
            fill(&mut block, i);
            file.write_all(&block)?;
        }
        file.sync_all()?;
    }
    let mut file = File::open(path)?;
    sys::disable_page_cache(&file)?;
    let mut block = vec![0u8; SEQ_BLOCK];
    let start = Instant::now();
    for _ in 0..blocks {
        file.read_exact(&mut block)?;
    }
    let seq = (blocks * SEQ_BLOCK as u64) as f64 / start.elapsed().as_secs_f64() / 1e9;
    let random = random_reads(&mut file, blocks * SEQ_BLOCK as u64, random_time)?;
    Ok(SsdResult {
        seq_read_gbps: seq,
        random_read_gbps: random,
    })
}

fn random_reads(file: &mut File, size: u64, time: Duration) -> std::io::Result<f64> {
    let slots = size / RANDOM_BLOCK as u64;
    let mut block = vec![0u8; RANDOM_BLOCK];
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    let (start, mut reads) = (Instant::now(), 0u64);
    while start.elapsed() < time || reads < 16 {
        // xorshift: cheap, deterministic offsets spread over the whole file.
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        file.seek(SeekFrom::Start((state % slots) * RANDOM_BLOCK as u64))?;
        file.read_exact(&mut block)?;
        reads += 1;
    }
    Ok((reads * RANDOM_BLOCK as u64) as f64 / start.elapsed().as_secs_f64() / 1e9)
}

fn fill(block: &mut [u8], seed: u64) {
    // Varying data so no layer can deduplicate or compress it away.
    let mut x = seed.wrapping_mul(0x2545_f491_4f6c_dd1d) | 1;
    for chunk in block.chunks_mut(8) {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        let bytes = x.to_le_bytes();
        chunk.copy_from_slice(&bytes[..chunk.len()]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn measures_and_removes_its_file() {
        let path = std::env::temp_dir().join(format!("shakedown-ssd-{}", std::process::id()));
        let result = measure(&path, 2 * SEQ_BLOCK as u64, Duration::from_millis(20)).unwrap();
        assert!(result.seq_read_gbps > 0.0 && result.random_read_gbps > 0.0);
        assert!(!path.exists());
    }
}
