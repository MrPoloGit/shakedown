//! Turns chunk timings into per-request numbers, and aggregates. Pure.

use std::time::Duration;

/// Numbers for one request.
#[derive(Debug, Clone, PartialEq)]
pub struct RequestStats {
    /// Prompt tokens.
    pub prompt_tokens: u32,
    /// Generated tokens.
    pub gen_tokens: u32,
    /// Time to first token, ms.
    pub ttft_ms: f64,
    /// Prompt tokens / TTFT.
    pub prompt_tokens_per_s: f64,
    /// Generation speed after the first chunk.
    pub gen_tokens_per_s: f64,
    /// Time between tokens, one entry per token after the first chunk, ms.
    pub inter_token_ms: Vec<f64>,
    /// Wall time of the whole request.
    pub total: Duration,
}

/// Spreads `total` tokens over chunks in proportion to their text length, so
/// several tokens in one chunk (speculative decoding) are counted right.
pub fn tokens_per_chunk(texts: &[&str], total: u32) -> Vec<u32> {
    if texts.is_empty() {
        return Vec::new();
    }
    let chars: Vec<usize> = texts.iter().map(|t| t.chars().count().max(1)).collect();
    let sum: usize = chars.iter().sum();
    // Largest-remainder rounding: shares add up to exactly `total`.
    let raw: Vec<f64> = chars
        .iter()
        .map(|c| *c as f64 * f64::from(total) / sum as f64)
        .collect();
    let mut shares: Vec<u32> = raw.iter().map(|r| r.floor() as u32).collect();
    let mut left = total.saturating_sub(shares.iter().sum());
    let mut order: Vec<usize> = (0..raw.len()).collect();
    order.sort_by(|a, b| (raw[*b] - raw[*b].floor()).total_cmp(&(raw[*a] - raw[*a].floor())));
    for i in order.into_iter().cycle() {
        if left == 0 {
            break;
        }
        shares[i] += 1;
        left -= 1;
    }
    shares
}

/// Computes request numbers. `gen_tokens` is the engine's count when it gave
/// one, else one token per chunk.
pub fn request_stats(
    chunks: &[(Duration, String)],
    total: Duration,
    prompt_tokens: u32,
    gen_tokens: Option<u32>,
) -> Option<RequestStats> {
    let (first_at, _) = chunks.first()?;
    let gen_tokens = gen_tokens
        .unwrap_or(chunks.len() as u32)
        .max(chunks.len() as u32);
    let texts: Vec<&str> = chunks.iter().map(|(_, t)| t.as_str()).collect();
    let shares = tokens_per_chunk(&texts, gen_tokens);
    let mut inter_token_ms = Vec::new();
    for (window, share) in chunks.windows(2).zip(shares.iter().skip(1)) {
        let gap = (window[1].0 - window[0].0).as_secs_f64() * 1000.0;
        let per_token = gap / f64::from((*share).max(1));
        inter_token_ms.extend(std::iter::repeat_n(per_token, (*share).max(1) as usize));
    }
    let last_at = chunks.last().map_or(*first_at, |(t, _)| *t);
    let after_first = gen_tokens.saturating_sub(shares[0]);
    let gen_secs = (last_at - *first_at).as_secs_f64();
    let ttft = first_at.as_secs_f64();
    Some(RequestStats {
        prompt_tokens,
        gen_tokens,
        ttft_ms: ttft * 1000.0,
        prompt_tokens_per_s: f64::from(prompt_tokens) / ttft.max(1e-9),
        gen_tokens_per_s: if gen_secs > 0.0 {
            f64::from(after_first) / gen_secs
        } else {
            0.0
        },
        inter_token_ms,
        total,
    })
}

/// Mean of values; 0 for none.
pub fn mean(values: &[f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    values.iter().sum::<f64>() / values.len() as f64
}

/// Sample standard deviation divided by the mean; 0 when undefined.
pub fn relative_spread(values: &[f64]) -> f64 {
    let m = mean(values);
    if values.len() < 2 || m == 0.0 {
        return 0.0;
    }
    let var = values.iter().map(|v| (v - m).powi(2)).sum::<f64>() / (values.len() - 1) as f64;
    var.sqrt() / m
}

/// Percentile by nearest rank, `p` in 0..=100; 0 for no values.
pub fn percentile(values: &[f64], p: f64) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let rank = ((p / 100.0) * sorted.len() as f64).ceil() as usize;
    sorted[rank.clamp(1, sorted.len()) - 1]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ms(n: u64) -> Duration {
        Duration::from_millis(n)
    }

    #[test]
    fn multi_token_chunks_do_not_inflate_speed() {
        // 8 tokens, 2 per chunk, a chunk every 20 ms => 100 tok/s either way.
        let one = |i: u64| (ms(100 + i * 10), "tok ".to_owned());
        let single: Vec<_> = (0..8).map(one).collect();
        let double: Vec<_> = (0..4)
            .map(|i| (ms(100 + 10 + i * 20), "tok tok ".to_owned()))
            .collect();
        let a = request_stats(&single, ms(200), 10, Some(8)).unwrap();
        let b = request_stats(&double, ms(200), 10, Some(8)).unwrap();
        assert!(
            (a.gen_tokens_per_s - 100.0).abs() < 1.0,
            "{}",
            a.gen_tokens_per_s
        );
        assert!(
            (b.gen_tokens_per_s - 100.0).abs() < 1.0,
            "{}",
            b.gen_tokens_per_s
        );
        assert_eq!(b.inter_token_ms.len(), 6);
        assert!(b.inter_token_ms.iter().all(|t| (t - 10.0).abs() < 1e-6));
    }

    #[test]
    fn ttft_and_prompt_speed_come_from_the_first_chunk() {
        let chunks = vec![(ms(250), "a".to_owned()), (ms(260), "b".to_owned())];
        let s = request_stats(&chunks, ms(300), 500, None).unwrap();
        assert!((s.ttft_ms - 250.0).abs() < 1e-9);
        assert!((s.prompt_tokens_per_s - 2000.0).abs() < 1e-6);
        assert_eq!(s.gen_tokens, 2);
    }

    #[test]
    fn token_shares_add_up() {
        for total in [0, 1, 7, 100] {
            let shares = tokens_per_chunk(&["a", "bbb", "cc", ""], total);
            assert_eq!(shares.iter().sum::<u32>(), total);
        }
    }

    #[test]
    fn percentiles_and_spread() {
        let v = [1.0, 2.0, 3.0, 4.0, 100.0];
        assert_eq!(percentile(&v, 50.0), 3.0);
        assert_eq!(percentile(&v, 95.0), 100.0);
        assert_eq!(relative_spread(&[5.0, 5.0, 5.0]), 0.0);
        assert!(relative_spread(&[9.0, 10.0, 11.0]) > 0.09);
    }
}
