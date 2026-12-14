//! Prompts of an exact token length, counted with the engine's own tokenizer.
//! Each request gets different text (by seed), so no prompt cache can help it.

use crate::engines::Endpoint;
use crate::load::stream::{StreamError, count_tokens};

const WORDS: [&str; 32] = [
    "river", "stone", "lantern", "harbor", "copper", "meadow", "signal", "orchard", "glacier",
    "violet", "engine", "canyon", "thunder", "quiet", "silver", "forest", "window", "garden",
    "planet", "anchor", "candle", "marble", "pepper", "rocket", "saddle", "timber", "valley",
    "whistle", "yellow", "zephyr", "basket", "cobalt",
];

/// Deterministic filler text of `words` words for a seed.
pub fn filler(seed: u64, words: usize) -> String {
    let mut state = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    let mut out = String::with_capacity(words * 7);
    for i in 0..words {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        if i > 0 {
            out.push(if i % 12 == 0 { '.' } else { ' ' });
            if i % 12 == 0 {
                out.push(' ');
            }
        }
        out.push_str(WORDS[(state % WORDS.len() as u64) as usize]);
    }
    out
}

/// A prompt and its token count as the engine counted it (`None` when the
/// engine has no tokenizer endpoint; then the count comes from usage later).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Prompt {
    /// Text.
    pub text: String,
    /// Tokens, by the engine's tokenizer.
    pub tokens: Option<u32>,
}

/// Builds a prompt as close to `target` tokens as the tokenizer allows: exact
/// in practice, within a couple of tokens when word boundaries merge.
pub async fn build(
    client: &reqwest::Client,
    endpoint: &Endpoint,
    seed: u64,
    target: u32,
) -> Result<Prompt, StreamError> {
    let mut words = (target as usize).max(1);
    let Some(mut count) = count_tokens(client, endpoint, &filler(seed, words)).await? else {
        return Ok(Prompt {
            text: filler(seed, words),
            tokens: None,
        });
    };
    let mut best = (words, count);
    for _ in 0..12 {
        if count == target {
            break;
        }
        let ratio = count as f64 / words as f64;
        let step = ((f64::from(target) - f64::from(count)) / ratio.max(0.1)).round() as i64;
        let next = (words as i64
            + if step == 0 {
                (target as i64 - count as i64).signum()
            } else {
                step
            })
        .max(1) as usize;
        if next == words {
            break;
        }
        words = next;
        count = count_tokens(client, endpoint, &filler(seed, words))
            .await?
            .unwrap_or(count);
        if count.abs_diff(target) < best.1.abs_diff(target)
            || (count.abs_diff(target) == best.1.abs_diff(target) && count <= target)
        {
            best = (words, count);
        }
    }
    Ok(Prompt {
        text: filler(seed, best.0),
        tokens: Some(best.1),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn filler_is_deterministic_and_varies_by_seed() {
        assert_eq!(filler(1, 50), filler(1, 50));
        assert_ne!(filler(1, 50), filler(2, 50));
        assert_eq!(filler(3, 25).split_whitespace().count(), 25);
    }
}
