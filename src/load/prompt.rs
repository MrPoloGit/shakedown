//! Prompts of an exact token length, counted with the engine's own tokenizer.
//! Each request gets different text (by seed), so no prompt cache can help it.

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

use crate::engines::Endpoint;
use crate::load::stream::{StreamError, count_tokens};

/// Words in the sample that sets the ratio when counting by usage.
const SAMPLE_WORDS: usize = 256;
/// Flips the seed so the sample text never matches a measured prompt.
const SAMPLE_SEED_MASK: u64 = 0x5bd1_e995_a3c7_f1d9;
/// Counting by usage prefills the whole prompt each time, so refine only a few times.
const MAX_ATTEMPTS_BY_USAGE: usize = 4;

const SUBJECTS: [&str; 16] = [
    "The old ferry captain",
    "A young engineer",
    "My neighbor",
    "The village baker",
    "Two students",
    "The night nurse",
    "A retired teacher",
    "The lighthouse keeper",
    "Our guide",
    "The farmer",
    "A traveling musician",
    "The librarian",
    "Several workers",
    "The mayor",
    "A curious child",
    "The harbor pilot",
];

const ACTIONS: [&str; 20] = [
    "repaired the broken fence",
    "carried a basket of apples",
    "studied the faded map",
    "painted the front door green",
    "counted the boats in the bay",
    "wrote a long letter home",
    "cooked soup for the whole street",
    "tested the new radio",
    "planted tulips along the path",
    "checked the weather report twice",
    "sorted old photographs on the table",
    "fixed the clock above the square",
    "swept the steps of the old school",
    "watered the garden behind the house",
    "read the notice posted at the gate",
    "packed bread and cheese for the trip",
    "oiled the hinges of the barn door",
    "measured the width of the river",
    "lit the lamps along the pier",
    "mended the net before the tide",
];

const PLACES: [&str; 16] = [
    "before sunrise",
    "after the rain stopped",
    "on a quiet Sunday",
    "near the river bend",
    "in the middle of winter",
    "while the town slept",
    "at the edge of the orchard",
    "during the long afternoon",
    "just past the market",
    "as the fog lifted",
    "with help from a friend",
    "on the last day of spring",
    "beside the old stone wall",
    "well into the evening",
    "under a pale grey sky",
    "before the first train arrived",
];

/// Deterministic prose of exactly `words` words for a seed: plain sentences, not
/// random words, because small models loop on word salad and some engines
/// (Ollama) abort a generation that repeats a token.
pub fn filler(seed: u64, words: usize) -> String {
    let mut state = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let mut out = String::with_capacity(words * 7);
    let mut count = 0;
    while count < words {
        let sentence = format!(
            "{} {} {}.",
            SUBJECTS[(next() % SUBJECTS.len() as u64) as usize],
            ACTIONS[(next() % ACTIONS.len() as u64) as usize],
            PLACES[(next() % PLACES.len() as u64) as usize],
        );
        for word in sentence.split_whitespace() {
            if count == words {
                break;
            }
            if count > 0 {
                out.push(' ');
            }
            out.push_str(word);
            count += 1;
        }
    }
    out
}

/// A prompt and its token count as the engine counted it (`None` when the
/// engine can't count; then the count comes from usage later).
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
    let by_usage = endpoint.tokenize_path.is_none();
    if by_usage && let Some(words) = known_size(endpoint, target) {
        // Sized once per run; every other seed's text has nearly the same length.
        return Ok(Prompt {
            text: filler(seed, words),
            tokens: None,
        });
    }
    let built = build_sized(client, endpoint, seed, target).await?;
    if by_usage {
        remember_size(endpoint, target, built.text.split_whitespace().count());
    }
    Ok(built)
}

/// Words that gave `target` tokens on this engine, found by counting from usage.
fn sizes() -> &'static Mutex<HashMap<(String, u32), usize>> {
    static SIZES: OnceLock<Mutex<HashMap<(String, u32), usize>>> = OnceLock::new();
    SIZES.get_or_init(Mutex::default)
}

fn known_size(endpoint: &Endpoint, target: u32) -> Option<usize> {
    let sizes = sizes().lock().ok()?;
    sizes.get(&(endpoint.base_url.clone(), target)).copied()
}

fn remember_size(endpoint: &Endpoint, target: u32, words: usize) {
    if let Ok(mut sizes) = sizes().lock() {
        sizes.insert((endpoint.base_url.clone(), target), words);
    }
}

async fn build_sized(
    client: &reqwest::Client,
    endpoint: &Endpoint,
    seed: u64,
    target: u32,
) -> Result<Prompt, StreamError> {
    let mut words = (target as usize).max(1);
    let by_usage = endpoint.tokenize_path.is_none();
    if by_usage && endpoint.keeps_prompt_cache {
        return build_from_sample(client, endpoint, seed, target).await;
    }
    if by_usage && words > SAMPLE_WORDS {
        // Counting by usage prefills the prompt, so learn the words-to-tokens
        // ratio on a short sample before sizing the real prompt.
        let sample = count_tokens(client, endpoint, &filler(seed, SAMPLE_WORDS)).await?;
        if let Some(sample) = sample.filter(|s| *s > 0) {
            let ratio = f64::from(sample) / SAMPLE_WORDS as f64;
            words = ((f64::from(target) / ratio).round() as usize).max(1);
        }
    }
    let attempts = if by_usage { MAX_ATTEMPTS_BY_USAGE } else { 12 };
    let Some(mut count) = count_tokens(client, endpoint, &filler(seed, words)).await? else {
        return Ok(Prompt {
            text: filler(seed, words),
            tokens: None,
        });
    };
    let mut best = (words, count);
    for _ in 0..attempts {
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

/// For engines that keep a prompt cache: the real text must not be sent before it
/// is measured, so its size comes from another seed's sample, within a few percent.
/// The exact count is read from the measured request's own usage.
async fn build_from_sample(
    client: &reqwest::Client,
    endpoint: &Endpoint,
    seed: u64,
    target: u32,
) -> Result<Prompt, StreamError> {
    let sample_words = SAMPLE_WORDS.min(target as usize).max(1);
    let other_seed = seed ^ SAMPLE_SEED_MASK;
    let words = match count_tokens(client, endpoint, &filler(other_seed, sample_words)).await? {
        Some(sample) if sample > 0 => {
            let ratio = f64::from(sample) / sample_words as f64;
            ((f64::from(target) / ratio).round() as usize).max(1)
        }
        _ => target as usize,
    };
    Ok(Prompt {
        text: filler(seed, words),
        tokens: None,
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

    #[test]
    fn filler_reads_as_sentences_and_is_the_prefix_of_a_longer_one() {
        let text = filler(9, 60);
        assert!(text.contains(". "), "{text}");
        assert!(text.starts_with(char::is_uppercase), "{text}");
        assert!(filler(9, 200).starts_with(&text), "same seed, same start");
        assert_eq!(filler(9, 0), "");
    }

    #[test]
    fn long_prompts_do_not_repeat_one_sentence() {
        let text = filler(4, 3000);
        let sentences: Vec<&str> = text.split(". ").collect();
        let distinct: std::collections::HashSet<_> = sentences.iter().collect();
        assert!(distinct.len() * 10 > sentences.len() * 8, "too repetitive");
    }
}
