//! Cheap checks that a setup isn't broken: generated text isn't garbage, and a few
//! easy questions at temperature 0 get the right answer. Not a quality benchmark.

use std::time::Duration;

use crate::engines::Endpoint;
use crate::load::stream::{Request, StreamError, stream_once};

/// An easy question and the lower-case words that count as a right answer.
pub struct Question {
    /// Raw completion prompt, so no chat template is involved.
    pub prompt: &'static str,
    /// Any one of these in the answer is correct.
    pub accepted: &'static [&'static str],
}

/// Questions every setup must mostly get right.
pub const QUESTIONS: [Question; 4] = [
    Question {
        prompt: "Question: What is the capital of France?\nAnswer:",
        accepted: &["paris"],
    },
    Question {
        prompt: "Question: What is 7 plus 5?\nAnswer:",
        accepted: &["12", "twelve"],
    },
    Question {
        prompt: "Question: What colour is the sky on a clear day?\nAnswer:",
        accepted: &["blue"],
    },
    Question {
        prompt: "Question: What is the chemical formula of water?\nAnswer:",
        accepted: &["h2o", "h\u{2082}o"],
    },
];

/// Right answers needed out of `QUESTIONS`.
const PASS_MARK: usize = 3;
/// Tokens allowed per answer.
const ANSWER_TOKENS: u32 = 24;

/// Asks every question and returns the answers in order.
pub async fn ask(
    client: &reqwest::Client,
    endpoint: &Endpoint,
    stall: Duration,
) -> Result<Vec<String>, StreamError> {
    let mut answers = Vec::new();
    for question in &QUESTIONS {
        let request = Request {
            prompt: question.prompt.to_owned(),
            max_tokens: ANSWER_TOKENS,
        };
        answers.push(stream_once(client, endpoint, &request, stall).await?.text());
    }
    Ok(answers)
}

/// `Err(reason)` when too few answers are right.
pub fn judge(answers: &[String]) -> Result<(), String> {
    let right = QUESTIONS
        .iter()
        .zip(answers)
        .filter(|(q, a)| {
            let a = a.to_lowercase();
            q.accepted.iter().any(|word| a.contains(word))
        })
        .count();
    if right >= PASS_MARK {
        return Ok(());
    }
    let first = answers.first().map_or("", |a| a.trim());
    Err(format!(
        "only {right} of {} easy questions were answered correctly (the first answer was \
         {first:?}); the model or its quantization may be broken",
        QUESTIONS.len()
    ))
}

/// Share of suspicious characters above which output counts as garbage.
const MAX_BAD_SHARE: f64 = 0.1;

/// `Err(reason)` when the text looks like garbage.
pub fn check(text: &str) -> Result<(), String> {
    let total = text.chars().count();
    if total == 0 {
        return Err("the engine generated no text".to_owned());
    }
    let replacement = text.chars().filter(|c| *c == '\u{fffd}').count();
    let control = text
        .chars()
        .filter(|c| c.is_control() && !matches!(c, '\n' | '\t' | '\r'))
        .count();
    // Raw tokenizer pieces leaking into text: unknown tokens and BPE space markers.
    let leaked = text.matches("<unk>").count() * 5 + text.matches('Ġ').count();
    let bad = replacement + control + leaked;
    let share = bad as f64 / total as f64;
    if share > MAX_BAD_SHARE {
        return Err(format!(
            "{:.0}% of the output is replacement characters, control codes or raw tokens",
            share * 100.0
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ordinary_text_passes_even_when_repetitive() {
        assert!(check("The river runs past the stone. The river runs past the stone.").is_ok());
        assert!(check("Ünïcödé text — with dashes, 数字 and emoji 🙂\n").is_ok());
    }

    fn answers(texts: [&str; 4]) -> Vec<String> {
        texts.iter().map(|t| (*t).to_owned()).collect()
    }

    #[test]
    fn right_answers_pass_in_any_wording_and_one_miss_is_allowed() {
        assert!(judge(&answers([" Paris.", " 12", " It is blue.", " H2O"])).is_ok());
        assert!(
            judge(&answers([
                " The capital is PARIS",
                " twelve",
                " green",
                " H₂O"
            ]))
            .is_ok()
        );
    }

    #[test]
    fn wrong_answers_fail_with_the_first_answer_in_the_message() {
        let err = judge(&answers([" asdf qwer", " ???", " blue", " zzz"])).unwrap_err();
        assert!(
            err.contains("only 1 of 4") && err.contains("asdf qwer"),
            "{err}"
        );
        assert!(judge(&[]).is_err(), "no answers is a failure");
    }

    #[test]
    fn garbage_fails() {
        assert!(check("").is_err());
        assert!(check("\u{fffd}<unk>ĠĠ###\u{0}\u{fffd}<unk>ĠĠ###\u{0}").is_err());
    }
}
