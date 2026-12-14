//! A cheap check that generated text isn't garbage, which happens with broken
//! quantization or engine bugs. Phase 2 adds prompts with checkable answers.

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

    #[test]
    fn garbage_fails() {
        assert!(check("").is_err());
        assert!(check("\u{fffd}<unk>ĠĠ###\u{0}\u{fffd}<unk>ĠĠ###\u{0}").is_err());
    }
}
