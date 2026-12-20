//! Text views for matching Spanish commands and preserving spoken content.

use unicode_normalization::{UnicodeNormalization, char::is_combining_mark};

pub const WAKE_WORDS: &[&str] = &[
    "nexa", "kaza", "alexa", "nexia", "neza", "nexta", "nesa", "next", "necks", "casa",
];

/// Spoken fillers which the parser can skip after a direct address. Name
/// verification must still inspect the first words that follow these.
pub const ADDRESS_FILLERS: &[&str] = &[
    "por favor",
    "porfa",
    "che",
    "hola",
    "ey",
    "oye",
    "bueno",
    "bue",
    "dale",
];

/// Lowercase NFC text with canonical whitespace. Voseo accents remain significant.
pub fn normalize_utterance(raw: &str) -> String {
    if raw.is_ascii() {
        let mut normalized = collapse(raw);
        normalized.make_ascii_lowercase();
        return normalized;
    }
    collapse(&raw.to_lowercase().nfc().collect::<String>())
}

/// Lowercase via NFD, removing combining marks (including the tilde in ñ).
pub fn fold(text: &str) -> String {
    if text.is_ascii() {
        return text.to_ascii_lowercase();
    }
    text.to_lowercase()
        .nfd()
        .filter(|c| !is_combining_mark(*c))
        .collect()
}

/// Fold accents and turn punctuation into word boundaries.
pub fn words(text: &str) -> String {
    let mut plain = String::with_capacity(text.len());
    let mut space = false;
    for c in fold(text).chars() {
        if c.is_alphanumeric() || c == '_' {
            if space {
                plain.push(' ');
                space = false;
            }
            plain.push(c);
        } else {
            space = !plain.is_empty();
        }
    }
    plain
}

pub(crate) fn collapse(text: &str) -> String {
    let mut result = String::with_capacity(text.len());
    for word in text.split_whitespace() {
        if !result.is_empty() {
            result.push(' ');
        }
        result.push_str(word);
    }
    result
}

pub(crate) fn has_phrase(text: &str, phrase: &str) -> bool {
    text.match_indices(phrase).any(|(start, _)| {
        let end = start + phrase.len();
        (start == 0 || text.as_bytes()[start - 1] == b' ')
            && (end == text.len() || text.as_bytes()[end] == b' ')
    })
}

pub(crate) fn prefix(text: &str, phrase: &str) -> bool {
    text == phrase
        || text
            .strip_prefix(phrase)
            .is_some_and(|tail| tail.starts_with(' '))
}

pub(crate) fn strip_head(text: &str, wakes: &[String]) -> String {
    strip_normalized_head(&normalize_utterance(text), wakes)
}

/// Strip a single courtesy suffix in normalized speech. Keep questions,
/// extra clauses and punctuation preceding a separate sentence intact.
/// The independent device checks use the same rule on the original body.
pub fn without_terminal_courtesy(text: &str) -> &str {
    let end = text.strip_suffix(['.', '!']).unwrap_or(text);
    let Some(tail) = end
        .strip_suffix("por favor")
        .or_else(|| end.strip_suffix("porfa"))
    else {
        return text;
    };
    tail.strip_suffix(", ")
        .or_else(|| tail.strip_suffix([' ', ',']))
        .filter(|body| body.ends_with(|c: char| c.is_alphanumeric() || c == '%'))
        .unwrap_or(text)
}

pub(crate) fn strip_normalized_head(mut text: &str, wakes: &[String]) -> String {
    // A pause after the exact initial name can be transcribed as a dash,
    // ellipsis or a question addressed to Nexa, with or without a space.
    // Do not change alias matching, exclamations or punctuation in the body.
    if let Some(body) = text.strip_prefix("¿nexa? ") {
        text = body;
    } else if let Some(tail) = text
        .strip_prefix("nexa")
        .and_then(|tail| tail.trim_start().strip_prefix(['…', '—', '–', '?']))
        .map(str::trim_start)
        .filter(|body| !body.is_empty())
    {
        text = tail;
    }
    let mut removed_question_mark = false;
    for _ in 0..6 {
        let core = text.trim_start_matches(['¿', '¡', ' ']);
        let next = wakes
            .iter()
            .map(String::as_str)
            .chain(WAKE_WORDS.iter().copied())
            .chain(ADDRESS_FILLERS.iter().copied())
            .filter(|word| !word.is_empty())
            .find_map(|word| {
                let tail = core.get(word.len()..)?;
                ((tail.is_empty() || tail.starts_with([' ', ',', '.', ':', ';', '-']))
                    && core.get(..word.len()).is_some_and(|head| {
                        head == word || (!head.is_ascii() && fold(head) == word)
                    }))
                .then(|| tail.trim_start_matches([' ', ',', '.', ':', ';', '-']))
            });
        match next {
            Some(tail) => {
                // Preserve an opening mark lost with the name or a filler.
                // ASR may not supply a matching final question mark.
                removed_question_mark |= text[..text.len() - core.len()].contains('¿');
                text = tail;
            }
            None => break,
        }
    }
    text = without_terminal_courtesy(text);
    let folded_end = fold(text);
    if let Some(wake) = wakes
        .iter()
        .map(String::as_str)
        .chain(WAKE_WORDS.iter().copied())
        .filter(|word| !word.is_empty())
        .find(|word| {
            folded_end
                .strip_suffix(word)
                .is_some_and(|prefix| prefix.ends_with([' ', ',', '.', ':', ';', '-']))
        })
    {
        let keep = text.len().saturating_sub(wake.len());
        if text.is_char_boundary(keep) {
            let trimmed = text[..keep].trim_end_matches([' ', ',', '.', ':', ';', '-']);
            if !trimmed.is_empty() {
                text = trimmed;
            }
        }
    }
    if removed_question_mark && !text.contains(['¿', '?']) {
        return format!("¿{text}");
    }
    text.to_owned()
}
