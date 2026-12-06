use std::borrow::Cow;
use std::collections::{BTreeSet, HashSet};
use std::fmt::Write as _;

use crate::utils::text::truncate_with_ellipsis;
use jieba_rs::Jieba;
use regex::Regex;
use std::sync::LazyLock;
use url::Url;

pub const CURRENT_SEARCH_SCHEMA_VERSION: i64 = 3;
pub const SEARCH_INDEX_REBUILDING_ERROR: &str = "search_index_rebuilding";
const MAX_SEARCH_TEXT_CHARS: usize = 4_000;
const MAX_SEARCH_TOKEN_CHARS: usize = 8_000;
const MAX_SNIPPET_SOURCE_CHARS: usize = 2_000;

static JIEBA: LazyLock<Jieba> = LazyLock::new(Jieba::new);
static URL_REGEX: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r#"https?://[^\s<>"'()\[\]]+"#).expect("valid url regex"));
static HTML_TAG_REGEX: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?is)<[^>]+>").expect("valid html regex"));
static MODEL_LINE_REGEX: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?im)(?:^|\s)Model:\s*[^\n]+$").expect("valid model regex"));
static TELEGRAPH_WRAPPER_REGEX: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\[(?:Telegraph|Twitter) content extracted from [^\]]+\]")
        .expect("valid telegraph wrapper regex")
});
static VIEW_IT_HERE_REGEX: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)I have too much to say\.?\s*View it here").expect("valid telegraph view regex")
});
static ASK_PREFIX_REGEX: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)^\s*Ask(?: about chat)? [^:]{0,100}:\s*").expect("valid ask prefix regex")
});
static REPLY_CONTEXT_LABEL_REGEX: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\bContext from replied message\s*:").expect("valid reply label regex")
});
static QUESTION_LABEL_REGEX: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)\bQuestion\s*:").expect("valid question label regex"));
static COMMAND_REGEX: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r#"(?i)^\s*/([a-z0-9_]+)(?:@\w+)?(?:\s|$)"#).expect("valid command regex")
});
static QUERY_TOKEN_REGEX: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r#"[\p{L}\p{N}_#@.]+"#).expect("valid query token regex"));

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum SearchMatchStage {
    Phrase,
    And,
    OrPrefix,
}

impl SearchMatchStage {
    pub fn label(self) -> &'static str {
        match self {
            Self::Phrase => "phrase",
            Self::And => "and",
            Self::OrPrefix => "or_prefix",
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct SearchProvenance {
    pub asks_ai: bool,
    pub ai_command: Option<String>,
    pub is_command: bool,
    pub is_synthetic_record: bool,
}

#[derive(Debug, Clone)]
pub struct SearchDocument {
    pub search_text: Option<String>,
    pub search_tags: Option<String>,
    pub provenance: SearchProvenance,
}

#[derive(Debug, Clone)]
pub struct SearchQuery {
    pub phrase_text: Option<String>,
    pub phrase_eligible: bool,
    pub semantic_tokens: Vec<String>,
    pub tag_tokens: Vec<String>,
}

fn starts_with_ascii_ci(haystack: &str, prefix: &str) -> bool {
    haystack
        .get(..prefix.len())
        .is_some_and(|head| head.eq_ignore_ascii_case(prefix))
}

pub fn derive_search_provenance(text: &str) -> SearchProvenance {
    let trimmed = text.trim();
    let command = COMMAND_REGEX
        .captures(trimmed)
        .and_then(|captures| captures.get(1))
        .map(|capture| capture.as_str().to_lowercase());
    let ai_command = command
        .as_deref()
        .filter(|value| matches!(*value, "q" | "qc" | "qq" | "factcheck"))
        .map(str::to_string);
    let synthetic_command = if starts_with_ascii_ci(trimmed, "ask about chat ") {
        Some("qc".to_string())
    } else if starts_with_ascii_ci(trimmed, "ask ") {
        Some("q".to_string())
    } else {
        None
    };

    SearchProvenance {
        asks_ai: ai_command.is_some() || synthetic_command.is_some(),
        ai_command: ai_command.or(synthetic_command),
        is_command: trimmed.starts_with('/'),
        is_synthetic_record: starts_with_ascii_ci(trimmed, "ask "),
    }
}

pub fn normalize_message_document(
    chat_id: i64,
    raw_text: Option<&str>,
    search_source_text: Option<&str>,
    explicit: &SearchProvenance,
) -> SearchDocument {
    let derived = raw_text.map(derive_search_provenance).unwrap_or_default();
    let provenance = merge_provenance(explicit, &derived);
    let semantic_source = search_source_text.unwrap_or_else(|| raw_text.unwrap_or_default());

    let mut tag_tokens = BTreeSet::new();
    let normalized_semantic = normalize_semantic_text(
        semantic_source,
        provenance.is_synthetic_record,
        Some(&mut tag_tokens),
    );
    add_provenance_tags(&mut tag_tokens, &provenance);
    tag_tokens.insert(chat_search_token(chat_id));

    let semantic_tokens = tokenize_search_text(&normalized_semantic);
    let search_text = build_search_text(&normalized_semantic, &semantic_tokens);
    let search_tags = join_tokens(tag_tokens);

    SearchDocument {
        search_text,
        search_tags,
        provenance,
    }
}

/// A single tokenizer-safe term, including the full signed Telegram ID range.
pub fn chat_search_token(chat_id: i64) -> String {
    format!(
        "chat{}{}",
        if chat_id < 0 { "n" } else { "p" },
        chat_id.unsigned_abs()
    )
}

pub fn scope_match_expression(chat_id: i64, expression: &str) -> String {
    format!(
        "search_tags : {} AND ({expression})",
        chat_search_token(chat_id)
    )
}

pub fn normalize_search_query(query: &str) -> SearchQuery {
    let query_lower = query.to_lowercase();
    let mut tag_tokens = BTreeSet::new();
    let normalized_semantic = normalize_semantic_text(query, false, Some(&mut tag_tokens));
    let semantic_tokens = tokenize_search_text(&normalized_semantic);
    expand_alias_tags(&query_lower, &semantic_tokens, &mut tag_tokens);
    expand_command_tags(&query_lower, &mut tag_tokens);

    let han_chars = normalized_semantic.chars().filter(|ch| is_han(*ch)).count();
    let phrase_eligible = semantic_tokens.len() >= 2 || han_chars >= 4;
    let phrase_text = (!normalized_semantic.is_empty()).then_some(normalized_semantic);

    SearchQuery {
        phrase_text,
        phrase_eligible,
        semantic_tokens,
        tag_tokens: tag_tokens.into_iter().collect(),
    }
}

pub fn build_and_match_expression(query: &SearchQuery) -> Option<String> {
    let mut terms = query
        .semantic_tokens
        .iter()
        .map(|token| token.trim())
        .filter(|token| !token.is_empty())
        .map(|token| format!("search_text : {token}"))
        .collect::<Vec<_>>();
    terms.extend(
        query
            .tag_tokens
            .iter()
            .map(|token| token.trim())
            .filter(|token| !token.is_empty())
            .map(|token| format!("search_tags : {token}")),
    );
    (!terms.is_empty()).then(|| terms.join(" AND "))
}

pub fn clean_text_for_display(text: &str, is_synthetic_record: bool) -> String {
    let cleaned = strip_noise_and_urls(text, is_synthetic_record, None, false);
    truncate_with_ellipsis(&cleaned, MAX_SNIPPET_SOURCE_CHARS)
}

fn merge_provenance(explicit: &SearchProvenance, derived: &SearchProvenance) -> SearchProvenance {
    // Synthetic answers carry authoritative provenance. Their prose can quote
    // commands (or begin with "Ask ...") without becoming a user AI request.
    if explicit.is_synthetic_record
        && !explicit.asks_ai
        && !explicit.is_command
        && explicit.ai_command.is_none()
    {
        return explicit.clone();
    }
    SearchProvenance {
        asks_ai: explicit.asks_ai || derived.asks_ai,
        ai_command: explicit
            .ai_command
            .clone()
            .or_else(|| derived.ai_command.clone()),
        is_command: explicit.is_command || derived.is_command,
        is_synthetic_record: explicit.is_synthetic_record || derived.is_synthetic_record,
    }
}

#[inline]
fn is_zero_width_char(ch: char) -> bool {
    matches!(
        ch,
        '\u{200B}' | '\u{200C}' | '\u{200D}' | '\u{2060}' | '\u{FEFF}'
    )
}

#[inline]
fn replace_cow_space<'a>(cow: Cow<'a, str>, regex: &Regex) -> Cow<'a, str> {
    match regex.replace_all(&cow, " ") {
        Cow::Borrowed(_) => cow,
        Cow::Owned(owned) => Cow::Owned(owned),
    }
}

fn strip_noise_and_urls<'a>(
    text: &'a str,
    is_synthetic_record: bool,
    mut url_tags: Option<&mut BTreeSet<String>>,
    semantic_mode: bool,
) -> String {
    let mut cow: Cow<'a, str> = if text.chars().any(is_zero_width_char) {
        let mut s = String::with_capacity(text.len());
        for ch in text.chars() {
            if is_zero_width_char(ch) {
                s.push(' ');
            } else {
                s.push(ch);
            }
        }
        Cow::Owned(s)
    } else {
        Cow::Borrowed(text)
    };

    if cow.contains('<') {
        cow = replace_cow_space(cow, &HTML_TAG_REGEX);
    }
    if cow.contains(':') {
        cow = replace_cow_space(cow, &MODEL_LINE_REGEX);
    }
    if cow.contains('[') {
        cow = replace_cow_space(cow, &TELEGRAPH_WRAPPER_REGEX);
    }
    if cow.len() >= 28 {
        cow = replace_cow_space(cow, &VIEW_IT_HERE_REGEX);
    }
    if is_synthetic_record && cow.contains(':') {
        if let Cow::Owned(owned) = ASK_PREFIX_REGEX.replace(&cow, " ") {
            cow = Cow::Owned(owned);
        }
    }
    if cow.contains(':') {
        cow = replace_cow_space(cow, &REPLY_CONTEXT_LABEL_REGEX);
        cow = replace_cow_space(cow, &QUESTION_LABEL_REGEX);
    }
    if cow.contains("://") {
        let replaced = URL_REGEX.replace_all(&cow, |captures: &regex::Captures<'_>| {
            if let (Some(tags), Some(url_match)) = (url_tags.as_deref_mut(), captures.get(0)) {
                collect_url_tags(url_match.as_str(), tags);
            }
            " "
        });
        if let Cow::Owned(owned) = replaced {
            cow = Cow::Owned(owned);
        }
    }

    let mut out = String::with_capacity(if semantic_mode {
        cow.len().min(MAX_SEARCH_TEXT_CHARS * 3)
    } else {
        cow.len().min(MAX_SNIPPET_SOURCE_CHARS * 3)
    });
    let mut pending_space = false;
    let mut emitted_chars = 0usize;

    for ch in cow.chars() {
        let is_sep = ch.is_whitespace()
            || matches!(ch, '*' | '_' | '`' | '~')
            || (semantic_mode
                && matches!(
                    ch,
                    '[' | ']' | '(' | ')' | '{' | '}' | '"' | '\'' | '|' | '\\' | '>'
                ));
        if is_sep {
            if !out.is_empty() {
                pending_space = true;
            }
            continue;
        }
        if pending_space {
            if semantic_mode && emitted_chars >= MAX_SEARCH_TEXT_CHARS {
                break;
            }
            out.push(' ');
            emitted_chars += 1;
            pending_space = false;
        }
        if semantic_mode {
            if emitted_chars >= MAX_SEARCH_TEXT_CHARS {
                break;
            }
            if ch.is_ascii() {
                out.push(ch.to_ascii_lowercase());
                emitted_chars += 1;
            } else {
                for lc in ch.to_lowercase() {
                    if emitted_chars >= MAX_SEARCH_TEXT_CHARS {
                        break;
                    }
                    out.push(lc);
                    emitted_chars += 1;
                }
            }
        } else {
            out.push(ch);
        }
    }

    out
}

fn normalize_semantic_text(
    text: &str,
    is_synthetic_record: bool,
    url_tags: Option<&mut BTreeSet<String>>,
) -> String {
    strip_noise_and_urls(text, is_synthetic_record, url_tags, true)
}

fn collect_url_tags(url_text: &str, tags: &mut BTreeSet<String>) {
    let Ok(parsed) = Url::parse(url_text) else {
        return;
    };
    let Some(host) = parsed.host_str() else {
        return;
    };
    let normalized_host = host.trim_start_matches("www.").to_lowercase();
    if normalized_host.is_empty() {
        return;
    }

    tags.insert("has_url".to_string());
    tags.insert(domain_tag(&normalized_host));

    match normalized_host.as_str() {
        "x.com" => {
            tags.insert("twitter_link".to_string());
            tags.insert("x_link".to_string());
            tags.insert(domain_tag("twitter.com"));
        }
        "twitter.com" => {
            tags.insert("twitter_link".to_string());
            tags.insert("x_link".to_string());
            tags.insert(domain_tag("x.com"));
        }
        "youtube.com" => {
            tags.insert("youtube_link".to_string());
            tags.insert(domain_tag("youtu.be"));
        }
        "youtu.be" => {
            tags.insert("youtube_link".to_string());
            tags.insert(domain_tag("youtube.com"));
        }
        "telegra.ph" => {
            tags.insert("telegraph_link".to_string());
        }
        _ => {}
    }
}

fn add_provenance_tags(tags: &mut BTreeSet<String>, provenance: &SearchProvenance) {
    if provenance.asks_ai {
        tags.insert("asks_ai".to_string());
    }
    if let Some(command) = provenance.ai_command.as_deref() {
        tags.insert(command_tag(command));
    }
}

fn expand_alias_tags(
    query_lower: &str,
    semantic_tokens: &[String],
    tag_tokens: &mut BTreeSet<String>,
) {
    let raw_tokens = QUERY_TOKEN_REGEX
        .find_iter(query_lower)
        .map(|capture| capture.as_str().trim_matches('.').to_string())
        .collect::<BTreeSet<_>>();
    let has_link_word = semantic_tokens
        .iter()
        .any(|token| matches!(token.as_str(), "link" | "links" | "url" | "urls"))
        || query_lower.contains("\u{94fe}\u{63a5}")
        || query_lower.contains("\u{9023}\u{7d50}");

    if raw_tokens.contains("twitter")
        || raw_tokens.contains("twitter.com")
        || raw_tokens.contains("x.com")
        || raw_tokens.contains("tweet")
        || raw_tokens.contains("tweets")
        || raw_tokens.contains("x")
    {
        tag_tokens.insert("twitter_link".to_string());
        tag_tokens.insert("x_link".to_string());
        tag_tokens.insert(domain_tag("twitter.com"));
        tag_tokens.insert(domain_tag("x.com"));
    }

    if raw_tokens.contains("youtube")
        || raw_tokens.contains("youtube.com")
        || raw_tokens.contains("youtu.be")
        || raw_tokens.contains("video")
        || raw_tokens.contains("videos")
    {
        tag_tokens.insert("youtube_link".to_string());
        tag_tokens.insert(domain_tag("youtube.com"));
        tag_tokens.insert(domain_tag("youtu.be"));
    }

    if raw_tokens.contains("telegraph") || raw_tokens.contains("telegra.ph") {
        tag_tokens.insert("telegraph_link".to_string());
        tag_tokens.insert(domain_tag("telegra.ph"));
    }

    if has_link_word {
        tag_tokens.insert("has_url".to_string());
    }
}

fn expand_command_tags(query_lower: &str, tag_tokens: &mut BTreeSet<String>) {
    for (slash, phrase, tag) in [
        ("/q", "command q", "command_q"),
        ("/qc", "command qc", "command_qc"),
        ("/qq", "command qq", "command_qq"),
        ("/factcheck", "command factcheck", "command_factcheck"),
    ] {
        if query_lower.contains(slash) || query_lower.contains(phrase) {
            tag_tokens.insert(tag.to_string());
        }
    }
}

fn tokenize_search_text(text: &str) -> Vec<String> {
    if text.trim().is_empty() {
        return Vec::new();
    }

    let mut tokens = Vec::new();
    let mut seen = HashSet::new();

    for segment in JIEBA.cut(text, false) {
        let normalized = normalize_token(segment);
        if normalized.is_empty() || !token_should_be_indexed(&normalized) {
            continue;
        }
        if !seen.contains(&normalized) {
            seen.insert(normalized.clone());
            tokens.push(normalized);
        }
    }

    let initial_len = tokens.len();
    for idx in 0..initial_len {
        let token = tokens[idx].clone();
        add_han_bigrams(&token, &mut tokens, &mut seen);
    }
    add_han_span_tokens(text, &mut tokens, &mut seen);

    tokens
}

fn normalize_token(token: &str) -> String {
    let trimmed = token.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    let mut out = String::with_capacity(trimmed.len());
    for ch in trimmed.chars() {
        if ch.is_ascii() {
            if ch.is_ascii_alphanumeric() || ch == '_' {
                out.push(ch.to_ascii_lowercase());
            }
        } else {
            for lc in ch.to_lowercase() {
                if lc.is_alphanumeric() || lc == '_' || is_han(lc) {
                    out.push(lc);
                }
            }
        }
    }
    out
}

fn token_should_be_indexed(token: &str) -> bool {
    if token.is_empty() {
        return false;
    }
    if token.chars().any(is_han) {
        return true;
    }
    if token.len() == 1 && token.chars().all(|ch| ch.is_ascii_alphabetic()) {
        return false;
    }
    true
}

fn add_han_bigrams(token: &str, tokens: &mut Vec<String>, seen: &mut HashSet<String>) {
    if !token.chars().all(is_han) {
        return;
    }

    let mut chars = token.chars();
    let Some(mut prev) = chars.next() else {
        return;
    };
    let mut buf = [0u8; 8];
    for ch in chars {
        let prev_len = prev.encode_utf8(&mut buf).len();
        let cur_len = ch.encode_utf8(&mut buf[prev_len..]).len();
        let bigram = std::str::from_utf8(&buf[..prev_len + cur_len]).expect("valid utf8 bigram");
        if !seen.contains(bigram) {
            let owned = bigram.to_string();
            seen.insert(owned.clone());
            tokens.push(owned);
        }
        prev = ch;
    }
}

fn add_han_span_tokens(text: &str, tokens: &mut Vec<String>, seen: &mut HashSet<String>) {
    let mut current = String::new();
    let mut han_count = 0usize;
    for ch in text.chars() {
        if is_han(ch) {
            current.push(ch);
            han_count += 1;
            continue;
        }
        flush_han_span(&mut current, &mut han_count, tokens, seen);
    }
    flush_han_span(&mut current, &mut han_count, tokens, seen);
}

fn flush_han_span(
    current: &mut String,
    han_count: &mut usize,
    tokens: &mut Vec<String>,
    seen: &mut HashSet<String>,
) {
    if *han_count < 2 {
        current.clear();
        *han_count = 0;
        return;
    }

    if !seen.contains(current.as_str()) {
        let owned = current.clone();
        seen.insert(owned.clone());
        tokens.push(owned);
    }
    add_han_bigrams(current, tokens, seen);
    current.clear();
    *han_count = 0;
}

fn build_search_text(normalized_semantic: &str, semantic_tokens: &[String]) -> Option<String> {
    let semantic = normalized_semantic.trim();
    // Primary Jieba tokens precede supplemental spans/bigrams. Keep complete
    // tokens, with an independent budget so a long semantic prefix cannot
    // erase the segmented Chinese words.
    let mut token_block = String::new();
    let mut used = 0;
    for token in semantic_tokens {
        let cost = token.chars().count() + usize::from(!token_block.is_empty());
        if used + cost > MAX_SEARCH_TOKEN_CHARS {
            continue;
        }
        if !token_block.is_empty() {
            token_block.push(' ');
        }
        token_block.push_str(token);
        used += cost;
    }
    let combined = match (semantic.is_empty(), token_block.is_empty()) {
        (true, true) => String::new(),
        (false, true) => semantic.to_string(),
        (true, false) => token_block,
        (false, false) => format!("{semantic}\n{token_block}"),
    };
    (!combined.is_empty()).then_some(combined)
}

fn join_tokens(tokens: BTreeSet<String>) -> Option<String> {
    if tokens.is_empty() {
        return None;
    }
    let total_len: usize = tokens.iter().map(String::len).sum::<usize>() + tokens.len() - 1;
    let mut joined = String::with_capacity(total_len);
    for token in tokens {
        if !joined.is_empty() {
            joined.push(' ');
        }
        joined.push_str(&token);
    }
    (!joined.trim().is_empty()).then_some(joined)
}

fn domain_tag(domain: &str) -> String {
    let mut tag = String::with_capacity(7 + domain.len());
    tag.push_str("domain_");
    for ch in domain.chars() {
        tag.push(if ch == '.' { '_' } else { ch });
    }
    tag
}

fn command_tag(command: &str) -> String {
    let mut tag = String::with_capacity(8 + command.len());
    let _ = write!(tag, "command_{command}");
    tag
}

/// Zero-allocation Unicode `Script=Han` check, verified across all Unicode
/// scalar values against `regex`'s `\p{Han}`.
#[inline]
fn is_han(ch: char) -> bool {
    matches!(
        ch as u32,
        0x2E80..=0x2E99
            | 0x2E9B..=0x2EF3
            | 0x2F00..=0x2FD5
            | 0x3005
            | 0x3007
            | 0x3021..=0x3029
            | 0x3038..=0x303B
            | 0x3400..=0x4DBF
            | 0x4E00..=0x9FFF
            | 0xF900..=0xFA6D
            | 0xFA70..=0xFAD9
            | 0x16FE2..=0x16FE3
            | 0x16FF0..=0x16FF1
            | 0x20000..=0x2A6DF
            | 0x2A700..=0x2B739
            | 0x2B740..=0x2B81D
            | 0x2B820..=0x2CEA1
            | 0x2CEB0..=0x2EBE0
            | 0x2EBF0..=0x2EE5D
            | 0x2F800..=0x2FA1D
            | 0x30000..=0x3134A
            | 0x31350..=0x323AF
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chat_scope_tokens_are_single_and_cover_signed_extremes() {
        assert_eq!(chat_search_token(i64::MIN), "chatn9223372036854775808");
        assert_eq!(chat_search_token(i64::MAX), "chatp9223372036854775807");
        assert_eq!(chat_search_token(0), "chatp0");
        assert_eq!(
            scope_match_expression(-1, "alpha OR beta"),
            "search_tags : chatn1 AND (alpha OR beta)"
        );
    }

    #[test]
    fn synthetic_records_drop_bot_wrappers_from_semantic_search_text() {
        let provenance = SearchProvenance {
            asks_ai: true,
            ai_command: Some("qc".to_string()),
            is_command: true,
            is_synthetic_record: true,
        };
        let document = normalize_message_document(
            0,
            Some(
                "Ask about chat AI bot: Context from replied message: \"\u{65e7}\u{6d88}\u{606f}\"\n\nQuestion: \u{80a1}\u{7968}\u{600e}\u{4e48}\u{4e86}",
            ),
            Some(
                "Context from replied message: \"\u{65e7}\u{6d88}\u{606f}\"\n\nQuestion: \u{80a1}\u{7968}\u{600e}\u{4e48}\u{4e86}",
            ),
            &provenance,
        );

        let search_text = document.search_text.expect("search text should exist");
        assert!(!search_text.contains("ask about chat"));
        assert!(!search_text.contains("question:"));
        assert!(search_text.contains("\u{80a1}\u{7968}\u{600e}\u{4e48}\u{4e86}"));
    }

    #[test]
    fn normalization_extracts_url_tags_and_ai_provenance() {
        let document = normalize_message_document(
            0,
            Some("/qc look at this https://x.com/example/status/123"),
            None,
            &SearchProvenance::default(),
        );

        assert!(document.provenance.asks_ai);
        assert_eq!(document.provenance.ai_command.as_deref(), Some("qc"));
        let tags = document.search_tags.expect("tags should exist");
        assert!(tags.contains("has_url"));
        assert!(tags.contains("twitter_link"));
        assert!(tags.contains("x_link"));
        assert!(tags.contains("command_qc"));
    }

    #[test]
    fn synthetic_answers_do_not_infer_user_command_provenance() {
        for answer in ["/q is a command", "Ask about chat history", "Ask a friend"] {
            let document = normalize_message_document(
                -123,
                Some(answer),
                None,
                &SearchProvenance {
                    is_synthetic_record: true,
                    ..Default::default()
                },
            );
            assert!(!document.provenance.asks_ai);
            assert!(!document.provenance.is_command);
            assert!(document.provenance.ai_command.is_none());
            assert!(document.provenance.is_synthetic_record);
            let tags = document.search_tags.unwrap();
            assert!(!tags.contains("asks_ai"));
            assert!(!tags.contains("command_q"));
        }
    }

    #[test]
    fn chinese_queries_emit_segmented_tokens() {
        let query =
            normalize_search_query("\u{5173}\u{4e8e}\u{80a1}\u{7968}\u{7684}\u{5185}\u{5bb9}");
        assert!(query.phrase_eligible);
        assert!(query
            .semantic_tokens
            .iter()
            .any(|token| token.contains("\u{80a1}\u{7968}")));
    }

    #[test]
    fn query_aliases_expand_x_and_twitter_links() {
        let query = normalize_search_query("who posted the most twitter/x links");
        assert!(query.tag_tokens.iter().any(|token| token == "twitter_link"));
        assert!(query.tag_tokens.iter().any(|token| token == "x_link"));
        assert!(query.tag_tokens.iter().any(|token| token == "has_url"));
    }

    #[test]
    fn display_cleaning_removes_telegraph_wrappers() {
        let cleaned = clean_text_for_display(
            "Ask AI bot: [Telegraph content extracted from https://telegra.ph/x] I have too much to say. View it here. Model: gemini",
            true,
        );
        assert!(!cleaned.contains("Telegraph content extracted"));
        assert!(!cleaned.contains("View it here"));
        assert!(!cleaned.contains("Model:"));
    }

    #[test]
    fn is_han_matches_unicode_han_script_for_all_scalars() {
        let re = Regex::new(r"\p{Han}").expect("valid Han regex");
        let mut buf = [0u8; 4];
        for cp in 0..=0x10_FFFF_u32 {
            let Some(ch) = char::from_u32(cp) else {
                continue;
            };
            let s = ch.encode_utf8(&mut buf);
            assert_eq!(is_han(ch), re.is_match(s), "is_han mismatch at U+{cp:04X}");
        }
    }
}
