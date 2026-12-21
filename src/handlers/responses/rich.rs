use std::fmt::Write as _;

use pulldown_cmark::{Alignment, CodeBlockKind, Event, Options, Parser, Tag};
use teloxide::types::InputRichMessage;

use crate::utils::text::push_escaped_html;

use super::ResponseContent;

const MAX_TEXT_BYTES: usize = 32_768;
const MAX_BLOCKS: usize = 500;
const MAX_DEPTH: usize = 16;
const MAX_COLUMNS: usize = 20;

pub(super) fn render(response: &ResponseContent, overflowing: bool) -> Option<InputRichMessage> {
    let mut html = String::new();
    let mut bytes = 0;
    let mut blocks = 0;
    let mut depth = 0;
    let mut structured = overflowing;
    let mut table = None;
    let mut link_open = false;
    let mut in_quote = false;
    let mut code = None;
    let mut formula_depth = 0;
    if let Some(notice) = &response.notice {
        bytes += notice.len();
        blocks += 1;
        html.push_str("<p>");
        push_escaped_lines(&mut html, notice);
        html.push_str("</p>");
    }
    let options =
        Options::ENABLE_TABLES | Options::ENABLE_STRIKETHROUGH | Options::ENABLE_TASKLISTS;
    for (event, range) in Parser::new_ext(&response.markdown, options).into_offset_iter() {
        if formula_depth > 0 {
            match event {
                Event::Start(_) => formula_depth += 1,
                Event::End(_) => formula_depth -= 1,
                _ => {}
            }
            continue;
        }
        match event {
            Event::Start(tag) => {
                depth += 1;
                blocks += usize::from(matches!(
                    tag,
                    Tag::Paragraph
                        | Tag::BlockQuote
                        | Tag::List(_)
                        | Tag::Item
                        | Tag::Table(_)
                        | Tag::TableHead
                        | Tag::TableRow
                        | Tag::CodeBlock(_)
                        | Tag::Heading(..)
                ));
                if depth > MAX_DEPTH || blocks > MAX_BLOCKS {
                    return None;
                }
                if in_quote
                    && matches!(
                        tag,
                        Tag::BlockQuote
                            | Tag::List(_)
                            | Tag::Table(_)
                            | Tag::Heading(..)
                            | Tag::CodeBlock(_)
                    )
                {
                    // A RichBlockBlockQuotation accepts inline text only.
                    return None;
                }
                let opening = match tag {
                    Tag::Paragraph if in_quote => "",
                    Tag::Paragraph => {
                        if let Some(formula) = display_formula(&response.markdown[range.clone()]) {
                            structured = true;
                            bytes += formula.len();
                            html.push_str("<tg-math-block>");
                            push_escaped_html(&mut html, formula);
                            html.push_str("</tg-math-block>");
                            formula_depth = 1;
                            depth -= 1;
                            continue;
                        }
                        "<p>"
                    }
                    Tag::Heading(level, ..) => {
                        structured = true;
                        write!(html, "<{level}>").ok()?;
                        continue;
                    }
                    Tag::BlockQuote => {
                        structured = true;
                        in_quote = true;
                        "<blockquote expandable>"
                    }
                    Tag::CodeBlock(kind) => {
                        structured = true;
                        let lang = match &kind {
                            CodeBlockKind::Fenced(info) => info.split_whitespace().next(),
                            CodeBlockKind::Indented => None,
                        };
                        let math = lang == Some("math");
                        code = Some(math);
                        if math {
                            html.push_str("<tg-math-block>");
                        } else {
                            html.push_str("<pre><code");
                            if let Some(lang) = lang.filter(|lang| {
                                lang.len() <= 32
                                    && lang
                                        .bytes()
                                        .all(|c| c.is_ascii_alphanumeric() || b"+-#_".contains(&c))
                            }) {
                                write!(html, " class=\"language-{lang}\"").ok()?;
                            }
                            html.push('>');
                        }
                        continue;
                    }
                    Tag::List(Some(start)) => {
                        structured = true;
                        write!(html, "<ol start=\"{start}\">").ok()?;
                        continue;
                    }
                    Tag::List(None) => {
                        structured = true;
                        "<ul>"
                    }
                    Tag::Item => "<li>",
                    Tag::Table(alignments) => {
                        if alignments.len() > MAX_COLUMNS {
                            return None;
                        }
                        structured = true;
                        table = Some((alignments, false, 0usize));
                        "<table bordered>"
                    }
                    Tag::TableHead | Tag::TableRow => {
                        if let Some((_, heading, column)) = &mut table {
                            *heading = matches!(tag, Tag::TableHead);
                            *column = 0;
                        }
                        "<tr>"
                    }
                    Tag::TableCell => {
                        let (alignments, heading, column) = table.as_mut()?;
                        let cell = if *heading { "th" } else { "td" };
                        let align = match alignments.get(*column) {
                            Some(Alignment::Left) => " align=\"left\"",
                            Some(Alignment::Center) => " align=\"center\"",
                            Some(Alignment::Right) => " align=\"right\"",
                            _ => "",
                        };
                        *column += 1;
                        write!(html, "<{cell}{align}>").ok()?;
                        continue;
                    }
                    Tag::Emphasis => "<i>",
                    Tag::Strong => "<b>",
                    Tag::Strikethrough => "<s>",
                    Tag::Link(_, url, _) => {
                        if let Some(normalized) = safe_link(&url) {
                            link_open = true;
                            html.push_str("<a href=\"");
                            push_escaped_html(&mut html, &normalized);
                            html.push_str("\">");
                        } else {
                            link_open = false;
                        }
                        continue;
                    }
                    Tag::Image(..) | Tag::FootnoteDefinition(_) => continue,
                };
                html.push_str(opening);
            }
            Event::End(tag) => {
                depth -= 1;
                let closing = match tag {
                    Tag::Paragraph if in_quote => "<br><br>",
                    Tag::Paragraph => "</p>",
                    Tag::Heading(level, ..) => {
                        write!(html, "</{level}>").ok()?;
                        continue;
                    }
                    Tag::BlockQuote => {
                        in_quote = false;
                        if html.ends_with("<br><br>") {
                            html.truncate(html.len() - "<br><br>".len());
                        }
                        "</blockquote>"
                    }
                    Tag::CodeBlock(_) => {
                        if code.take()? {
                            "</tg-math-block>"
                        } else {
                            "</code></pre>"
                        }
                    }
                    Tag::List(Some(_)) => "</ol>",
                    Tag::List(None) => "</ul>",
                    Tag::Item => "</li>",
                    Tag::Table(_) => {
                        table = None;
                        "</table>"
                    }
                    Tag::TableHead | Tag::TableRow => "</tr>",
                    Tag::TableCell => {
                        if table.as_ref()?.1 {
                            "</th>"
                        } else {
                            "</td>"
                        }
                    }
                    Tag::Emphasis => "</i>",
                    Tag::Strong => "</b>",
                    Tag::Strikethrough => "</s>",
                    Tag::Link(..) if std::mem::take(&mut link_open) => "</a>",
                    Tag::Link(..) | Tag::Image(..) | Tag::FootnoteDefinition(_) => "",
                };
                html.push_str(closing);
            }
            Event::Text(text) => {
                bytes += text.len();
                if code.is_none() && !link_open {
                    if response.markdown[range.clone()] == *text {
                        structured |= push_inline_math(&mut html, &response.markdown, range);
                    } else {
                        // CommonMark consumed escapes or decoded character references.
                        push_text_with_links(&mut html, &text);
                    }
                } else {
                    push_escaped_html(&mut html, &text);
                }
            }
            Event::Html(text) => {
                bytes += text.len();
                push_escaped_html(&mut html, &text);
            }
            Event::Code(text) => {
                bytes += text.len();
                html.push_str("<code>");
                push_escaped_html(&mut html, &text);
                html.push_str("</code>");
            }
            Event::SoftBreak | Event::HardBreak => {
                bytes += 1;
                html.push_str("<br>");
            }
            Event::Rule if in_quote => html.push_str("———<br>"),
            Event::Rule => {
                structured = true;
                blocks += 1;
                html.push_str("<hr>");
            }
            Event::TaskListMarker(checked) => {
                html.push_str(if checked {
                    "<input type=\"checkbox\" checked>"
                } else {
                    "<input type=\"checkbox\">"
                });
            }
            Event::FootnoteReference(name) => {
                bytes += name.len() + 2;
                html.push('[');
                push_escaped_html(&mut html, &name);
                html.push(']');
            }
        }
        if depth > MAX_DEPTH
            || bytes > MAX_TEXT_BYTES
            || blocks > MAX_BLOCKS
            || html.len() > MAX_TEXT_BYTES * 2
        {
            return None;
        }
    }
    if let Some(label) = &response.model_label {
        bytes += 7 + label.len();
        blocks += 1;
        html.push_str("<footer>Model: ");
        push_escaped_lines(&mut html, label);
        html.push_str("</footer>");
    }
    (structured
        && bytes > 0
        && bytes <= MAX_TEXT_BYTES
        && blocks <= MAX_BLOCKS
        && html.len() <= MAX_TEXT_BYTES * 2)
        .then(|| InputRichMessage::html(html).skip_entity_detection(true))
}

fn push_escaped_lines(html: &mut String, text: &str) {
    for (index, line) in text.split('\n').enumerate() {
        if index > 0 {
            html.push_str("<br>");
        }
        push_escaped_html(html, line);
    }
}

fn safe_link(value: &str) -> Option<String> {
    let url = url::Url::parse(value).ok()?;
    let valid = match url.scheme() {
        "http" | "https" => url.has_host() && url.username().is_empty() && url.password().is_none(),
        "mailto" => !url.path().is_empty(),
        "tg" if url.host_str() == Some("openmessage") => {
            let parameters = url.query_pairs().collect::<Vec<_>>();
            url.username().is_empty()
                && url.password().is_none()
                && url.port().is_none()
                && matches!(url.path(), "" | "/")
                && parameters.len() == 2
                && ["user_id", "message_id"].iter().all(|key| {
                    parameters.iter().any(|(name, value)| {
                        *name == *key && value.parse::<u64>().is_ok_and(|id| id > 0)
                    })
                })
                && url.fragment().is_none()
        }
        _ => false,
    };
    valid.then(|| url.to_string())
}

fn display_formula(markdown: &str) -> Option<&str> {
    let trimmed = markdown.trim();
    let formula = trimmed.strip_prefix("$$")?.strip_suffix("$$")?.trim();
    (!formula.is_empty() && !formula.contains("$$")).then_some(formula)
}

fn push_inline_math(html: &mut String, source: &str, range: std::ops::Range<usize>) -> bool {
    static MATH: std::sync::LazyLock<regex::Regex> = std::sync::LazyLock::new(|| {
        regex::Regex::new(r"\$([^\s$](?:[^$\r\n]*[^\s$])?)\$").expect("inline math regex")
    });
    let text = &source[range.clone()];
    let mut last = 0;
    for matched in MATH.captures_iter(text) {
        let full = matched.get(0).expect("whole match");
        let open = range.start + full.start();
        let close = range.start + full.end() - 1;
        if escaped_at(source, open)
            || escaped_at(source, close)
            || source[..open].ends_with('$')
            || source[close + 1..].starts_with(|ch: char| ch == '$' || ch.is_ascii_digit())
            || !looks_like_math(&matched[1])
        {
            continue;
        }
        push_text_with_links(html, &text[last..full.start()]);
        html.push_str("<tg-math>");
        push_escaped_html(html, &matched[1]);
        html.push_str("</tg-math>");
        last = full.end();
    }
    push_text_with_links(html, &text[last..]);
    last != 0
}

fn escaped_at(text: &str, offset: usize) -> bool {
    text.as_bytes()[..offset]
        .iter()
        .rev()
        .take_while(|&&byte| byte == b'\\')
        .count()
        % 2
        != 0
}

fn looks_like_math(text: &str) -> bool {
    let trimmed = text.trim();
    let mut chars = trimmed.chars();
    let single_alpha = chars
        .next()
        .is_some_and(|first| first.is_alphabetic() && chars.next().is_none());
    let has_infix_slash = trimmed.match_indices('/').any(|(index, _)| {
        let before = trimmed[..index].chars().next_back();
        let after = trimmed[index + 1..].chars().next();
        before.is_some_and(|ch| !ch.is_whitespace()) && after.is_some_and(|ch| !ch.is_whitespace())
    });
    single_alpha
        || has_infix_slash
        || trimmed.contains([
            '=', '^', '_', '+', '*', '<', '>', '×', '÷', '±', '√', '∑', '∫', '≤', '≥', '≠',
        ])
        || trimmed
            .as_bytes()
            .windows(2)
            .any(|pair| pair[0] == b'\\' && pair[1].is_ascii_alphabetic())
        || trimmed.chars().any(|ch| ch.is_numeric())
            && (trimmed.contains('-') || trimmed.contains('−'))
            && !trimmed.chars().any(char::is_whitespace)
}

fn push_text_with_links(html: &mut String, text: &str) {
    static URL: std::sync::LazyLock<regex::Regex> = std::sync::LazyLock::new(|| {
        regex::Regex::new(r#"(?i)https?://[^\s<>"']+"#).expect("bare URL regex")
    });
    let mut last = 0;
    for matched in URL.find_iter(text) {
        let raw_url = matched
            .as_str()
            .trim_end_matches(['.', ',', ':', ';', '!', '?', ')', ']']);
        let Some(normalized) = safe_link(raw_url) else {
            continue;
        };
        push_escaped_html(html, &text[last..matched.start()]);
        html.push_str("<a href=\"");
        push_escaped_html(html, &normalized);
        html.push_str("\">");
        push_escaped_html(html, raw_url);
        html.push_str("</a>");
        last = matched.start() + raw_url.len();
    }
    push_escaped_html(html, &text[last..]);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn structured_html_escapes_model_text_and_preserves_native_blocks() {
        let response = ResponseContent::new(
            "# Overview\n\n| Source | Value |\n|---|---:|\n| [source](https://example.com) | $x^2$ |\n\n> Quoted\n\n$$\nE = mc^2\n$$\n\n```rust\nlet x = \"<&>\";\n```\n\n<script>bad</script>\n\n![alt](https://example.com/img)\n\n[bad](javascript:foo)\n\nSee https://example.com/bare.",
        )
        .with_model("model_*<&")
        .with_notice(Some("Notice <&".into()));
        let request = render(&response, false).unwrap();
        let html = request.html.unwrap();
        for text in [
            "<h1>Overview</h1>",
            "<table bordered>",
            "<td align=\"right\"><tg-math>x^2</tg-math>",
            "<blockquote expandable>Quoted</blockquote>",
            "<tg-math-block>E = mc^2</tg-math-block>",
            "language-rust",
            "href=\"https://example.com/\"",
            "href=\"https://example.com/bare\"",
            "&lt;script&gt;",
            "Notice &lt;&amp;",
            "Model: model_*&lt;&amp;",
            "alt",
        ] {
            assert!(html.contains(text), "{text} missing from {html}");
        }
        assert!(!html.contains("javascript:"));
        assert!(!html.contains("<img"));
        assert!(request.skip_entity_detection.unwrap());
    }

    #[test]
    fn long_answers_fit_or_fall_back_as_a_whole() {
        assert!(render(&ResponseContent::new("a".repeat(8_000)), true).is_some());
        assert!(render(&ResponseContent::new("好".repeat(12_000)), true).is_none());
        assert!(render(&ResponseContent::new("# block\n\n".repeat(501)), true).is_none());
        assert!(render(&ResponseContent::new("plain short text"), false).is_none());
    }

    #[test]
    fn display_math_keeps_enclosing_list_end_and_following_paragraph() {
        let answer = ResponseContent::new("- First paragraph\n\n  $$x^2$$\n\nOutside");
        let html = render(&answer, false).unwrap().html.unwrap();
        assert!(
            html.contains("<tg-math-block>x^2</tg-math-block></li></ul><p>Outside</p>"),
            "{html}"
        );
    }

    #[test]
    fn inline_math_respects_escaped_dollars_and_ordinary_prose() {
        let answer = ResponseContent::new(
            r"# Test

\$x^2$ and $ordinary prose$ at $5 and $10 and $HOME/$USER.

$x^2$ and `$y^2$`.",
        );
        let html = render(&answer, false).unwrap().html.unwrap();
        assert_eq!(html.matches("<tg-math>").count(), 1, "{html}");
        assert!(html.contains("<tg-math>x^2</tg-math>"));
        assert!(html.contains("$ordinary prose$"));
        assert!(html.contains("$5 and $10"));
        assert!(html.contains("$HOME/$USER"));
        assert!(html.contains("<code>$y^2$</code>"));
        assert!(render(&ResponseContent::new("Check $HOME/$USER"), false).is_none());
    }
}
