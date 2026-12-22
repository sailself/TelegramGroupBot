use std::fmt::Write as _;

use pulldown_cmark::{Alignment, CodeBlockKind, Event, Tag};
use teloxide::types::InputRichMessage;

use crate::utils::text::push_escaped_html;

use super::{sections, ResponseContent};

const MAX_TEXT_BYTES: usize = 32_768;
const MAX_BLOCKS: usize = 500;
const MAX_DEPTH: usize = 16;
const MAX_COLUMNS: usize = 20;

pub(super) struct RenderedRich {
    pub(super) message: InputRichMessage,
    pub(super) folded: bool,
}

enum FoldRender {
    Ready(InputRichMessage),
    RetryUnfolded,
    Unsupported,
}

#[cfg(test)]
pub(super) fn render(response: &ResponseContent, overflowing: bool) -> Option<RenderedRich> {
    let adaptive_fold = match response.folding {
        super::Folding::Adaptive { max_chars, .. } => response.exceeds_visible_limits(max_chars),
        _ => false,
    };
    render_with_policy(response, overflowing, adaptive_fold)
}

pub(super) fn render_with_policy(
    response: &ResponseContent,
    overflowing: bool,
    adaptive_fold: bool,
) -> Option<RenderedRich> {
    let folds = match response.folding {
        super::Folding::Adaptive { .. } if !adaptive_fold => Vec::new(),
        folding => sections::folds(&response.markdown, folding),
    };
    if folds.is_empty() {
        return render_unfolded(response, overflowing).map(|message| RenderedRich {
            message,
            folded: false,
        });
    }
    match render_with_folds(response, overflowing, folds) {
        FoldRender::Ready(message) => Some(RenderedRich {
            message,
            folded: true,
        }),
        FoldRender::RetryUnfolded => render_unfolded(response, true).map(|message| RenderedRich {
            message,
            folded: false,
        }),
        FoldRender::Unsupported => None,
    }
}

pub(super) fn render_unfolded(
    response: &ResponseContent,
    allow_plain: bool,
) -> Option<InputRichMessage> {
    match render_with_folds(response, allow_plain, Vec::new()) {
        FoldRender::Ready(message) => Some(message),
        FoldRender::RetryUnfolded | FoldRender::Unsupported => None,
    }
}

fn render_with_folds(
    response: &ResponseContent,
    allow_plain: bool,
    folds: Vec<sections::Fold>,
) -> FoldRender {
    let has_folds = !folds.is_empty();
    let initial_capacity = response
        .markdown
        .len()
        .saturating_add(response.markdown.len() / 4)
        .saturating_add(response.notice.as_deref().map_or(0, str::len))
        .saturating_add(response.model_label.as_deref().map_or(0, |l| l.len() + 24))
        .min(MAX_TEXT_BYTES * 2);
    let mut html = String::with_capacity(initial_capacity);
    let mut bytes = 0;
    let mut blocks = 0;
    let mut depth = 0;
    let mut structured = false;
    let mut table = None;
    let mut link_open = false;
    let mut in_quote = false;
    let mut code = None;
    let mut formula_depth = 0;
    let mut folds = folds.into_iter().peekable();
    let mut fold_end = None;
    let mut in_summary = false;
    // Track generated summaries separately so their overhead can fall back
    // to the original rich answer when it alone exceeds a Telegram limit.
    let mut summary_bytes = 0;
    let mut summary_blocks = 0;
    if let Some(notice) = &response.notice {
        bytes += notice.len();
        blocks += 1;
        html.push_str("<p>");
        push_escaped_lines(&mut html, notice);
        html.push_str("</p>");
    }
    for (event, range) in sections::markdown_events(&response.markdown) {
        if formula_depth > 0 {
            match event {
                Event::Start(_) => formula_depth += 1,
                Event::End(_) => formula_depth -= 1,
                _ => {}
            }
            continue;
        }
        // End events carry their parent's range. Wait for the next top-level
        // block so the details wrapper closes after every child tag.
        if depth == 0 && fold_end.is_some_and(|end| range.start >= end) {
            html.push_str("</details>");
            fold_end = None;
        }
        if depth == 0 {
            if let Some(fold) =
                folds.next_if(|fold| fold.heading.is_empty() && fold.heading.start == range.start)
            {
                if fold_end.is_some() || range.start >= fold.end {
                    return FoldRender::RetryUnfolded;
                }
                let summary = "Read more";
                summary_bytes += summary.len();
                summary_blocks += 1;
                structured = true;
                fold_end = Some(fold.end);
                let _ = write!(html, "<details><summary>{summary}</summary>");
            }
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
                    return FoldRender::Unsupported;
                }
                if fold_end.is_some() && depth + 1 > MAX_DEPTH {
                    return FoldRender::RetryUnfolded;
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
                    return FoldRender::Unsupported;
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
                    Tag::Heading(..)
                        if depth == 1 && folds.peek().is_some_and(|fold| fold.heading == range) =>
                    {
                        if fold_end.is_some() {
                            return FoldRender::RetryUnfolded;
                        }
                        let Some(fold) = folds.next() else {
                            return FoldRender::RetryUnfolded;
                        };
                        fold_end = Some(fold.end);
                        in_summary = true;
                        structured = true;
                        "<details><summary>"
                    }
                    Tag::Heading(level, ..) => {
                        structured = true;
                        let _ = write!(html, "<{level}>");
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
                                let _ = write!(html, " class=\"language-{lang}\"");
                            }
                            html.push('>');
                        }
                        continue;
                    }
                    Tag::List(Some(start)) => {
                        structured = true;
                        let _ = write!(html, "<ol start=\"{start}\">");
                        continue;
                    }
                    Tag::List(None) => {
                        structured = true;
                        "<ul>"
                    }
                    Tag::Item => "<li>",
                    Tag::Table(alignments) => {
                        if alignments.len() > MAX_COLUMNS {
                            return FoldRender::Unsupported;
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
                        let Some((alignments, heading, column)) = table.as_mut() else {
                            return FoldRender::Unsupported;
                        };
                        let cell = if *heading { "th" } else { "td" };
                        let align = match alignments.get(*column) {
                            Some(Alignment::Left) => " align=\"left\"",
                            Some(Alignment::Center) => " align=\"center\"",
                            Some(Alignment::Right) => " align=\"right\"",
                            _ => "",
                        };
                        *column += 1;
                        let _ = write!(html, "<{cell}{align}>");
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
                    Tag::Heading(..) if std::mem::take(&mut in_summary) => "</summary>",
                    Tag::Heading(level, ..) => {
                        let _ = write!(html, "</{level}>");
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
                        let Some(is_math) = code.take() else {
                            return FoldRender::Unsupported;
                        };
                        if is_math {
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
                        let Some((_, is_heading, _)) = table.as_ref() else {
                            return FoldRender::Unsupported;
                        };
                        if *is_heading {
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
        if bytes > MAX_TEXT_BYTES || blocks > MAX_BLOCKS {
            return FoldRender::Unsupported;
        }
        if html.len() > MAX_TEXT_BYTES * 2 {
            return if has_folds {
                FoldRender::RetryUnfolded
            } else {
                FoldRender::Unsupported
            };
        }
    }
    if folds.peek().is_some() {
        return FoldRender::RetryUnfolded;
    }
    if fold_end.is_some() {
        html.push_str("</details>");
    }
    if let Some(label) = &response.model_label {
        bytes += 7 + label.len();
        blocks += 1;
        html.push_str("<footer>Model: ");
        push_escaped_lines(&mut html, label);
        html.push_str("</footer>");
    }
    if (!structured && !allow_plain) || bytes == 0 || bytes > MAX_TEXT_BYTES || blocks > MAX_BLOCKS
    {
        return FoldRender::Unsupported;
    }
    if bytes + summary_bytes > MAX_TEXT_BYTES
        || blocks + summary_blocks > MAX_BLOCKS
        || html.len() > MAX_TEXT_BYTES * 2
    {
        return if has_folds {
            FoldRender::RetryUnfolded
        } else {
            FoldRender::Unsupported
        };
    }
    FoldRender::Ready(InputRichMessage::html(html).skip_entity_detection(true))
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
        let request = render(&response, false).unwrap().message;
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
    fn adaptive_folds_keep_intro_notice_and_quick_footer_visible() {
        let body = "内容".repeat(64);
        let answer = format!("摘要\n\n**{body}**\n\n## Sources\n\n{body}");
        let response = ResponseContent::new(format!("{answer}\n\nQuick footer"))
            .with_notice(Some("Notice".into()))
            .with_model("Test")
            .with_qa_delivery(true, answer.len(), 80);
        let unfolded = ResponseContent::new(format!("{answer}\n\nQuick footer"))
            .with_notice(Some("Notice".into()))
            .with_model("Test")
            .with_qa_delivery(true, answer.len(), 500);
        assert!(!render(&unfolded, false).unwrap().folded);
        let expected = format!(
            "<p>Notice</p><p>摘要</p><details><summary>Read more</summary><p><b>{body}</b></p></details>\
             <details><summary>Sources</summary><p>{body}</p></details><p>Quick footer</p><footer>Model: Test</footer>"
        );
        // Adaptive folding is decoupled from overflowing (TELEGRAM_MAX_LENGTH).
        let below_overflow = render(&response, false).unwrap();
        assert!(below_overflow.folded);
        assert_eq!(below_overflow.message.html.unwrap(), expected);
        let rendered = render(&response, true).unwrap();
        assert!(rendered.folded);
        assert_eq!(rendered.message.html.unwrap(), expected);
    }

    #[test]
    fn generated_summary_overhead_retries_unfolded_at_rich_limits() {
        for answer in [
            format!("a\n\n{}", "b".repeat(MAX_TEXT_BYTES - 1)),
            "paragraph\n\n".repeat(MAX_BLOCKS),
        ] {
            let end = answer.len();
            let response = ResponseContent::new(answer).with_qa_delivery(true, end, 80);
            assert!(!sections::folds(&response.markdown, response.folding).is_empty());
            let rendered = render(&response, false).unwrap();
            assert!(!rendered.folded);
            assert_eq!(
                rendered.message.html,
                render_unfolded(&response, true).unwrap().html
            );
        }
    }

    #[test]
    fn factcheck_keeps_verdict_and_summary_above_folded_evidence() {
        let answer = ResponseContent::new(
            "# 核查结论：部分属实，但具有误导性\n\n\
             两项说法可以分别验证。\n\n\
             ## 一、逐项核查\n\n\
             | 说法 | 结论 |\n|---|---|\n| 图片给出了统计数据 | 部分属实 |\n\n\
             ## 二、图片中的数据准确吗？\n\n\
             ### 数据来源\n\n\
             | 证据 | 值 |\n|---|---:|\n| [原始报告](https://example.com/report) | $x^2$ |\n\n\
             ## 三、**上下文** & [参考资料](https://example.com/source) <i>\n\n\
             - 第一项证据\n- 第二项证据\n",
        )
        .with_notice(Some("补充 <&".into()))
        .with_model("模型 <&")
        .with_factcheck_folding();
        let rendered = render(&answer, false).unwrap();
        assert!(rendered.folded);
        let html = rendered.message.html.unwrap();
        let (visible, details) = html.split_once("<details>").unwrap();
        assert!(
            visible.starts_with("<p>补充 &lt;&amp;</p><h1>核查结论：部分属实，但具有误导性</h1>")
        );
        assert!(visible.contains("<p>两项说法可以分别验证。</p><h2>一、逐项核查</h2>"));
        assert!(visible.contains("<table bordered>"));
        assert!(details.starts_with("<summary>二、图片中的数据准确吗？</summary><h3>数据来源</h3>"));
        assert!(details.contains("<a href=\"https://example.com/report\">原始报告</a>"));
        assert!(details.contains("<tg-math>x^2</tg-math>"));
        assert!(details.contains(concat!(
            "</table></details><details><summary>三、<b>上下文</b> &amp; ",
            "<a href=\"https://example.com/source\">参考资料</a> &lt;i&gt;</summary>",
        )));
        assert!(details.ends_with("</li></ul></details><footer>Model: 模型 &lt;&amp;</footer>"));
    }

    #[test]
    fn digest_keeps_preface_and_followup_outside_the_detailed_sections() {
        let preface = "### 主要话题\n\n- 发布进度 [↗](https://t.me/example/42)\n\n\
                       ### 已做决定\n\n- 分阶段发布\n\n\
                       ### 待解问题\n\n- 下次更新的时间\n\n";
        let details = "## 一、群聊主要内容汇总\n\n\
                       ### 发布状态\n\n\
                       ```text\n## 代码中的标题标记\n```\n\n\
                       ## 二、后续安排\n\n\
                       $$x^2$$\n\n";
        let answer = ResponseContent::new(format!("{preface}{details}点击按钮查看来源。"))
            .with_digest_folding(preface.len()..preface.len() + details.len());
        let rendered = render(&answer, false).unwrap();
        assert!(rendered.folded);
        let html = rendered.message.html.unwrap();
        let (visible, details) = html.split_once("<details>").unwrap();
        assert!(visible.contains("<h3>主要话题</h3>"));
        assert!(visible.contains("<a href=\"https://t.me/example/42\">↗</a>"));
        assert!(visible.contains("<h3>已做决定</h3>"));
        assert!(visible.contains("<h3>待解问题</h3>"));
        assert!(details.starts_with("<summary>一、群聊主要内容汇总</summary><h3>发布状态</h3>"));
        assert!(details.contains("## 代码中的标题标记\n</code></pre></details>"));
        assert!(details.ends_with(
            "<details><summary>二、后续安排</summary><tg-math-block>x^2</tg-math-block></details><p>点击按钮查看来源。</p>"
        ));
    }

    #[test]
    fn folding_at_the_depth_limit_keeps_unfolded_rich_blocks() {
        let preface = "### 主要话题\n\n- 发布进度\n\n";
        let mut markdown = format!("{preface}## 详细内容\n\n");
        for level in 0..MAX_DEPTH / 2 {
            writeln!(markdown, "{}- Level {}", "  ".repeat(level), level + 1).unwrap();
        }
        let end = markdown.len();
        let answer = ResponseContent::new(markdown).with_digest_folding(preface.len()..end);
        let rendered = render(&answer, false).unwrap();
        assert!(!rendered.folded);
        let html = rendered.message.html.unwrap();
        assert_eq!(html, render_unfolded(&answer, false).unwrap().html.unwrap());
        assert!(html.contains("<h2>详细内容</h2>"));
        assert_eq!(html.matches("<ul>").count(), 1 + MAX_DEPTH / 2);
    }

    #[test]
    fn fold_independent_failure_returns_unsupported_without_retrying() {
        let preface = "### 主要话题\n\n- 发布进度\n\n";
        let body = "## 详细内容\n\n> - nested list item";
        let answer = ResponseContent::new(format!("{preface}{body}"))
            .with_digest_folding(preface.len()..preface.len() + body.len());
        let folds = sections::folds(&answer.markdown, answer.folding);
        assert!(!folds.is_empty());
        assert!(matches!(
            render_with_folds(&answer, false, folds),
            FoldRender::Unsupported
        ));
        assert!(render(&answer, false).is_none());
    }

    #[test]
    fn display_math_keeps_enclosing_list_end_and_following_paragraph() {
        let answer = ResponseContent::new("- First paragraph\n\n  $$x^2$$\n\nOutside");
        let html = render(&answer, false).unwrap().message.html.unwrap();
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
        let html = render(&answer, false).unwrap().message.html.unwrap();
        assert_eq!(html.matches("<tg-math>").count(), 1, "{html}");
        assert!(html.contains("<tg-math>x^2</tg-math>"));
        assert!(html.contains("$ordinary prose$"));
        assert!(html.contains("$5 and $10"));
        assert!(html.contains("$HOME/$USER"));
        assert!(html.contains("<code>$y^2$</code>"));
        assert!(render(&ResponseContent::new("Check $HOME/$USER"), false).is_none());
    }
}
