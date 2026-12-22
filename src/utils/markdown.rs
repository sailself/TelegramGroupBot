//! Render a constrained subset of Markdown (LLM output, static prompt text)
//! into the HTML markup Telegram's `ParseMode::Html` accepts. Only
//! `b i u s code pre a blockquote tg-spoiler` are supported tags; this
//! renderer never emits anything else, and every text node/attribute value
//! goes through `crate::utils::text::escape_html` so raw HTML in the input
//! can never reach Telegram unescaped.

use std::fmt::Write as _;

use pulldown_cmark::{CodeBlockKind, Event, Options, Parser, Tag};

use crate::utils::text::push_escaped_html;

/// Accumulates the rows of a Markdown table while it is being walked so it
/// can be rendered as a `|`-aligned grid inside a single `<pre>` block.
#[derive(Default)]
struct TableAccumulator {
    rows: Vec<Vec<String>>,
    current_row: Vec<String>,
}

/// Walks the `pulldown_cmark` event stream once and builds the Telegram-safe
/// HTML string. `buffer_stack` holds the in-progress text for whichever link,
/// image or table cell is currently open (nesting is rare but handled), so
/// every text-producing event can write through the same `sink()` regardless
/// of context.
struct Renderer {
    out: String,
    list_stack: Vec<Option<u64>>,
    buffer_stack: Vec<String>,
    table: Option<TableAccumulator>,
    /// True from `Tag::Table`'s start to its end. Telegram's `<pre>` (which
    /// a table renders inside) cannot itself contain nested entities, so
    /// while this is set every inline construct degrades to plain escaped
    /// text instead of emitting `<b>`/`<i>`/`<s>`/`<code>`/`<a>`.
    in_table: bool,
}

impl Renderer {
    fn new(capacity: usize) -> Self {
        Self {
            out: String::with_capacity(capacity),
            list_stack: Vec::new(),
            buffer_stack: Vec::new(),
            table: None,
            in_table: false,
        }
    }

    /// The string currently being written to: the innermost open link/image
    /// alt-text/table-cell buffer, or the top-level output.
    fn sink(&mut self) -> &mut String {
        match self.buffer_stack.last_mut() {
            Some(buffer) => buffer,
            None => &mut self.out,
        }
    }

    /// Break onto a fresh line unless we already are on one, so block-level
    /// markers (list bullets, nested lists) never glue onto prior text.
    fn ensure_newline(&mut self) {
        let sink = self.sink();
        if !sink.is_empty() && !sink.ends_with('\n') {
            sink.push('\n');
        }
    }

    fn push_text(&mut self, text: &str) {
        push_escaped_html(self.sink(), text);
    }

    fn push_raw(&mut self, text: &str) {
        self.sink().push_str(text);
    }

    fn handle(&mut self, event: Event) {
        match event {
            Event::Start(tag) => self.start_tag(tag),
            Event::End(tag) => self.end_tag(tag),
            Event::Text(text) => self.push_text(&text),
            // Raw inline/block HTML is never trusted: escape it like any
            // other text node instead of passing it through.
            Event::Html(text) => self.push_text(&text),
            Event::Code(text) => {
                if self.in_table {
                    self.push_text(&text);
                } else {
                    let sink = self.sink();
                    sink.push_str("<code>");
                    push_escaped_html(sink, &text);
                    sink.push_str("</code>");
                }
            }
            Event::SoftBreak | Event::HardBreak => self.push_raw("\n"),
            Event::Rule => {
                self.ensure_newline();
                self.push_raw("———\n\n");
            }
            Event::TaskListMarker(checked) => {
                self.push_raw(if checked { "[x] " } else { "[ ] " });
            }
            Event::FootnoteReference(_) => {}
        }
    }

    fn start_tag(&mut self, tag: Tag) {
        match tag {
            Tag::Paragraph => {}
            Tag::Heading(..) => self.push_raw("<b>"),
            Tag::BlockQuote => self.push_raw("<blockquote>"),
            Tag::CodeBlock(kind) => push_code_block_open_tag(self.sink(), &kind),
            Tag::List(start) => {
                self.ensure_newline();
                self.list_stack.push(start);
            }
            Tag::Item => {
                self.ensure_newline();
                let depth = self.list_stack.len().saturating_sub(1);
                let next_number = match self.list_stack.last_mut() {
                    Some(Some(number)) => {
                        let current = *number;
                        *number += 1;
                        Some(current)
                    }
                    _ => None,
                };
                let sink = self.sink();
                for _ in 0..depth {
                    sink.push_str("  ");
                }
                match next_number {
                    Some(number) => {
                        let _ = write!(sink, "{number}. ");
                    }
                    None => sink.push_str("• "),
                }
            }
            Tag::Emphasis => {
                if !self.in_table {
                    self.push_raw("<i>");
                }
            }
            Tag::Strong => {
                if !self.in_table {
                    self.push_raw("<b>");
                }
            }
            Tag::Strikethrough => {
                if !self.in_table {
                    self.push_raw("<s>");
                }
            }
            Tag::Link(..) | Tag::Image(..) | Tag::TableCell => {
                self.buffer_stack.push(String::new());
            }
            Tag::Table(_) => {
                self.table = Some(TableAccumulator::default());
                self.in_table = true;
            }
            Tag::TableHead | Tag::TableRow => {}
            _ => {}
        }
    }

    fn end_tag(&mut self, tag: Tag) {
        match tag {
            Tag::Paragraph => self.push_raw("\n\n"),
            Tag::Heading(..) => self.push_raw("</b>\n"),
            Tag::BlockQuote => self.push_raw("</blockquote>\n\n"),
            Tag::CodeBlock(_) => self.push_raw("</code></pre>\n\n"),
            Tag::List(_) => {
                self.list_stack.pop();
                self.ensure_newline();
                if self.list_stack.is_empty() {
                    self.push_raw("\n");
                }
            }
            Tag::Item => self.ensure_newline(),
            Tag::Emphasis => {
                if !self.in_table {
                    self.push_raw("</i>");
                }
            }
            Tag::Strong => {
                if !self.in_table {
                    self.push_raw("</b>");
                }
            }
            Tag::Strikethrough => {
                if !self.in_table {
                    self.push_raw("</s>");
                }
            }
            Tag::Link(_, url, _) => {
                let text = self.buffer_stack.pop().unwrap_or_default();
                let in_table = self.in_table;
                let sink = self.sink();
                if in_table {
                    // <pre> cannot contain a nested <a>, so every link
                    // (regardless of scheme) flattens to plain text here.
                    sink.push_str(&text);
                    // Only compare raw unescaped text == escaped url cleanly when needed:
                    let url_start = sink.len();
                    push_escaped_html(sink, &url);
                    if text == sink[url_start..] {
                        sink.truncate(url_start);
                    } else {
                        let escaped_len = sink.len() - url_start;
                        let mut escaped_url = sink.split_off(url_start);
                        debug_assert_eq!(escaped_url.len(), escaped_len);
                        sink.push_str(" (");
                        sink.push_str(&escaped_url);
                        sink.push(')');
                        escaped_url.clear();
                    }
                } else if allowed_link_scheme(&url) {
                    sink.push_str("<a href=\"");
                    push_escaped_html(sink, &url);
                    sink.push_str("\">");
                    sink.push_str(&text);
                    sink.push_str("</a>");
                } else {
                    sink.push_str(&text);
                    sink.push_str(" (");
                    push_escaped_html(sink, &url);
                    sink.push(')');
                }
            }
            Tag::Image(..) => {
                let alt = self.buffer_stack.pop().unwrap_or_default();
                self.push_raw(&alt);
            }
            Tag::Table(_) => {
                if let Some(table) = self.table.take() {
                    let sink = self.sink();
                    sink.push_str("<pre>");
                    write_table(&table.rows, sink);
                    sink.push_str("</pre>\n\n");
                }
                self.in_table = false;
            }
            Tag::TableHead | Tag::TableRow => {
                if let Some(table) = self.table.as_mut() {
                    let row = std::mem::take(&mut table.current_row);
                    table.rows.push(row);
                }
            }
            Tag::TableCell => {
                let cell = self.buffer_stack.pop().unwrap_or_default();
                if let Some(table) = self.table.as_mut() {
                    table.current_row.push(cell);
                }
            }
            _ => {}
        }
    }
}

/// The opening `<pre><code>` tag for a code block, with a `language-*` class
/// only when the fence declares one (indented code blocks never do).
fn push_code_block_open_tag(dst: &mut String, kind: &CodeBlockKind) {
    let lang = match kind {
        CodeBlockKind::Fenced(info) => info.split_whitespace().next().unwrap_or(""),
        CodeBlockKind::Indented => "",
    };
    if lang.is_empty() {
        dst.push_str("<pre><code>");
    } else {
        dst.push_str("<pre><code class=\"language-");
        push_escaped_html(dst, lang);
        dst.push_str("\">");
    }
}

/// Telegram only lets `<a href>` point at a handful of schemes; anything else
/// (e.g. `javascript:`) is flattened to plain text by the caller.
fn allowed_link_scheme(url: &str) -> bool {
    match url.find(':') {
        Some(idx) => {
            let scheme = &url[..idx];
            scheme.eq_ignore_ascii_case("http")
                || scheme.eq_ignore_ascii_case("https")
                || scheme.eq_ignore_ascii_case("tg")
        }
        None => false,
    }
}

fn trim_in_place(mut s: String) -> String {
    let trimmed_end = s.trim_end().len();
    s.truncate(trimmed_end);
    let leading = s.len() - s.trim_start().len();
    if leading > 0 {
        s.drain(..leading);
    }
    s
}

fn for_each_plain_text_piece(
    input: &str,
    include_link_destinations: bool,
    mut visit: impl FnMut(&str) -> std::ops::ControlFlow<()>,
) {
    for event in Parser::new_ext(
        input,
        Options::ENABLE_TABLES | Options::ENABLE_STRIKETHROUGH,
    ) {
        let flow = match event {
            Event::Text(text) | Event::Code(text) | Event::Html(text) => visit(&text),
            Event::SoftBreak | Event::HardBreak => visit("\n"),
            Event::Start(Tag::Item) => visit("• "),
            Event::End(Tag::Link(_, url, _)) if include_link_destinations => visit(" (")
                .is_continue()
                .then(|| visit(&url))
                .filter(std::ops::ControlFlow::is_continue)
                .map_or(std::ops::ControlFlow::Break(()), |_| visit(")")),
            Event::End(
                Tag::Paragraph
                | Tag::Heading(..)
                | Tag::CodeBlock(_)
                | Tag::BlockQuote
                | Tag::List(_)
                | Tag::Table(_),
            ) => visit("\n\n"),
            Event::End(Tag::Item | Tag::TableHead | Tag::TableRow) => visit("\n"),
            Event::End(Tag::TableCell) => visit(" | "),
            Event::Rule => visit("\n———\n"),
            Event::TaskListMarker(checked) => visit(if checked { "[x] " } else { "[ ] " }),
            _ => std::ops::ControlFlow::Continue(()),
        };
        if flow.is_break() {
            break;
        }
    }
}

/// Plain text for fallback; omit destinations when measuring visible text.
pub fn markdown_to_plain_text(input: &str, include_link_destinations: bool) -> String {
    let mut out = String::with_capacity(input.len());
    for_each_plain_text_piece(input, include_link_destinations, |piece| {
        out.push_str(piece);
        std::ops::ControlFlow::Continue(())
    });
    trim_in_place(out)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PlainTextMetrics {
    pub chars: usize,
    pub lines: usize,
}

#[derive(Default)]
struct TrimmedPlainTextCounter {
    chars: usize,
    lines: usize,
    pending_chars: usize,
    pending_newlines: usize,
}

impl TrimmedPlainTextCounter {
    fn push(
        &mut self,
        piece: &str,
        max_chars: usize,
        max_lines: usize,
    ) -> std::ops::ControlFlow<()> {
        for ch in piece.chars() {
            if ch.is_whitespace() {
                if self.lines == 0 {
                    continue;
                }
                self.pending_chars += 1;
                if ch == '\n' {
                    self.pending_newlines += 1;
                }
            } else {
                if self.lines == 0 {
                    self.chars = 1;
                    self.lines = 1;
                } else {
                    self.chars += self.pending_chars + 1;
                    self.lines += self.pending_newlines;
                    self.pending_chars = 0;
                    self.pending_newlines = 0;
                }
                if self.chars > max_chars || self.lines > max_lines {
                    return std::ops::ControlFlow::Break(());
                }
            }
        }
        std::ops::ControlFlow::Continue(())
    }
}

/// Count trimmed visible text without building a plain-text copy or including
/// link destinations. Counting stops after either limit is exceeded. The
/// Markdown parser still performs its own first pass and allocates internally.
pub fn markdown_plain_text_metrics(
    input: &str,
    max_chars: usize,
    max_lines: usize,
) -> PlainTextMetrics {
    let mut counter = TrimmedPlainTextCounter::default();
    for_each_plain_text_piece(input, false, |piece| {
        counter.push(piece, max_chars, max_lines)
    });
    PlainTextMetrics {
        chars: counter.chars,
        lines: counter.lines,
    }
}

/// Render a Markdown table as a monospace, `|`-aligned grid meant to sit
/// inside a `<pre>` block (Telegram has no native table markup).
fn write_table(rows: &[Vec<String>], out: &mut String) {
    if rows.is_empty() {
        return;
    }
    let columns = rows.iter().map(Vec::len).max().unwrap_or(0);
    let mut widths = vec![0usize; columns];
    for row in rows {
        for (index, cell) in row.iter().enumerate() {
            widths[index] = widths[index].max(cell.chars().count());
        }
    }

    for (row_index, row) in rows.iter().enumerate() {
        if row_index > 0 {
            out.push('\n');
        }
        out.push_str("| ");
        for (index, width) in widths.iter().enumerate() {
            if index > 0 {
                out.push_str(" | ");
            }
            let cell = row.get(index).map(String::as_str).unwrap_or("");
            let _ = write!(out, "{cell:width$}");
        }
        out.push_str(" |");
        if row_index == 0 {
            out.push_str("\n|-");
            for (index, width) in widths.iter().enumerate() {
                if index > 0 {
                    out.push_str("-|-");
                }
                for _ in 0..*width {
                    out.push('-');
                }
            }
            out.push_str("-|");
        }
    }
}

/// Render `input` (Markdown, as produced by an LLM or a static prompt) into
/// HTML restricted to Telegram's supported tag set. Unsupported constructs
/// degrade gracefully (unsafe link schemes flatten to plain text, images
/// become their alt text) rather than emitting a tag Telegram would reject.
pub fn markdown_to_telegram_html(input: &str) -> String {
    let options = Options::ENABLE_STRIKETHROUGH | Options::ENABLE_TABLES;
    let parser = Parser::new_ext(input, options);
    let mut renderer = Renderer::new(input.len() + input.len() / 8);
    for event in parser {
        renderer.handle(event);
    }
    trim_in_place(renderer.out)
}

#[cfg(test)]
mod tests {
    use super::{markdown_plain_text_metrics, markdown_to_plain_text, markdown_to_telegram_html};

    #[test]
    fn bold_italic_code_and_links_render_as_telegram_tags() {
        let html =
            markdown_to_telegram_html("**bold** and *it* and `x < y` [t](https://a.b/c?d=1&e=2)");
        assert_eq!(
            html,
            "<b>bold</b> and <i>it</i> and <code>x &lt; y</code> <a href=\"https://a.b/c?d=1&amp;e=2\">t</a>"
        );
    }

    #[test]
    fn unmatched_markers_and_raw_html_are_escaped_not_interpreted() {
        let html = markdown_to_telegram_html("5 * 3 = 15, a_b_c, <script>alert(1)</script> & done");
        assert!(html.contains("5 * 3 = 15"));
        assert!(html.contains("a_b_c"));
        assert!(html.contains("&lt;script&gt;alert(1)&lt;/script&gt; &amp; done"));
        assert!(!html.contains("<script"));
    }

    #[test]
    fn fenced_code_keeps_language_and_escapes_body() {
        let html = markdown_to_telegram_html("```rust\nlet a = 1 < 2;\n```");
        assert_eq!(
            html,
            "<pre><code class=\"language-rust\">let a = 1 &lt; 2;\n</code></pre>"
        );
    }

    #[test]
    fn headings_and_lists_become_bold_lines_and_bullets() {
        let html = markdown_to_telegram_html(
            "## Title\n\n- one\n- two\n  - nested\n\n1. first\n2. second",
        );
        assert!(html.starts_with("<b>Title</b>\n"));
        assert!(html.contains("• one\n• two\n  • nested\n"));
        assert!(html.contains("1. first\n2. second"));
    }

    #[test]
    fn unsafe_link_schemes_are_flattened() {
        let html = markdown_to_telegram_html("[x](javascript:alert(1))");
        assert_eq!(html, "x (javascript:alert(1))");
    }

    #[test]
    fn plain_text_round_trips_without_extra_tags() {
        assert_eq!(markdown_to_telegram_html("hello world"), "hello world");
    }

    #[test]
    fn table_cells_render_as_plain_text_inside_pre() {
        let html =
            markdown_to_telegram_html("| **Alice** | [link](https://x.y) |\n|---|---|\n| a | b |");
        let pre_start = html
            .find("<pre>")
            .expect("table should render inside <pre>");
        let pre_end = html.find("</pre>").expect("table's <pre> should close");
        let pre_body = &html[pre_start..pre_end];
        assert!(pre_body.contains("Alice"));
        assert!(pre_body.contains("link (https://x.y)"));
        assert!(!pre_body.contains("<b>"));
        assert!(!pre_body.contains("<a "));
    }

    #[test]
    fn plain_text_metrics_match_rendered_counts_and_stop_early() {
        let long_link = format!("[short](https://example.com/{})", "x".repeat(500));
        let samples = [
            "",
            "   \n\n\t  ",
            "\n\n  hello  \n\n",
            "line1\r\nline2\r\n\r\n",
            "bare\rcarriage return",
            "你好，世界\n\n第二段",
            long_link.as_str(),
            "| A | B |\n|---|---|\n| 1 | 2 |\n\n- one\n- two\n\n```rust\nlet x = 1;\n```\n\n---",
        ];
        for sample in samples {
            let rendered = markdown_to_plain_text(sample, false);
            let expected_chars = rendered.chars().count();
            let expected_lines = rendered.lines().count();
            let metrics = markdown_plain_text_metrics(sample, usize::MAX, usize::MAX);
            assert_eq!(
                (metrics.chars, metrics.lines),
                (expected_chars, expected_lines),
                "sample: {sample:?}"
            );
            for max_chars in [0, expected_chars.saturating_sub(1), expected_chars] {
                for max_lines in [0, expected_lines.saturating_sub(1), expected_lines] {
                    let bounded = markdown_plain_text_metrics(sample, max_chars, max_lines);
                    assert_eq!(
                        bounded.chars > max_chars || bounded.lines > max_lines,
                        expected_chars > max_chars || expected_lines > max_lines,
                        "sample={sample:?} max_chars={max_chars} max_lines={max_lines}"
                    );
                }
            }
        }
    }
}
