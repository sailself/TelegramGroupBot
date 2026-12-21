use std::ops::Range;

use pulldown_cmark::{Event, HeadingLevel, Options, Parser, Tag};

use super::Folding;

pub(super) struct Fold {
    pub(super) heading: Range<usize>,
    pub(super) end: usize,
}

struct Heading {
    range: Range<usize>,
    level: HeadingLevel,
    title: String,
    has_body: bool,
}

pub(super) fn markdown_events(markdown: &str) -> impl Iterator<Item = (Event<'_>, Range<usize>)> {
    let options =
        Options::ENABLE_TABLES | Options::ENABLE_STRIKETHROUGH | Options::ENABLE_TASKLISTS;
    Parser::new_ext(markdown, options).into_offset_iter()
}

pub(super) fn folds(markdown: &str, folding: Folding) -> Vec<Fold> {
    let (start, end) = match folding {
        Folding::None => return Vec::new(),
        Folding::Factcheck => (0, markdown.len()),
        Folding::Digest { start, end } => (start, end),
    };
    if markdown.get(start..end).is_none() {
        return Vec::new();
    }
    let Some(headings) = collect_headings(markdown, start..end) else {
        return Vec::new();
    };
    let factcheck = matches!(folding, Folding::Factcheck);
    let mut headings = headings.as_slice();
    if let [first, rest @ ..] = headings {
        // A lone H1 can introduce the document, or introduce the verdict in
        // any language. A numbered H1 can itself be a substantive section.
        if first.level == HeadingLevel::H1
            && (factcheck
                || !first.has_body
                || rest.first().is_some_and(|next| numbered_title(&next.title)))
            && !numbered_title(&first.title)
            && !rest.is_empty()
            && rest.iter().all(|heading| heading.level > first.level)
        {
            headings = rest;
        }
    }
    if let Some((_, rest)) = headings
        .split_first()
        .filter(|(first, _)| factcheck && verdict_title(&first.title))
    {
        headings = rest;
    }

    let Some(level) = headings.iter().map(|heading| heading.level).min() else {
        return Vec::new();
    };
    let mut sections = headings
        .iter()
        .enumerate()
        .filter(|(_, heading)| heading.level == level)
        .skip(usize::from(factcheck))
        .peekable();
    let mut folds = Vec::new();
    while let Some((index, heading)) = sections.next() {
        let (next, end) = sections
            .peek()
            .map_or((headings.len(), end), |(i, h)| (*i, h.range.start));
        let has_body = heading.has_body
            || headings[index + 1..next]
                .iter()
                .any(|nested| nested.has_body || !nested.title.trim().is_empty());
        if has_body && usable_title(&heading.title) {
            folds.push(Fold {
                heading: heading.range.clone(),
                end,
            });
        }
    }
    folds
}

fn collect_headings(markdown: &str, scope: Range<usize>) -> Option<Vec<Heading>> {
    let mut headings: Vec<Heading> = Vec::new();
    let mut depth = 0;
    let mut in_scope = false;
    let mut in_heading = false;
    for (event, range) in markdown_events(markdown) {
        if depth == 0 {
            if range.start >= scope.end {
                break;
            }
            in_scope = scope.contains(&range.start);
            for boundary in [scope.start, scope.end] {
                if range.start < boundary
                    && range.end > boundary
                    && !markdown[boundary..range.end].trim().is_empty()
                {
                    // Parser ranges can include trailing blank lines. Only
                    // non-whitespace across a boundary makes a fold unsafe.
                    return None;
                }
            }
        }
        match event {
            Event::Start(Tag::Heading(level, ..)) if in_scope && depth == 0 => {
                headings.push(Heading {
                    range,
                    level,
                    title: String::new(),
                    has_body: false,
                });
                in_heading = true;
                depth += 1;
            }
            Event::Start(_) => depth += 1,
            Event::End(_) => {
                depth -= 1;
                if depth == 0 {
                    in_heading = false;
                }
            }
            event if in_scope => {
                if let Some(heading) = headings.last_mut() {
                    match event {
                        Event::Text(text) | Event::Code(text) | Event::Html(text) => {
                            if in_heading {
                                heading.title.push_str(&text);
                            } else if !heading.has_body && !text.trim().is_empty() {
                                heading.has_body = true;
                            }
                        }
                        Event::SoftBreak | Event::HardBreak if in_heading => {
                            heading.title.push(' ')
                        }
                        Event::TaskListMarker(_) => heading.has_body = true,
                        _ => {}
                    }
                }
            }
            _ => {}
        }
    }
    Some(headings)
}

fn numbered_title(title: &str) -> bool {
    let trimmed = title.trim_start();
    let Some((prefix, rest)) = trimmed.split_once(['、', '.', '．', ')', '）']) else {
        return false;
    };
    let separator = trimmed[prefix.len()..].chars().next();
    let valid_boundary = !matches!(separator, Some('.' | ')'))
        || rest
            .chars()
            .next()
            .is_some_and(|c| c.is_whitespace() || !c.is_ascii());
    valid_boundary
        && !prefix.is_empty()
        && prefix.chars().all(|c| {
            c.is_ascii_digit() || "１２３４５６７８９０一二三四五六七八九十IVXLCDM".contains(c)
        })
}

fn usable_title(title: &str) -> bool {
    let title = title.trim();
    !title.is_empty()
        && !title.split_once("://").is_some_and(|(scheme, rest)| {
            (scheme.eq_ignore_ascii_case("http") || scheme.eq_ignore_ascii_case("https"))
                && !rest.is_empty()
                && !rest.contains(char::is_whitespace)
        })
}

fn verdict_title(title: &str) -> bool {
    let trimmed = title.trim_start_matches(|c: char| !c.is_alphanumeric());
    let segment = trimmed
        .split([':', '：', ',', '，', '—', '–', '。'])
        .next()
        .unwrap_or_default();
    let label = segment
        .split(" - ")
        .next()
        .unwrap_or_default()
        .trim_end_matches(|c: char| !c.is_alphanumeric());
    matches!(
        label.to_ascii_lowercase().as_str(),
        "verdict"
            | "overall verdict"
            | "fact-check verdict"
            | "fact check verdict"
            | "true"
            | "false"
            | "mostly true"
            | "mostly false"
            | "partially true"
            | "insufficient evidence"
            | "misleading"
            | "核查结论"
            | "核查結論"
            | "结论"
            | "結論"
            | "事实核查结论"
            | "事實核查結論"
            | "属实"
            | "屬實"
            | "基本属实"
            | "基本屬實"
            | "基本不实"
            | "基本不實"
            | "不实"
            | "不實"
            | "虚假"
            | "虛假"
            | "部分属实"
            | "部分屬實"
            | "证据不足"
            | "證據不足"
            | "无法证实"
            | "無法證實"
            | "误导"
            | "誤導"
            | "误导性"
            | "誤導性"
            | "具有误导性"
            | "具有誤導性"
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn headings(markdown: &str, folds: &[Fold]) -> Vec<String> {
        folds
            .iter()
            .map(|fold| markdown[fold.heading.clone()].trim().to_owned())
            .collect()
    }

    #[test]
    fn factcheck_keeps_same_level_verdict_and_first_numbered_section_visible() {
        let markdown = "## 核查结论：部分属实\n\n引言。\n\n\
            ## 一、逐项核查\n\n| 说法 | 结论 |\n| --- | --- |\n| A | 真 |\n\n\
            ## 二、数据来源\n\n### 统计方法\n\n原始数据。\n\n\
            ## 三、结论\n\n解释。";
        let folds = folds(markdown, Folding::Factcheck);
        assert_eq!(
            headings(markdown, &folds),
            ["## 二、数据来源", "## 三、结论"]
        );
        assert!(markdown[folds[0].heading.end..folds[0].end].contains("### 统计方法"));
        assert_eq!(folds[0].end, folds[1].heading.start);
    }

    #[test]
    fn factcheck_keeps_first_section_visible_with_unheaded_or_localized_verdict() {
        let sections = "## 1. Overview\n\nClaim summary.\n\n\
            ## 2. Evidence\n\nLinked evidence.\n\n## Sources\n\nCitations.";
        for verdict in ["Mostly true.\n\n", "# Teilweise richtig\n\nErklärung.\n\n"] {
            let markdown = format!("{verdict}{sections}");
            let folds = folds(&markdown, Folding::Factcheck);
            assert_eq!(
                headings(&markdown, &folds),
                ["## 2. Evidence", "## Sources"]
            );
        }
    }

    #[test]
    fn digest_folds_body_headings_below_a_document_title() {
        let preface = "## 群聊摘要\n\n简介。\n\n";
        let body = "# 群聊总结\n\n## 一、话题\n\n### 细节\n\n讨论。\n\n\
            ## 二、发言者\n\n- 甲\n- 乙";
        let markdown = format!("{preface}{body}\n\n## 提示\n\n试试其他时段。");
        let start = preface.len();
        let end = start + body.len();
        let folds = folds(&markdown, Folding::Digest { start, end });
        assert_eq!(
            headings(&markdown, &folds),
            ["## 一、话题", "## 二、发言者"]
        );
        assert!(markdown[folds[0].heading.end..folds[0].end].contains("### 细节"));
        assert_eq!(folds[1].end, end);
    }

    #[test]
    fn digest_accepts_trailing_separators_but_rejects_a_split_block() {
        for body in [
            "- first\n- second",
            "```text\nexample\n```",
            "| header |\n| --- |\n| value |",
        ] {
            let detail = format!("## Detail\n\n{body}");
            let markdown = format!("{detail}\n\nHint.");
            assert_eq!(
                folds(
                    &markdown,
                    Folding::Digest {
                        start: 0,
                        end: detail.len()
                    }
                )
                .len(),
                1,
            );
            assert!(folds(
                &markdown,
                Folding::Digest {
                    start: 0,
                    end: detail.len() - 1
                }
            )
            .is_empty());
        }
    }

    #[test]
    fn folds_skip_heading_only_sections_and_container_headings() {
        let markdown = "## Empty\n\n## https://example.com\n\nURL heading.\n\n\
            ## Real\n\n- # Nested list heading\n\n> # Quoted heading\n\n\
            ```markdown\n# Fenced heading\n```\n\n## Last empty";
        let folds = folds(
            markdown,
            Folding::Digest {
                start: 0,
                end: markdown.len(),
            },
        );
        assert_eq!(headings(markdown, &folds), ["## Real"]);
        assert!(markdown[folds[0].heading.end..folds[0].end].contains("# Fenced heading"));
        assert!(markdown[folds[0].end..].starts_with("## Last empty"));
    }

    #[test]
    fn numbered_first_level_heading_retains_nested_parts() {
        let markdown = "# 一、逐项核查\n\n## A\n\nOne.\n\n## B\n\nTwo.";
        assert!(folds(markdown, Folding::Factcheck).is_empty());
        let folds = folds(
            markdown,
            Folding::Digest {
                start: 0,
                end: markdown.len(),
            },
        );
        assert_eq!(headings(markdown, &folds), ["# 一、逐项核查"]);
        assert_eq!(folds[0].end, markdown.len());
    }

    #[test]
    fn factcheck_matches_chinese_and_hyphenated_same_level_verdicts() {
        let sections = "## 一、逐项核查\n\n| 说法 | 结论 |\n| --- | --- |\n| A | 假 |\n\n\
            ## 二、证据与纠正\n\n详细依据。\n\n## 三、来源\n\n链接。";
        for verdict in [
            "## 虚假：该消息不实\n\n",
            "## 不实\n\n",
            "## 属实\n\n",
            "## 证据不足\n\n",
            "## Verdict - Partially True\n\n",
            "## 核查结论 - 部分属实\n\n",
        ] {
            let markdown = format!("{verdict}{sections}");
            let folds = folds(&markdown, Folding::Factcheck);
            assert_eq!(
                headings(&markdown, &folds),
                ["## 二、证据与纠正", "## 三、来源"],
                "verdict: {verdict:?}"
            );
        }
    }

    #[test]
    fn dotted_acronyms_and_decimals_in_h1_are_not_numbered_headings() {
        let sections = "## 1. Overview\n\nSummary.\n\n## 2. Evidence\n\nProof.";
        for title in [
            "# X.com Post: Misleading\n\n",
            "# C.D.C. Claim: False\n\n",
            "# 5.0% Inflation Claim: False\n\n",
            "# 2026.04 Report: False\n\n",
        ] {
            let markdown = format!("{title}{sections}");
            let folds = folds(&markdown, Folding::Factcheck);
            assert_eq!(
                headings(&markdown, &folds),
                ["## 2. Evidence"],
                "title: {title:?}"
            );
        }
        assert!(numbered_title("1. Overview"));
        assert!(numbered_title("1.概述"));
        assert!(numbered_title("I. Overview"));
        assert!(numbered_title("1) Overview"));
        assert!(numbered_title("1）概述"));
        assert!(!numbered_title("X.com Post: Misleading"));
        assert!(!numbered_title("C.D.C. Claim: False"));
        assert!(!numbered_title("5.0% Inflation Claim: False"));
        assert!(!numbered_title("2026.04 Report: False"));
    }

    #[test]
    fn digest_strips_intro_h1_only_before_numbered_sections() {
        let numbered = "# 群聊总结\n\n简短概述。\n\n\
            ## 一、话题\n\n讨论内容。\n\n\
            ## 二、参与者\n\n观点汇总。";
        let numbered_folds = folds(
            numbered,
            Folding::Digest {
                start: 0,
                end: numbered.len(),
            },
        );
        assert_eq!(
            headings(numbered, &numbered_folds),
            ["## 一、话题", "## 二、参与者"]
        );

        let unnumbered = "# 群聊主要内容汇总\n\n正文内容。\n\n## 投资相关信息\n\n暂无。";
        let unnumbered_folds = folds(
            unnumbered,
            Folding::Digest {
                start: 0,
                end: unnumbered.len(),
            },
        );
        assert_eq!(
            headings(unnumbered, &unnumbered_folds),
            ["# 群聊主要内容汇总"]
        );
        assert_eq!(unnumbered_folds[0].end, unnumbered.len());
    }
}
