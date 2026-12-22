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
        Folding::Adaptive { end, max_chars } => {
            let mut blocks = Vec::new();
            if markdown.get(..end).is_none() {
                return Vec::new();
            }
            let Some(headings) = collect_headings(markdown, 0..end, Some(&mut blocks)) else {
                return Vec::new();
            };
            return adaptive_folds(&markdown[..end], &headings, &blocks, max_chars);
        }
        Folding::Factcheck => (0, markdown.len()),
        Folding::Digest { start, end } => (start, end),
    };
    if markdown.get(start..end).is_none() {
        return Vec::new();
    }
    let Some(headings) = collect_headings(markdown, start..end, None) else {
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

struct BodyBlock {
    start: usize,
    chars: usize,
}

fn adaptive_folds(
    markdown: &str,
    headings: &[Heading],
    blocks: &[BodyBlock],
    max_chars: usize,
) -> Vec<Fold> {
    let Some(first_body) = blocks.first().map(|b| b.start) else {
        return vec![];
    };
    // Headings before or at the first body block act as introductory titles;
    // fold peer sections only from the headings that follow the opening body.
    let intro_heading_count = headings.partition_point(|h| h.range.start <= first_body);
    let pre_intro_headings = &headings[..intro_heading_count];
    let post_intro_headings = &headings[intro_heading_count..];
    let level = post_intro_headings.iter().map(|h| h.level).min();
    let mut peers = post_intro_headings
        .iter()
        .filter(|h| Some(h.level) == level)
        .peekable();
    let mut result = Vec::new();
    // Only shorten the leading run of prose. Stop before any nested outline.
    let intro_end = post_intro_headings
        .first()
        .map_or(markdown.len(), |h| h.range.start);
    let intro = &markdown[..intro_end];

    let intro_blocks = &blocks[..blocks.partition_point(|b| b.start < intro_end)];
    // Plain text separates substantive blocks with two newlines and trims
    // trailing whitespace. The separator at a fold belongs to neither side.
    const GAP: usize = 2;
    let mut chars: usize = pre_intro_headings
        .iter()
        .filter(|h| !h.title.trim().is_empty())
        .map(|h| h.title.chars().count() + GAP)
        .sum();
    let total = chars
        + intro_blocks.iter().map(|b| b.chars).sum::<usize>()
        + GAP * intro_blocks.len().saturating_sub(1);
    if total > max_chars || intro.lines().nth(super::OVERFLOW_LINE_LIMIT).is_some() {
        let mut split = None;
        let mut previous = 0;
        let mut lines = 0;
        for pair in intro_blocks.windows(2) {
            let start = pair[1].start;
            chars += pair[0].chars;
            lines += intro[previous..start].lines().count();
            if split.is_some() && (chars > max_chars || lines > super::OVERFLOW_LINE_LIMIT) {
                break;
            }
            if !worth_folding(total - chars - GAP, &intro[start..]) {
                break;
            }
            split = Some(start);
            chars += GAP;
            previous = start;
        }
        if let Some(start) = split {
            result.push(Fold {
                heading: start..start,
                end: intro_end,
            });
        }
    }
    let mut block_index = intro_blocks.len();
    while let Some(heading) = peers.next() {
        let end = peers.peek().map_or(markdown.len(), |next| next.range.start);
        while block_index < blocks.len() && blocks[block_index].start < heading.range.end {
            block_index += 1;
        }
        let body_start = block_index;
        while block_index < blocks.len() && blocks[block_index].start < end {
            block_index += 1;
        }
        let body = &blocks[body_start..block_index];
        if usable_title(&heading.title)
            && !body.is_empty()
            && worth_folding(
                body.iter().map(|b| b.chars).sum(),
                &markdown[heading.range.end..end],
            )
        {
            result.push(Fold {
                heading: heading.range.clone(),
                end,
            });
        }
    }
    result
}

fn worth_folding(chars: usize, body: &str) -> bool {
    chars >= 80 || body.trim().lines().nth(4).is_some()
}

fn collect_headings(
    markdown: &str,
    scope: Range<usize>,
    mut blocks: Option<&mut Vec<BodyBlock>>,
) -> Option<Vec<Heading>> {
    let mut headings: Vec<Heading> = Vec::new();
    let mut depth = 0;
    let mut in_scope = false;
    let mut in_heading = false;
    let mut block_start = None;
    let mut html_block_start = None;
    let mut html_block_end = None;
    for (event, range) in markdown_events(markdown) {
        if depth == 0 {
            if range.start >= scope.end {
                break;
            }
            match event {
                Event::Start(ref tag) if !matches!(tag, Tag::Heading(..)) => {
                    block_start = Some(range.start);
                    html_block_start = None;
                    html_block_end = None;
                }
                Event::Html(_) => {
                    if html_block_end != Some(range.start) {
                        html_block_start = Some(range.start);
                    }
                    html_block_end = Some(range.end);
                }
                _ => {
                    html_block_start = None;
                    html_block_end = None;
                }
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
                    block_start = None;
                }
            }
            event if in_scope => {
                if let (Some(start), Some(blocks)) = (block_start.or(html_block_start), &mut blocks)
                {
                    // Count breaks and spaces between formatted spans, but don't
                    // let whitespace alone create a foldable body block.
                    let piece = match &event {
                        Event::Text(text) | Event::Code(text) | Event::Html(text) => text.as_ref(),
                        Event::SoftBreak | Event::HardBreak => "\n",
                        _ => "",
                    };
                    if let Some(block) = blocks.last_mut().filter(|block| block.start == start) {
                        block.chars += piece.chars().count();
                    } else if !piece.trim().is_empty() {
                        blocks.push(BodyBlock {
                            start,
                            chars: piece.chars().count(),
                        });
                    }
                }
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

    #[test]
    fn adaptive_preserves_intro_or_first_body_and_groups_subheadings() {
        let detail = "细节".repeat(60);
        for intro in [
            "# Title\n\nOpening.",
            "# Title\n\n## Empty\n\n## Answer\n\nOpening.",
            "Opening.",
        ] {
            let answer =
                format!("{intro}\n\n## More\n\n### Nested\n\n{detail}\n\n## Note\n\nShort.");
            let selected = folds(
                &answer,
                Folding::Adaptive {
                    end: answer.len(),
                    max_chars: 100,
                },
            );
            assert_eq!(headings(&answer, &selected), ["## More"]);
            assert!(answer[selected[0].end..].starts_with("## Note"));
        }
    }

    #[test]
    fn adaptive_ignores_empty_blocks_and_link_destinations() {
        let markdown = format!(
            "~~~\n~~~\n\n## Answer\n\n[Short](https://example.com/{})\n\n{}",
            "x".repeat(500),
            "a".repeat(90)
        );
        assert!(folds(
            &markdown,
            Folding::Adaptive {
                end: markdown.len(),
                max_chars: 150
            }
        )
        .is_empty());
    }

    #[test]
    fn adaptive_counts_paragraph_separators_only_between_visible_blocks() {
        for (size, expected) in [(349, 0), (350, 1)] {
            let paragraph = "文".repeat(size);
            let answer = format!("{paragraph}\n\n{paragraph}");
            let selected = folds(
                &answer,
                Folding::Adaptive {
                    end: answer.len(),
                    max_chars: 700,
                },
            );
            assert_eq!(selected.len(), expected);
        }

        let intro = format!("{}\n\n", "a".repeat(350));
        let answer = format!("{intro}{intro}{}", "b".repeat(100));
        let selected = folds(
            &answer,
            Folding::Adaptive {
                end: answer.len(),
                max_chars: 700,
            },
        );
        assert_eq!(selected.len(), 1);
        assert_eq!(selected[0].heading, intro.len()..intro.len());
    }

    #[test]
    fn adaptive_counts_visible_breaks_and_spaces_between_formatted_spans() {
        for separator in ["\n", "  \n", " "] {
            let answer = format!(
                "**{}**{separator}*{}*\n\n{}",
                "a".repeat(200),
                "b".repeat(149),
                "c".repeat(349)
            );
            let visible = crate::utils::markdown::markdown_to_plain_text(&answer, false);
            assert_eq!(visible.chars().count(), 701);
            for (max_chars, expected) in [(700, 1), (701, 0)] {
                let selected = folds(
                    &answer,
                    Folding::Adaptive {
                        end: answer.len(),
                        max_chars,
                    },
                );
                assert_eq!(selected.len(), expected, "separator={separator:?}");
            }
        }
    }

    #[test]
    fn adaptive_uses_character_budget_and_excludes_footer() {
        let intro = "介绍。\n\n第二段。\n\n";
        let answer = format!("{intro}{}", "文".repeat(160));
        let markdown = format!("{answer}\n\nQuick footer");
        let selected = folds(
            &markdown,
            Folding::Adaptive {
                end: answer.len(),
                max_chars: intro.chars().count(),
            },
        );
        assert_eq!(selected.len(), 1);
        assert_eq!(selected[0].heading, intro.len()..intro.len());
        assert_eq!(selected[0].end, answer.len());
        for end in [answer.len() - 1, answer.len() - 3] {
            assert!(folds(&markdown, Folding::Adaptive { end, max_chars: 10 }).is_empty());
        }
    }

    #[test]
    fn adaptive_never_splits_a_container_or_absorbs_the_next_heading() {
        for block in [
            format!("~~~\n{}~~~", "sample\n".repeat(30)),
            "- item\n".repeat(30),
            format!("| title |\n| --- |\n{}", "| row |\n".repeat(30)),
        ] {
            let mode = |end| Folding::Adaptive {
                end,
                max_chars: 4096,
            };
            assert!(folds(&block, mode(block.len())).is_empty());
            let intro = "Opening.\n\n";
            let markdown = format!("{intro}{block}\n\n## End\n\nBye.");
            let selected = folds(&markdown, mode(markdown.len()));
            assert_eq!(selected.len(), 1);
            assert_eq!(selected[0].heading, intro.len()..intro.len());
            assert!(markdown[selected[0].end..].starts_with("## End"));
        }
    }

    #[test]
    fn adaptive_folds_subsections_after_single_intro_h2_or_h1_plus_h2() {
        let detail = "细节".repeat(60);
        for intro in [
            "## Summary\n\nOpening.",
            "# Title\n\n## Overview\n\nOpening.",
        ] {
            let answer = format!("{intro}\n\n### Part 1\n\n{detail}\n\n### Part 2\n\n{detail}");
            let selected = folds(
                &answer,
                Folding::Adaptive {
                    end: answer.len(),
                    max_chars: 700,
                },
            );
            assert_eq!(headings(&answer, &selected), ["### Part 1", "### Part 2"]);
        }
    }

    #[test]
    fn adaptive_excludes_pre_intro_link_destinations_and_empty_fence_whitespace() {
        let heading_with_url = format!(
            "# [Answer](https://example.com/{})\n\nPara 1.\n\n{}",
            "x".repeat(500),
            "a".repeat(90)
        );
        assert!(folds(
            &heading_with_url,
            Folding::Adaptive {
                end: heading_with_url.len(),
                max_chars: 150,
            },
        )
        .is_empty());

        let empty_fence = format!(
            "~~~\n{}\n~~~\n\nPara 1.\n\n{}",
            " ".repeat(200),
            "b".repeat(90)
        );
        assert!(folds(
            &empty_fence,
            Folding::Adaptive {
                end: empty_fence.len(),
                max_chars: 150,
            },
        )
        .is_empty());
    }

    #[test]
    fn adaptive_treats_multiline_html_block_as_atomic_body_block() {
        let html_block = format!("<div>\n{}</div>", "<span>row</span>\n".repeat(12));
        let intro = "Opening.\n\n";
        let with_intro = format!("{intro}{html_block}");
        let intro_folds = folds(
            &with_intro,
            Folding::Adaptive {
                end: with_intro.len(),
                max_chars: 120,
            },
        );
        assert_eq!(intro_folds.len(), 1);
        assert_eq!(intro_folds[0].heading, intro.len()..intro.len());
        assert_eq!(intro_folds[0].end, with_intro.len());

        let standalone = folds(
            &html_block,
            Folding::Adaptive {
                end: html_block.len(),
                max_chars: 50,
            },
        );
        assert!(standalone.is_empty());

        let sectioned = format!("Opening.\n\n## Details\n\n{html_block}");
        let section_folds = folds(
            &sectioned,
            Folding::Adaptive {
                end: sectioned.len(),
                max_chars: 700,
            },
        );
        assert_eq!(headings(&sectioned, &section_folds), ["## Details"]);
    }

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
