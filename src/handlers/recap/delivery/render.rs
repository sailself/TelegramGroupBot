use teloxide::types::{
    InputMediaPhoto, InputRichBlock, InputRichBlockDetails, InputRichBlockFooter,
    InputRichBlockParagraph, InputRichBlockPhoto, InputRichBlockPullQuotation,
    InputRichBlockSectionHeading, InputRichBlockTable, InputRichMessage, RichBlockCaption,
    RichBlockTableCell, RichBlockTableCellAlign, RichBlockTableCellValign, RichText,
};

use crate::recaps::{Content, Motif};

use super::Cover;

pub(in crate::handlers::recap) struct Story {
    pub rich: InputRichMessage,
    pub plain: String,
}

fn paragraph(text: &str) -> InputRichBlock {
    InputRichBlock::Paragraph(InputRichBlockParagraph { text: text.into() })
}

fn fold(title: &str, body: &str, open: bool, table: &[Vec<String>]) -> InputRichBlock {
    let mut blocks = vec![paragraph(body)];
    if !table.is_empty() {
        let cells = table
            .iter()
            .enumerate()
            .map(|(i, row)| {
                row.iter()
                    .map(|value| RichBlockTableCell {
                        text: Some(RichText::Plain(value.clone())),
                        is_header: i == 0,
                        colspan: None,
                        rowspan: None,
                        align: if i == 0 {
                            RichBlockTableCellAlign::Center
                        } else {
                            RichBlockTableCellAlign::Left
                        },
                        valign: RichBlockTableCellValign::Middle,
                    })
                    .collect()
            })
            .collect();
        blocks.push(InputRichBlock::Table(InputRichBlockTable {
            cells,
            is_bordered: true,
            is_striped: true,
            is_compact: true,
            caption: None,
        }));
    }
    InputRichBlock::Details(InputRichBlockDetails {
        summary: title.into(),
        blocks,
        is_open: open,
    })
}

fn describe(motifs: &[Motif]) -> String {
    motifs
        .iter()
        .map(|m| format!("{} — {}", m.object, m.meaning))
        .collect::<Vec<_>>()
        .join("\n")
}

fn push_motif_folds(
    blocks: &mut Vec<InputRichBlock>,
    plaintext: &mut Vec<String>,
    content: &Content,
    cover: Option<&Cover>,
) {
    let legend = cover.map_or(&[][..], |cover| cover.legend.as_slice());
    let inspiration: Vec<_> = content
        .motifs
        .iter()
        .filter(|m| !legend.contains(m))
        .cloned()
        .collect();
    for (title, motifs) in [
        ("🔍 画中藏着的秘密", legend),
        ("创作灵感", inspiration.as_slice()),
    ] {
        if !motifs.is_empty() {
            let body = describe(motifs);
            blocks.push(fold(title, &body, false, &[]));
            plaintext.push(format!("{title}\n{body}"));
        }
    }
}

pub(super) fn story(
    content: &Content,
    cover: Option<&Cover>,
    retry: bool,
    force_fold_sections: bool,
) -> Story {
    let mut blocks = Vec::new();
    let mut plaintext = vec![content.title.clone(), content.intro.clone()];
    if let Some(cover) = cover {
        blocks.push(InputRichBlock::Photo(InputRichBlockPhoto {
            photo: InputMediaPhoto::new(cover.file.clone()),
            caption: Some(RichBlockCaption {
                text: RichText::from("2026 · 年鉴"),
                credit: None,
            }),
        }));
    }
    blocks.push(InputRichBlock::SectionHeading(
        InputRichBlockSectionHeading {
            text: RichText::Plain(content.title.clone()),
            size: 1,
        },
    ));
    if !content.intro.is_empty() {
        blocks.push(paragraph(&content.intro));
    }
    if let Some(quote) = &content.highlight {
        blocks.push(InputRichBlock::PullQuotation(InputRichBlockPullQuotation {
            text: RichText::Plain(quote.text.clone()),
            credit: Some(RichText::Plain(quote.credit.clone())),
        }));
        plaintext.push(format!("「{}」\n{}", quote.text, quote.credit));
    }
    if force_fold_sections {
        // Preserve normal card block order (Motif Folds -> Sections -> Closing -> Footer)
        // while keeping group plain-text fallback compact.
        let mut unused = Vec::new();
        push_motif_folds(&mut blocks, &mut unused, content, cover);
        let has_motifs = !unused.is_empty();
        for section in &content.sections {
            blocks.push(fold(&section.title, &section.body, false, &section.table));
        }
        if !content.closing.is_empty() {
            blocks.push(paragraph(&content.closing));
            plaintext.push(content.closing.clone());
        }
        if !content.cutoff.is_empty() {
            blocks.push(InputRichBlock::Footer(InputRichBlockFooter {
                text: RichText::Plain(content.cutoff.clone()),
            }));
            plaintext.push(content.cutoff.clone());
        }
        if !content.sections.is_empty() || has_motifs {
            plaintext.push(
                "（完整分节与画中彩蛋已折叠，请使用支持富文本消息的 Telegram 客户端查看）".into(),
            );
        }
        if retry {
            let notice = "这次没能附上画作，稍后在原聊天中发送 /my2026 重试。";
            blocks.push(paragraph(notice));
            plaintext.push(notice.into());
        }
        return Story {
            rich: InputRichMessage::blocks(blocks).skip_entity_detection(true),
            plain: plaintext
                .into_iter()
                .filter(|line| !line.is_empty())
                .collect::<Vec<_>>()
                .join("\n\n"),
        };
    }
    push_motif_folds(&mut blocks, &mut plaintext, content, cover);
    for section in &content.sections {
        blocks.push(fold(
            &section.title,
            &section.body,
            section.open,
            &section.table,
        ));
        let mut plain = format!("{}\n{}", section.title, section.body);
        for row in &section.table {
            plain.push('\n');
            plain.push_str(&row.join(" · "));
        }
        plaintext.push(plain);
    }
    if !content.closing.is_empty() {
        blocks.push(paragraph(&content.closing));
        plaintext.push(content.closing.clone());
    }
    if !content.cutoff.is_empty() {
        blocks.push(InputRichBlock::Footer(InputRichBlockFooter {
            text: RichText::Plain(content.cutoff.clone()),
        }));
        plaintext.push(content.cutoff.clone());
    }
    if retry {
        let notice = "这次没能附上画作，稍后在原聊天中发送 /my2026 重试。";
        blocks.push(paragraph(notice));
        plaintext.push(notice.into());
    }
    Story {
        rich: InputRichMessage::blocks(blocks).skip_entity_detection(true),
        plain: plaintext
            .into_iter()
            .filter(|line| !line.is_empty())
            .collect::<Vec<_>>()
            .join("\n\n"),
    }
}

pub(in crate::handlers::recap) fn style_card(
    title: &str,
    style_label: &str,
    content: &Content,
    cover: &Cover,
) -> Story {
    let heading = format!("{title} · {style_label}");
    let mut blocks = vec![
        InputRichBlock::Photo(InputRichBlockPhoto {
            photo: InputMediaPhoto::new(cover.file.clone()),
            caption: Some(RichBlockCaption {
                text: RichText::Plain(format!("2026 · {style_label}")),
                credit: None,
            }),
        }),
        InputRichBlock::SectionHeading(InputRichBlockSectionHeading {
            text: RichText::Plain(heading.clone()),
            size: 1,
        }),
    ];
    let mut plaintext = vec![heading];
    push_motif_folds(&mut blocks, &mut plaintext, content, Some(cover));
    if !content.cutoff.is_empty() {
        blocks.push(InputRichBlock::Footer(InputRichBlockFooter {
            text: RichText::Plain(content.cutoff.clone()),
        }));
        plaintext.push(content.cutoff.clone());
    }
    Story {
        rich: InputRichMessage::blocks(blocks).skip_entity_detection(true),
        plain: plaintext
            .into_iter()
            .filter(|line| !line.is_empty())
            .collect::<Vec<_>>()
            .join("\n\n"),
    }
}

// A single unbroken line can exceed Telegram's limit. Count UTF-16 units and
// keep separators where possible, skipping whitespace-only messages.
pub(in crate::handlers::recap) fn chunks(mut text: &str, limit: usize) -> Vec<&str> {
    let limit = limit.clamp(2, 4096);
    let mut parts = Vec::new();
    while !text.is_empty() {
        let mut used = 0;
        let mut end = text.len();
        for (offset, ch) in text.char_indices() {
            used += ch.len_utf16();
            if used > limit {
                end = offset;
                break;
            }
        }
        if end < text.len() {
            if let Some(newline) = text[..end].rfind('\n') {
                if newline >= end / 2 {
                    end = newline + 1;
                }
            }
        }
        let (part, rest) = text.split_at(end);
        if !part.trim().is_empty() {
            parts.push(part);
        }
        text = rest;
    }
    parts
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn long_single_line_and_supplementary_characters_fit() {
        let text = format!("小船\n{}\n结尾", "🌙".repeat(5000));
        let parts = chunks(&text, 4096);
        assert_eq!(parts.concat(), text);
        assert!(parts.iter().all(|part| part.encode_utf16().count() <= 4096));
    }

    #[test]
    fn absent_or_unconfirmed_symbols_are_inspiration_only() {
        let motifs = ["boat", "lamp"].map(|object| Motif {
            object: object.into(),
            meaning: "memory".into(),
        });
        let content = Content {
            title: "Year".into(),
            motifs: motifs.to_vec(),
            ..Default::default()
        };
        let cover = Cover {
            file: teloxide::types::InputFile::memory(vec![1]),
            legend: vec![motifs[0].clone()],
            cached: false,
        };
        let rendered = story(&content, Some(&cover), false, false);
        let (legend, inspiration) = rendered.plain.split_once("创作灵感").unwrap();
        assert!(legend.contains("boat") && !legend.contains("lamp"));
        assert!(inspiration.contains("lamp") && !inspiration.contains("boat"));
        let text = story(&content, None, true, false).plain;
        assert!(!text.contains("画中藏着的秘密"));
        assert!(text.contains("boat") && text.contains("lamp") && text.contains("/my2026"));
    }

    #[test]
    fn force_fold_sections_collapses_open_sections() {
        let content = Content {
            title: "Year".into(),
            motifs: vec![Motif {
                object: "boat".into(),
                meaning: "memory".into(),
            }],
            sections: vec![
                crate::recaps::Section {
                    title: "Open".into(),
                    body: "Body 1".into(),
                    open: true,
                    table: Vec::new(),
                },
                crate::recaps::Section {
                    title: "Closed".into(),
                    body: "Body 2".into(),
                    open: false,
                    table: Vec::new(),
                },
            ],
            ..Default::default()
        };
        let cover = Cover {
            file: teloxide::types::InputFile::memory(vec![1]),
            legend: content.motifs.clone(),
            cached: false,
        };
        let expanded = story(&content, Some(&cover), false, false);
        let expanded_states: Vec<bool> = expanded
            .rich
            .blocks
            .unwrap()
            .into_iter()
            .filter_map(|block| match block {
                InputRichBlock::Details(details) => Some(details.is_open),
                _ => None,
            })
            .collect();
        assert_eq!(expanded_states, vec![false, true, false]);

        let folded = story(&content, Some(&cover), false, true);
        let folded_states: Vec<bool> = folded
            .rich
            .blocks
            .unwrap()
            .into_iter()
            .filter_map(|block| match block {
                InputRichBlock::Details(details) => Some(details.is_open),
                _ => None,
            })
            .collect();
        assert_eq!(folded_states, vec![false, false, false]);
        assert!(!folded.plain.contains("Body 1"));
        assert!(!folded.plain.contains("Body 2"));
        assert!(folded.plain.contains("完整分节与画中彩蛋已折叠"));
    }

    #[test]
    fn style_card_renders_compact_print_blocks_and_plain_text() {
        let motifs = ["boat", "lamp"].map(|object| Motif {
            object: object.into(),
            meaning: "memory".into(),
        });
        let content = Content {
            title: "Full Title".into(),
            cutoff: "Dec 24".into(),
            motifs: motifs.to_vec(),
            sections: vec![crate::recaps::Section {
                title: "Award".into(),
                body: "Hidden from style card".into(),
                open: true,
                table: Vec::new(),
            }],
            ..Default::default()
        };
        let cover = Cover {
            file: teloxide::types::InputFile::memory(vec![1]),
            legend: vec![motifs[0].clone()],
            cached: false,
        };

        let rendered = style_card("Year", "水彩", &content, &cover);
        assert_eq!(rendered.rich.skip_entity_detection, Some(true));
        let blocks = rendered.rich.blocks.unwrap();
        assert_eq!(blocks.len(), 5);
        match &blocks[0] {
            InputRichBlock::Photo(photo) => {
                assert_eq!(
                    photo.caption.as_ref().map(|c| &c.text),
                    Some(&RichText::Plain("2026 · 水彩".into()))
                );
            }
            other => panic!("expected photo block, got {other:?}"),
        }
        match &blocks[1] {
            InputRichBlock::SectionHeading(heading) => {
                assert_eq!(heading.size, 1);
                assert_eq!(heading.text, RichText::Plain("Year · 水彩".into()));
            }
            other => panic!("expected heading block, got {other:?}"),
        }
        match &blocks[2] {
            InputRichBlock::Details(details) => {
                assert!(!details.is_open);
                assert_eq!(details.summary, RichText::Plain("🔍 画中藏着的秘密".into()));
            }
            other => panic!("expected legend details block, got {other:?}"),
        }
        match &blocks[3] {
            InputRichBlock::Details(details) => {
                assert!(!details.is_open);
                assert_eq!(details.summary, RichText::Plain("创作灵感".into()));
            }
            other => panic!("expected inspiration details block, got {other:?}"),
        }
        match &blocks[4] {
            InputRichBlock::Footer(footer) => {
                assert_eq!(footer.text, RichText::Plain("Dec 24".into()));
            }
            other => panic!("expected footer block, got {other:?}"),
        }
        assert!(rendered.plain.contains("Year · 水彩"));
        let (legend, inspiration) = rendered.plain.split_once("创作灵感").unwrap();
        assert!(legend.contains("🔍 画中藏着的秘密"));
        assert!(legend.contains("boat") && !legend.contains("lamp"));
        assert!(inspiration.contains("lamp") && !inspiration.contains("boat"));
        assert!(rendered.plain.ends_with("Dec 24"));
        assert!(!rendered.plain.contains("Hidden from style card"));

        let minimal_content = Content {
            motifs: vec![motifs[1].clone()],
            ..Default::default()
        };
        let minimal_cover = Cover {
            file: teloxide::types::InputFile::memory(vec![1]),
            legend: Vec::new(),
            cached: false,
        };
        let minimal = style_card("Year", "版画", &minimal_content, &minimal_cover);
        assert_eq!(minimal.rich.blocks.unwrap().len(), 3);
        assert!(!minimal.plain.contains("画中藏着的秘密"));
        assert!(minimal.plain.contains("创作灵感"));
        assert!(minimal.plain.contains("lamp"));
    }
}
