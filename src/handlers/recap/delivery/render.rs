use teloxide::types::{
    InputMediaPhoto, InputRichBlock, InputRichBlockDetails, InputRichBlockFooter,
    InputRichBlockParagraph, InputRichBlockPhoto, InputRichBlockPullQuotation,
    InputRichBlockSectionHeading, InputRichBlockTable, InputRichMessage, RichBlockCaption,
    RichBlockTableCell, RichBlockTableCellAlign, RichBlockTableCellValign, RichText,
};

use crate::recaps::{Content, Motif};

use super::Cover;

pub(super) struct Story {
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

pub(super) fn story(content: &Content, cover: Option<&Cover>, retry: bool) -> Story {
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

// A single unbroken line can exceed Telegram's limit. Count UTF-16 units and
// keep separators where possible, skipping whitespace-only messages.
pub(super) fn chunks(mut text: &str, limit: usize) -> Vec<&str> {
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
        let rendered = story(&content, Some(&cover), false);
        let (legend, inspiration) = rendered.plain.split_once("创作灵感").unwrap();
        assert!(legend.contains("boat") && !legend.contains("lamp"));
        assert!(inspiration.contains("lamp") && !inspiration.contains("boat"));
        let text = story(&content, None, true).plain;
        assert!(!text.contains("画中藏着的秘密"));
        assert!(text.contains("boat") && text.contains("lamp") && text.contains("/my2026"));
    }
}
