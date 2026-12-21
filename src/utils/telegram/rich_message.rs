//! Project Bot API rich messages into the text and file references used by handlers.

pub(crate) use teloxide::types::RichMention;
use teloxide::types::{FileId, MediaText, Message, MessageKind, RichMediaKind, RichMessageContent};

use crate::llm::media::MediaKind;

#[derive(Debug, Clone)]
pub(crate) struct RichMedia {
    pub file_id: FileId,
    /// MIME type supplied by Telegram for this file.
    pub mime_type: Option<String>,
    pub fallback_mime_type: Option<&'static str>,
    pub file_name: Option<String>,
    pub kind: Option<MediaKind>,
}

#[derive(Debug, Default, Clone)]
pub(crate) struct RichUpdate {
    pub message: Option<Vec<RichMedia>>,
    pub message_mentions: Vec<RichMention>,
    pub reply: Option<Vec<RichMedia>>,
}

impl RichUpdate {
    /// Expose projected text to existing command, history and link helpers.
    /// Only the incoming message and its direct reply supply attachments.
    pub(crate) fn project(mut message: Message) -> (Message, Self) {
        let mut rich = Self::default();
        if let MessageKind::Common(common) = &mut message.kind {
            if let Some(reply) = common.reply_to_message.as_deref_mut() {
                rich.reply = project_message(reply).map(|(media, _)| media);
            }
        }
        if let Some((media, mentions)) = project_message(&mut message) {
            rich.message = Some(media);
            rich.message_mentions = mentions;
        }
        (message, rich)
    }
}

/// Only an explicit selection on a local, direct reply narrows the request.
/// Telegram also synthesizes automatic quotes, which are often truncated.
pub(crate) fn manual_quote(message: &Message) -> Option<String> {
    message
        .reply_to_message()
        .filter(|reply| reply.chat.id == message.chat.id)?;
    let quote = message.quote().filter(|q| q.is_manual)?;
    let selected = quote
        .project_rich_texts()
        .map(|v| v.text)
        .filter(|v| !v.trim().is_empty())
        .unwrap_or_else(|| quote.text.clone());
    (!selected.trim().is_empty()).then_some(selected)
}

fn project_message(message: &mut Message) -> Option<(Vec<RichMedia>, Vec<RichMention>)> {
    let RichMessageContent {
        text,
        entities,
        media,
        mentions,
    } = message.rich_message()?.project();
    let MessageKind::Common(common) = &mut message.kind else {
        return None;
    };
    common.media_kind = teloxide::types::MediaKind::Text(MediaText {
        text,
        entities,
        link_preview_options: None,
    });
    Some((media.into_iter().map(RichMedia::from).collect(), mentions))
}

impl From<teloxide::types::RichMedia> for RichMedia {
    fn from(file: teloxide::types::RichMedia) -> Self {
        let (kind, fallback_mime_type) = match file.kind {
            RichMediaKind::Photo => (Some(MediaKind::Image), None),
            RichMediaKind::Animation | RichMediaKind::Video => {
                (Some(MediaKind::Video), Some("video/mp4"))
            }
            RichMediaKind::Audio => (Some(MediaKind::Audio), Some("audio/mpeg")),
            RichMediaKind::VoiceNote => (Some(MediaKind::Audio), Some("audio/ogg")),
            RichMediaKind::Document => (None, None),
        };
        Self {
            file_id: file.file_id,
            mime_type: file.mime_type,
            file_name: file.file_name,
            kind,
            fallback_mime_type,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{json, Value};
    use teloxide::types::{MessageEntityRef, Update, UpdateKind};

    fn decode_update(raw: Value) -> (Message, RichUpdate) {
        let update: Update = serde_json::from_value(raw).unwrap();
        let UpdateKind::Message(message) = update.kind else {
            panic!("expected a message")
        };
        RichUpdate::project(message)
    }

    fn project(mut fields: Value) -> (Message, RichUpdate) {
        fields["message_id"] = json!(1);
        fields["date"] = json!(1);
        fields["chat"] = json!({"id":5,"type":"private"});
        decode_update(json!({"update_id":1,"message":fields}))
    }

    #[test]
    fn manual_quote_prefers_rich_selection_and_ignores_automatic_previews() {
        let selected = |quote: Value| {
            let (message, _) = project(json!({
                "text":"/q","quote":quote,
                "reply_to_message":{"message_id":4,"date":1,"chat":{"id":5,"type":"private"},"text":"Full text"}
            }));
            manual_quote(&message)
        };
        assert_eq!(selected(json!({"text":"Full","position":0})), None);
        assert_eq!(
            selected(json!({"text":"text","position":5,"is_manual":true})).as_deref(),
            Some("text")
        );
        assert_eq!(
            selected(json!({"text":"","position":1,"is_manual":true,"rich_texts":["one","two"]}))
                .as_deref(),
            Some("one\ntwo")
        );
    }

    #[test]
    fn typed_updates_decode_regular_and_projected_messages() {
        let (message, rich) = decode_update(json!({
            "update_id": 1,
            "message": {"message_id": 1, "date": 1, "chat": {"id": 5, "type": "private"}, "text": "ordinary"}
        }));
        assert_eq!(message.text(), Some("ordinary"));
        assert!(rich.message.is_none());

        let (message, rich) = decode_update(json!({
            "update_id": 2,
            "message": {
                "message_id": 2, "date": 1, "chat": {"id": 5, "type": "private"}, "text": "/factcheck",
                "reply_to_message": {
                    "message_id": 1, "date": 1, "chat": {"id": 5, "type": "private"},
                    "rich_message": {"blocks": [
                        {"type": "paragraph", "text": "projected text"},
                        {"type": "document", "document": {"file_id": "reference"}}
                    ]}
                }
            }
        }));
        assert_eq!(message.text(), Some("/factcheck"));
        assert_eq!(
            message.reply_to_message().and_then(Message::text),
            Some("projected text")
        );
        assert_eq!(rich.reply.unwrap()[0].file_id.0, "reference");
    }

    #[test]
    fn projection_counts_utf16_offsets_and_keeps_newlines_inside_entities() {
        let message = json!({"rich_message": {"blocks": [
            {"type": "paragraph", "text": "🧭"},
            {"type": "table", "cells": [[
                {"text": "a"},
                {"text": {"type": "url", "text": "界🚀\n", "url": "https://example.org/"}}
            ]]}
        ]}});

        let (message, _) = project(message);

        let text = message.text().unwrap();
        assert_eq!(text, "🧭\na | 界🚀\n");
        let entities = message.entities().unwrap();
        assert_eq!(entities[0].offset, 7);
        assert_eq!(entities[0].length, 4);
        assert_eq!(MessageEntityRef::parse(text, entities)[0].text(), "界🚀\n");
    }

    #[test]
    fn projection_removes_only_the_generated_final_separator() {
        let message = json!({"rich_message": {"blocks": [
            {"type": "paragraph", "text": "first"},
            {"type": "paragraph", "text": "second"},
            {"type": "paragraph", "text": ""}
        ]}});

        let (message, _) = project(message);

        assert_eq!(message.text().unwrap(), "first\nsecond");
    }

    #[test]
    fn projection_keeps_attachment_mime_separate_from_the_block_fallback() {
        let message = json!({"rich_message": {"blocks": [
            {"type": "audio", "audio": {"file_id": "explicit", "mime_type": "audio/flac"}},
            {"type": "audio", "audio": {"file_id": "unspecified"}},
            {"type": "voice_note", "voice_note": {"file_id": "voice", "mime_type": ""}}
        ]}});

        let media = project(message).1.message.unwrap();

        assert_eq!(media[0].mime_type.as_deref(), Some("audio/flac"));
        assert_eq!(media[0].fallback_mime_type, Some("audio/mpeg"));
        assert_eq!(media[1].mime_type, None);
        assert_eq!(media[1].fallback_mime_type, Some("audio/mpeg"));
        assert_eq!(media[2].mime_type, None);
        assert_eq!(media[2].fallback_mime_type, Some("audio/ogg"));
    }
}
