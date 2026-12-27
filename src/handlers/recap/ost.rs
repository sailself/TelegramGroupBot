//! On-demand group 2026 OST playback and generation. Lyrics stay inside Telegram.

use std::collections::VecDeque;
use std::sync::Mutex;
use std::time::{Duration, Instant};

use anyhow::{bail, ensure, Result};
use teloxide::prelude::*;
use teloxide::types::{
    CallbackQueryId, FileId, InlineKeyboardButton, InputFile, InputRichBlock,
    InputRichBlockDetails, InputRichBlockFooter, InputRichBlockParagraph,
    InputRichBlockSectionHeading, InputRichMessage, MaybeInaccessibleMessage, MessageId,
    ReplyParameters, RichText, ThreadId,
};
use teloxide::RequestError;
use tokio::time::timeout;
use tracing::warn;

use crate::config::CONFIG;
use crate::handlers::responses::interactive::no_link_preview;
use crate::recaps::{CachedOst, Report, Scope};
use crate::state::AppState;
use crate::utils::telegram::run_with_status_message;

use super::delivery;

const CALLBACK_DATA: &str = "recap:ost";
const LABEL_PLAY: &str = "🎵 播放本群 2026 片尾曲";
const LABEL_GENERATE: &str = "🎵 生成本群 2026 片尾曲";
const AUDIO_MP3_FILE: &str = "group_2026_ost.mp3";
const AUDIO_WAV_FILE: &str = "group_2026_ost.wav";
const AUDIO_PERFORMER: &str = "2026 年度回顾";
const LYRICS_SUMMARY: &str = "📜 2026 片尾曲歌词";
const LYRICS_EMPTY: &str = "（本次生成未返回文字歌词）";
const NOTES_SUMMARY: &str = "🎼 编曲手记";
const STATUS_GENERATING: &str = "🎵 正在为本群谱写 2026 片尾曲（约需 30–60 秒）…";
const OST_FAILURE: &str = "未能生成本群片尾曲，请稍后再试。";

const REPLAY_COOLDOWN: Duration = Duration::from_secs(30);
const GEN_CHAT_COOLDOWN: Duration = Duration::from_secs(120);
const GEN_WINDOW: Duration = Duration::from_secs(3600);
const MAX_GEN_PER_HOUR: usize = 6;
const OST_GEN_TIMEOUT: Duration = Duration::from_secs(180);
const API_WAIT: Duration = Duration::from_secs(12);
const UPLOAD_WAIT: Duration = Duration::from_secs(90);

static REPLAYS: Mutex<VecDeque<(Instant, i64)>> = Mutex::new(VecDeque::new());
static GENERATIONS: Mutex<VecDeque<(Instant, i64)>> = Mutex::new(VecDeque::new());

struct LyricsCard {
    rich: InputRichMessage,
    plain: String,
}

#[derive(Clone, Copy)]
struct Target {
    chat: ChatId,
    reply_to: MessageId,
    thread_id: Option<ThreadId>,
}

enum AudioSendError {
    Telegram(RequestError),
    Timeout,
    Withdrawn,
}

fn replay_ready_in(replays: &mut VecDeque<(Instant, i64)>, chat_id: i64, now: Instant) -> bool {
    replays.retain(|(time, _)| now.duration_since(*time) < REPLAY_COOLDOWN);
    !replays.iter().any(|(_, id)| *id == chat_id)
}

fn record_replay_in(replays: &mut VecDeque<(Instant, i64)>, chat_id: i64, now: Instant) {
    replays.retain(|(time, id)| now.duration_since(*time) < REPLAY_COOLDOWN && *id != chat_id);
    replays.push_back((now, chat_id));
}

fn reserve_generation_in(
    attempts: &mut VecDeque<(Instant, i64)>,
    chat_id: i64,
    now: Instant,
) -> bool {
    attempts.retain(|(time, _)| now.duration_since(*time) < GEN_WINDOW);
    if attempts.len() >= MAX_GEN_PER_HOUR
        || attempts
            .iter()
            .any(|(time, id)| *id == chat_id && now.duration_since(*time) < GEN_CHAT_COOLDOWN)
    {
        return false;
    }
    attempts.push_back((now, chat_id));
    true
}

fn replay_ready(chat_id: i64, now: Instant) -> bool {
    let mut replays = REPLAYS.lock().unwrap_or_else(|err| err.into_inner());
    replay_ready_in(&mut replays, chat_id, now)
}

fn record_replay(chat_id: i64, now: Instant) {
    let mut replays = REPLAYS.lock().unwrap_or_else(|err| err.into_inner());
    record_replay_in(&mut replays, chat_id, now);
}

fn reserve_generation(chat_id: i64, now: Instant) -> bool {
    let mut attempts = GENERATIONS.lock().unwrap_or_else(|err| err.into_inner());
    reserve_generation_in(&mut attempts, chat_id, now)
}

fn is_mp3_mime(mime: &str) -> bool {
    let trimmed = mime.trim();
    trimmed.eq_ignore_ascii_case("audio/mpeg") || trimmed.eq_ignore_ascii_case("audio/mp3")
}

fn audio_file_name(is_audio: bool) -> &'static str {
    if is_audio {
        AUDIO_MP3_FILE
    } else {
        AUDIO_WAV_FILE
    }
}

fn track_title(report_title: &str) -> String {
    let trimmed = report_title.trim();
    if trimmed.is_empty() {
        "2026 片尾曲".to_owned()
    } else {
        format!("{trimmed} · 2026 片尾曲")
    }
}

fn paragraph(text: &str) -> InputRichBlock {
    InputRichBlock::Paragraph(InputRichBlockParagraph {
        text: RichText::Plain(text.to_owned()),
    })
}

fn build_lyrics_card(title: &str, ost: &CachedOst) -> LyricsCard {
    let trimmed_title = title.trim();
    let heading = if trimmed_title.is_empty() {
        "🎵 2026 片尾曲".to_owned()
    } else {
        format!("🎵 {trimmed_title} · 片尾曲")
    };
    let lyrics = ost.lyrics_text.trim();
    let lyrics_body = if lyrics.is_empty() {
        LYRICS_EMPTY
    } else {
        lyrics
    };

    let mut blocks = vec![
        InputRichBlock::SectionHeading(InputRichBlockSectionHeading {
            text: RichText::Plain(heading.clone()),
            size: 1,
        }),
        InputRichBlock::Details(InputRichBlockDetails {
            summary: RichText::Plain(LYRICS_SUMMARY.to_owned()),
            blocks: vec![paragraph(lyrics_body)],
            is_open: false,
        }),
    ];
    let mut plain_parts = vec![heading, format!("{LYRICS_SUMMARY}\n{lyrics_body}")];

    let notes = ost.notes_text.trim();
    if !notes.is_empty() {
        blocks.push(InputRichBlock::Details(InputRichBlockDetails {
            summary: RichText::Plain(NOTES_SUMMARY.to_owned()),
            blocks: vec![paragraph(notes)],
            is_open: false,
        }));
        plain_parts.push(format!("{NOTES_SUMMARY}\n{notes}"));
    }

    let model = ost.model_used.trim();
    if !model.is_empty() {
        let footer = format!("Generated by {model}");
        blocks.push(InputRichBlock::Footer(InputRichBlockFooter {
            text: RichText::Plain(footer.clone()),
        }));
        plain_parts.push(footer);
    }

    LyricsCard {
        rich: InputRichMessage::blocks(blocks).skip_entity_detection(true),
        plain: plain_parts.join("\n\n"),
    }
}

fn extract_audio_file_id(msg: &Message, is_audio: bool) -> Option<String> {
    let audio_id = || msg.audio().map(|a| a.file.id.0.clone());
    let doc_id = || msg.document().map(|d| d.file.id.0.clone());
    let id = if is_audio {
        audio_id().or_else(doc_id)
    } else {
        doc_id().or_else(audio_id)
    };
    id.filter(|value| !value.trim().is_empty())
}

fn cached_audio_is_audio(msg: &Message, requested_is_audio: bool) -> bool {
    if requested_is_audio {
        msg.audio().is_some() || msg.document().is_none()
    } else {
        msg.document().is_none() && msg.audio().is_some()
    }
}

pub(super) async fn ost_button(
    state: &AppState,
    report: &Report,
    bot_id: u64,
) -> Option<InlineKeyboardButton> {
    if report.key.scope_kind != Scope::Group
        || !CONFIG.gemini_api_available()
        || CONFIG.gemini.music_model.trim().is_empty()
        || report
            .content
            .song_prompt
            .as_deref()
            .is_none_or(|p| p.trim().is_empty())
    {
        return None;
    }
    let cached = state
        .recaps
        .cached_ost(report, bot_id)
        .await
        .ok()
        .flatten()
        .is_some();
    let label = if cached { LABEL_PLAY } else { LABEL_GENERATE };
    Some(InlineKeyboardButton::callback(label, CALLBACK_DATA))
}

async fn answer_alert(bot: &Bot, query_id: CallbackQueryId, text: &str) {
    let _ = timeout(
        API_WAIT,
        bot.answer_callback_query(query_id)
            .text(text)
            .show_alert(true),
    )
    .await;
}

async fn answer_toast(bot: &Bot, query_id: CallbackQueryId, text: &str) {
    let _ = timeout(API_WAIT, bot.answer_callback_query(query_id).text(text)).await;
}

#[allow(clippy::too_many_arguments)]
async fn send_audio_request(
    bot: &Bot,
    state: &AppState,
    report: &Report,
    target: Target,
    file: InputFile,
    title: &str,
    is_audio: bool,
    wait: Duration,
) -> Result<Message, AudioSendError> {
    let mut retries = 0;
    loop {
        if !matches!(state.recaps.current(report).await, Ok(true)) {
            return Err(AudioSendError::Withdrawn);
        }
        let reply = ReplyParameters::new(target.reply_to).allow_sending_without_reply();
        let outcome = if is_audio {
            let mut req = bot
                .send_audio(target.chat, file.clone())
                .title(track_title(title))
                .performer(AUDIO_PERFORMER)
                .reply_parameters(reply);
            if let Some(thread) = target.thread_id {
                req = req.message_thread_id(thread);
            }
            timeout(wait, req).await
        } else {
            let mut req = bot
                .send_document(target.chat, file.clone())
                .reply_parameters(reply);
            if let Some(thread) = target.thread_id {
                req = req.message_thread_id(thread);
            }
            timeout(wait, req).await
        };
        match outcome {
            Ok(Ok(message)) => return Ok(message),
            Ok(Err(error)) => {
                let Some(delay) = delivery::safe_retry_delay(&error, retries) else {
                    return Err(AudioSendError::Telegram(error));
                };
                retries += 1;
                tokio::time::sleep(delay).await;
            }
            Err(_) => return Err(AudioSendError::Timeout),
        }
    }
}

async fn send_cached_audio(
    bot: &Bot,
    state: &AppState,
    report: &Report,
    target: Target,
    title: &str,
    ost: &CachedOst,
) -> Result<Message, AudioSendError> {
    let file = InputFile::file_id(FileId(ost.file_id.clone()));
    send_audio_request(
        bot,
        state,
        report,
        target,
        file,
        title,
        ost.is_audio,
        API_WAIT,
    )
    .await
}

async fn send_uploaded_audio(
    bot: &Bot,
    state: &AppState,
    report: &Report,
    target: Target,
    title: &str,
    audio_bytes: Vec<u8>,
    is_audio: bool,
) -> Result<Message, AudioSendError> {
    let file = InputFile::memory(audio_bytes).file_name(audio_file_name(is_audio));
    send_audio_request(
        bot,
        state,
        report,
        target,
        file,
        title,
        is_audio,
        UPLOAD_WAIT,
    )
    .await
}

async fn send_plain_chunk(
    bot: &Bot,
    state: &AppState,
    report: &Report,
    target: Target,
    text: &str,
) -> Result<bool> {
    let mut retries = 0;
    loop {
        if !state.recaps.current(report).await? {
            return Ok(false);
        }
        let reply = ReplyParameters::new(target.reply_to).allow_sending_without_reply();
        let mut req = bot
            .send_message(target.chat, text.to_owned())
            .reply_parameters(reply)
            .link_preview_options(no_link_preview());
        if let Some(thread) = target.thread_id {
            req = req.message_thread_id(thread);
        }
        match timeout(API_WAIT, req).await {
            Ok(Ok(_)) => return Ok(true),
            Ok(Err(error)) => {
                let Some(delay) = delivery::safe_retry_delay(&error, retries) else {
                    bail!("group OST lyrics text delivery failed");
                };
                retries += 1;
                tokio::time::sleep(delay).await;
            }
            Err(_) => bail!("group OST lyrics text delivery timed out"),
        }
    }
}

async fn send_lyrics(
    bot: &Bot,
    state: &AppState,
    report: &Report,
    target: Target,
    card: &LyricsCard,
) -> Result<()> {
    let mut retries = 0;
    loop {
        if !state.recaps.current(report).await? {
            return Ok(());
        }
        let reply = ReplyParameters::new(target.reply_to).allow_sending_without_reply();
        let mut req = bot
            .send_rich_message(target.chat, card.rich.clone())
            .reply_parameters(reply);
        if let Some(thread) = target.thread_id {
            req = req.message_thread_id(thread);
        }
        match timeout(API_WAIT, req).await {
            Ok(Ok(_)) => return Ok(()),
            Ok(Err(error)) if delivery::rejected_format(&error) => break,
            Ok(Err(error)) => {
                let Some(delay) = delivery::safe_retry_delay(&error, retries) else {
                    bail!("group OST lyrics delivery failed");
                };
                retries += 1;
                tokio::time::sleep(delay).await;
            }
            Err(_) => bail!("group OST lyrics delivery timed out"),
        }
    }
    for part in delivery::chunks(&card.plain, delivery::PLAIN_FALLBACK_LIMIT) {
        if !send_plain_chunk(bot, state, report, target, part).await? {
            return Ok(());
        }
    }
    Ok(())
}

async fn send_status(
    bot: &Bot,
    state: &AppState,
    report: &Report,
    target: Target,
    text: &str,
) -> Result<Option<MessageId>> {
    let mut retries = 0;
    loop {
        if !state.recaps.current(report).await? {
            return Ok(None);
        }
        let reply = ReplyParameters::new(target.reply_to).allow_sending_without_reply();
        let mut req = bot
            .send_message(target.chat, text.to_owned())
            .reply_parameters(reply);
        if let Some(thread) = target.thread_id {
            req = req.message_thread_id(thread);
        }
        match timeout(API_WAIT, req).await {
            Ok(Ok(sent)) => {
                ensure!(
                    sent.chat.id == target.chat && sent.id.0 > 0,
                    "invalid OST status message"
                );
                return Ok(Some(sent.id));
            }
            Ok(Err(error)) => {
                let Some(delay) = delivery::safe_retry_delay(&error, retries) else {
                    bail!("group OST status delivery failed");
                };
                retries += 1;
                tokio::time::sleep(delay).await;
            }
            Err(_) => bail!("group OST status delivery timed out"),
        }
    }
}

pub(super) async fn callback(bot: Bot, state: AppState, query: CallbackQuery) -> Result<()> {
    let user = i64::try_from(query.from.id.0).unwrap_or_default();
    let msg = match (query.message, query.data.as_deref()) {
        (Some(MaybeInaccessibleMessage::Regular(msg)), Some(CALLBACK_DATA))
            if user > 0 && !query.from.is_bot && msg.chat.id.0 < 0 =>
        {
            msg
        }
        _ => {
            answer_alert(&bot, query.id, "无法在此操作本群片尾曲。").await;
            return Ok(());
        }
    };
    let key = super::group(msg.chat.id.0);
    if !super::permitted(user, key) {
        answer_alert(&bot, query.id, "当前无法播放本群片尾曲。").await;
        return Ok(());
    }
    if !CONFIG.gemini_api_available() || CONFIG.gemini.music_model.trim().is_empty() {
        answer_alert(&bot, query.id, "片尾曲功能当前未启用。").await;
        return Ok(());
    }

    let bot_id = u64::try_from(state.bot_user_id)?;
    let Some(report) = state.recaps.lookup(key).await? else {
        answer_alert(&bot, query.id, "本群暂未配置片尾曲。").await;
        return Ok(());
    };
    let Some(song_prompt) = report
        .content
        .song_prompt
        .as_deref()
        .map(str::trim)
        .filter(|p| !p.is_empty())
        .map(str::to_owned)
    else {
        answer_alert(&bot, query.id, "本群暂未配置片尾曲。").await;
        return Ok(());
    };

    if !replay_ready(msg.chat.id.0, Instant::now()) {
        answer_alert(&bot, query.id, "片尾曲刚刚播放过，请稍后再点。").await;
        return Ok(());
    }
    answer_toast(&bot, query.id, "正在准备本群 2026 片尾曲…").await;

    let target = Target {
        chat: msg.chat.id,
        reply_to: msg.id,
        thread_id: msg.thread_id.filter(|_| msg.is_topic_message),
    };
    let _lock = state.recaps.lock_ost(target.chat.0).await;
    if !replay_ready(target.chat.0, Instant::now()) || !state.recaps.current(&report).await? {
        return Ok(());
    }

    let mut skip_cache = false;
    for _ in 0..2 {
        if !skip_cache {
            if let Some(ost) = state.recaps.cached_ost(&report, bot_id).await? {
                if !state.recaps.current(&report).await? {
                    return Ok(());
                }
                match send_cached_audio(&bot, &state, &report, target, &report.content.title, &ost)
                    .await
                {
                    Ok(_) => {
                        if !state.recaps.current(&report).await? {
                            return Ok(());
                        }
                        let card = build_lyrics_card(&report.content.title, &ost);
                        send_lyrics(&bot, &state, &report, target, &card).await?;
                        record_replay(target.chat.0, Instant::now());
                        return Ok(());
                    }
                    Err(AudioSendError::Withdrawn) => return Ok(()),
                    Err(AudioSendError::Telegram(err)) if delivery::invalid_photo(&err) => {
                        warn!(chat_id = target.chat.0, "Cached group OST file_id rejected");
                        skip_cache = true;
                        continue;
                    }
                    Err(_) => bail!("cached group OST delivery failed"),
                }
            }
        }

        if !state.recaps.current(&report).await? {
            return Ok(());
        }
        if !reserve_generation(target.chat.0, Instant::now()) {
            let _ = super::notice(&bot, target.chat, "片尾曲生成过于频繁，请稍后再试。").await;
            return Ok(());
        }
        let _permit = state.acquire_heavy_command_permit().await;
        if !state.recaps.current(&report).await? {
            return Ok(());
        }
        let Some(status_id) = send_status(&bot, &state, &report, target, STATUS_GENERATING).await?
        else {
            return Ok(());
        };
        let bot_ref = &bot;
        let state_ref = &state;
        let report_ref = &report;
        let prompt_ref = song_prompt.as_str();
        return run_with_status_message(bot_ref, target.chat, status_id, OST_FAILURE, async {
            let generated = match timeout(
                OST_GEN_TIMEOUT,
                crate::llm::generate_music_with_lyria(prompt_ref, None),
            )
            .await
            {
                Ok(Ok(result)) => result,
                Ok(Err(_)) => {
                    warn!(chat_id = target.chat.0, "Group OST generation failed");
                    bail!("group OST generation failed");
                }
                Err(_) => {
                    warn!(chat_id = target.chat.0, "Group OST generation timed out");
                    bail!("group OST generation timed out");
                }
            };
            if !state_ref.recaps.current(report_ref).await? {
                let _ = timeout(API_WAIT, bot_ref.delete_message(target.chat, status_id)).await;
                return Ok(());
            }
            ensure!(
                !generated.audio_bytes.is_empty(),
                "group OST audio bytes are empty"
            );

            let is_audio = is_mp3_mime(&generated.audio_mime_type);
            let sent = match send_uploaded_audio(
                bot_ref,
                state_ref,
                report_ref,
                target,
                &report_ref.content.title,
                generated.audio_bytes,
                is_audio,
            )
            .await
            {
                Ok(sent) => sent,
                Err(AudioSendError::Withdrawn) => {
                    let _ = timeout(API_WAIT, bot_ref.delete_message(target.chat, status_id)).await;
                    return Ok(());
                }
                Err(_) => {
                    warn!(chat_id = target.chat.0, "Group OST upload failed");
                    bail!("group OST upload failed");
                }
            };

            let file_id = extract_audio_file_id(&sent, is_audio);
            let ost = CachedOst {
                file_id: file_id.clone().unwrap_or_default(),
                is_audio: cached_audio_is_audio(&sent, is_audio),
                lyrics_text: generated.lyrics_text,
                notes_text: generated.notes_text.unwrap_or_default(),
                model_used: generated.model_used,
            };
            if !state_ref.recaps.current(report_ref).await? {
                let _ = timeout(API_WAIT, bot_ref.delete_message(target.chat, status_id)).await;
                return Ok(());
            }
            let card = build_lyrics_card(&report_ref.content.title, &ost);
            if send_lyrics(bot_ref, state_ref, report_ref, target, &card)
                .await
                .is_err()
            {
                warn!(chat_id = target.chat.0, "Group OST lyrics delivery failed");
            }
            if file_id.is_some()
                && state_ref.recaps.current(report_ref).await?
                && state_ref
                    .recaps
                    .cache_ost(report_ref, bot_id, &ost)
                    .await
                    .is_err()
            {
                warn!(chat_id = target.chat.0, "Could not cache group OST");
            }
            record_replay(target.chat.0, Instant::now());
            let _ = timeout(API_WAIT, bot_ref.delete_message(target.chat, status_id)).await;
            Ok(())
        })
        .await;
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::recaps::{Content, Key};
    use crate::test_support::{response_with_status, ExpectedRequest, TestServer};
    use serde_json::{json, Value};

    fn sample_ost(notes: &str, model: &str) -> CachedOst {
        CachedOst {
            file_id: "ost_file_1".into(),
            is_audio: true,
            lyrics_text: "第一行歌词\n第二行歌词".into(),
            notes_text: notes.into(),
            model_used: model.into(),
        }
    }

    fn telegram(method: &str, status: u16, body: Vec<u8>) -> ExpectedRequest {
        ExpectedRequest::new(
            "POST",
            &format!("/bot123:test/{method}"),
            response_with_status(status, body),
        )
    }

    #[test]
    fn lyrics_card_folds_lyrics_and_notes_with_no_telegraph_links() {
        let card = build_lyrics_card("夜航群", &sample_ost("合成器与海浪声", "lyria-3-pro"));
        let rich = serde_json::to_value(&card.rich).unwrap();
        let blocks = rich["blocks"].as_array().unwrap();
        assert_eq!(blocks.len(), 4);
        assert_eq!(blocks[0]["type"], "heading");
        assert_eq!(blocks[0]["size"], 1);
        assert_eq!(blocks[0]["text"], "🎵 夜航群 · 片尾曲");

        assert_eq!(blocks[1]["type"], "details");
        assert_eq!(blocks[1]["summary"], LYRICS_SUMMARY);
        assert!(!blocks[1]
            .get("is_open")
            .and_then(Value::as_bool)
            .unwrap_or(false));
        assert_eq!(blocks[1]["blocks"][0]["type"], "paragraph");
        assert_eq!(blocks[1]["blocks"][0]["text"], "第一行歌词\n第二行歌词");

        assert_eq!(blocks[2]["type"], "details");
        assert_eq!(blocks[2]["summary"], NOTES_SUMMARY);
        assert!(!blocks[2]
            .get("is_open")
            .and_then(Value::as_bool)
            .unwrap_or(false));
        assert_eq!(blocks[2]["blocks"][0]["text"], "合成器与海浪声");

        assert_eq!(blocks[3]["type"], "footer");
        assert_eq!(blocks[3]["text"], "Generated by lyria-3-pro");

        let serialized = serde_json::to_string(&rich).unwrap();
        assert!(!serialized.contains("telegra.ph"));
        assert!(!card.plain.contains("telegra.ph"));
        assert!(card.plain.contains("🎵 夜航群 · 片尾曲"));
        assert!(card.plain.contains("第一行歌词\n第二行歌词"));
        assert!(card.plain.contains("合成器与海浪声"));
        assert!(card.plain.contains("Generated by lyria-3-pro"));
    }

    #[test]
    fn lyrics_card_omits_optional_sections_and_handles_empty_lyrics() {
        let ost = CachedOst {
            file_id: "ost_file_2".into(),
            is_audio: false,
            lyrics_text: "   ".into(),
            notes_text: " ".into(),
            model_used: "".into(),
        };
        let card = build_lyrics_card("  ", &ost);
        let rich = serde_json::to_value(&card.rich).unwrap();
        let blocks = rich["blocks"].as_array().unwrap();
        assert_eq!(blocks.len(), 2);
        assert_eq!(blocks[0]["text"], "🎵 2026 片尾曲");
        assert_eq!(blocks[1]["blocks"][0]["text"], LYRICS_EMPTY);
        assert!(card.plain.contains(LYRICS_EMPTY));
        assert!(!card.plain.contains(NOTES_SUMMARY));
        assert!(!card.plain.contains("Generated by"));
        assert!(!card.plain.contains("telegra.ph"));
    }

    #[test]
    fn replay_and_generation_windows_enforce_exact_boundaries() {
        let now = Instant::now();
        let mut replays = VecDeque::new();
        assert!(replay_ready_in(&mut replays, -1, now));
        record_replay_in(&mut replays, -1, now);
        assert!(!replay_ready_in(&mut replays, -1, now));
        assert!(!replay_ready_in(
            &mut replays,
            -1,
            now + Duration::from_secs(29)
        ));
        assert!(replay_ready_in(&mut replays, -2, now));
        assert!(replay_ready_in(&mut replays, -1, now + REPLAY_COOLDOWN));

        let mut generations = VecDeque::new();
        assert!(reserve_generation_in(&mut generations, -1, now));
        assert!(!reserve_generation_in(
            &mut generations,
            -1,
            now + Duration::from_secs(119)
        ));
        assert!(reserve_generation_in(
            &mut generations,
            -1,
            now + GEN_CHAT_COOLDOWN
        ));
        for chat in [-2, -3, -4, -5] {
            assert!(reserve_generation_in(
                &mut generations,
                chat,
                now + GEN_CHAT_COOLDOWN
            ));
        }
        assert!(!reserve_generation_in(
            &mut generations,
            -6,
            now + GEN_CHAT_COOLDOWN
        ));
        assert!(!reserve_generation_in(
            &mut generations,
            -6,
            now + Duration::from_secs(3599)
        ));
        assert!(reserve_generation_in(
            &mut generations,
            -6,
            now + GEN_WINDOW
        ));
    }

    #[test]
    fn mime_and_filename_helpers_distinguish_mp3_and_wav() {
        assert!(is_mp3_mime("audio/mpeg"));
        assert!(is_mp3_mime(" AUDIO/MP3 "));
        assert!(is_mp3_mime("Audio/Mpeg"));
        assert!(!is_mp3_mime("audio/wav"));
        assert!(!is_mp3_mime("audio/x-wav"));
        assert!(!is_mp3_mime(""));
        assert_eq!(audio_file_name(true), "group_2026_ost.mp3");
        assert_eq!(audio_file_name(false), "group_2026_ost.wav");
        assert_eq!(track_title("夜航群"), "夜航群 · 2026 片尾曲");
        assert_eq!(track_title("  "), "2026 片尾曲");
    }

    #[test]
    fn extract_audio_file_id_falls_back_across_audio_and_document() {
        let audio_msg: Message = serde_json::from_value(json!({
            "message_id": 1,
            "date": 100,
            "chat": { "id": -100, "type": "group", "title": "Group" },
            "audio": { "file_id": "aud_1", "file_unique_id": "u1", "duration": 90 }
        }))
        .unwrap();
        let doc_msg: Message = serde_json::from_value(json!({
            "message_id": 2,
            "date": 100,
            "chat": { "id": -100, "type": "group", "title": "Group" },
            "document": { "file_id": "doc_1", "file_unique_id": "u2" }
        }))
        .unwrap();
        assert_eq!(
            extract_audio_file_id(&audio_msg, true).as_deref(),
            Some("aud_1")
        );
        assert_eq!(
            extract_audio_file_id(&audio_msg, false).as_deref(),
            Some("aud_1")
        );
        assert!(cached_audio_is_audio(&audio_msg, false));
        assert_eq!(
            extract_audio_file_id(&doc_msg, false).as_deref(),
            Some("doc_1")
        );
        assert_eq!(
            extract_audio_file_id(&doc_msg, true).as_deref(),
            Some("doc_1")
        );
        assert!(!cached_audio_is_audio(&doc_msg, true));
    }

    #[tokio::test]
    async fn ost_button_hides_for_non_group_or_missing_prompt() {
        let state = AppState::new(
            crate::db::test_support::init_test_db("recap-ost-btn").await,
            42,
            "fixture_bot".into(),
        );
        let personal = Report {
            key: Key {
                scope_kind: Scope::UserGroup,
                chat_id: -100,
                user_id: 7,
            },
            edition_id: "e1".into(),
            content: Content {
                song_prompt: Some("dreamy synthpop".into()),
                ..Default::default()
            },
        };
        let empty_prompt = Report {
            key: Key {
                scope_kind: Scope::Group,
                chat_id: -100,
                user_id: 0,
            },
            edition_id: "e1".into(),
            content: Content {
                song_prompt: Some("   ".into()),
                ..Default::default()
            },
        };
        assert!(ost_button(&state, &personal, 42).await.is_none());
        assert!(ost_button(&state, &empty_prompt, 42).await.is_none());
        state.db.shutdown().await;
    }

    #[tokio::test]
    async fn cached_ost_delivery_sends_audio_and_rich_lyrics_without_telegraph() {
        let audio_resp = json!({
            "ok": true,
            "result": {
                "message_id": 20,
                "date": 100,
                "chat": { "id": -100, "type": "group", "title": "Group" },
                "audio": { "file_id": "ost_file_1", "file_unique_id": "u1", "duration": 120 }
            }
        });
        let rich_resp = json!({
            "ok": true,
            "result": {
                "message_id": 21,
                "date": 100,
                "chat": { "id": -100, "type": "group", "title": "Group" },
                "rich_message": { "blocks": [{ "type": "paragraph", "text": "Sent" }] }
            }
        });
        let server = TestServer::new(vec![
            telegram("SendAudio", 200, audio_resp.to_string().into_bytes())
                .with_body_fragment(b"ost_file_1")
                .with_body_fragment("2026 年度回顾".as_bytes())
                .with_body_fragment("夜航群 · 2026 片尾曲".as_bytes())
                .with_body_fragment(b"name=\"chat_id\"\r\n\r\n-100\r\n")
                .with_body_fragment(b"name=\"message_thread_id\"\r\n\r\n9\r\n"),
            telegram("SendRichMessage", 200, rich_resp.to_string().into_bytes())
                .with_body_fragment(br#""type":"details""#)
                .with_body_fragment(LYRICS_SUMMARY.as_bytes())
                .with_body_fragment("第一行歌词".as_bytes())
                .with_body_fragment("合成器与海浪声".as_bytes())
                .with_body_fragment(b"Generated by lyria-3-pro")
                .with_body_fragment(b"message_thread_id"),
        ]);
        let bot = Bot::new("123:test").set_api_url(server.base_url());
        let target = Target {
            chat: ChatId(-100),
            reply_to: MessageId(15),
            thread_id: Some(ThreadId(MessageId(9))),
        };
        let dir = tempfile::tempdir().unwrap();
        let mut state = AppState::new(
            crate::db::test_support::init_test_db("recap-ost-cached").await,
            42,
            "fixture_bot".into(),
        );
        state.recaps = std::sync::Arc::new(crate::recaps::RecapStore::new(dir.path().to_owned()));
        crate::recaps::tests::publish(dir.path(), "ost1", "夜航群", None).await;
        state.recaps.reload().await.unwrap();
        let report = state
            .recaps
            .lookup(super::super::group(-1))
            .await
            .unwrap()
            .unwrap();
        let ost = sample_ost("合成器与海浪声", "lyria-3-pro");
        assert!(
            send_cached_audio(&bot, &state, &report, target, "夜航群", &ost)
                .await
                .is_ok()
        );
        let card = build_lyrics_card("夜航群", &ost);
        send_lyrics(&bot, &state, &report, target, &card)
            .await
            .unwrap();
        server.join().unwrap();
        state.db.shutdown().await;
    }

    #[tokio::test]
    async fn lyrics_format_rejection_falls_back_to_plain_text_without_telegraph() {
        let dir = tempfile::tempdir().unwrap();
        let mut state = AppState::new(
            crate::db::test_support::init_test_db("recap-ost-fallback").await,
            42,
            "fixture_bot".into(),
        );
        state.recaps = std::sync::Arc::new(crate::recaps::RecapStore::new(dir.path().to_owned()));
        crate::recaps::tests::publish(dir.path(), "ost2", "夜航群", None).await;
        state.recaps.reload().await.unwrap();
        let report = state
            .recaps
            .lookup(super::super::group(-1))
            .await
            .unwrap()
            .unwrap();

        let reject = br#"{"ok":false,"error_code":400,"description":"Bad Request: rich messages are not supported"}"#;
        let text_resp = json!({
            "ok": true,
            "result": {
                "message_id": 22,
                "date": 100,
                "chat": { "id": -100, "type": "group", "title": "Group" },
                "text": "Sent"
            }
        });
        let server = TestServer::new(vec![
            telegram("SendRichMessage", 400, reject.to_vec()),
            telegram("SendMessage", 200, text_resp.to_string().into_bytes())
                .with_body_fragment(br#""is_disabled":true"#)
                .with_body_fragment("第一行歌词".as_bytes())
                .with_body_fragment("合成器与海浪声".as_bytes())
                .with_body_fragment(b"Generated by lyria-3-pro"),
        ]);
        let bot = Bot::new("123:test").set_api_url(server.base_url());
        let target = Target {
            chat: ChatId(-100),
            reply_to: MessageId(15),
            thread_id: Some(ThreadId(MessageId(9))),
        };
        let card = build_lyrics_card("夜航群", &sample_ost("合成器与海浪声", "lyria-3-pro"));
        send_lyrics(&bot, &state, &report, target, &card)
            .await
            .unwrap();
        server.join().unwrap();
        state.db.shutdown().await;
    }

    #[tokio::test]
    async fn send_lyrics_stops_when_group_is_withdrawn() {
        let dir = tempfile::tempdir().unwrap();
        let mut state = AppState::new(
            crate::db::test_support::init_test_db("recap-ost-withdrawn").await,
            42,
            "fixture_bot".into(),
        );
        state.recaps = std::sync::Arc::new(crate::recaps::RecapStore::new(dir.path().to_owned()));
        crate::recaps::tests::publish(dir.path(), "ost3", "夜航群", None).await;
        state.recaps.reload().await.unwrap();
        let report = state
            .recaps
            .lookup(super::super::group(-1))
            .await
            .unwrap()
            .unwrap();
        state
            .recaps
            .withdraw(super::super::group(-1))
            .await
            .unwrap();

        let server = TestServer::new(vec![]);
        let bot = Bot::new("123:test").set_api_url(server.base_url());
        let target = Target {
            chat: ChatId(-1),
            reply_to: MessageId(15),
            thread_id: None,
        };
        let card = build_lyrics_card("夜航群", &sample_ost("合成器与海浪声", "lyria-3-pro"));
        send_lyrics(&bot, &state, &report, target, &card)
            .await
            .unwrap();
        server.join().unwrap();
        state.db.shutdown().await;
    }

    #[tokio::test]
    async fn retry_after_stops_when_group_withdrawn_during_delay() {
        let retry_429 = br#"{"ok":false,"error_code":429,"description":"Too Many Requests: retry after 1","parameters":{"retry_after":1}}"#;
        let reject = br#"{"ok":false,"error_code":400,"description":"Bad Request: rich messages are not supported"}"#;

        // Audio retry path
        let dir1 = tempfile::tempdir().unwrap();
        let mut state1 = AppState::new(
            crate::db::test_support::init_test_db("recap-ost-retry-audio").await,
            42,
            "fixture_bot".into(),
        );
        state1.recaps = std::sync::Arc::new(crate::recaps::RecapStore::new(dir1.path().to_owned()));
        crate::recaps::tests::publish(dir1.path(), "ost_ra", "夜航群", None).await;
        state1.recaps.reload().await.unwrap();
        let report1 = state1
            .recaps
            .lookup(super::super::group(-1))
            .await
            .unwrap()
            .unwrap();

        let server1 = TestServer::new(vec![telegram("SendAudio", 429, retry_429.to_vec())]);
        let bot1 = Bot::new("123:test").set_api_url(server1.base_url());
        let target = Target {
            chat: ChatId(-1),
            reply_to: MessageId(15),
            thread_id: None,
        };
        let w1 = state1.clone();
        let t1 = tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(150)).await;
            w1.recaps.withdraw(super::super::group(-1)).await.unwrap();
        });
        let audio_res = send_cached_audio(
            &bot1,
            &state1,
            &report1,
            target,
            "夜航群",
            &sample_ost("合成器", "lyria-4"),
        )
        .await;
        t1.await.unwrap();
        assert!(matches!(audio_res, Err(AudioSendError::Withdrawn)));
        server1.join().unwrap();
        state1.db.shutdown().await;

        // Plain-text fallback retry path
        let dir2 = tempfile::tempdir().unwrap();
        let mut state2 = AppState::new(
            crate::db::test_support::init_test_db("recap-ost-retry-text").await,
            42,
            "fixture_bot".into(),
        );
        state2.recaps = std::sync::Arc::new(crate::recaps::RecapStore::new(dir2.path().to_owned()));
        crate::recaps::tests::publish(dir2.path(), "ost_rt", "夜航群", None).await;
        state2.recaps.reload().await.unwrap();
        let report2 = state2
            .recaps
            .lookup(super::super::group(-1))
            .await
            .unwrap()
            .unwrap();

        let server2 = TestServer::new(vec![
            telegram("SendRichMessage", 400, reject.to_vec()),
            telegram("SendMessage", 429, retry_429.to_vec()),
        ]);
        let bot2 = Bot::new("123:test").set_api_url(server2.base_url());
        let w2 = state2.clone();
        let t2 = tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(150)).await;
            w2.recaps.withdraw(super::super::group(-1)).await.unwrap();
        });
        let card = build_lyrics_card("夜航群", &sample_ost("合成器", "lyria-4"));
        send_lyrics(&bot2, &state2, &report2, target, &card)
            .await
            .unwrap();
        t2.await.unwrap();
        server2.join().unwrap();
        state2.db.shutdown().await;
    }
}
