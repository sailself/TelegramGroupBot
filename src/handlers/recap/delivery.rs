//! Recaps stay in Telegram. A transport or decode failure can mean Telegram
//! already accepted a message, so only explicit API rejections permit fallback.

mod art;
mod render;
#[cfg(test)]
mod tests;

use std::time::Duration;

use anyhow::{bail, ensure, Result};
use teloxide::{
    prelude::*,
    types::{
        FileId, InlineKeyboardMarkup, InputFile, InputRichMessage, MessageId, ReplyParameters,
        RichMediaKind, ThreadId,
    },
    ApiError, RequestError,
};

use crate::handlers::responses::interactive::no_link_preview;
use crate::recaps::{CachedMedia, Key, Motif, Report, Scope};
use crate::state::AppState;

pub(super) use art::{generate_with_prompt, reserve as reserve_art};
pub(super) use render::{chunks, style_card};

pub(super) const PLAIN_FALLBACK_LIMIT: usize = 4096;

/// Retry only when Telegram definitely did not accept the request: a failed
/// connection establishment or a short explicit flood wait. Never retry
/// timeouts, mid-body transport errors, or response decoding failures.
pub(super) fn safe_retry_delay(err: &RequestError, retries: u32) -> Option<Duration> {
    if retries >= 2 {
        return None;
    }
    match err {
        RequestError::Network(e) if e.is_connect() => Some(Duration::from_secs(1 << retries)),
        RequestError::RetryAfter(wait) if wait.duration().as_secs() <= 10 => Some(wait.duration()),
        _ => None,
    }
}

pub(super) struct Cover {
    pub file: InputFile,
    pub legend: Vec<Motif>,
    pub cached: bool,
}

struct Destination<'a> {
    bot: &'a Bot,
    state: &'a AppState,
    report: &'a Report,
    chat: ChatId,
    thread: Option<ThreadId>,
    reply_to: Option<MessageId>,
}

#[derive(Debug)]
enum SendError {
    Telegram(RequestError),
    Withdrawn,
}

fn matches_scope(key: Key, dest: ChatId) -> bool {
    match key.scope_kind {
        Scope::Group => key.user_id == 0 && key.chat_id < 0 && dest.0 == key.chat_id,
        Scope::UserGroup => key.chat_id < 0 && key.user_id > 0 && dest.0 == key.chat_id,
        Scope::UserPrivate => {
            key.chat_id == key.user_id && key.user_id > 0 && dest.0 == key.user_id
        }
    }
}

/// Preview only an offline, reviewed cover. No user profiles, generation,
/// destination selection or writes to the normal delivery cache.
pub(super) fn preview_card(
    content: &crate::recaps::Content,
    png: Vec<u8>,
) -> Result<InputRichMessage> {
    let cover =
        art::reviewed(png, content).ok_or_else(|| anyhow::anyhow!("invalid yearbook artwork"))?;
    Ok(render::story(content, Some(&cover), false, false).rich)
}

pub(super) fn cached_preview(report: &Report, media: CachedMedia) -> InputRichMessage {
    let cover = Cover {
        file: InputFile::file_id(FileId(media.file_id)),
        legend: media.legend,
        cached: true,
    };
    render::story(&report.content, Some(&cover), false, false).rich
}

#[allow(clippy::too_many_arguments)]
pub(super) async fn deliver(
    bot: &Bot,
    state: &AppState,
    thread_id: Option<ThreadId>,
    dest: ChatId,
    report: Report,
    reply_to: Option<MessageId>,
    reply_markup: Option<InlineKeyboardMarkup>,
    force_fold_sections: bool,
) -> Result<()> {
    ensure!(matches_scope(report.key, dest), "Invalid recap destination");
    ensure!(
        report.key.scope_kind != Scope::UserGroup || report.content.group_public,
        "UserGroup report not approved for group delivery"
    );
    let target = Destination {
        bot,
        state,
        report: &report,
        chat: dest,
        thread: thread_id,
        reply_to,
    };
    let bot_id = u64::try_from(state.bot_user_id)?;
    let store = &state.recaps;
    let _lock = store.lock(&report).await;
    let content = &report.content;
    let generate = report.key.scope_kind != Scope::Group && !content.image_prompt.trim().is_empty();
    let mut cover = store.cached(&report, bot_id).await?.map(|cached| Cover {
        file: InputFile::file_id(FileId(cached.file_id)),
        legend: cached.legend,
        cached: true,
    });

    // An expired Telegram reference can be replaced by a reviewed upload or
    // one new generation. Never loop back after submitting a fresh upload.
    loop {
        if cover.is_none() && content.art_sha256.is_some() {
            cover = store
                .art(&report)
                .await
                .ok()
                .flatten()
                .and_then(|bytes| art::reviewed(bytes, content));
        } else if cover.is_none() && generate {
            let _permit = state.acquire_heavy_command_permit().await;
            check(state, &report).await?;
            if art::reserve(report.key.user_id) {
                cover = art::generate(content).await;
            }
        }
        let story = render::story(
            content,
            cover.as_ref(),
            cover.is_none() && generate,
            force_fold_sections,
        );
        check(state, &report).await?;
        let result = match (target.rich(story.rich, reply_markup.as_ref()).await, &cover) {
            (Ok(None), Some(image)) => {
                check(state, &report).await?;
                target.photo(image.file.clone()).await.map(Some)
            }
            (Ok(Some(message)), _) => {
                save(state, &report, bot_id, cover.as_ref(), &message).await;
                return Ok(());
            }
            (other, _) => other,
        };
        let plain = match result {
            Ok(Some(message)) => {
                save(state, &report, bot_id, cover.as_ref(), &message).await;
                story.plain
            }
            Ok(None) => story.plain,
            Err(SendError::Withdrawn) => bail!("Recap is no longer available"),
            Err(SendError::Telegram(error)) if invalid_photo(&error) && cover.is_some() => {
                if cover.take().is_some_and(|image| image.cached) {
                    continue;
                }
                render::story(content, None, generate, force_fold_sections).plain
            }
            Err(SendError::Telegram(_)) => bail!("Recap delivery failed"),
        };
        let parts = render::chunks(&plain, PLAIN_FALLBACK_LIMIT);
        let last = parts.len().saturating_sub(1);
        for (index, part) in parts.into_iter().enumerate() {
            check(state, &report).await?;
            let markup = (index == last).then_some(reply_markup.as_ref()).flatten();
            target
                .text(part, index == 0, markup)
                .await
                .map_err(|err| match err {
                    SendError::Withdrawn => anyhow::anyhow!("Recap is no longer available"),
                    SendError::Telegram(_) => anyhow::anyhow!("Recap text delivery failed"),
                })?;
        }
        return Ok(());
    }
}

async fn save(
    state: &AppState,
    report: &Report,
    bot_id: u64,
    cover: Option<&Cover>,
    message: &Message,
) {
    let Some(image) = cover.filter(|image| !image.cached) else {
        return;
    };
    let Some(file_id) = photo_id(message) else {
        return;
    };
    let media = CachedMedia {
        file_id,
        legend: image.legend.clone(),
    };
    if !matches!(state.recaps.current(report).await, Ok(true)) {
        return;
    }
    // The store atomically checks the edition and withdrawal status before writing.
    if state.recaps.cache(report, bot_id, &media).await.is_err() {
        tracing::warn!("Could not cache recap media");
    }
}

async fn check(state: &AppState, report: &Report) -> Result<()> {
    if !state.recaps.current(report).await? {
        bail!("Recap is no longer available");
    }
    Ok(())
}

fn reply_params(id: MessageId) -> ReplyParameters {
    ReplyParameters::new(id).allow_sending_without_reply()
}

impl Destination<'_> {
    async fn rich(
        &self,
        story: InputRichMessage,
        reply_markup: Option<&InlineKeyboardMarkup>,
    ) -> Result<Option<Message>, SendError> {
        let mut retries = 0;
        loop {
            if !matches!(self.state.recaps.current(self.report).await, Ok(true)) {
                return Err(SendError::Withdrawn);
            }
            let mut request = self
                .bot
                .send_rich_message(self.chat, story.clone())
                .protect_content(self.chat.0 > 0);
            if let Some(thread) = self.thread {
                request = request.message_thread_id(thread);
            }
            if let Some(id) = self.reply_to {
                request = request.reply_parameters(reply_params(id));
            }
            if let Some(kb) = reply_markup {
                request = request.reply_markup(kb.clone());
            }
            match request.await {
                Ok(message) => return Ok(Some(message)),
                Err(error) if rejected_format(&error) => return Ok(None),
                Err(error) => {
                    let Some(delay) = safe_retry_delay(&error, retries) else {
                        return Err(SendError::Telegram(error));
                    };
                    retries += 1;
                    tokio::time::sleep(delay).await;
                }
            }
        }
    }

    async fn photo(&self, image: InputFile) -> Result<Message, SendError> {
        let mut retries = 0;
        loop {
            if !matches!(self.state.recaps.current(self.report).await, Ok(true)) {
                return Err(SendError::Withdrawn);
            }
            let mut request = self
                .bot
                .send_photo(self.chat, image.clone())
                .protect_content(self.chat.0 > 0);
            if let Some(thread) = self.thread {
                request = request.message_thread_id(thread);
            }
            if let Some(id) = self.reply_to {
                request = request.reply_parameters(reply_params(id));
            }
            match request.await {
                Ok(message) => return Ok(message),
                Err(error) => {
                    let Some(delay) = safe_retry_delay(&error, retries) else {
                        return Err(SendError::Telegram(error));
                    };
                    retries += 1;
                    tokio::time::sleep(delay).await;
                }
            }
        }
    }

    async fn text(
        &self,
        text: &str,
        include_reply: bool,
        reply_markup: Option<&InlineKeyboardMarkup>,
    ) -> Result<Message, SendError> {
        let mut retries = 0;
        loop {
            if !matches!(self.state.recaps.current(self.report).await, Ok(true)) {
                return Err(SendError::Withdrawn);
            }
            let mut request = self
                .bot
                .send_message(self.chat, text.to_owned())
                .protect_content(self.chat.0 > 0)
                .link_preview_options(no_link_preview());
            if let Some(thread) = self.thread {
                request = request.message_thread_id(thread);
            }
            if include_reply {
                if let Some(id) = self.reply_to {
                    request = request.reply_parameters(reply_params(id));
                }
            }
            if let Some(kb) = reply_markup {
                request = request.reply_markup(kb.clone());
            }
            match request.await {
                Ok(message) => return Ok(message),
                Err(error) => {
                    let Some(delay) = safe_retry_delay(&error, retries) else {
                        return Err(SendError::Telegram(error));
                    };
                    retries += 1;
                    tokio::time::sleep(delay).await;
                }
            }
        }
    }
}

pub(super) fn rejected_format(error: &RequestError) -> bool {
    matches!(
        error,
        RequestError::Api(
            ApiError::CantParseEntities(_)
                | ApiError::MessageIsTooLong
                | ApiError::MessageTextIsEmpty
        )
    ) || matches!(error, RequestError::Api(ApiError::Unknown(reason))
        if matches!(reason.as_str(),
            "Method Not Found" | "Bad Request: rich messages are unavailable"
            | "Bad Request: rich messages are not supported" | "Bad Request: rich message is too long")
            || reason.starts_with("Bad Request: can't parse rich message"))
}

pub(super) fn invalid_photo(error: &RequestError) -> bool {
    matches!(
        error,
        RequestError::Api(
            ApiError::WrongFileId | ApiError::WrongFileIdOrUrl | ApiError::FileIdInvalid
        )
    ) || matches!(error, RequestError::Api(ApiError::Unknown(reason))
            if matches!(reason.as_str(), "Bad Request: FILE_REFERENCE_EXPIRED"
                | "Bad Request: PHOTO_INVALID_DIMENSIONS" | "Bad Request: IMAGE_PROCESS_FAILED"))
}

pub(super) fn photo_id(message: &Message) -> Option<String> {
    if let Some(rich) = message.rich_message() {
        return rich
            .project()
            .media
            .into_iter()
            .find(|media| media.kind == RichMediaKind::Photo)
            .map(|media| media.file_id.0);
    }
    Some(message.photo()?.last()?.file.id.0.clone())
}
