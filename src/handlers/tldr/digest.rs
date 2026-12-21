use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;
use std::ops::Range;
use std::sync::Arc;
use std::time::Duration;

use anyhow::Result;
use parking_lot::Mutex;
use pulldown_cmark::{CodeBlockKind, Event, Parser, Tag};
use serde::{Deserialize, Deserializer};
use teloxide::prelude::*;
use teloxide::types::{EphemeralMessageId, InlineKeyboardButton, InlineKeyboardMarkup, MessageId};

use crate::agents::step::WallClock;
use crate::db::models::MessageRow;
use crate::handlers::access::{command_access_allowed, is_rate_limited, panel_open_limited};
use crate::handlers::responses::interactive::{
    answer_callback, open_private_panel, update_private_panel, update_private_response, PanelCache,
};
use crate::handlers::responses::ResponseContent;
use crate::llm::audit::callback_audit;
use crate::llm::resolved_model::{ModelCatalogSnapshot, ResolvedTextModel};
use crate::llm::text_model::ModelRequestCapabilities;
use crate::state::AppState;
use crate::utils::telegram::build_message_link;
use crate::utils::text::{escape_html, truncate_with_ellipsis};

const CALLBACK_PREFIX: &str = "digest:";
const MAX_ITEMS: usize = 4;
const MAX_SOURCES: usize = 3;
const MAX_FOLLOWUP_MESSAGES: usize = 100;
static DIGESTS: PanelCache<(ChatId, MessageId), Digest> = PanelCache::new();
static READERS: PanelCache<(ChatId, UserId, EphemeralMessageId), MessageId> = PanelCache::new();

struct CachedWindow {
    ids: Vec<i64>,
    response: Arc<ResponseContent>,
}

#[derive(Default)]
struct WindowJob {
    in_flight: tokio::sync::Mutex<()>,
    cached: Mutex<Option<CachedWindow>>,
}

impl WindowJob {
    fn response(&self, ids: Option<&[i64]>) -> Option<Arc<ResponseContent>> {
        let cached = self.cached.lock();
        let value = cached
            .as_ref()
            .filter(|window| ids.is_none_or(|ids| window.ids == ids))?;
        Some(Arc::clone(&value.response))
    }

    fn store(&self, ids: Vec<i64>, response: ResponseContent) -> Arc<ResponseContent> {
        let response = Arc::new(response);
        *self.cached.lock() = Some(CachedWindow {
            ids,
            response: Arc::clone(&response),
        });
        response
    }
}

#[derive(Clone, Copy)]
struct DigestWindow {
    earliest: i64,
    latest: i64,
    limit: i64,
}

#[derive(Clone, Copy)]
enum WindowAction {
    Earlier,
    Refresh,
}

impl WindowAction {
    fn job(self, digest: &Digest) -> &WindowJob {
        match self {
            Self::Earlier => &digest.earlier,
            Self::Refresh => &digest.refresh,
        }
    }

    fn parse(action: &str) -> Option<Self> {
        match action {
            "earlier" => Some(Self::Earlier),
            "refresh" => Some(Self::Refresh),
            _ => None,
        }
    }

    fn label(self) -> &'static str {
        match self {
            Self::Earlier => "上一个时段",
            Self::Refresh => "总结新消息",
        }
    }

    fn code(self) -> &'static str {
        match self {
            Self::Earlier => "earlier",
            Self::Refresh => "refresh",
        }
    }

    async fn messages(
        self,
        state: &AppState,
        chat: ChatId,
        window: DigestWindow,
    ) -> Result<Vec<MessageRow>> {
        match self {
            Self::Earlier => {
                state
                    .db
                    .select_messages_before_id(chat.0, window.earliest, window.limit + 1)
                    .await
            }
            Self::Refresh => {
                state
                    .db
                    .select_messages_from_id(chat.0, window.latest + 1, window.limit + 1)
                    .await
            }
        }
    }
}

#[derive(Clone, Copy)]
enum Section {
    Topics,
    Decisions,
    Questions,
}

impl Section {
    const ALL: [Self; 3] = [Self::Topics, Self::Decisions, Self::Questions];

    fn parse(code: &str) -> Option<Self> {
        match code {
            "t" => Some(Self::Topics),
            "d" => Some(Self::Decisions),
            "q" => Some(Self::Questions),
            _ => None,
        }
    }

    fn code(self) -> &'static str {
        match self {
            Self::Topics => "t",
            Self::Decisions => "d",
            Self::Questions => "q",
        }
    }

    fn label(self) -> &'static str {
        match self {
            Self::Topics => "主要话题",
            Self::Decisions => "已做决定",
            Self::Questions => "待解问题",
        }
    }
}

#[derive(Default, Deserialize)]
pub(super) struct Digest {
    #[serde(default, deserialize_with = "null_default")]
    topics: Vec<Item>,
    #[serde(default, deserialize_with = "null_default")]
    decisions: Vec<Item>,
    #[serde(default, deserialize_with = "null_default")]
    questions: Vec<Item>,
    #[serde(skip)]
    followup: String,
    #[serde(skip)]
    owner: i64,
    #[serde(skip)]
    window: Option<DigestWindow>,
    #[serde(skip)]
    earlier: WindowJob,
    #[serde(skip)]
    refresh: WindowJob,
}

fn null_default<'de, D, T>(deserializer: D) -> Result<T, D::Error>
where
    D: Deserializer<'de>,
    T: Deserialize<'de> + Default,
{
    Ok(Option::deserialize(deserializer)?.unwrap_or_default())
}

#[derive(Deserialize)]
struct Item {
    title: String,
    detail: String,
    #[serde(default, deserialize_with = "null_default")]
    message_ids: Vec<serde_json::Value>,
    #[serde(skip)]
    sources: Vec<Source>,
}

struct Source {
    id: i64,
    link: Option<String>,
    author: String,
    text: String,
    time: String,
}

fn split_footer(text: &str) -> Option<(Cow<'_, str>, String)> {
    // An actual top-level fenced block is required. A digest-looking line
    // quoted within another Markdown code block or blockquote remains prose.
    let mut depth = 0;
    let mut active = None;
    let mut footer = None;
    for (event, range) in Parser::new(text).into_offset_iter() {
        match event {
            Event::Start(tag) => {
                if depth == 0
                    && matches!(tag,
                        Tag::CodeBlock(CodeBlockKind::Fenced(info)) if info.trim().eq_ignore_ascii_case("digest")
                    )
                {
                    active = Some((range, String::new()));
                }
                depth += 1;
            }
            Event::Text(text) => {
                if let Some((_, payload)) = &mut active {
                    payload.push_str(&text);
                }
            }
            Event::End(tag) => {
                depth -= 1;
                if matches!(tag, Tag::CodeBlock(_)) && active.is_some() {
                    footer = active.take();
                }
            }
            _ => {}
        }
    }
    let (range, payload) = footer?;
    let before = text[..range.start].trim_end();
    let after = text[range.end..].trim_start();
    let body = match (before.is_empty(), after.is_empty()) {
        (true, _) => Cow::Borrowed(after),
        (_, true) => Cow::Borrowed(before),
        _ => Cow::Owned(format!("{before}\n\n{after}")),
    };
    Some((body, payload))
}

fn followup_limit(messages: usize, configured_limit: usize) -> i64 {
    let requested = if messages < 20 {
        super::TLDR_DEFAULT_MESSAGE_COUNT as usize
    } else {
        messages
    };
    requested
        .min(configured_limit)
        .clamp(1, MAX_FOLLOWUP_MESSAGES) as i64
}

impl Digest {
    pub(super) fn extract<'a>(
        text: &'a str,
        chat: ChatId,
        messages: &[MessageRow],
    ) -> (Cow<'a, str>, Self) {
        let Some((body, payload)) = split_footer(text) else {
            return (Cow::Borrowed(text), Self::default());
        };
        let mut digest = serde_json::from_str::<Self>(payload.trim()).unwrap_or_default();
        let sources: HashMap<_, _> = messages
            .iter()
            .filter(|row| row.chat_id == chat.0 && row.message_id > 0)
            .filter_map(|row| {
                row.text
                    .as_ref()
                    .filter(|text| !text.trim().is_empty())
                    .map(|text| (row.message_id, (row, text)))
            })
            .collect();
        for entries in [
            &mut digest.topics,
            &mut digest.decisions,
            &mut digest.questions,
        ] {
            entries.retain_mut(|item| {
                if item.title.trim().is_empty() || item.detail.trim().is_empty() {
                    return false;
                }
                item.title = truncate_with_ellipsis(item.title.trim(), 56);
                item.detail = truncate_with_ellipsis(item.detail.trim(), 240);
                for id in item
                    .message_ids
                    .drain(..)
                    .filter_map(|id| id.as_i64().or_else(|| id.as_str()?.trim().parse().ok()))
                {
                    if item.sources.iter().any(|source| source.id == id) {
                        continue;
                    }
                    if let Some((row, text)) = sources.get(&id) {
                        item.sources.push(Source {
                            id,
                            link: build_message_link(chat.0, id),
                            author: truncate_with_ellipsis(
                                row.username.as_deref().unwrap_or("Anonymous"),
                                48,
                            ),
                            text: truncate_with_ellipsis(text, 280),
                            time: row.date.format("%Y-%m-%d %H:%M UTC").to_string(),
                        });
                    }
                    if item.sources.len() >= MAX_SOURCES {
                        break;
                    }
                }
                !item.sources.is_empty()
            });
            entries.truncate(MAX_ITEMS);
        }
        (body, digest)
    }

    fn entries(&self, section: Section) -> &[Item] {
        match section {
            Section::Topics => &self.topics,
            Section::Decisions => &self.decisions,
            Section::Questions => &self.questions,
        }
    }

    fn markdown(&self) -> String {
        let mut output = String::new();
        for section in Section::ALL {
            let entries = self.entries(section);
            if entries.is_empty() {
                continue;
            }
            let _ = writeln!(output, "### {}\n", section.label());
            for item in entries {
                let _ = write!(output, "- {}", markdown_literal(&item.title));
                for source in &item.sources {
                    if let Some(link) = &source.link {
                        let _ = write!(output, " [↗](<{link}>)");
                    }
                }
                output.push('\n');
            }
            output.push('\n');
        }
        output
    }

    /// Scope folding to the generated detail. An empty range keeps the body
    /// readable when the model provides no usable digest to show above it.
    pub(super) fn compose_summary(
        &self,
        preface: &str,
        body: &str,
    ) -> Option<(String, Range<usize>)> {
        let digest = self.markdown();
        if digest.is_empty() && body.trim().is_empty() {
            return None;
        }
        let mut markdown = String::with_capacity(preface.len() + digest.len() + body.len());
        markdown.push_str(preface);
        markdown.push_str(&digest);
        let start = markdown.len();
        markdown.push_str(body);
        let end = if digest.is_empty() {
            start
        } else {
            markdown.len()
        };
        Some((markdown, start..end))
    }

    pub(super) fn publish(
        mut self,
        chat: ChatId,
        message: MessageId,
        owner: i64,
        summary: &str,
        messages: &[MessageRow],
    ) -> InlineKeyboardMarkup {
        let buttons: Vec<_> = Section::ALL
            .into_iter()
            .filter(|&section| !self.entries(section).is_empty())
            .map(|section| {
                InlineKeyboardButton::callback(
                    section.label(),
                    format!("{CALLBACK_PREFIX}{}", section.code()),
                )
            })
            .collect();
        let mut context = truncate_with_ellipsis(summary, 8_000);
        let mut seen = HashSet::new();
        for source in Section::ALL
            .into_iter()
            .flat_map(|section| self.entries(section))
            .flat_map(|item| &item.sources)
            .filter(|source| seen.insert(source.id))
            .take(8)
        {
            let _ = write!(
                context,
                "\n\n[Source message {}] {} · {}: {}",
                source.id, source.author, source.time, source.text
            );
        }
        self.followup = context;
        self.owner = owner;
        self.window = match (
            messages.iter().map(|row| row.message_id).min(),
            messages.iter().map(|row| row.message_id).max(),
        ) {
            (Some(earliest), Some(latest)) if earliest > 0 && latest < i64::MAX => {
                Some(DigestWindow {
                    earliest,
                    latest,
                    limit: followup_limit(messages.len(), super::CONFIG.agents.tldr_max_messages),
                })
            }
            _ => None,
        };
        let mut windows: Vec<_> = if self.window.is_some() {
            [WindowAction::Earlier, WindowAction::Refresh]
                .into_iter()
                .map(|action| {
                    InlineKeyboardButton::callback(
                        action.label(),
                        format!("{CALLBACK_PREFIX}{}", action.code()),
                    )
                })
                .collect()
        } else {
            Vec::new()
        };
        if owner > 0 && command_access_allowed(owner, chat.0, "vote") {
            windows.push(InlineKeyboardButton::callback(
                "生成投票草稿",
                "digest:vote",
            ));
        }
        DIGESTS.insert((chat, message), self);
        InlineKeyboardMarkup::new([buttons, windows].into_iter().filter(|row| !row.is_empty()))
    }

    fn section_panel(&self, section: Section) -> (String, InlineKeyboardMarkup) {
        let mut html = format!("<b>{}</b>", section.label());
        let mut buttons = Vec::new();
        for (index, item) in self.entries(section).iter().enumerate() {
            let _ = write!(
                html,
                "\n\n<b>{}. {}</b>\n{}",
                index + 1,
                escape_html(&item.title),
                escape_html(&item.detail)
            );
            buttons.push(InlineKeyboardButton::callback(
                format!("查看 {}", index + 1),
                format!("{CALLBACK_PREFIX}{}:{index}", section.code()),
            ));
        }
        (html, InlineKeyboardMarkup::new([buttons]))
    }

    fn item_panel(&self, section: Section, index: usize) -> Option<(String, InlineKeyboardMarkup)> {
        let item = self.entries(section).get(index)?;
        let mut html = format!(
            "<b>{}</b>\n{}\n\n<b>依据消息</b>",
            escape_html(&item.title),
            escape_html(&item.detail)
        );
        for source in &item.sources {
            let link = source
                .link
                .as_deref()
                .map(|url| format!("<a href=\"{}\">原消息</a>", escape_html(url)))
                .unwrap_or_else(|| format!("#{}", source.id));
            let _ = write!(
                html,
                "\n\n{} · {} · {link}\n{}",
                escape_html(&source.author),
                source.time,
                escape_html(&source.text)
            );
        }
        let keyboard = InlineKeyboardMarkup::new([[InlineKeyboardButton::callback(
            "‹ 返回",
            format!("{CALLBACK_PREFIX}{}", section.code()),
        )]]);
        Some((html, keyboard))
    }
}

pub(crate) fn digest_context(chat: ChatId, id: MessageId) -> Option<String> {
    DIGESTS
        .get((chat, id))
        .map(|digest| digest.followup.clone())
}

pub(super) fn remove_digest(chat: ChatId, id: MessageId) {
    DIGESTS.remove(&(chat, id));
}

fn markdown_literal(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for ch in text.chars() {
        if ch.is_ascii_punctuation() {
            out.push('\\');
        }
        out.push(if ch.is_control() { ' ' } else { ch });
    }
    out
}

pub(crate) async fn digest_callback(bot: Bot, state: AppState, query: CallbackQuery) -> Result<()> {
    let Some(message) = query.message.as_ref() else {
        return answer_callback(&bot, &query, "此摘要已过期。").await;
    };
    let chat = message.chat().id;
    let user = query.from.id;
    let Ok(reader) = i64::try_from(user.0) else {
        return answer_callback(&bot, &query, "你无法在此查看摘要。").await;
    };
    if !command_access_allowed(reader, chat.0, "tldr") {
        return answer_callback(&bot, &query, "你无法在此查看摘要。").await;
    }
    let source_panel = query
        .regular_message()
        .and_then(|msg| msg.ephemeral_message_id);
    let original = match source_panel {
        Some(private) => match READERS.get((chat, user, private)) {
            Some(original) => *original,
            _ => return answer_callback(&bot, &query, "此私人面板已过期。").await,
        },
        None => message.id(),
    };
    let Some(digest) = DIGESTS.get((chat, original)) else {
        return answer_callback(&bot, &query, "此摘要已过期。").await;
    };
    let data = query
        .data
        .as_deref()
        .unwrap_or_default()
        .strip_prefix(CALLBACK_PREFIX)
        .unwrap_or_default();
    if data == "vote" {
        if source_panel.is_some()
            || reader == 0
            || reader != digest.owner
            || !command_access_allowed(reader, chat.0, "vote")
        {
            return answer_callback(&bot, &query, "只有有权限的摘要请求者可以生成投票草稿。").await;
        }
        let Some(source) = query.regular_message() else {
            return answer_callback(&bot, &query, "此摘要已过期。").await;
        };
        if is_rate_limited(reader) {
            return answer_callback(&bot, &query, "请求太快，请稍后再试。").await;
        }
        answer_callback(&bot, &query, "正在创建投票草稿，发布前需要确认。").await?;
        return crate::handlers::social::digest_vote(
            &bot,
            &state,
            source,
            &query.from,
            &digest.followup,
        )
        .await;
    }
    if let Some(action) = WindowAction::parse(data) {
        if source_panel.is_some() || reader == 0 || reader != digest.owner {
            return answer_callback(&bot, &query, "只有请求摘要的人可以使用此按钮。").await;
        }
        let Some(window) = digest.window else {
            return answer_callback(&bot, &query, "此摘要选项不可用。").await;
        };
        let job = action.job(&digest);
        let Ok(in_flight) = job.in_flight.try_lock() else {
            return answer_callback(&bot, &query, "正在生成此摘要。").await;
        };
        if is_rate_limited(reader) {
            return answer_callback(&bot, &query, "请求太快，请稍后再试。").await;
        }
        let Some(panel) = open_private_panel(&bot, &query).await? else {
            return Ok(());
        };
        let response = summarize_window(&state, &query, chat, original, action, window, job)
            .await
            .unwrap_or_else(|error| {
                tracing::warn!("Digest window summarization failed: {error}");
                Arc::new(ResponseContent::new(
                    crate::utils::telegram::terminal_error_message(
                        &error,
                        "暂时无法生成摘要，请稍后再试。",
                    )
                    .0,
                ))
            });
        drop(in_flight);
        return update_private_response(&bot, &query, chat, panel, &response).await;
    }
    let (code, index) = data
        .split_once(':')
        .map_or((data, None), |(code, index)| (code, Some(index)));
    let Some(section) = Section::parse(code).filter(|&section| !digest.entries(section).is_empty())
    else {
        return answer_callback(&bot, &query, "此摘要选项不可用。").await;
    };
    let panel_content = match (source_panel, index) {
        (_, None) => Some(digest.section_panel(section)),
        (Some(_), Some(index)) => index
            .parse()
            .ok()
            .and_then(|index| digest.item_panel(section, index)),
        (None, Some(_)) => None,
    };
    let Some((html, keyboard)) = panel_content else {
        return answer_callback(&bot, &query, "此摘要选项不可用。").await;
    };
    let target = if let Some(private) = source_panel {
        answer_callback(&bot, &query, "").await?;
        private
    } else {
        if panel_open_limited(user) {
            return answer_callback(&bot, &query, "请求太快，请稍后再试。").await;
        }
        let Some(private) = open_private_panel(&bot, &query).await? else {
            return Ok(());
        };
        READERS.insert((chat, user, private), original);
        private
    };
    update_private_panel(&bot, &query, chat, target, html, Some(keyboard)).await
}

async fn summarize_window(
    state: &AppState,
    query: &CallbackQuery,
    chat: ChatId,
    original: MessageId,
    action: WindowAction,
    window: DigestWindow,
    job: &WindowJob,
) -> Result<Arc<ResponseContent>> {
    if matches!(action, WindowAction::Earlier) {
        if let Some(response) = job.response(None) {
            return Ok(response);
        }
    }
    match tokio::time::timeout(Duration::from_secs(1), state.db.flush_pending_writes()).await {
        Ok(Ok(())) => {}
        Ok(Err(error)) => {
            tracing::warn!("Could not flush messages before digest follow-up: {error}")
        }
        Err(_) => tracing::warn!("Timed out flushing messages before digest follow-up"),
    }
    let mut messages = action.messages(state, chat, window).await?;
    messages.sort_by_key(|message| message.message_id);
    let ids: Vec<_> = messages.iter().map(|message| message.message_id).collect();
    if let Some(response) = job.response(Some(&ids)) {
        return Ok(response);
    }
    if messages.is_empty() {
        return Ok(job.store(
            ids,
            ResponseContent::new(match action {
                WindowAction::Earlier => "没有已记录的更早消息。",
                WindowAction::Refresh => "这份摘要之后还没有已记录的新消息。",
            }),
        ));
    }
    let notice = if messages.len() > window.limit as usize {
        messages.drain(..messages.len() - window.limit as usize);
        Some(match action {
            WindowAction::Earlier => format!("仅总结该时段最近的 {} 条消息。", window.limit),
            WindowAction::Refresh => format!("仅总结最近 {} 条消息。", window.limit),
        })
    } else {
        None
    };
    let audit_context = callback_audit(state, &query.from, chat, original, "tldr", None).await;
    let mut snapshot = ModelCatalogSnapshot::load();
    let capabilities = ModelRequestCapabilities {
        require_tools: true,
        ..Default::default()
    };
    let id = snapshot.resolve_default(capabilities)?;
    let _permit = state.acquire_heavy_command_permit().await;
    let clock = WallClock::start();
    let model = clock
        .run(ResolvedTextModel::prepare(&id, &mut snapshot, None))
        .await?;
    let result = clock
        .run(super::tldr_single_call(
            &model,
            &messages,
            audit_context.as_ref(),
        ))
        .await;
    let (summary, label) = match result {
        Ok(response) => response,
        Err(error) => {
            let Some(stand_in) = model.quota_stand_in(&error, capabilities).await else {
                return Err(error);
            };
            WallClock::start()
                .run(super::tldr_single_call(
                    &stand_in.model,
                    &messages,
                    audit_context.as_ref(),
                ))
                .await?
        }
    };
    let (body, digest) = Digest::extract(&summary, chat, &messages);
    let preface = format!("## {}\n\n", action.label());
    let Some((text, detail_range)) = digest.compose_summary(&preface, &body) else {
        anyhow::bail!("empty digest window summary");
    };
    Ok(job.store(
        ids,
        ResponseContent::new(text)
            .with_digest_folding(detail_range)
            .with_notice(notice)
            .with_model(label),
    ))
}

#[cfg(test)]
mod tests {
    use chrono::Utc;

    use super::*;

    fn message(chat: ChatId, id: i64) -> MessageRow {
        MessageRow {
            message_id: id,
            chat_id: chat.0,
            user_id: None,
            username: Some("<Alice>".into()),
            text: Some("<source text>".into()),
            date: Utc::now(),
            reply_to_message_id: None,
            asks_ai: false,
            ai_command: None,
            is_synthetic_record: false,
        }
    }

    #[test]
    fn digest_rejects_unknown_and_cross_chat_sources_and_escapes_entries() {
        let chat = ChatId(-1001234567890);
        let text = "完整总结\n\n```digest\n{\"topics\":[{\"title\":\"**Topic**\",\"detail\":\"<details>\",\"message_ids\":[999,61,60,60]}],\"decisions\":[{\"title\":\"Not decided\",\"detail\":\"detail\",\"message_ids\":[61]}]}\n```";
        let (body, digest) =
            Digest::extract(text, chat, &[message(chat, 60), message(ChatId(1), 61)]);
        assert_eq!(body, "完整总结");
        assert_eq!(digest.topics[0].sources.len(), 1);
        assert_eq!(digest.topics[0].sources[0].id, 60);
        assert!(digest.decisions.is_empty());
        assert!(digest.markdown().contains(r"\*\*Topic\*\*"));
        assert!(digest.markdown().contains("https://t.me/c/1234567890/60"));
        let (panel, _) = digest.item_panel(Section::Topics, 0).unwrap();
        assert!(panel.contains("&lt;details&gt;"));
        assert!(panel.contains("&lt;source text&gt;"));
    }

    #[test]
    fn malformed_footer_leaves_the_plain_summary_available() {
        let summary = "## 一、群聊主要内容汇总\n\n详细内容";
        let broken = format!("{summary}\n```digest\n{{broken");
        let (body, digest) = Digest::extract(&broken, ChatId(1), &[]);
        let (text, details) = digest.compose_summary("", &body).unwrap();
        assert_eq!(text, summary);
        assert!(details.is_empty());
    }

    #[test]
    fn detail_range_excludes_the_preface_source_digest_and_followup() {
        let chat = ChatId(-1001234567890);
        let summary = "## 一、群聊主要内容汇总\n\n详细内容\n\n## 二、主要参与者及其观点\n\n观点";
        let model_text = format!(
            "{summary}\n\n```digest\n{{\"topics\":[{0}],\"decisions\":[{0}],\"questions\":[{0}]}}\n```",
            r#"{"title":"话题","detail":"细节","message_ids":[60]}"#,
        );
        let (body, digest) = Digest::extract(&model_text, chat, &[message(chat, 60)]);
        let preface = "## 上一个时段\n\n";
        let footer = "\n\n回复这条消息并使用 `/q 你的问题`，可以继续追问。";
        let (mut markdown, details) = digest.compose_summary(preface, &body).unwrap();
        markdown.push_str(footer);

        let visible = &markdown[..details.start];
        assert!(visible.starts_with(preface));
        let topics = visible.find("### 主要话题\n").unwrap();
        let decisions = visible.find("### 已做决定\n").unwrap();
        let questions = visible.find("### 待解问题\n").unwrap();
        assert!(topics < decisions && decisions < questions);
        assert!(visible.contains("https://t.me/c/1234567890/60"));
        assert_eq!(&markdown[details.clone()], summary);
        assert_eq!(&markdown[details.end..], footer);
    }

    #[test]
    fn title_alone_is_not_a_window_summary() {
        assert!(Digest::default()
            .compose_summary("## 总结新消息\n\n", " \n")
            .is_none());
    }
}
