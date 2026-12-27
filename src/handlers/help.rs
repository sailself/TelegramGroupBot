//! Help, support, and start command handlers.

use anyhow::Result;
use teloxide::prelude::*;
use teloxide::types::{InlineKeyboardButton, InlineKeyboardMarkup, ParseMode, ReplyParameters};

use crate::config::CONFIG;
use crate::handlers::access::check_access_control;
use crate::utils::text::escape_html;

const HELP_PARSE_MODE: Option<ParseMode> = None;

fn filter_gemini_help_text(help_text: &str, gemini_available: bool) -> String {
    let mut text = help_text.to_string();
    if gemini_available {
        return text;
    }

    for command in ["vid", "mysong"] {
        let marker = format!("\n/{command} -");
        let Some(start) = text.find(&marker) else {
            continue;
        };
        let after_start = start + marker.len();
        let end = text[after_start..]
            .find("\n\n")
            .map(|offset| after_start + offset + 2)
            .unwrap_or(text.len());
        text.replace_range(start..end, "\n");
    }

    text
}

fn command_help_text() -> &'static str {
    r#"
TelegramGroupHelperBot 指令说明

/tldr - 汇总最近 N 条消息
用法：回复一条消息后发送 `/tldr`，会汇总从那条消息到现在的聊天内容。
也可以直接使用 `/tldr 50` 指定汇总最近 50 条消息。
同时启用 Gemini 和 Codex 时，会先让你选择使用哪个模型。点击摘要下方的话题、决定或待解问题可查看依据。

/catchup - 私下查看上次发言后错过的重点
用法：在群里发送 `/catchup`，必要时点按钮打开私人摘要。

/recap - 选择已发布的年度回顾（私聊含 2026 加密时光胶囊）
/group2026 - 查看本群的年度画卷（支持切换画风与生成片尾曲）
/my2026 - 领取你在当前聊天中的年度画像。群聊会直接在本群折叠回复，私聊保持保护模式；群聊与私聊分开统计。
发送 `/my2026 withdraw` 查看撤回说明。
/guess2026 - 开启本群 2026 年度趣味竞猜，支持 `/guess2026 [1-5] [--ranked]`

/vote - 发起匿名投票
回复相册发送 `/vote 哪张最合适？` 会直接发起图片投票。发送 `/vote` 则根据讨论生成草稿，确认后才发布。

/quiz - 根据群聊或指定内容出题
用法：`/quiz 3`，可指定 1–5 题。也可回复文字、图片、Telegraph 文章或 X 帖子。默认匿名；使用 `/quiz --ranked 3` 会公开投票并开启 30 分钟排行榜。

/factcheck - 对文字、图片、视频、音频消息做事实核查
用法：`/factcheck [要核查的内容]`
或选中一句话，引用回复 `/factcheck` 只核查该句。点击报告下方按钮，可私下查看补充说明和来源。
同时启用 Gemini 和 Codex 且两者都支持该内容时，会先让你选择模型。

/q - 提问或分析媒体内容
用法：`/q [你的问题]`，可引用选中的段落，也可回复摘要继续提问。私聊支持在生成时按停止。

/qc - 询问本群历史内容
用法：`/qc [你的问题]`

/qq - Quick Question（快问快答）
用法：`/qq [你的问题]`
跳过模型选择并优先简短回答；只在确有时效性需要时联网搜索一次。需要深入核实时请使用 `/q`。

/burn_baby_burn - 查看你在当前聊天里烧掉了多少 tokens
用法：`/burn_baby_burn`

/token_devourers - 查看本群最能吃 token 的排行榜
用法：`/token_devourers [1-20]`

/s - 搜索本群相关消息并返回直达链接
用法：`/s [搜索关键词]`，可翻页，点击结果下方的按钮可私下查看上下文。

/img - 用 Gemini 或 Codex gpt-image-2 生成或编辑图片；Codex 会自动决定尺寸
用法：`/img [描述]` 用于生成新图片
或回复一张图片后发送 `/img [描述]` 来编辑图片

/gif - 用 Codex 生成 GIF 动画，可回复静态图片或在图片标题中使用
用法：`/gif [描述]`。回复实况照片使用 `/gif --live` 可直接转成 GIF。

/image - 与 /img 相同；Gemini 可选分辨率和长宽比，Codex 可选图片尺寸
用法：`/image [描述]`，然后选择模型和生成尺寸；Gemini 长宽比可选择 Auto

/vid - 用 Gemini Omni 生成视频，可用图片或视频作为输入
用法：`/vid [提示词]`
回复图片/视频，或把 `/vid [提示词]` 写在图片、相册、视频的标题里：一张图片会被做成视频，两张图片作为首尾帧，最多六张图片作为参考，视频则按提示词编辑或续写。
模型选错模式时，可在提示词开头加 `--t2v`（文生视频）、`--i2v`（图生视频）、`--ref`（参考生成）、`--edit`（编辑）或 `--extend`（续写）来指定。

/profileme - 基于你在本群的聊天记录生成个人简介
用法：`/profileme`
或：`/profileme [简介风格说明]`

/mysong - 基于你在本群的聊天记录生成你的主题歌
用法：`/mysong`
或：`/mysong [风格、语言或额外要求]`

/paintme - 基于你在本群的聊天记录生成艺术形象
用法：`/paintme`

/portraitme - 基于你在本群的聊天记录生成肖像
用法：`/portraitme`

/support - 查看投喂信息
用法：`/support`

/help - 查看这份帮助说明

"#
}

#[allow(deprecated)]
pub async fn help_handler(bot: Bot, message: Message) -> Result<()> {
    if !check_access_control(&bot, &message, "help").await {
        return Ok(());
    }

    let help_text = command_help_text();
    let help_text = filter_gemini_help_text(help_text, CONFIG.gemini_api_available());

    let request = bot
        .send_message(message.chat.id, help_text)
        .reply_parameters(ReplyParameters::new(message.id));

    if let Some(parse_mode) = HELP_PARSE_MODE {
        request.parse_mode(parse_mode).await?;
    } else {
        request.await?;
    }

    Ok(())
}

pub async fn support_handler(bot: Bot, message: Message) -> Result<()> {
    if !check_access_control(&bot, &message, "support").await {
        return Ok(());
    }

    let support_message = escape_html(&CONFIG.telegram.support_message);

    let support_url = match reqwest::Url::parse(CONFIG.telegram.support_link.trim()) {
        Ok(url) => url,
        Err(_) => {
            bot.send_message(message.chat.id, support_message)
                .reply_parameters(ReplyParameters::new(message.id))
                .parse_mode(ParseMode::Html)
                .await?;
            return Ok(());
        }
    };

    let keyboard = InlineKeyboardMarkup::new(vec![vec![InlineKeyboardButton::url(
        "Support the bot",
        support_url,
    )]]);

    bot.send_message(message.chat.id, support_message)
        .reply_parameters(ReplyParameters::new(message.id))
        .reply_markup(keyboard)
        .parse_mode(ParseMode::Html)
        .await?;
    Ok(())
}

pub async fn start_handler(bot: Bot, message: Message) -> Result<()> {
    bot.send_message(
        message.chat.id,
        "Hello! I am TelegramGroupHelperBot. Use /help to see commands.",
    )
    .reply_parameters(ReplyParameters::new(message.id))
    .await?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn help_text_keeps_search_when_gemini_is_disabled() {
        let raw =
            "\n/s - search\nusage\n\n/vid - video\nusage\n\n/mysong - song\nusage\n\n/q - ask\n";
        let filtered = filter_gemini_help_text(raw, false);

        assert!(filtered.contains("/s -"));
        assert!(!filtered.contains("/vid -"));
        assert!(!filtered.contains("/mysong -"));
        assert!(filtered.contains("/q -"));
    }

    #[test]
    fn help_text_is_not_sent_with_markdown_parse_mode() {
        assert!(HELP_PARSE_MODE.is_none());
    }

    #[test]
    fn help_text_keeps_img2_and_vid2_hidden() {
        assert!(!command_help_text().contains("/img2"));
        assert!(!command_help_text().contains("/vid2"));
    }
}
