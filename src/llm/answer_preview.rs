//! A request-scoped preview of user-visible answer text. Providers signal
//! explicitly which protocol fields are safe to publish.

use std::future::Future;

use tokio::sync::watch;

const MAX_PREVIEW_UTF16: usize = 4096;

tokio::task_local! {
    static PREVIEW: watch::Sender<String>;
}

pub(crate) async fn with_preview<T>(
    sender: watch::Sender<String>,
    work: impl Future<Output = T>,
) -> T {
    PREVIEW.scope(sender, work).await
}

pub(super) fn enabled() -> bool {
    PREVIEW
        .try_with(|sender| !sender.is_closed())
        .unwrap_or(false)
}

/// Private QA keeps its answer-only contract even when Telegram declines
/// the draft or the selected provider returns a non-streaming response.
pub(super) fn requires_answer_text() -> bool {
    PREVIEW.try_with(|_| ()).is_ok()
}

pub(crate) fn reset() {
    let _ = PREVIEW.try_with(|sender| {
        sender.send_if_modified(|text| {
            let changed = !text.is_empty();
            text.clear();
            changed
        });
    });
}

/// Each HTTP attempt owns its prefix. Reset on a retry or a new tool-loop
/// turn, and retain only what Telegram can show.
pub(crate) struct PreviewText {
    sender: watch::Sender<String>,
    units: usize,
    full: bool,
    has_visible_text: bool,
}

impl PreviewText {
    pub(crate) fn begin() -> Option<Self> {
        let sender = PREVIEW.try_with(Clone::clone).ok()?;
        if sender.is_closed() {
            return None;
        }
        reset();
        Some(Self {
            sender,
            units: 0,
            full: false,
            has_visible_text: false,
        })
    }

    pub(super) fn can_grow(&self) -> bool {
        !self.full && !self.sender.is_closed()
    }

    pub(crate) fn push(&mut self, delta: &str) {
        if !self.can_grow() {
            return;
        }
        let mut end = 0;
        for (index, ch) in delta.char_indices() {
            if self.units + ch.len_utf16() > MAX_PREVIEW_UTF16 {
                self.full = true;
                break;
            }
            self.units += ch.len_utf16();
            self.has_visible_text |= !ch.is_whitespace();
            end = index + ch.len_utf8();
        }
        self.full |= self.units == MAX_PREVIEW_UTF16;
        if end > 0 {
            self.sender.send_if_modified(|text| {
                text.push_str(&delta[..end]);
                self.has_visible_text
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn preview_is_bounded_and_retry_starts_a_new_prefix() {
        let (tx, rx) = watch::channel(String::new());
        with_preview(tx, async {
            let mut first = PreviewText::begin().unwrap();
            first.push(&"a".repeat(MAX_PREVIEW_UTF16 - 1));
            first.push("🦀x");
            first.push("y");
            assert_eq!(rx.borrow().len(), MAX_PREVIEW_UTF16 - 1);
            assert!(!first.can_grow());
            let mut second = PreviewText::begin().unwrap();
            assert!(rx.borrow().is_empty());
            second.push("fresh");
            second.push(" answer");
            assert_eq!(&*rx.borrow(), "fresh answer");
        })
        .await;
        assert!(!enabled());
    }
}
