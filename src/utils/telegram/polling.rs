//! Keep raw, unrecognized updates out of the dispatcher's error logs.

use futures_util::{stream::BoxStream, StreamExt};
use teloxide::types::{Update, UpdateKind};
use teloxide::update_listeners::{
    polling_default, AsUpdateStream, Polling, StatefulListener, UpdateListener,
};
use teloxide::{Bot, RequestError};

pub(crate) async fn safe_polling(bot: Bot) -> impl UpdateListener<Err = RequestError> {
    StatefulListener::new_with_hints(
        polling_default(bot).await,
        filtered_stream,
        UpdateListener::stop_token,
        Some(UpdateListener::hint_allowed_updates),
    )
}

fn filtered_stream(listener: &mut Polling<Bot>) -> BoxStream<'_, Result<Update, RequestError>> {
    listener
        .as_stream()
        .filter(|result| std::future::ready(keep_update(result)))
        .boxed()
}

fn keep_update(result: &Result<Update, RequestError>) -> bool {
    // Keep malformed payloads out of downstream error handlers even with library redaction.
    if matches!(result, Err(RequestError::InvalidJson { .. })) {
        tracing::warn!("Could not decode Telegram polling response");
        return false;
    }
    if let Ok(Update {
        id,
        kind: UpdateKind::Error(_),
    }) = result
    {
        tracing::warn!(update_id = id.0, "Skipping unsupported Telegram update");
        return false;
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use teloxide::types::UpdateId;

    #[test]
    fn raw_errors_do_not_reach_dispatcher_logging() {
        let update = Update {
            id: UpdateId(1),
            kind: UpdateKind::Error(serde_json::json!({"future_update": "private text"})),
        };
        assert!(!keep_update(&Ok(update)));
        let invalid = RequestError::InvalidJson {
            source: serde_json::from_str::<Update>("{}").unwrap_err().into(),
            raw: "private text".into(),
        };
        assert!(!keep_update(&Err(invalid)));
    }
}
