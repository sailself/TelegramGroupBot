use std::time::Duration;

use anyhow::{anyhow, Result};
use serde::Deserialize;
use tracing::info;

use crate::utils::http::get_http_client;

pub(crate) const TELEGRAPH_HOSTS: &[&str] = &["telegra.ph", "graph.org"];

#[derive(Debug, Deserialize)]
struct TelegraphResponse {
    ok: bool,
    result: Option<TelegraphResult>,
    error: Option<String>,
}

#[derive(Debug, Deserialize)]
struct TelegraphResult {
    content: Option<Vec<serde_json::Value>>,
}

#[derive(Debug, Default, Clone)]
pub struct TelegraphContent {
    pub text_content: String,
    pub image_urls: Vec<String>,
    pub video_urls: Vec<String>,
}

pub async fn extract_telegraph_content(url: &str) -> Result<TelegraphContent> {
    info!("Starting Telegraph extraction for url: {}", url);
    let parsed =
        crate::utils::http::parse_https_allowlisted("Telegraph", url, Some(TELEGRAPH_HOSTS))?;
    let path = parsed.path().trim_start_matches('/');
    if path.is_empty() {
        return Err(anyhow!("Invalid Telegraph URL: Missing path component"));
    }

    let api_url = format!(
        "https://api.telegra.ph/getPage/{}?return_content=true",
        path
    );
    let client = get_http_client();
    let response = client
        .get(&api_url)
        .timeout(Duration::from_secs(15))
        .send()
        .await?;

    if !response.status().is_success() {
        return Err(anyhow!(
            "Telegraph API request failed with status {}",
            response.status()
        ));
    }

    let body = crate::utils::http::read_body_capped("Telegraph", response, 2 * 1024 * 1024).await?;
    let data = serde_json::from_slice::<TelegraphResponse>(&body)?;
    if !data.ok {
        return Err(anyhow!(
            "Telegraph API error: {}",
            crate::utils::text::external_failure_excerpt(
                &data.error.unwrap_or_else(|| "Unknown error".to_string())
            )
        ));
    }

    let nodes = data
        .result
        .and_then(|result| result.content)
        .unwrap_or_default();

    let mut content = TelegraphContent::default();
    let mut image_counter = 0;
    let mut video_counter = 0;

    use std::fmt::Write as _;

    fn process_nodes(
        nodes: &[serde_json::Value],
        content: &mut TelegraphContent,
        image_counter: &mut usize,
        video_counter: &mut usize,
        out: &mut String,
    ) {
        for node in nodes {
            if let Some(text) = node.as_str() {
                out.push_str(text);
                continue;
            }

            let Some(obj) = node.as_object() else {
                continue;
            };

            let tag = obj.get("tag").and_then(|v| v.as_str()).unwrap_or("");
            let children = obj
                .get("children")
                .and_then(|v| v.as_array())
                .map(Vec::as_slice)
                .unwrap_or(&[]);

            match tag {
                "img" => {
                    *image_counter += 1;
                    if let Some(src) = obj
                        .get("attrs")
                        .and_then(|v| v.get("src"))
                        .and_then(|v| v.as_str())
                    {
                        let url = if src.starts_with('/') {
                            format!("https://telegra.ph{}", src)
                        } else {
                            src.to_string()
                        };
                        content.image_urls.push(url);
                        let _ = write!(out, "[image_{image_counter}]");
                    }
                }
                "video" | "iframe" => {
                    *video_counter += 1;
                    if let Some(src) = obj
                        .get("attrs")
                        .and_then(|v| v.get("src"))
                        .and_then(|v| v.as_str())
                    {
                        let url = if src.starts_with("/embed/youtube") {
                            format!("https://www.youtube.com{}", src)
                        } else if src.starts_with("/embed/vimeo") {
                            format!("https://player.vimeo.com{}", src)
                        } else if src.starts_with('/') {
                            format!("https://telegra.ph{}", src)
                        } else {
                            src.to_string()
                        };
                        content.video_urls.push(url);
                        let _ = write!(out, "[video_{video_counter}]");
                    }
                }
                "figure" => {
                    process_nodes(children, content, image_counter, video_counter, out);
                    out.push('\n');
                }
                "p" | "a" | "li" | "h3" | "h4" | "em" | "strong" | "figcaption" | "blockquote"
                | "code" | "span" => {
                    process_nodes(children, content, image_counter, video_counter, out);
                    if matches!(tag, "p" | "h3" | "h4" | "li" | "blockquote") {
                        out.push('\n');
                    }
                }
                "br" => out.push('\n'),
                "hr" => out.push_str("\n---\n"),
                "ul" | "ol" => {
                    for child in children {
                        if let Some(child_tag) = child.get("tag").and_then(|v| v.as_str()) {
                            if child_tag == "li" {
                                let child_nodes = child
                                    .get("children")
                                    .and_then(|v| v.as_array())
                                    .map(Vec::as_slice)
                                    .unwrap_or(&[]);
                                out.push_str("- ");
                                process_nodes(
                                    child_nodes,
                                    content,
                                    image_counter,
                                    video_counter,
                                    out,
                                );
                                out.push('\n');
                                continue;
                            }
                        }
                        if let Some(child_nodes) = child.as_array() {
                            process_nodes(child_nodes, content, image_counter, video_counter, out);
                        } else {
                            process_nodes(
                                std::slice::from_ref(child),
                                content,
                                image_counter,
                                video_counter,
                                out,
                            );
                        }
                    }
                    out.push('\n');
                }
                "pre" => {
                    let mut code_block = String::new();
                    for child in children {
                        if child.get("tag").and_then(|v| v.as_str()) == Some("code") {
                            let child_nodes = child
                                .get("children")
                                .and_then(|v| v.as_array())
                                .map(Vec::as_slice)
                                .unwrap_or(&[]);
                            process_nodes(
                                child_nodes,
                                content,
                                image_counter,
                                video_counter,
                                &mut code_block,
                            );
                        } else {
                            process_nodes(
                                std::slice::from_ref(child),
                                content,
                                image_counter,
                                video_counter,
                                &mut code_block,
                            );
                        }
                    }
                    let _ = write!(out, "\n```\n{}\n```\n", code_block.trim());
                }
                _ => {
                    if !children.is_empty() {
                        process_nodes(children, content, image_counter, video_counter, out);
                    }
                }
            }
        }
    }

    let mut raw_text = String::new();
    process_nodes(
        &nodes,
        &mut content,
        &mut image_counter,
        &mut video_counter,
        &mut raw_text,
    );
    let trimmed_end = raw_text.trim_end().len();
    raw_text.truncate(trimmed_end);
    let leading = raw_text.len() - raw_text.trim_start().len();
    if leading > 0 {
        raw_text.drain(..leading);
    }
    content.text_content = raw_text;

    Ok(content)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[tokio::test]
    async fn extractor_rejects_non_telegraph_hosts_before_network_access() {
        for url in [
            "https://example.test/page",
            "https://telegra.ph.example.test/page",
            "https://t.me/c/123/1",
            "http://telegra.ph/page",
            "https://user:password@telegra.ph/page",
        ] {
            assert!(extract_telegraph_content(url).await.is_err(), "{url}");
        }
    }
}
