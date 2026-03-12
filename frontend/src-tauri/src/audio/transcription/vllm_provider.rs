// audio/transcription/vllm_provider.rs
//
// Generic WebSocket streaming transcription provider. Connects to any
// WebSocket server that speaks the OpenAI Realtime-compatible protocol
// (e.g. vLLM, Voxtral, or any compatible endpoint).
//
// Protocol (OpenAI Realtime-compatible):
//   1. Connect → optional session.created handshake
//   2. If session.created received → session.update (set model)
//   3. Per chunk: input_audio_buffer.append (PCM16 base64) → commit → transcription.delta* → done
//
// Audio format: raw 16-bit signed PCM, mono, 16kHz, base64 encoded.
// NOTE: No WAV header — unlike RunPod which sends a full WAV file.

use super::provider::{TranscriptionError, TranscriptionProvider, TranscriptResult};
use async_trait::async_trait;
use futures_util::{SinkExt, StreamExt};
use log::{debug, info, warn};
use tokio_tungstenite::tungstenite::Message;

const CONNECT_TIMEOUT_SECS: u64 = 10;
const RESPONSE_TIMEOUT_SECS: u64 = 10;

type WsStream = tokio_tungstenite::WebSocketStream<
    tokio_tungstenite::MaybeTlsStream<tokio::net::TcpStream>,
>;

/// Active WebSocket connection state.
struct WsConnection {
    ws: WsStream,
}

/// Generic WebSocket streaming transcription provider.
/// Connects to any WebSocket server that speaks the OpenAI Realtime-compatible protocol.
pub struct WebSocketProvider {
    host: String,
    model: String,
    api_key: Option<String>,
    connection: tokio::sync::Mutex<Option<WsConnection>>,
}

impl WebSocketProvider {
    pub fn new(host: String, model: String, api_key: Option<String>) -> Result<Self, String> {
        if host.is_empty() {
            return Err("WebSocket URL cannot be empty".to_string());
        }
        if !host.starts_with("ws://") && !host.starts_with("wss://") {
            return Err(format!(
                "WebSocket URL must start with ws:// or wss://, got '{}'",
                host
            ));
        }
        info!("WebSocketProvider initialized: url={}, model={}", host, model);
        Ok(Self {
            host,
            model,
            api_key,
            connection: tokio::sync::Mutex::new(None),
        })
    }

    /// Parse a combined "host::model_name" string from the config model field.
    pub fn parse_model_field(model_field: &str) -> (String, String) {
        match model_field.split_once("::") {
            Some((host, model_name)) => (host.to_string(), model_name.to_string()),
            None => (model_field.to_string(), "mistralai/Voxtral-Mini-4B-Realtime-2602".to_string()),
        }
    }

    /// Encode f32 audio samples to raw 16-bit PCM base64 (no WAV header).
    fn encode_pcm16_base64(audio: &[f32]) -> String {
        use base64::{engine::general_purpose::STANDARD, Engine};
        let mut pcm = Vec::with_capacity(audio.len() * 2);
        for &sample in audio {
            let clamped = sample.clamp(-1.0, 1.0);
            let i16_val = (clamped * 32767.0) as i16;
            pcm.extend_from_slice(&i16_val.to_le_bytes());
        }
        STANDARD.encode(&pcm)
    }

    /// Connect to the WebSocket server. If the server sends a session.created
    /// handshake (OpenAI Realtime protocol), responds with session.update.
    /// Otherwise assumes the connection is ready immediately.
    async fn connect(&self) -> Result<WsConnection, TranscriptionError> {
        let url = self.host.trim_end_matches('/');
        info!("WS: Connecting to {}", url);

        // Build request with optional auth header
        let mut req_builder = tokio_tungstenite::tungstenite::http::Request::builder()
            .uri(url);

        if let Some(ref key) = self.api_key {
            req_builder = req_builder.header("Authorization", format!("Bearer {}", key));
        }

        let request = req_builder
            .body(())
            .map_err(|e| TranscriptionError::EngineFailed(format!("Failed to build request: {}", e)))?;

        let (mut ws, _response) = tokio::time::timeout(
            std::time::Duration::from_secs(CONNECT_TIMEOUT_SECS),
            tokio_tungstenite::connect_async(request),
        )
        .await
        .map_err(|_| TranscriptionError::EngineFailed(format!(
            "WebSocket connection timed out ({}s) to {}", CONNECT_TIMEOUT_SECS, url
        )))?
        .map_err(|e| TranscriptionError::EngineFailed(format!(
            "WebSocket connection failed to {}: {}", url, e
        )))?;

        info!("WS: Connected to {}", url);

        // Try to read session.created handshake (2s timeout — skip if server doesn't send one)
        match Self::read_text(&mut ws, 2).await {
            Ok(msg) => {
                if let Ok(parsed) = serde_json::from_str::<serde_json::Value>(&msg) {
                    if parsed["type"].as_str() == Some("session.created") {
                        info!("WS: Received session.created, sending session.update");
                        let session_update = serde_json::json!({
                            "type": "session.update",
                            "model": self.model
                        });
                        ws.send(Message::Text(session_update.to_string().into()))
                            .await
                            .map_err(|e| TranscriptionError::EngineFailed(
                                format!("Failed to send session.update: {}", e)
                            ))?;
                        info!("WS: Session configured with model '{}'", self.model);
                    } else {
                        debug!("WS: Server sent '{}' instead of session.created, skipping handshake", parsed["type"]);
                    }
                }
            }
            Err(_) => {
                debug!("WS: No session.created handshake, assuming connection is ready");
            }
        }

        Ok(WsConnection { ws })
    }

    /// Read the next text message, skipping pings/pongs.
    async fn read_text(ws: &mut WsStream, timeout_secs: u64) -> Result<String, TranscriptionError> {
        loop {
            let msg = tokio::time::timeout(
                std::time::Duration::from_secs(timeout_secs),
                ws.next(),
            )
            .await
            .map_err(|_| TranscriptionError::EngineFailed(format!(
                "WS response timed out after {}s", timeout_secs
            )))?;

            match msg {
                Some(Ok(Message::Text(text))) => return Ok(text.to_string()),
                Some(Ok(Message::Ping(_))) | Some(Ok(Message::Pong(_))) => continue,
                Some(Ok(Message::Close(_))) => {
                    return Err(TranscriptionError::EngineFailed("WebSocket closed by server".to_string()));
                }
                Some(Ok(_)) => continue,
                Some(Err(e)) => {
                    return Err(TranscriptionError::EngineFailed(format!("WebSocket error: {}", e)));
                }
                None => {
                    return Err(TranscriptionError::EngineFailed("WebSocket stream ended".to_string()));
                }
            }
        }
    }
}

#[async_trait]
impl TranscriptionProvider for WebSocketProvider {
    async fn transcribe(
        &self,
        audio: Vec<f32>,
        _language: Option<String>,
    ) -> std::result::Result<TranscriptResult, TranscriptionError> {
        let audio_base64 = Self::encode_pcm16_base64(&audio);

        let mut conn_guard = self.connection.lock().await;

        // Lazy connect if needed
        if conn_guard.is_none() {
            match self.connect().await {
                Ok(conn) => *conn_guard = Some(conn),
                Err(e) => {
                    warn!("WS: Connection failed: {}", e);
                    return Err(e);
                }
            }
        }

        let conn = conn_guard.as_mut().unwrap();

        // Send audio append
        let append_msg = serde_json::json!({
            "type": "input_audio_buffer.append",
            "audio": audio_base64
        });
        if let Err(e) = conn.ws.send(Message::Text(append_msg.to_string().into())).await {
            warn!("WS: Send failed, clearing connection: {}", e);
            *conn_guard = None;
            return Err(TranscriptionError::EngineFailed(format!("WS send failed: {}", e)));
        }

        // Send commit
        let commit_msg = serde_json::json!({ "type": "input_audio_buffer.commit" });
        if let Err(e) = conn.ws.send(Message::Text(commit_msg.to_string().into())).await {
            warn!("WS: Commit send failed, clearing connection: {}", e);
            *conn_guard = None;
            return Err(TranscriptionError::EngineFailed(format!("WS commit failed: {}", e)));
        }

        // Collect deltas until transcription.done
        let mut text = String::new();
        loop {
            let msg = match Self::read_text(&mut conn.ws, RESPONSE_TIMEOUT_SECS).await {
                Ok(msg) => msg,
                Err(e) => {
                    warn!("WS: Read failed, clearing connection: {}", e);
                    *conn_guard = None;
                    return Err(e);
                }
            };

            let parsed: serde_json::Value = serde_json::from_str(&msg)
                .map_err(|e| TranscriptionError::EngineFailed(format!("Invalid WS JSON: {}", e)))?;

            match parsed["type"].as_str().unwrap_or("") {
                "transcription.delta" => {
                    if let Some(delta) = parsed["delta"].as_str() {
                        text.push_str(delta);
                    }
                }
                "transcription.done" => {
                    // Use final text if we got no deltas
                    if text.is_empty() {
                        if let Some(final_text) = parsed["text"].as_str() {
                            text = final_text.to_string();
                        }
                    }
                    break;
                }
                "error" => {
                    let error_msg = parsed["error"].as_str().unwrap_or("Unknown server error");
                    *conn_guard = None;
                    return Err(TranscriptionError::EngineFailed(format!("WS server error: {}", error_msg)));
                }
                other => {
                    debug!("WS: Ignoring event '{}'", other);
                }
            }
        }

        Ok(TranscriptResult {
            text,
            confidence: None,
            is_partial: false,
        })
    }

    async fn is_model_loaded(&self) -> bool {
        true
    }

    async fn get_current_model(&self) -> Option<String> {
        Some(format!("ws:{}", self.model))
    }

    fn provider_name(&self) -> &'static str {
        "WebSocket Streaming"
    }
}
