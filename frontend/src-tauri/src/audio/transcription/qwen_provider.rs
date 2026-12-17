//! A local MLX session owned by one live recording or one batch job.
//! Rust owns the child and its pipes. No listener, URL, or audio files are needed.
use super::provider::{TranscriptResult, TranscriptionError, TranscriptionProvider};
use async_trait::async_trait;
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::Duration;
use tauri::{AppHandle, Manager, Runtime};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader, Lines};
use tokio::process::{Child, ChildStdin, ChildStdout, Command};
use tokio::sync::Mutex;
use tokio::time::timeout;

pub const ID: &str = "qwen3Asr";
const MODEL: &str = "qwen3-asr-1.7b-4bit";
const WEIGHTS_BYTES: u64 = 1_309_676_755;
const WORKER: &str = include_str!("qwen_asr.py");
const SUPPORTED: bool = cfg!(all(target_os = "macos", target_arch = "aarch64"));
static INSTALL: Mutex<()> = Mutex::const_new(());
static CANCEL_INSTALL: once_cell::sync::Lazy<tokio::sync::broadcast::Sender<()>> =
    once_cell::sync::Lazy::new(|| tokio::sync::broadcast::channel(1).0);

fn directory<R: Runtime>(app: &AppHandle<R>) -> Result<PathBuf, String> {
    if !SUPPORTED {
        return Err("Local Qwen3-ASR requires an Apple Silicon Mac.".into());
    }
    let base = app.path().app_data_dir().map_err(|e| e.to_string())?;
    Ok(base.join("models").join(MODEL))
}

fn python(dir: &Path) -> PathBuf {
    dir.join("runtime/bin/python")
}

fn ready(dir: &Path) -> bool {
    python(dir).is_file()
        && dir.join("ready-v1").is_file()
        && [
            "config.json",
            "merges.txt",
            "vocab.json",
            "quantization_config.json",
            "tokenizer_config.json",
        ]
        .iter()
        .all(|name| dir.join(name).is_file())
        && dir
            .join("weights.safetensors")
            .metadata()
            .is_ok_and(|m| m.len() == WEIGHTS_BYTES)
}

pub fn validate<R: Runtime>(app: &AppHandle<R>, model: &str) -> Result<PathBuf, String> {
    if model != MODEL {
        return Err(
            "Unknown Qwen3-ASR model. Select Qwen3-ASR 1.7B in Transcription settings.".into(),
        );
    }
    let dir = directory(app)?;
    if INSTALL.try_lock().is_err() || !ready(&dir) {
        return Err("Set up Qwen3-ASR in Settings → Transcription before recording.".into());
    }
    Ok(dir)
}

#[tauri::command]
pub fn qwen_has_available_models<R: Runtime>(app: AppHandle<R>) -> bool {
    validate(&app, MODEL).is_ok()
}

#[tauri::command]
pub fn qwen_get_available_models<R: Runtime>(app: AppHandle<R>) -> Result<Vec<Value>, String> {
    if !SUPPORTED {
        return Ok(vec![]);
    }
    let dir = directory(&app)?;
    let status = if INSTALL.try_lock().is_err() {
        json!({"Downloading": { "progress": 0 }})
    } else if ready(&dir) {
        json!("Available")
    } else {
        json!("Missing")
    };
    Ok(vec![
        json!({"name": MODEL, "size_mb": 1254, "status": status}),
    ])
}

async fn setup_step(cmd: &mut Command, message: &str) -> Result<(), String> {
    let status = timeout(
        Duration::from_secs(3600),
        cmd.kill_on_drop(true)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status(),
    )
    .await
    .map_err(|_| "Qwen3-ASR setup timed out. Retry setup.".to_string())?
    .map_err(|_| message.to_string())?;
    if !status.success() {
        return Err(message.to_string());
    }
    Ok(())
}

fn worker(dir: &Path) -> Command {
    let mut cmd = Command::new(python(dir));
    cmd.args(["-I", "-u", "-c", WORKER])
        .arg(dir)
        .env("HF_HUB_DISABLE_TELEMETRY", "1")
        .env("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
        .env("HF_HUB_DISABLE_XET", "1")
        .kill_on_drop(true);
    cmd
}

#[tauri::command]
pub async fn qwen_install<R: Runtime>(app: AppHandle<R>) -> Result<(), String> {
    let _guard = INSTALL
        .try_lock()
        .map_err(|_| "Qwen3-ASR setup is already running.")?;
    let mut cancellation = CANCEL_INSTALL.subscribe();
    tokio::select! {
        result = install_model(&app) => result,
        _ = cancellation.recv() => Err("Setup stopped. Retry to finish installing Qwen3-ASR.".into()),
    }
}

#[tauri::command]
pub fn qwen_cancel_install() {
    let _ = CANCEL_INSTALL.send(());
}

async fn install_model<R: Runtime>(app: &AppHandle<R>) -> Result<(), String> {
    let dir = directory(app)?;
    if ready(&dir) {
        return Ok(());
    }
    // A previous, damaged installation must not appear ready during a retry.
    if dir.join("ready-v1").exists() {
        tokio::fs::remove_file(dir.join("ready-v1"))
            .await
            .map_err(|_| "Cannot reset Qwen3-ASR setup.")?;
    }
    tokio::fs::create_dir_all(&dir)
        .await
        .map_err(|_| "Cannot create the Qwen3-ASR folder.")?;
    let user_uv = app
        .path()
        .home_dir()
        .map_err(|e| e.to_string())?
        .join(".local/bin/uv");
    let uv = if user_uv.is_file() {
        user_uv
    } else {
        PathBuf::from("uv")
    };
    setup_step(
        Command::new(&uv)
            .args([
                "--no-config",
                "venv",
                "--allow-existing",
                "--python",
                "3.12",
            ])
            .arg(dir.join("runtime")),
        "Could not create the Qwen3-ASR runtime. Install uv in ~/.local/bin or on PATH and retry.",
    )
    .await?;
    setup_step(
        Command::new(&uv)
            .args(["--no-config", "pip", "install", "--python"])
            .arg(python(&dir))
            .arg("mlx-qwen3-asr==0.4.4"),
        "Could not install the MLX runtime. Check network access to PyPI and retry.",
    )
    .await?;
    setup_step(
        worker(&dir).arg("--install"),
        "Qwen3-ASR download or verification failed. Check Hugging Face access, disk space and Metal support.",
    ).await?;
    tokio::fs::write(dir.join("ready-v1"), MODEL)
        .await
        .map_err(|_| "Failed to save Qwen3-ASR setup.".to_string())
}

struct Session {
    child: Child,
    input: ChildStdin,
    output: Lines<BufReader<ChildStdout>>,
}

impl Session {
    async fn read(&mut self) -> Result<Value, String> {
        let line = self
            .output
            .next_line()
            .await
            .map_err(|_| "Could not read the Qwen3-ASR response.")?
            .ok_or("Qwen3-ASR stopped unexpectedly. Check model setup and available memory.")?;
        serde_json::from_str(&line).map_err(|_| "Invalid response from Qwen3-ASR.".into())
    }

    async fn start(mut cmd: Command) -> Result<Self, String> {
        let mut child = cmd
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .kill_on_drop(true)
            .spawn()
            .map_err(|_| "Could not launch Qwen3-ASR. Check the local runtime.")?;
        let input = child.stdin.take().ok_or("Missing Qwen3-ASR input pipe.")?;
        let output = BufReader::new(
            child
                .stdout
                .take()
                .ok_or("Missing Qwen3-ASR output pipe.")?,
        )
        .lines();
        let mut session = Self {
            child,
            input,
            output,
        };
        if session.read().await?["ready"] != true {
            return Err("Qwen3-ASR failed to load.".into());
        }
        Ok(session)
    }

    async fn infer(&mut self, audio: &[f32], language: Option<String>) -> Result<String, String> {
        let mut frame = json!({"samples":audio.len(), "language":language})
            .to_string()
            .into_bytes();
        frame.push(b'\n');
        frame.reserve(audio.len() * 4);
        for sample in audio {
            frame.extend_from_slice(&sample.to_le_bytes());
        }
        self.input
            .write_all(&frame)
            .await
            .map_err(|_| "Could not send audio to local Qwen3-ASR.")?;
        let result = self.read().await?;
        result["text"]
            .as_str()
            .map(str::to_owned)
            .ok_or("Missing Qwen3-ASR transcript.".into())
    }
}

pub struct QwenProvider {
    session: Mutex<Option<Session>>,
}

impl QwenProvider {
    pub async fn load<R: Runtime>(app: &AppHandle<R>, model: Option<&str>) -> Result<Self, String> {
        let dir = validate(app, model.unwrap_or(MODEL))?;
        let session = timeout(Duration::from_secs(90), Session::start(worker(&dir)))
            .await
            .map_err(|_| "Loading Qwen3-ASR timed out.")??;
        Ok(Self {
            session: Mutex::new(Some(session)),
        })
    }
}

#[async_trait]
impl TranscriptionProvider for QwenProvider {
    async fn transcribe(
        &self,
        audio: Vec<f32>,
        language: Option<String>,
    ) -> Result<TranscriptResult, TranscriptionError> {
        if audio.is_empty() {
            return Err(TranscriptionError::AudioTooShort {
                samples: 0,
                minimum: 1,
            });
        }
        let mut guard = self.session.lock().await;
        // Taking ownership also kills a partially written session if this future is cancelled.
        let mut session = guard.take().ok_or(TranscriptionError::ModelNotLoaded)?;
        let text = timeout(Duration::from_secs(120), session.infer(&audio, language))
            .await
            .map_err(|_| TranscriptionError::EngineFailed("Qwen3-ASR timed out.".into()))?
            .map_err(TranscriptionError::EngineFailed)?;
        *guard = Some(session);
        Ok(TranscriptResult {
            text,
            confidence: None,
            is_partial: false,
        })
    }

    async fn is_model_loaded(&self) -> bool {
        self.session
            .lock()
            .await
            .as_mut()
            .is_some_and(|s| matches!(s.child.try_wait(), Ok(None)))
    }

    async fn get_current_model(&self) -> Option<String> {
        self.is_model_loaded().await.then(|| MODEL.to_string())
    }

    fn provider_name(&self) -> &'static str {
        "Qwen3-ASR"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn missing_install_is_not_ready() {
        let temp = std::env::temp_dir().join(uuid::Uuid::new_v4().to_string());
        assert!(!ready(&temp));
        std::fs::create_dir_all(&temp).unwrap();
        std::fs::write(temp.join("ready-v1"), MODEL).unwrap();
        assert!(!ready(&temp));
        std::fs::remove_file(temp.join("ready-v1")).unwrap();
        std::fs::remove_dir(temp).unwrap();
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn worker_reuses_session_and_reads_one_reply_per_chunk() {
        let mut cmd = Command::new("python3");
        cmd.args([
            "-I",
            "-u",
            "-c",
            r#"
import json, struct, sys
print('{"ready":true}')
for i in range(2):
    request = json.loads(sys.stdin.buffer.readline())
    assert request == {'samples': 2, 'language': 'zh'}
    assert struct.unpack('<ff', sys.stdin.buffer.read(8)) == (0.5, -1.0)
    print(json.dumps({"text": '第%d段' % i}))
"#,
        ]);
        let mut session = Session::start(cmd).await.unwrap();
        for i in 0..2 {
            assert_eq!(
                session
                    .infer(&[0.5, -1.0], Some("zh".into()))
                    .await
                    .unwrap(),
                format!("第{}段", i)
            );
        }
        assert!(session.child.wait().await.unwrap().success());
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn worker_startup_errors_do_not_echo_child_output() {
        let mut cmd = Command::new("sh");
        cmd.args(["-c", "echo private_test_marker"]);
        let error = Session::start(cmd).await.err().unwrap();
        assert!(!error.contains("private_test_marker"));
    }

    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    #[tokio::test]
    #[ignore = "requires the local MLX runtime, model and a synthetic WAV"]
    async fn local_mlx_smoke() {
        use crate::audio::{
            common::split_segment_at_silence, decoder::decode_audio_file, vad::get_speech_chunks,
        };
        let dir = PathBuf::from(std::env::var_os("QWEN_TEST_DIR").unwrap());
        let file = PathBuf::from(std::env::var_os("QWEN_TEST_WAV").unwrap());
        let audio = decode_audio_file(&file).unwrap().to_whisper_format();
        let mut session = Session::start(worker(&dir)).await.unwrap();
        let mut transcript = Vec::new();
        for segment in get_speech_chunks(&audio, 2000).unwrap() {
            let parts = if segment.samples.len() > 25 * 16000 {
                split_segment_at_silence(&segment, 25 * 16000)
            } else {
                vec![segment]
            };
            for part in parts {
                if part.samples.len() >= 1600 {
                    let text = session.infer(&part.samples, None).await.unwrap();
                    transcript.push(text);
                }
            }
        }
        assert!(!transcript.join("").is_empty());
        if let Some(output) = std::env::var_os("QWEN_TEST_OUTPUT") {
            std::fs::write(output, serde_json::to_vec(&transcript).unwrap()).unwrap();
        }
        drop(session.input);
        assert!(timeout(Duration::from_secs(10), session.child.wait())
            .await
            .unwrap()
            .unwrap()
            .success());
    }

    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    #[tokio::test]
    #[ignore = "requires the local MLX runtime and a synthetic 48 kHz stereo speech WAV"]
    async fn live_dual_source_smoke() {
        use crate::audio::{
            decoder::decode_audio_file,
            device_detection::InputDeviceKind::Unknown,
            pipeline::AudioPipeline,
            recording_state::{AudioChunk, DeviceType, RecordingState},
        };
        use tokio::sync::mpsc::unbounded_channel;
        let dir = PathBuf::from(std::env::var_os("QWEN_TEST_DIR").unwrap());
        let file = PathBuf::from(std::env::var_os("QWEN_TEST_DUAL_WAV").unwrap());
        let wav = decode_audio_file(&file).unwrap();
        assert_eq!((wav.sample_rate, wav.channels), (48_000, 2));
        let (input, receiver) = unbounded_channel();
        let (sender, mut speech) = unbounded_channel();
        let pipeline = AudioPipeline::new(
            receiver,
            sender,
            RecordingState::new(),
            true,
            48000,
            "test-mic".into(),
            Unknown,
            "test-system".into(),
            Unknown,
        )
        .unwrap();
        for (id, samples) in wav.samples.chunks(960).enumerate() {
            for (index, role) in [DeviceType::Microphone, DeviceType::System]
                .into_iter()
                .enumerate()
            {
                input
                    .send(AudioChunk {
                        data: samples.iter().skip(index).step_by(2).copied().collect(),
                        sample_rate: 48000,
                        timestamp: id as f64 / 100.,
                        chunk_id: id as u64,
                        device_type: role,
                    })
                    .unwrap();
            }
        }
        drop(input);
        pipeline.run().await.unwrap();
        let mut session = Session::start(worker(&dir)).await.unwrap();
        let mut turns = Vec::new();
        while let Some(chunk) = speech.recv().await {
            assert_eq!(chunk.sample_rate, 16000);
            let text = session.infer(&chunk.data, None).await.unwrap();
            if !text.is_empty() {
                turns.push((
                    chunk.timestamp,
                    chunk.device_type == DeviceType::Microphone,
                    text,
                ));
            }
        }
        assert!(turns.iter().any(|t| t.1) && turns.iter().any(|t| !t.1));
        turns.sort_by(|a, b| a.0.total_cmp(&b.0));
        if let Some(path) = std::env::var_os("QWEN_TEST_DUAL_OUTPUT") {
            std::fs::write(path, serde_json::to_vec(&turns).unwrap()).unwrap();
        }
    }
}
