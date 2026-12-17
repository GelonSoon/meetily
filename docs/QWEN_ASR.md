# Local Qwen3-ASR on Apple silicon

This branch adds Qwen3-ASR 1.7B as a transcription option for recordings, audio imports and retranscription. Build the desktop app from this branch using the [build guide](BUILDING.md). The upstream release does not include these changes.

## Set up the model

1. Use a native arm64 build on an Apple silicon Mac with Metal support. Install [uv](https://docs.astral.sh/uv/getting-started/installation/) in `~/.local/bin` or on the app's `PATH`. Finder-launched apps may have a different `PATH` from Terminal.
2. Complete Meetily's initial setup. Open **Settings → Transcription** and choose **Qwen3-ASR (Local MLX · Apple Silicon)**.
3. Choose **Set up locally**. Allow space for approximately 1.31 GB of model files plus Python, packages and temporary downloads. Setup needs access to Python distributions, PyPI and Hugging Face. **Cancel setup** stops the current setup step. Retry setup to finish an interrupted install.
4. Choose **Use model** and confirm the button reads **Selected**. Use automatic language detection or a supported language hint, such as Chinese or Cantonese. For imports and retranscription, check the model in the dialog before starting.

Qwen recognizes speech in the original language. The integration offers 30 language hints and automatic detection. It does not identify people by voice, translate to English or enforce a particular Chinese script. Summaries use the separately configured summary provider, which may be a cloud service.

## Live microphone and system audio

New Qwen recordings use a separate speech detector for each input. Both feed one MLX session. **Mic** and **System audio** identify the audio input. People on the same remote call share a label. Use headphones to reduce speaker bleed into the microphone.

The recognition path applies the existing RNNoise filter to the microphone only. Background speech can still be transcribed. A short buffer on each channel preserves quiet starts. Results are ordered by audio start time, even when one person interrupts another. No voiceprints are collected.

- The saved recording remains a single mixed MP4. Retranscribing that file replaces source labels with a mixed transcript. Direct imports also have no input labels.
- At the end of an automatically titled recording, the app looks for a clear topic in the first 12 labelled turns. A phrase such as “今天讨论订单系统改造” can name the meeting, folder and MP4. Names include a timestamp on disk. An unclear topic keeps the generated name. A naming conflict leaves the original files in place. Later summary titles can change the in-app name independently.
- **Settings → Transcription → Qwen3-ASR → Transcript corrections** supports local phrase rules, one per line. For example, use `上报时间类型 => 上报事件类型`. Use at least three characters of context on the left. Built-in rules cover narrow phrases such as “这起时间” and “时间总线” while leaving “处理时间” alone.
- Corrections apply to labelled transcript views, copies and newly generated summaries. Expand a corrected segment to compare the original. Settings apply across labelled meetings in this app profile. The database and transcript JSON keep the original speech recognition text. Existing summaries are unchanged.

## What runs on the Mac

The app creates `models/qwen3-asr-1.7b-4bit` inside its Tauri application data directory. Setup uses uv to create a Python 3.12 environment under `runtime/`, installs [mlx-qwen3-asr](https://github.com/moona3k/mlx-qwen3-asr) 0.4.4 and obtains a [pinned MLX checkpoint](https://huggingface.co/moona3k/mlx-qwen3-asr-1.7b-4bit/tree/b2315a2537123353af98e37fc93eae078f1b7cf3). It verifies the SHA-256 digest of the weights and loads the model once before marking it ready. No separate server or API key is needed.

Each transcription job starts a local Python process with Hugging Face in offline mode. Meetily passes speech segments as mono 16 kHz float32 samples through private pipes and retains its own segment timestamps. One process handles all segments of that job. It exits when recording transcription finishes draining or the file job ends. There is no idle model server. Runtime memory also includes MLX buffers and varies with the audio. The installed files remain on disk for later use.

## Verify locally

Run from the repository root after completing the [desktop build prerequisites](BUILDING.md). The default tests cover model readiness, process errors and reusing a worker.

```sh
cargo test --locked -p meetily --lib qwen_provider
```

For the optional MLX test, point `QWEN_TEST_DIR` at the installed directory containing `runtime/` and the weights. Use a synthetic speech WAV. This test decodes the file, runs voice activity detection, transcribes speech and checks that the worker exits after its input closes.

```sh
QWEN_TEST_DIR="/path/to/models/qwen3-asr-1.7b-4bit" \
QWEN_TEST_WAV="/path/to/synthetic-speech.wav" \
cargo test --locked -p meetily --lib local_mlx_smoke -- --ignored
```

To exercise the live pipeline offline, use a synthetic stereo 48 kHz WAV with speech on both channels. The test routes the left channel to the microphone and the right channel to system audio. It drains both detectors and checks transcription with a single model session.

```sh
QWEN_TEST_DIR="/path/to/models/qwen3-asr-1.7b-4bit" \
QWEN_TEST_DUAL_WAV="/path/to/two-sources.wav" \
cargo test --locked -p meetily --lib live_dual_source_smoke -- --ignored
```

For an end-to-end check, import the synthetic WAV with Qwen selected, inspect the transcript and timestamps, and retranscribe it with a language hint. Test microphone and system audio separately with the required macOS permissions.
