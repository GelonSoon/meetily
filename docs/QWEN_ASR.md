# Local Qwen3-ASR on Apple silicon

This branch adds Qwen3-ASR 1.7B as a transcription option for recordings, audio imports and retranscription. Build the desktop app from this branch using the [build guide](BUILDING.md). The upstream release does not include these changes.

## Set up the model

1. Use a native arm64 build on an Apple silicon Mac with Metal support. Install [uv](https://docs.astral.sh/uv/getting-started/installation/) in `~/.local/bin` or on the app's `PATH`. Finder-launched apps may have a different `PATH` from Terminal.
2. Complete Meetily's initial setup. Open **Settings → Transcription** and choose **Qwen3-ASR (Local MLX · Apple Silicon)**.
3. Choose **Set up locally**. Allow space for approximately 1.31 GB of model files plus Python, packages and temporary downloads. Setup needs access to Python distributions, PyPI and Hugging Face. **Cancel setup** stops the current setup step. Retry setup to finish an interrupted install.
4. Choose **Use model** and confirm the button reads **Selected**. Use automatic language detection or a supported language hint, such as Chinese or Cantonese. For imports and retranscription, check the model in the dialog before starting.

Qwen recognizes speech in the original language. The integration offers 30 language hints and automatic detection. It does not label speakers, translate to English or enforce a particular Chinese script. Summaries use the separately configured summary provider, which may be a cloud service.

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
cargo test --locked -p meetily --lib qwen_provider -- --include-ignored
```

For an end-to-end check, import the synthetic WAV with Qwen selected, inspect the transcript and timestamps, and retranscribe it with a language hint. Test microphone and system audio separately with the required macOS permissions.
