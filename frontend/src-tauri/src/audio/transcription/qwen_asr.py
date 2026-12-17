"""Embedded MLX worker. Only --install is allowed to fetch model files."""
import hashlib
import json
import os
from pathlib import Path
import sys

REPO = "moona3k/mlx-qwen3-asr-1.7b-4bit"
REVISION = "b2315a2537123353af98e37fc93eae078f1b7cf3"
SHA256 = "5c9177b6fc67851d3c1af234ab8bd9d240faf07d08499bf3e751257d1ec88c5f"
LANGUAGES = {
    "zh": "Chinese", "en": "English", "yue": "Cantonese", "ar": "Arabic",
    "de": "German", "fr": "French", "es": "Spanish", "pt": "Portuguese",
    "id": "Indonesian", "it": "Italian", "ko": "Korean", "ru": "Russian",
    "th": "Thai", "vi": "Vietnamese", "ja": "Japanese", "tr": "Turkish",
    "hi": "Hindi", "ms": "Malay", "nl": "Dutch", "sv": "Swedish",
    "da": "Danish", "fi": "Finnish", "pl": "Polish", "cs": "Czech",
    "tl": "Filipino", "fa": "Persian", "el": "Greek", "ro": "Romanian",
    "hu": "Hungarian", "mk": "Macedonian",
}


def install(path):
    from huggingface_hub import snapshot_download

    required = ["config.json", "vocab.json", "merges.txt", "tokenizer_config.json",
                "quantization_config.json", "weights.safetensors"]
    # A complete manually staged checkpoint can be verified without downloading twice.
    if not all((path / name).is_file() for name in required):
        snapshot_download(
            REPO, revision=REVISION, local_dir=path, token=False, allow_patterns=required,
        )
    with (path / "weights.safetensors").open("rb") as weights:
        if hashlib.file_digest(weights, "sha256").hexdigest() != SHA256:
            (path / "weights.safetensors").unlink()
            raise ValueError("Invalid Qwen3-ASR weights")


def serve(session, source, output):
    import numpy as np

    print('{"ready":true}', file=output, flush=True)
    while header := source.readline(1024):
        # One JSON header followed by exactly N little-endian float32 samples.
        request = json.loads(header)
        count = request["samples"]
        if not 0 < count <= 16000 * 120:
            raise ValueError("Invalid audio frame size")
        data = source.read(count * 4)
        if len(data) != count * 4:
            raise EOFError("Incomplete audio frame")
        audio = np.frombuffer(data, dtype="<f4")
        result = session.transcribe(
            (audio, 16000), language=LANGUAGES.get(request.get("language"))
        )
        print(json.dumps({"text": result.text.strip()}), file=output, flush=True)


def main():
    path = Path(sys.argv[1])
    if "--install" in sys.argv:
        install(path)
        # Reaching ready requires an actual model load, even on a fresh install.
    else:
        os.environ["HF_HUB_OFFLINE"] = "1"
    from mlx_qwen3_asr import Session

    session = Session(str(path))
    serve(session, sys.stdin.buffer, sys.stdout)


if __name__ == "__main__":
    main()
