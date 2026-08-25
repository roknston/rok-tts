# rok-tts

A small Wayland overlay text-to-speech client for Linux using GTK4 and PipeWire.

Rok TTS keeps each TTS engine in its own isolated `uv` environment. The GTK application communicates with the selected engine through a small stdin/stdout worker protocol, so adding or removing an engine does not require installing that engine's dependencies into the main application environment.

# Requirements

Rok TTS currently targets Linux/Wayland.

## System dependencies

On Arch Linux:

```bash
sudo pacman -S git uv python-gobject gtk4 gtk4-layer-shell pipewire pipewire-audio wireplumber
```

For GPU synthesis, you also need a working NVIDIA driver and a CUDA-capable NVIDIA GPU.

CUDA and cuDNN do not need to be installed system-wide for the supported engines. The engine environments use the CUDA/cuDNN packages installed through their own `uv` environments.

---

# Installation

## 1. Clone the project

```bash
git clone https://github.com/roknston/rok-tts.git
cd rok-tts
```

## 2. Install the main GTK application

From the project root:

```bash
uv sync
```

This installs only the dependencies required by the GTK application.

Follow the instructions below to set up the specific engines you want to use. You can also remove the directories for engines you do not want.

---

# Configuration

You can configure the application using `config.json` in the project root.

For example:

```json
{
  "engine": "kokoro",
  "hide_on_enter": false,
  "engines": {
    "piper": {
      "cuda": false,
      "voice": "en_US-joe-medium"
    },
    "kokoro": {
      "cuda": true,
      "voice": "af_nicole"
    },
    "chatterbox": {
      "cuda": true,
      "voice": "31_Martin_Clifton"
    }
  }
}
```

Each engine can have its own CUDA setting and selected voice.

---

# Piper

Piper uses local ONNX voice models. It is recommended if you have limited resources and want something very fast, even on CPU, while still providing relatively good speech quality.

## 1. Create the Piper environment

```bash
cd engines/piper
uv sync
```

This creates:

```text
engines/piper/.venv/
```

with Piper and ONNX Runtime GPU support.

## 2. Add Piper voices

Piper voices belong in:

```text
engines/piper/voices/
```

A voice requires both files:

```text
engines/piper/voices/
├── en_US-lessac-medium.onnx
└── en_US-lessac-medium.onnx.json
```

You can download a Piper voice using the Piper downloader from the Piper environment:

```bash
cd engines/piper

uv run python -m piper.download_voices \
    --data-dir voices \
    en_US-lessac-medium
```

Or:

```bash
uv run python -m piper.download_voices \
    --data-dir voices \
    en_US-joe-medium
```

You can check out Piper's available voices and listen to voice demos here:

https://rhasspy.github.io/piper-samples/

---

# Kokoro

Kokoro uses local ONNX models and local `.bin` voice bundles.

It consumes more resources than Piper, but it is still relatively fast while providing better voice quality.

It also supports blending different voices to create or fine-tune a new voice.

## 1. Create the Kokoro environment

```bash
cd engines/kokoro
uv sync
```

## 2. Download the Kokoro model

Kokoro ONNX model files are available from the `kokoro-onnx` model release:

https://github.com/thewh1teagle/kokoro-onnx/releases/tag/model-files-v1.1

Download:

```text
kokoro-v1.0.onnx
```

and place it in:

```text
engines/kokoro/models/
```

The release also provides smaller FP16 and INT8 variants. The FP16 model is approximately half the size of the full-precision model.

If you want to try another variant, change the model name in `kokoro/worker.py`:

```python
MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "kokoro-v1.0.onnx"
)
```

## 3. Download Kokoro voices

The same release provides:

```text
voices-v1.0.bin
```

Place it in:

```text
engines/kokoro/voices/
```

The current worker can also load additional `.bin` voice bundles from this directory and merge them into one voice list.

For example:

```text
engines/kokoro/voices/
├── voices-v1.0.bin
├── voices-v1.1-zh.bin
└── am_granite.bin
```

Every `.bin` file is loaded automatically.

Kokoro's v1.1 model release contains both English and Chinese voices, while the v1.0 bundle contains the original 54-voice set.

I recommend using the same version of the voice `.bin` files as the model you are using for the best voice quality.

---

# Chatterbox Turbo

Chatterbox Turbo is a voice-cloning engine.

Unlike Piper and Kokoro, the voice is a reference WAV file rather than a fixed voice embedding.

You can provide your own `.wav` file for any voice you want.

Chatterbox does not provide streaming audio, so its response is slower and more resource-intensive. However, it provides very natural speech and makes it easy to use custom voices.

## 1. Create the Chatterbox environment

```bash
cd engines/chatterbox
uv sync
```

## 2. Download the Chatterbox Turbo ONNX model

The official ONNX model is available here:

https://huggingface.co/ResembleAI/chatterbox-turbo-ONNX

The model is divided into four ONNX components:

```text
speech_encoder
embed_tokens
language_model
conditional_decoder
```

Each ONNX graph has an accompanying `.onnx_data` file.

The official model repository provides several precision variants:

```text
fp32
fp16
q8
q4
q4f16
```

Use the same precision for all four components.

For example, the FP16 setup used by this project is:

```text
engines/chatterbox/models/
├── conditional_decoder_fp16.onnx
├── conditional_decoder_fp16.onnx_data
├── embed_tokens_fp16.onnx
├── embed_tokens_fp16.onnx_data
├── language_model_fp16.onnx
├── language_model_fp16.onnx_data
├── speech_encoder_fp16.onnx
└── speech_encoder_fp16.onnx_data
```

If you wish to use another variant, you can change these variables in `chatterbox/worker.py`:

```python
SPEECH_ENCODER_MODEL = (
    "speech_encoder_fp16.onnx"
)

EMBED_TOKENS_MODEL = (
    "embed_tokens_fp16.onnx"
)

LANGUAGE_MODEL = (
    "language_model_fp16.onnx"
)

CONDITIONAL_DECODER_MODEL = (
    "conditional_decoder_fp16.onnx"
)
```

## 3. Add Chatterbox voices

Custom reference recordings go in:

```text
engines/chatterbox/voices/
```

For example:

```text
engines/chatterbox/voices/
├── alice.wav
├── bob.wav
└── my_voice.wav
```

The GTK voice selector will display:

```text
alice
bob
my_voice
```

A Chatterbox reference recording should contain around 15–30 seconds of clean speech. Avoid long periods of silence, clipping, music, and heavy background noise.

The current Chatterbox implementation uses CUDA for:

```text
speech encoder
embed tokens
language model
```

and CPU for the conditional decoder because the FP16 decoder currently produces invalid waveform output when executed with CUDA in this setup.

---

# Run rok-tts

From the project root:

```bash
uv run rok-tts
```

---

# Hyprland global shortcut

Bind any key combination you want to launch or toggle Rok TTS.

For example:

```lua
hl.bind(
    "ALT + Y",
    hl.dsp.exec_cmd(
        "uv run --project /path/to/rok-tts rok-tts"
    )
)
```

When Rok TTS is not running, the shortcut starts it.

When it is already running, the shortcut shows or hides the overlay.

---

# Adding an engine

You can add your own TTS engine by following the structure of one of the existing `worker.py` files.

The exact model setup and dependencies are up to the engine, but the worker must follow the same basic protocol so the GTK application can communicate with it.

The worker should support these commands:

```text
load
speak
quit
```

It should report:

```text
READY
VOICE_LOADED
AUDIO_START
AUDIO
AUDIO_END
SPEAK_DONE
ERROR
```

The `AUDIO_START` message must provide the audio format, and `AUDIO` messages must contain signed 16-bit PCM audio.

As long as the worker follows this protocol and the engine directory contains its own `pyproject.toml`, the GTK application can discover and use it without engine-specific code in `src/rok_tts`.

---

# Contribution

Rok TTS is still in an early stage and is mainly being used to test the idea.

The engine system is intentionally kept simple:

```text
engine/
├── worker.py
├── pyproject.toml
├── models/
└── voices/
```

A worker exposes a small common interface to the GTK client:

```text
load
speak
quit
```

and streams PCM audio back to the application.

New engines should remain isolated from the GTK application and should not require engine-specific dependencies in the root Python environment.

Testing, feedback, and contributions are welcome.
