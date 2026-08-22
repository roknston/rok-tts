# rok-tts

A small Wayland overlay text-to-speech client for Linux using Piper, GTK4, and PipeWire.

## Usage

### 1. Install system dependencies

On Arch Linux:

```bash
sudo pacman -S git uv python-gobject gtk4 gtk4-layer-shell pipewire pipewire-audio wireplumber
```

For GPU synthesis, you also need a working NVIDIA driver and a CUDA-capable NVIDIA GPU.

### 2. Clone the project

```bash
git clone https://github.com/roknston/rok-tts.git
cd rok-tts
```

### 3. Install Python dependencies

```bash
uv sync
```

### 4. Add a Piper voice

Voice models are stored in:

```text
voices/
```

A voice requires both files:

```text
voices/
├── en_US-lessac-medium.onnx
└── en_US-lessac-medium.onnx.json
```

Download a voice with:

```bash
uv run python -m piper.download_voices \
    --data-dir voices \
    en_US-lessac-medium
```

Replace `en_US-lessac-medium` with the voice you want.

### 5. Run rok-tts

```bash
uv run rok-tts
```

The application opens as a small overlay. Select a voice, type your text, and press `Enter` to speak.

The last selected voice is saved in `config.json` in the project directory.

You can also enable or disable GPU-accelerated synthesis in `config.json` by setting cuda to false.

### 6. Add a Hyprland global shortcut

Bind any key combination you want to launch/toggle rok-tts.

For example:

```lua
hl.bind("ALT + Y", hl.dsp.exec_cmd("uv run --project /path/to/rok-tts rok-tts"))
```

When rok-tts is not running, the shortcut starts it. When it is already running, the shortcut shows or hides the overlay.

## Contribution

rok-tts is still in an early stage and is mainly being used to test the idea. The client may move to Rust in the future.

Testing, feedback, and contributions are welcome.
