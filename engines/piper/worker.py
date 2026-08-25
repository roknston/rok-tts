from __future__ import annotations

import argparse
import gc
import json
import struct
import sys
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parent
VOICES_DIR = PROJECT_ROOT / "voices"

TYPE_COMMAND = 1
TYPE_READY = 2
TYPE_VOICE_LOADED = 3
TYPE_AUDIO_START = 4
TYPE_AUDIO = 5
TYPE_AUDIO_END = 6
TYPE_SPEAK_DONE = 7
TYPE_ERROR = 8

HEADER = struct.Struct("!BI")


def write_frame(
    message_type: int,
    payload: bytes = b"",
) -> None:
    output = sys.stdout.buffer

    output.write(
        HEADER.pack(
            message_type,
            len(payload),
        )
    )

    if payload:
        output.write(payload)

    output.flush()


def write_json(
    message_type: int,
    value: dict[str, Any],
) -> None:
    write_frame(
        message_type,
        json.dumps(
            value,
            separators=(",", ":"),
        ).encode("utf-8"),
    )


def read_exact(
    size: int,
) -> bytes | None:
    input_stream = sys.stdin.buffer

    data = bytearray()

    while len(data) < size:
        chunk = input_stream.read(
            size - len(data)
        )

        if not chunk:
            return None

        data.extend(chunk)

    return bytes(data)


def read_frame() -> tuple[int, bytes] | None:
    header = read_exact(
        HEADER.size
    )

    if header is None:
        return None

    message_type, length = HEADER.unpack(
        header
    )

    payload = read_exact(
        length
    )

    if payload is None:
        return None

    return (
        message_type,
        payload,
    )


def discover_voices() -> list[dict[str, str]]:
    voices: list[dict[str, str]] = []

    for model_path in sorted(
        VOICES_DIR.glob("*.onnx")
    ):
        config_path = Path(
            f"{model_path}.json"
        )

        if not config_path.exists():
            continue

        voices.append(
            {
                "id": model_path.stem,
                "name": model_path.stem,
            }
        )

    return voices


def run_worker(
    use_cuda: bool,
) -> int:
    try:
        import onnxruntime

        onnxruntime.preload_dlls(
            directory=""
        )

        from piper import PiperVoice
        from piper import SynthesisConfig

        voices = {
            voice["id"]: voice
            for voice in discover_voices()
        }

    except Exception as exc:
        write_json(
            TYPE_ERROR,
            {
                "command": "startup",
                "error": str(exc),
            },
        )

        return 1

    loaded_voice: PiperVoice | None = None

    write_json(
        TYPE_READY,
        {
            "voices": list(
                voices.values()
            )
        },
    )

    while True:
        frame = read_frame()

        if frame is None:
            return 0

        message_type, payload = frame

        if message_type != TYPE_COMMAND:
            continue

        command: dict[str, Any] = {}

        try:
            command = json.loads(
                payload.decode("utf-8")
            )

            if not isinstance(
                command,
                dict,
            ):
                raise ValueError(
                    "Command must be a JSON object"
                )

            action = command.get(
                "command"
            )

            if action == "quit":
                return 0

            if action == "load":
                voice_name = command.get(
                    "voice"
                )

                if not isinstance(
                    voice_name,
                    str,
                ):
                    raise ValueError(
                        "load requires a voice"
                    )

                if voice_name not in voices:
                    raise ValueError(
                        f"Unknown voice: "
                        f"{voice_name}"
                    )

                model_path = (
                    VOICES_DIR
                    / f"{voice_name}.onnx"
                )

                loaded_voice = None

                gc.collect()

                loaded_voice = PiperVoice.load(
                    model_path,
                    use_cuda=use_cuda,
                )

                if use_cuda:
                    providers = (
                        loaded_voice.session.get_providers()
                    )

                    if (
                        "CUDAExecutionProvider"
                        not in providers
                    ):
                        raise RuntimeError(
                            "CUDA was requested but "
                            "CUDAExecutionProvider "
                            "is not active. "
                            "Please set cuda to false "
                            "in config.json to use CPU "
                            "instead. "
                            f"Active providers: "
                            f"{providers}"
                        )

                write_json(
                    TYPE_VOICE_LOADED,
                    {
                        "voice": voice_name,
                    },
                )

                continue

            if action == "speak":
                text = command.get(
                    "text"
                )

                if not isinstance(
                    text,
                    str,
                ):
                    raise ValueError(
                        "speak requires text"
                    )

                if loaded_voice is None:
                    raise RuntimeError(
                        "No voice is loaded"
                    )

                config = SynthesisConfig()

                started = False

                for chunk in loaded_voice.synthesize(
                    text,
                    config,
                ):
                    if not started:
                        write_json(
                            TYPE_AUDIO_START,
                            {
                                "sample_rate": (
                                    chunk.sample_rate
                                ),
                                "sample_width": (
                                    chunk.sample_width
                                ),
                                "channels": (
                                    chunk.sample_channels
                                ),
                            },
                        )

                        started = True

                    write_frame(
                        TYPE_AUDIO,
                        chunk.audio_int16_bytes,
                    )

                if started:
                    write_frame(
                        TYPE_AUDIO_END
                    )

                write_frame(
                    TYPE_SPEAK_DONE
                )

                continue

            raise ValueError(
                f"Unknown command: {action!r}"
            )

        except Exception as exc:
            write_json(
                TYPE_ERROR,
                {
                    "command": command.get(
                        "command",
                        "",
                    ),
                    "error": str(exc),
                },
            )


def main() -> int:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--list-voices",
        action="store_true",
    )

    parser.add_argument(
        "--cuda",
        action="store_true",
    )

    args = parser.parse_args()

    if args.list_voices:
        try:
            print(
                json.dumps(
                    discover_voices(),
                    separators=(",", ":"),
                )
            )

        except Exception as exc:
            print(
                str(exc),
                file=sys.stderr,
            )

            return 1

        return 0

    return run_worker(
        use_cuda=args.cuda
    )


if __name__ == "__main__":
    raise SystemExit(main())