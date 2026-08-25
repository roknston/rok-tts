from __future__ import annotations

import argparse
import asyncio
import json
import os
import struct
import sys
from pathlib import Path
from typing import Any

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parent

MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "kokoro-v1.0.onnx"
)

VOICES_DIR = (
    PROJECT_ROOT
    / "voices"
)

TYPE_COMMAND = 1
TYPE_READY = 2
TYPE_VOICE_LOADED = 3
TYPE_AUDIO_START = 4
TYPE_AUDIO = 5
TYPE_AUDIO_END = 6
TYPE_SPEAK_DONE = 7
TYPE_ERROR = 8

HEADER = struct.Struct("!BI")

SAMPLE_WIDTH = 2
CHANNELS = 1


# ----------------------------------------------------------------------
# IPC
# ----------------------------------------------------------------------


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


# ----------------------------------------------------------------------
# Voices
# ----------------------------------------------------------------------


def discover_voices() -> dict[str, np.ndarray]:
    voices: dict[str, np.ndarray] = {}

    voice_files = sorted(
        VOICES_DIR.glob("*.bin")
    )

    if not voice_files:
        raise FileNotFoundError(
            f"No Kokoro voice bundles found in:\n"
            f"{VOICES_DIR}"
        )

    for voice_path in voice_files:
        with np.load(
            voice_path,
            allow_pickle=False,
        ) as bundle:
            for voice_id in bundle.files:
                if voice_id in voices:
                    raise RuntimeError(
                        f"Duplicate Kokoro voice "
                        f"{voice_id!r} found in:\n"
                        f"{voice_path}"
                    )

                voices[voice_id] = np.asarray(
                    bundle[voice_id]
                )

    if not voices:
        raise RuntimeError(
            f"No voices found in:\n"
            f"{VOICES_DIR}"
        )

    return voices


def voice_language(
    voice: str,
) -> str:
    languages = {
        "a": "en-us",
        "b": "en-gb",
        "e": "es",
        "f": "fr-fr",
        "h": "hi",
        "i": "it",
        "j": "ja",
        "p": "pt-br",
        "z": "zh",
    }

    language = languages.get(
        voice[:1]
    )

    if language is None:
        raise ValueError(
            f"Unsupported Kokoro voice: {voice}"
        )

    return language


# ----------------------------------------------------------------------
# Synthesis
# ----------------------------------------------------------------------


async def synthesize(
    kokoro: Any,
    text: str,
    voice: str,
) -> None:
    started = False

    async for samples, sample_rate in (
        kokoro.create_stream(
            text,
            voice=voice,
            speed=1.0,
            lang=voice_language(voice),
            trim=True,
            sentence_pause=0.0,
            clause_pause=0.0,
        )
    ):
        if not started:
            write_json(
                TYPE_AUDIO_START,
                {
                    "sample_rate": int(
                        sample_rate
                    ),
                    "sample_width": SAMPLE_WIDTH,
                    "channels": CHANNELS,
                },
            )

            started = True

        samples = np.clip(
            samples,
            -1.0,
            1.0,
        )

        pcm = (
            samples * 32767.0
        ).astype(
            np.int16
        ).tobytes()

        write_frame(
            TYPE_AUDIO,
            pcm,
        )

    if started:
        write_frame(
            TYPE_AUDIO_END
        )

    write_frame(
        TYPE_SPEAK_DONE
    )


# ----------------------------------------------------------------------
# Worker
# ----------------------------------------------------------------------


def run_worker(
    use_cuda: bool,
) -> int:
    if not MODEL_PATH.exists():
        write_json(
            TYPE_ERROR,
            {
                "command": "startup",
                "error": (
                    f"Kokoro model not found:\n"
                    f"{MODEL_PATH}"
                ),
            },
        )

        return 1

    try:
        import onnxruntime

        onnxruntime.preload_dlls(
            directory=""
        )

        if use_cuda:
            os.environ[
                "ONNX_PROVIDER"
            ] = "CUDAExecutionProvider"
        else:
            os.environ[
                "ONNX_PROVIDER"
            ] = "CPUExecutionProvider"

        from kokoro_onnx import Kokoro

        voices = discover_voices()

        # Kokoro currently accepts one voice-bundle path during
        # construction. Use any local bundle to initialize it, then
        # replace the internal voice mapping with all local bundles.
        first_voice_file = sorted(
            VOICES_DIR.glob("*.bin")
        )[0]

        kokoro = Kokoro(
            str(MODEL_PATH),
            str(first_voice_file),
        )

        # Merge all local voice bundles into this one Kokoro instance.
        kokoro.voices = voices

        if use_cuda:
            providers = (
                kokoro.sess.get_providers()
            )

            if (
                "CUDAExecutionProvider"
                not in providers
            ):
                raise RuntimeError(
                    "CUDA was requested but "
                    "CUDAExecutionProvider "
                    "is not active. "
                    "Please set the Kokoro "
                    "cuda setting to false "
                    "to use CPU instead. "
                    f"Active providers: "
                    f"{providers}"
                )

    except Exception as exc:
        write_json(
            TYPE_ERROR,
            {
                "command": "startup",
                "error": str(exc),
            },
        )

        return 1

    loaded_voice: str | None = None

    write_json(
        TYPE_READY,
        {
            "voices": [
                {
                    "id": voice_id,
                    "name": voice_id,
                }
                for voice_id in sorted(
                    voices
                )
            ]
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

            # ----------------------------------------------------------
            # Quit
            # ----------------------------------------------------------

            if action == "quit":
                return 0

            # ----------------------------------------------------------
            # Load voice
            # ----------------------------------------------------------

            if action == "load":
                voice = command.get(
                    "voice"
                )

                if not isinstance(
                    voice,
                    str,
                ):
                    raise ValueError(
                        "load requires a voice"
                    )

                if voice not in voices:
                    raise ValueError(
                        f"Unknown voice: "
                        f"{voice}"
                    )

                # This also verifies that the merged mapping contains
                # a usable style vector for the requested voice.
                kokoro.get_voice_style(
                    voice
                )

                loaded_voice = voice

                write_json(
                    TYPE_VOICE_LOADED,
                    {
                        "voice": voice,
                    },
                )

                continue

            # ----------------------------------------------------------
            # Speak
            # ----------------------------------------------------------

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

                asyncio.run(
                    synthesize(
                        kokoro,
                        text,
                        loaded_voice,
                    )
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


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------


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
            voices = discover_voices()

            print(
                json.dumps(
                    [
                        {
                            "id": voice_id,
                            "name": voice_id,
                        }
                        for voice_id in sorted(
                            voices
                        )
                    ],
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