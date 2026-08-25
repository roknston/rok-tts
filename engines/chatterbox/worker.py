from __future__ import annotations

import argparse
import gc
import json
import struct
import sys
from pathlib import Path
from typing import Any

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parent

MODEL_DIR = PROJECT_ROOT / "models"
TOKENIZER_PATH = PROJECT_ROOT / "tokenizer.json"

DEFAULT_VOICE_PATH = (
    PROJECT_ROOT / "default_voice.wav"
)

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


# ----------------------------------------------------------------------
# Chatterbox Turbo
# ----------------------------------------------------------------------

SAMPLE_RATE = 24000
SAMPLE_WIDTH = 2
CHANNELS = 1

START_SPEECH_TOKEN = 6561
STOP_SPEECH_TOKEN = 6562
SILENCE_TOKEN = 4299

NUM_KV_HEADS = 16
HEAD_DIM = 64

MAX_NEW_TOKENS = 1024
REPETITION_PENALTY = 1.2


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


def discover_voices() -> list[dict[str, str]]:
    voices: list[dict[str, str]] = []

    if DEFAULT_VOICE_PATH.exists():
        voices.append(
            {
                "id": "default",
                "name": "Default",
            }
        )

    if VOICES_DIR.exists():
        for voice_path in sorted(
            VOICES_DIR.glob("*.wav")
        ):
            voices.append(
                {
                    "id": voice_path.stem,
                    "name": voice_path.stem,
                }
            )

    return voices


def get_voice_path(
    voice_id: str,
) -> Path:
    if voice_id == "default":
        path = DEFAULT_VOICE_PATH
    else:
        path = (
            VOICES_DIR
            / f"{voice_id}.wav"
        )

    if not path.exists():
        raise FileNotFoundError(
            f"Voice file not found:\n"
            f"{path}"
        )

    return path


# ----------------------------------------------------------------------
# Repetition penalty
# ----------------------------------------------------------------------


class RepetitionPenalty:
    def __init__(
        self,
        penalty: float,
    ) -> None:
        if penalty <= 0:
            raise ValueError(
                "Repetition penalty must be positive"
            )

        self.penalty = penalty

    def __call__(
        self,
        input_ids: np.ndarray,
        scores: np.ndarray,
    ) -> np.ndarray:
        score = np.take_along_axis(
            scores,
            input_ids,
            axis=1,
        )

        score = np.where(
            score < 0,
            score * self.penalty,
            score / self.penalty,
        )

        processed = scores.copy()

        np.put_along_axis(
            processed,
            input_ids,
            score,
            axis=1,
        )

        return processed


# ----------------------------------------------------------------------
# Chatterbox
# ----------------------------------------------------------------------


class Chatterbox:
    def __init__(
        self,
        onnxruntime: Any,
        tokenizer: Any,
        use_cuda: bool,
    ) -> None:
        self.ort = onnxruntime
        self.tokenizer = tokenizer

        generation_providers = (
            self._generation_providers(
                use_cuda
            )
        )

        # The conditional decoder currently runs on CPU.
        # The other three sessions use CUDA when enabled.
        decoder_providers = [
            "CPUExecutionProvider"
        ]

        self.speech_encoder = (
            self._load_session(
                SPEECH_ENCODER_MODEL,
                generation_providers,
            )
        )

        self.embed_tokens = (
            self._load_session(
                EMBED_TOKENS_MODEL,
                generation_providers,
            )
        )

        self.language_model = (
            self._load_session(
                LANGUAGE_MODEL,
                generation_providers,
            )
        )

        self.conditional_decoder = (
            self._load_session(
                CONDITIONAL_DECODER_MODEL,
                decoder_providers,
            )
        )

        if use_cuda:
            self._verify_cuda()

        self.repetition_penalty = (
            RepetitionPenalty(
                REPETITION_PENALTY
            )
        )

    # ------------------------------------------------------------------
    # Runtime providers
    # ------------------------------------------------------------------

    def _generation_providers(
        self,
        use_cuda: bool,
    ) -> list[str]:
        if not use_cuda:
            return [
                "CPUExecutionProvider"
            ]

        available = (
            self.ort.get_available_providers()
        )

        if (
            "CUDAExecutionProvider"
            not in available
        ):
            raise RuntimeError(
                "CUDA was requested but "
                "CUDAExecutionProvider "
                "is not available. "
                f"Available providers: "
                f"{available}"
            )

        return [
            "CUDAExecutionProvider",
            "CPUExecutionProvider",
        ]

    def _load_session(
        self,
        filename: str,
        providers: list[str],
    ) -> Any:
        path = MODEL_DIR / filename

        if not path.exists():
            raise FileNotFoundError(
                f"Chatterbox model not found:\n"
                f"{path}"
            )

        return self.ort.InferenceSession(
            str(path),
            providers=providers,
        )

    def _verify_cuda(self) -> None:
        sessions = (
            self.speech_encoder,
            self.embed_tokens,
            self.language_model,
        )

        for session in sessions:
            if (
                "CUDAExecutionProvider"
                not in session.get_providers()
            ):
                raise RuntimeError(
                    "CUDA was requested but "
                    "CUDAExecutionProvider "
                    "is not active for all "
                    "Chatterbox generation sessions."
                )

        if (
            "CUDAExecutionProvider"
            in self.conditional_decoder.get_providers()
        ):
            raise RuntimeError(
                "Conditional decoder must run "
                "on CPU in Chatterbox CUDA mode."
            )

    # ------------------------------------------------------------------
    # Speaker conditioning
    # ------------------------------------------------------------------

    def encode_voice(
        self,
        voice_path: Path,
    ) -> tuple:
        import librosa

        if not voice_path.exists():
            raise FileNotFoundError(
                f"Voice file not found:\n"
                f"{voice_path}"
            )

        audio, _ = librosa.load(
            str(voice_path),
            sr=SAMPLE_RATE,
        )

        duration = (
            len(audio) / SAMPLE_RATE
        )

        if duration < 5.0:
            raise ValueError(
                "Chatterbox reference audio must "
                "be at least 5 seconds long."
            )

        if not np.isfinite(audio).all():
            raise ValueError(
                "Chatterbox reference audio contains "
                "NaN or Inf values."
            )

        peak = float(
            np.max(
                np.abs(audio)
            )
        )

        if peak <= 0.0:
            raise ValueError(
                "Chatterbox reference audio is silent."
            )

        # Normalize the recording so unusually quiet or loud
        # reference files do not produce invalid speaker features.
        audio = audio / peak

        # Keep the reference reasonably sized.
        # Ten seconds is enough for speaker conditioning and avoids
        # carrying unnecessarily large recordings through the model.
        audio = audio[
            :SAMPLE_RATE * 10
        ]

        audio_values = (
            audio[
                np.newaxis,
                :,
            ]
            .astype(np.float32)
        )

        outputs = (
            self.speech_encoder.run(
                None,
                {
                    "audio_values": (
                        audio_values
                    )
                },
            )
        )

        if len(outputs) != 4:
            raise RuntimeError(
                "Speech encoder returned "
                f"{len(outputs)} outputs; "
                "expected 4."
            )

        (
            cond_emb,
            prompt_token,
            speaker_embeddings,
            speaker_features,
        ) = outputs

        if not np.isfinite(
            speaker_features
        ).all():
            raise RuntimeError(
                "Chatterbox could not extract valid "
                "speaker features from this reference "
                "audio. Try a clean 5-10 second recording "
                "containing mostly speech."
            )

        if not np.isfinite(
            speaker_embeddings
        ).all():
            raise RuntimeError(
                "Chatterbox could not extract valid "
                "speaker embeddings from this reference "
                "audio."
            )

        return (
            cond_emb,
            prompt_token,
            speaker_embeddings,
            speaker_features,
        )

    # ------------------------------------------------------------------
    # Synthesis
    # ------------------------------------------------------------------

    def synthesize(
        self,
        text: str,
        speaker_conditioning: tuple,
    ) -> np.ndarray:
        (
            cond_emb,
            prompt_token,
            speaker_embeddings,
            speaker_features,
        ) = speaker_conditioning

        encoded = self.tokenizer.encode(
            text
        )

        input_ids = np.array(
            [
                encoded.ids
            ],
            dtype=np.int64,
        )

        if input_ids.shape[1] == 0:
            raise ValueError(
                "Tokenizer produced zero tokens."
            )

        generated_tokens = np.array(
            [
                [START_SPEECH_TOKEN]
            ],
            dtype=np.int64,
        )

        past_key_values: dict[
            str,
            np.ndarray,
        ] = {}

        attention_mask: np.ndarray | None = None
        position_ids: np.ndarray | None = None
        batch_size: int | None = None

        for step in range(
            MAX_NEW_TOKENS
        ):
            inputs_embeds = (
                self.embed_tokens.run(
                    None,
                    {
                        "input_ids": input_ids
                    },
                )[0]
            )

            if step == 0:
                inputs_embeds = (
                    np.concatenate(
                        (
                            cond_emb,
                            inputs_embeds,
                        ),
                        axis=1,
                    )
                )

                (
                    batch_size,
                    sequence_length,
                    _,
                ) = inputs_embeds.shape

                if batch_size != 1:
                    raise RuntimeError(
                        "Expected batch size 1, "
                        f"got {batch_size}"
                    )

                past_key_values = {
                    input_info.name: np.zeros(
                        [
                            batch_size,
                            int(input_info.shape[1]),
                            0,
                            int(input_info.shape[3]),
                        ],
                        dtype=(
                            np.float16
                            if input_info.type
                            == "tensor(float16)"
                            else np.float32
                        ),
                    )
                    for input_info in (
                        self.language_model.get_inputs()
                    )
                    if "past_key_values"
                    in input_info.name
                }

                attention_mask = np.ones(
                    (
                        batch_size,
                        sequence_length,
                    ),
                    dtype=np.int64,
                )

                position_ids = np.arange(
                    sequence_length,
                    dtype=np.int64,
                ).reshape(
                    1,
                    -1,
                ).repeat(
                    batch_size,
                    axis=0,
                )

            if (
                attention_mask is None
                or position_ids is None
                or batch_size is None
            ):
                raise RuntimeError(
                    "Generation state was not initialized."
                )

            outputs = (
                self.language_model.run(
                    None,
                    {
                        "inputs_embeds": (
                            inputs_embeds
                        ),
                        "attention_mask": (
                            attention_mask
                        ),
                        "position_ids": (
                            position_ids
                        ),
                        **past_key_values,
                    },
                )
            )

            logits = outputs[0]

            present_key_values = (
                outputs[1:]
            )

            logits = logits[
                :,
                -1,
                :,
            ]

            logits = (
                self.repetition_penalty(
                    generated_tokens,
                    logits,
                )
            )

            next_token = np.argmax(
                logits,
                axis=-1,
                keepdims=True,
            ).astype(
                np.int64
            )

            generated_tokens = (
                np.concatenate(
                    [
                        generated_tokens,
                        next_token,
                    ],
                    axis=-1,
                )
            )

            if (
                next_token.flatten()
                == STOP_SPEECH_TOKEN
            ).all():
                break

            input_ids = next_token

            attention_mask = np.concatenate(
                [
                    attention_mask,
                    np.ones(
                        (
                            batch_size,
                            1,
                        ),
                        dtype=np.int64,
                    ),
                ],
                axis=1,
            )

            position_ids = (
                position_ids[:, -1:]
                + 1
            )

            for key, value in zip(
                past_key_values.keys(),
                present_key_values,
            ):
                past_key_values[key] = value

        speech_tokens = generated_tokens[
            :,
            1:-1,
        ]

        if speech_tokens.shape[1] == 0:
            raise RuntimeError(
                "No speech tokens were generated."
            )

        silence_tokens = np.full(
            (
                speech_tokens.shape[0],
                3,
            ),
            SILENCE_TOKEN,
            dtype=np.int64,
        )

        speech_tokens = np.concatenate(
            [
                prompt_token,
                speech_tokens,
                silence_tokens,
            ],
            axis=1,
        )

        waveform = (
            self.conditional_decoder.run(
                None,
                {
                    "speech_tokens": (
                        speech_tokens
                    ),
                    "speaker_embeddings": (
                        speaker_embeddings
                    ),
                    "speaker_features": (
                        speaker_features
                    ),
                },
            )[0]
        )

        if not np.isfinite(
            waveform
        ).all():
            raise RuntimeError(
                "Chatterbox conditional decoder "
                "produced invalid audio."
            )

        return np.squeeze(
            waveform,
            axis=0,
        ).astype(
            np.float32
        )


# ----------------------------------------------------------------------
# Worker
# ----------------------------------------------------------------------


def run_worker(
    use_cuda: bool,
) -> int:
    try:
        import onnxruntime

        from tokenizers import Tokenizer

        if not TOKENIZER_PATH.exists():
            raise FileNotFoundError(
                f"Tokenizer not found:\n"
                f"{TOKENIZER_PATH}"
            )

        required_models = (
            SPEECH_ENCODER_MODEL,
            EMBED_TOKENS_MODEL,
            LANGUAGE_MODEL,
            CONDITIONAL_DECODER_MODEL,
        )

        for filename in required_models:
            path = MODEL_DIR / filename

            if not path.exists():
                raise FileNotFoundError(
                    f"Chatterbox model not found:\n"
                    f"{path}"
                )

        onnxruntime.preload_dlls(
            directory=""
        )

        tokenizer = Tokenizer.from_file(
            str(TOKENIZER_PATH)
        )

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

    model: Chatterbox | None = None

    loaded_voice: str | None = None
    speaker_conditioning: tuple | None = None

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

            # ----------------------------------------------------------
            # Quit
            # ----------------------------------------------------------

            if action == "quit":
                return 0

            # ----------------------------------------------------------
            # Load voice
            # ----------------------------------------------------------

            if action == "load":
                requested_voice = command.get(
                    "voice"
                )

                if not isinstance(
                    requested_voice,
                    str,
                ):
                    raise ValueError(
                        "load requires a voice"
                    )

                if requested_voice not in voices:
                    raise ValueError(
                        f"Unknown voice: "
                        f"{requested_voice}"
                    )

                if model is None:
                    model = Chatterbox(
                        onnxruntime,
                        tokenizer,
                        use_cuda,
                    )

                speaker_conditioning = (
                    model.encode_voice(
                        get_voice_path(
                            requested_voice
                        )
                    )
                )

                loaded_voice = requested_voice

                write_json(
                    TYPE_VOICE_LOADED,
                    {
                        "voice": requested_voice,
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

                if model is None:
                    raise RuntimeError(
                        "Chatterbox is not loaded"
                    )

                if loaded_voice is None:
                    raise RuntimeError(
                        "No voice is loaded"
                    )

                if speaker_conditioning is None:
                    raise RuntimeError(
                        "Voice conditioning "
                        "is not loaded"
                    )

                waveform = model.synthesize(
                    text,
                    speaker_conditioning,
                )

                write_json(
                    TYPE_AUDIO_START,
                    {
                        "sample_rate": SAMPLE_RATE,
                        "sample_width": SAMPLE_WIDTH,
                        "channels": CHANNELS,
                    },
                )

                chunk_size = (
                    SAMPLE_RATE // 4
                )

                for start in range(
                    0,
                    len(waveform),
                    chunk_size,
                ):
                    chunk = np.clip(
                        waveform[
                            start:
                            start + chunk_size
                        ],
                        -1.0,
                        1.0,
                    )

                    pcm = (
                        chunk * 32767.0
                    ).astype(
                        np.int16
                    ).tobytes()

                    write_frame(
                        TYPE_AUDIO,
                        pcm,
                    )

                write_frame(
                    TYPE_AUDIO_END
                )

                write_frame(
                    TYPE_SPEAK_DONE
                )

                del waveform

                gc.collect()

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