from __future__ import annotations

import gc
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from typing import Iterator

import onnxruntime

# Load the CUDA/cuDNN libraries installed by uv before Piper creates
# its ONNX Runtime session.
onnxruntime.preload_dlls(directory="")

from piper import PiperVoice, SynthesisConfig


@dataclass(frozen=True)
class VoiceModel:
    name: str
    model_path: Path


class PiperEngine:
    def __init__(
        self,
        voices_dir: Path,
        use_cuda: bool = True,
    ) -> None:
        self.voices_dir = voices_dir
        self.use_cuda = use_cuda

        self._voice: PiperVoice | None = None
        self._loaded_name: str | None = None

        self._lock = Lock()

        if self.use_cuda:
            self._check_cuda_provider()

    def _check_cuda_provider(self) -> None:
        providers = onnxruntime.get_available_providers()

        if "CUDAExecutionProvider" not in providers:
            raise RuntimeError(
                "CUDAExecutionProvider is not available. "
                f"Available providers: {providers}"
            )

    def discover_voices(self) -> list[VoiceModel]:
        voices: list[VoiceModel] = []

        for model_path in sorted(
            self.voices_dir.glob("*.onnx")
        ):
            config_path = Path(
                f"{model_path}.json"
            )

            if not config_path.exists():
                continue

            voices.append(
                VoiceModel(
                    name=model_path.stem,
                    model_path=model_path,
                )
            )

        return voices

    def load(
        self,
        model: VoiceModel,
    ) -> None:
        with self._lock:
            if self._loaded_name == model.name:
                return

            # Release previous voice before loading another.
            self._voice = None
            self._loaded_name = None

            gc.collect()

            voice = PiperVoice.load(
                model.model_path,
                use_cuda=self.use_cuda,
            )

            # CUDAExecutionProvider can be installed but fail to
            # initialize. Check the actual Piper session.
            if self.use_cuda:
                providers = voice.session.get_providers()

                if "CUDAExecutionProvider" not in providers:
                    raise RuntimeError(
                        "CUDA was requested but "
                        "CUDAExecutionProvider is not active. "
                        f"Active providers: {providers}"
                    )

            self._voice = voice
            self._loaded_name = model.name

    def is_loaded(
        self,
        model_name: str,
    ) -> bool:
        with self._lock:
            return self._loaded_name == model_name

    def synthesize(
        self,
        text: str,
        model_name: str,
    ) -> Iterator:
        with self._lock:
            if self._voice is None:
                raise RuntimeError(
                    "No Piper voice is loaded"
                )

            if self._loaded_name != model_name:
                raise RuntimeError(
                    f"Loaded voice is {self._loaded_name!r}, "
                    f"but requested {model_name!r}"
                )

            voice = self._voice

        config = SynthesisConfig()

        yield from voice.synthesize(
            text,
            config,
        )

    def unload(self) -> None:
        with self._lock:
            self._voice = None
            self._loaded_name = None

        gc.collect()