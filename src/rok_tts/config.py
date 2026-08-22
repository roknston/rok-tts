from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_FILE = PROJECT_ROOT / "config.json"


@dataclass
class Config:
    voice: str | None = None
    cuda: bool = True
    hide_on_enter: bool = False

    @classmethod
    def load(cls) -> Config:
        if not CONFIG_FILE.exists():
            config = cls()
            config.save()
            return config

        try:
            with CONFIG_FILE.open(
                "r",
                encoding="utf-8",
            ) as file:
                data: Any = json.load(file)

            if not isinstance(data, dict):
                raise ValueError("config.json must contain an object")

            voice = data.get("voice")

            if voice is not None and not isinstance(voice, str):
                voice = None

            cuda = data.get("cuda", True)

            if not isinstance(cuda, bool):
                cuda = True

            hide_on_enter = data.get(
                "hide_on_enter",
                False,
            )

            if not isinstance(hide_on_enter, bool):
                hide_on_enter = False

            return cls(
                voice=voice,
                cuda=cuda,
                hide_on_enter=hide_on_enter,
            )

        except (
            OSError,
            ValueError,
            TypeError,
            json.JSONDecodeError,
        ) as exc:
            print(
                f"Could not load config.json: {exc}",
                flush=True,
            )

            return cls()

    def save(self) -> None:
        try:
            with CONFIG_FILE.open(
                "w",
                encoding="utf-8",
            ) as file:
                json.dump(
                    {
                        "voice": self.voice,
                        "cuda": self.cuda,
                        "hide_on_enter": self.hide_on_enter,
                    },
                    file,
                    indent=4,
                )

                file.write("\n")

        except OSError as exc:
            print(
                f"Could not save config.json: {exc}",
                flush=True,
            )

    def set_voice(self, voice: str) -> None:
        self.voice = voice
        self.save()