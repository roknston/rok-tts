from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_FILE = PROJECT_ROOT / "config.json"


@dataclass
class Config:
    engine: str | None = None
    hide_on_enter: bool = False
    engines: dict[str, dict[str, Any]] = field(
        default_factory=dict
    )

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
                raise ValueError(
                    "config.json must contain an object"
                )

            engine = data.get("engine")
            if not isinstance(engine, str):
                engine = None

            hide_on_enter = data.get(
                "hide_on_enter",
                False,
            )

            if not isinstance(
                hide_on_enter,
                bool,
            ):
                hide_on_enter = False

            engines_data = data.get(
                "engines",
                {},
            )

            if not isinstance(
                engines_data,
                dict,
            ):
                engines_data = {}

            engines: dict[
                str,
                dict[str, Any],
            ] = {}

            for engine_id, settings in (
                engines_data.items()
            ):
                if not isinstance(
                    engine_id,
                    str,
                ):
                    continue

                if not isinstance(
                    settings,
                    dict,
                ):
                    continue

                engines[engine_id] = dict(
                    settings
                )

            return cls(
                engine=engine,
                hide_on_enter=hide_on_enter,
                engines=engines,
            )

        except (
            OSError,
            ValueError,
            TypeError,
            json.JSONDecodeError,
        ) as exc:
            print(
                f"Could not load config.json: "
                f"{exc}",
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
                        "engine": self.engine,
                        "hide_on_enter": (
                            self.hide_on_enter
                        ),
                        "engines": self.engines,
                    },
                    file,
                    indent=4,
                )

                file.write("\n")

        except OSError as exc:
            print(
                f"Could not save config.json: "
                f"{exc}",
                flush=True,
            )

    def set_engine(
        self,
        engine: str,
    ) -> None:
        self.engine = engine
        self.save()

    def get_engine_voice(
        self,
        engine: str,
    ) -> str | None:
        settings = self.engines.get(
            engine,
            {},
        )

        if not isinstance(
            settings,
            dict,
        ):
            return None

        voice = settings.get("voice")

        if not isinstance(voice, str):
            return None

        return voice

    def set_engine_voice(
        self,
        engine: str,
        voice: str,
    ) -> None:
        settings = self.engines.setdefault(
            engine,
            {},
        )

        settings["voice"] = voice

        self.save()

    def get_engine_cuda(
        self,
        engine: str,
    ) -> bool:
        settings = self.engines.get(
            engine,
            {},
        )

        if not isinstance(
            settings,
            dict,
        ):
            return True

        cuda = settings.get(
            "cuda",
            True,
        )

        if not isinstance(
            cuda,
            bool,
        ):
            return True

        return cuda

    def set_engine_cuda(
        self,
        engine: str,
        enabled: bool,
    ) -> None:
        settings = self.engines.setdefault(
            engine,
            {},
        )

        settings["cuda"] = enabled

        self.save()