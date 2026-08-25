from __future__ import annotations

import json
import os
import struct
import subprocess
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable


TYPE_COMMAND = 1
TYPE_READY = 2
TYPE_VOICE_LOADED = 3
TYPE_AUDIO_START = 4
TYPE_AUDIO = 5
TYPE_AUDIO_END = 6
TYPE_SPEAK_DONE = 7
TYPE_ERROR = 8

HEADER = struct.Struct("!BI")


@dataclass(frozen=True)
class Voice:
    id: str
    name: str


@dataclass(frozen=True)
class Engine:
    id: str
    name: str
    project_dir: Path
    worker_path: Path
    voices: tuple[Voice, ...]


class EngineManager:
    def __init__(
        self,
        engines_dir: Path,
        player: Any,
        on_speak_finished: Callable[
            [],
            None,
        ]
        | None = None,
        on_error: Callable[
            [str],
            None,
        ]
        | None = None,
    ) -> None:
        self.engines_dir = engines_dir
        self.player = player

        self.on_speak_finished = (
            on_speak_finished
        )
        self.on_error = on_error

        self.process: (
            subprocess.Popen[bytes]
            | None
        ) = None

        self.engine: Engine | None = None
        self.voice: Voice | None = None

        self.reader_thread: (
            threading.Thread
            | None
        ) = None

        self.ready_event = (
            threading.Event()
        )

        self.start_error: str | None = None

        self.voice_loaded_event = (
            threading.Event()
        )

        self.voice_load_error: str | None = None

        self.write_lock = threading.Lock()

        self.audio_started = False

        self.generation = 0

    # ------------------------------------------------------------------
    # Discovery
    # ------------------------------------------------------------------

    def discover(self) -> list[Engine]:
        engines: list[Engine] = []

        if not self.engines_dir.exists():
            return engines

        for project_dir in sorted(
            self.engines_dir.iterdir()
        ):
            if not project_dir.is_dir():
                continue

            worker_path = (
                project_dir / "worker.py"
            )

            pyproject = (
                project_dir / "pyproject.toml"
            )

            if (
                not worker_path.exists()
                or not pyproject.exists()
            ):
                continue

            voices = self.discover_voices(
                project_dir
            )

            engines.append(
                Engine(
                    id=project_dir.name,
                    name=project_dir.name.replace(
                        "_",
                        " ",
                    ).title(),
                    project_dir=project_dir,
                    worker_path=worker_path,
                    voices=tuple(voices),
                )
            )

        return engines

    def discover_voices(
        self,
        project_dir: Path,
    ) -> list[Voice]:
        result = subprocess.run(
            [
                str(
                    self._python(
                        project_dir
                    )
                ),
                "worker.py",
                "--list-voices",
            ],
            cwd=project_dir,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=False,
        )

        if result.returncode != 0:
            raise RuntimeError(
                f"Could not discover voices for "
                f"{project_dir.name}"
            )

        try:
            data: Any = json.loads(
                result.stdout
            )

        except json.JSONDecodeError as exc:
            raise RuntimeError(
                f"Invalid voice list from "
                f"{project_dir.name}"
            ) from exc

        if not isinstance(
            data,
            list,
        ):
            return []

        voices: list[Voice] = []

        for item in data:
            if not isinstance(
                item,
                dict,
            ):
                continue

            voice_id = item.get("id")
            voice_name = item.get("name")

            if not isinstance(
                voice_id,
                str,
            ):
                continue

            if not isinstance(
                voice_name,
                str,
            ):
                voice_name = voice_id

            voices.append(
                Voice(
                    id=voice_id,
                    name=voice_name,
                )
            )

        return voices

    @staticmethod
    def _python(
        project_dir: Path,
    ) -> Path:
        python = (
            project_dir
            / ".venv"
            / "bin"
            / "python"
        )

        if not python.exists():
            raise RuntimeError(
                f"Missing engine environment:\n"
                f"{python}\n\n"
                f"Run:\n"
                f"cd {project_dir}\n"
                f"uv sync"
            )

        return python

    # ------------------------------------------------------------------
    # Process
    # ------------------------------------------------------------------

    def start(
        self,
        engine: Engine,
        cuda: bool,
    ) -> None:
        self.stop()

        self.generation += 1

        generation = self.generation

        env = os.environ.copy()

        env.pop(
            "VIRTUAL_ENV",
            None,
        )

        command = [
            str(
                self._python(
                    engine.project_dir
                )
            ),
            str(engine.worker_path),
        ]

        if cuda:
            command.append(
                "--cuda"
            )

        process = subprocess.Popen(
            command,
            cwd=engine.project_dir,
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=None,
        )

        self.process = process
        self.engine = engine
        self.voice = None

        self.ready_event.clear()
        self.start_error = None

        self.reader_thread = threading.Thread(
            target=self._reader,
            args=(
                process,
                generation,
            ),
            daemon=True,
        )

        self.reader_thread.start()

        if not self.ready_event.wait(
            timeout=30
        ):
            self.stop()

            raise RuntimeError(
                f"{engine.name} worker "
                "did not become ready"
            )

        if self.start_error is not None:
            error = self.start_error

            self.stop()

            raise RuntimeError(error)

    def stop(self) -> None:
        self.generation += 1

        process = self.process

        self.process = None
        self.engine = None
        self.voice = None

        self.ready_event.clear()
        self.start_error = None

        self.voice_loaded_event.clear()
        self.voice_load_error = None

        self.player.stop()
        self.audio_started = False

        if process is None:
            return

        if process.poll() is None:
            try:
                self._send(
                    {
                        "command": "quit"
                    },
                    process,
                )

            except Exception:
                pass

            try:
                process.wait(
                    timeout=1
                )

            except subprocess.TimeoutExpired:
                process.terminate()

                try:
                    process.wait(
                        timeout=1
                    )

                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()

        if process.stdin is not None:
            try:
                process.stdin.close()

            except OSError:
                pass

        if process.stdout is not None:
            try:
                process.stdout.close()

            except OSError:
                pass

    # ------------------------------------------------------------------
    # Voice
    # ------------------------------------------------------------------

    def load_voice(
        self,
        voice: Voice,
    ) -> None:
        if self.process is None:
            raise RuntimeError(
                "No engine worker is running"
            )

        if self.voice == voice:
            return

        self.voice_loaded_event.clear()
        self.voice_load_error = None

        self._send(
            {
                "command": "load",
                "voice": voice.id,
            }
        )

        if not self.voice_loaded_event.wait(
            timeout=120
        ):
            raise RuntimeError(
                f"Timed out loading "
                f"{voice.name}"
            )

        if self.voice_load_error is not None:
            error = self.voice_load_error

            self.voice_load_error = None

            raise RuntimeError(error)

        self.voice = voice

    # ------------------------------------------------------------------
    # Speech
    # ------------------------------------------------------------------

    def speak(
        self,
        text: str,
    ) -> bool:
        process = self.process

        if process is None:
            raise RuntimeError(
                "No engine worker is running"
            )

        if process.poll() is not None:
            raise RuntimeError(
                "Engine worker exited"
            )

        if self.voice is None:
            return False

        self._send(
            {
                "command": "speak",
                "text": text,
            }
        )

        return True

    # ------------------------------------------------------------------
    # IPC
    # ------------------------------------------------------------------

    def _send(
        self,
        data: dict[str, Any],
        process: (
            subprocess.Popen[bytes]
            | None
        ) = None,
    ) -> None:
        process = (
            process
            if process is not None
            else self.process
        )

        if process is None:
            raise RuntimeError(
                "No engine worker is running"
            )

        if process.stdin is None:
            raise RuntimeError(
                "Engine worker stdin is unavailable"
            )

        payload = json.dumps(
            data,
            separators=(",", ":"),
        ).encode("utf-8")

        frame = (
            HEADER.pack(
                TYPE_COMMAND,
                len(payload),
            )
            + payload
        )

        with self.write_lock:
            process.stdin.write(
                frame
            )

            process.stdin.flush()

    @staticmethod
    def _read_exact(
        stream: Any,
        size: int,
    ) -> bytes | None:
        data = bytearray()

        while len(data) < size:
            chunk = stream.read(
                size - len(data)
            )

            if not chunk:
                return None

            data.extend(chunk)

        return bytes(data)

    def _read_frame(
        self,
        stream: Any,
    ) -> tuple[int, bytes] | None:
        header = self._read_exact(
            stream,
            HEADER.size,
        )

        if header is None:
            return None

        message_type, length = (
            HEADER.unpack(header)
        )

        payload = self._read_exact(
            stream,
            length
        )

        if payload is None:
            return None

        return (
            message_type,
            payload,
        )

    def _reader(
        self,
        process: subprocess.Popen[bytes],
        generation: int,
    ) -> None:
        stdout = process.stdout

        if stdout is None:
            return

        try:
            while True:
                frame = self._read_frame(
                    stdout
                )

                if frame is None:
                    return

                if generation != self.generation:
                    return

                message_type, payload = frame

                self._handle(
                    message_type,
                    payload,
                    generation,
                )

        except Exception as exc:
            if (
                generation
                == self.generation
            ):
                self._engine_error(
                    str(exc)
                )

    # ------------------------------------------------------------------
    # Worker messages
    # ------------------------------------------------------------------

    def _handle(
        self,
        message_type: int,
        payload: bytes,
        generation: int,
    ) -> None:
        if generation != self.generation:
            return

        if message_type == TYPE_READY:
            self.ready_event.set()
            return

        if message_type == TYPE_ERROR:
            data = json.loads(
                payload.decode("utf-8")
            )

            error = str(
                data.get(
                    "error",
                    "Unknown engine error",
                )
            )

            command = data.get(
                "command"
            )

            if command == "startup":
                self.start_error = error
                self.ready_event.set()
                return

            if command == "load":
                self.voice_load_error = error
                self.voice_loaded_event.set()
                return

            self._engine_error(
                error
            )
            return

        if message_type == TYPE_VOICE_LOADED:
            self.voice_loaded_event.set()
            return

        if message_type == TYPE_AUDIO_START:
            data = json.loads(
                payload.decode("utf-8")
            )

            if generation != self.generation:
                return

            self.player.start(
                sample_rate=int(
                    data["sample_rate"]
                ),
                sample_width=int(
                    data["sample_width"]
                ),
                channels=int(
                    data["channels"]
                ),
            )

            self.audio_started = True
            return

        if message_type == TYPE_AUDIO:
            if generation != self.generation:
                return

            if not self.audio_started:
                raise RuntimeError(
                    "Received audio before "
                    "AUDIO_START"
                )

            self.player.write(
                payload
            )
            return

        if message_type == TYPE_AUDIO_END:
            if generation != self.generation:
                return

            if self.audio_started:
                self.player.finish()

            self.audio_started = False
            return

        if message_type == TYPE_SPEAK_DONE:
            if generation != self.generation:
                return

            if self.on_speak_finished is not None:
                self.on_speak_finished()

            return

        raise RuntimeError(
            f"Unknown worker message "
            f"type: {message_type}"
        )

    def _engine_error(
        self,
        error: str,
    ) -> None:
        self.player.stop()
        self.audio_started = False

        if self.on_error is not None:
            self.on_error(error)