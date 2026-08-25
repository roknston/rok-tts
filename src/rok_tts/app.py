from __future__ import annotations

import ctypes
import threading
from pathlib import Path

ctypes.CDLL("libgtk4-layer-shell.so")

import gi

gi.require_version("Gtk", "4.0")
gi.require_version("Gdk", "4.0")

from gi.repository import Gio, GLib, Gtk

from .audio import PipeWirePlayer
from .config import Config
from .engine import Engine, EngineManager, Voice
from .window import TTSWindow


APP_ID = "com.roktts.RokTTS"

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ENGINES_DIR = PROJECT_ROOT / "engines"


class RokTTSApplication(Gtk.Application):
    def __init__(self) -> None:
        super().__init__(
            application_id=APP_ID,
            flags=Gio.ApplicationFlags.FLAGS_NONE,
        )

        self.config = Config.load()

        self.player: PipeWirePlayer | None = None
        self.engine_manager: EngineManager | None = None

        self.window: TTSWindow | None = None

        self.engines: list[Engine] = []

        self.current_engine: Engine | None = None
        self.current_voice: Voice | None = None

        self.loading = False
        self.busy = False
        self.shutting_down = False

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def do_activate(self) -> None:
        if self.shutting_down:
            return

        if self.engine_manager is None:
            try:
                self._initialize_backend()
            except Exception as exc:
                self.show_error(
                    "Could not start Rok TTS",
                    str(exc),
                )
                return

        if self.window is None:
            if not self.engines:
                self.show_error(
                    "No TTS engines found",
                    f"No engines were found in:\n"
                    f"{ENGINES_DIR}",
                )
                return

            self.current_engine = self._saved_engine()

            if self.current_engine is None:
                return

            self.current_voice = self._saved_voice(
                self.current_engine
            )

            self.window = TTSWindow(
                application=self,
                config=self.config,
                engines=self.engines,
                selected_engine=self.current_engine,
                voices=list(
                    self.current_engine.voices
                ),
                selected_voice=self.current_voice,
                on_quit=self.quit_application,
                on_speak=self.speak,
                on_engine_changed=self.engine_changed,
                on_voice_changed=self.voice_changed,
            )

            self.window.show()

            if self.current_voice is not None:
                self.loading = True

                self.window.set_controls_busy(
                    True
                )

                self._start_engine(
                    self.current_engine,
                    self.current_voice,
                )

            return

        if self.window.visible:
            self.window.hide()
        else:
            self.window.show()

    def _initialize_backend(self) -> None:
        self.player = PipeWirePlayer()

        self.engine_manager = EngineManager(
            engines_dir=ENGINES_DIR,
            player=self.player,
            on_speak_finished=self._speak_finished,
            on_error=self._engine_error,
        )

        self.engines = self.engine_manager.discover()

    def do_shutdown(self) -> None:
        self.shutting_down = True

        if self.engine_manager is not None:
            self.engine_manager.stop()

        if self.player is not None:
            self.player.close()

        Gtk.Application.do_shutdown(self)

    # ------------------------------------------------------------------
    # Selection
    # ------------------------------------------------------------------

    def _saved_engine(
        self,
    ) -> Engine | None:
        if self.config.engine is not None:
            for engine in self.engines:
                if engine.id == self.config.engine:
                    return engine

        return self.engines[0] if self.engines else None

    def _saved_voice(
        self,
        engine: Engine,
    ) -> Voice | None:
        saved_voice = self.config.get_engine_voice(
            engine.id
        )

        if saved_voice is not None:
            for voice in engine.voices:
                if voice.id == saved_voice:
                    return voice

        return (
            engine.voices[0]
            if engine.voices
            else None
        )

    # ------------------------------------------------------------------
    # Engine
    # ------------------------------------------------------------------

    def engine_changed(
        self,
        engine: Engine,
    ) -> None:
        if (
            self.shutting_down
            or self.busy
            or self.loading
        ):
            return

        self.current_engine = engine
        self.current_voice = self._saved_voice(
            engine
        )

        self.config.set_engine(
            engine.id
        )

        if self.engine_manager is not None:
            self.engine_manager.stop()

        if self.window is not None:
            self.window.set_voices(
                list(engine.voices),
                self.current_voice,
            )

        if self.current_voice is None:
            return

        self.loading = True

        if self.window is not None:
            self.window.set_controls_busy(
                True
            )

        self._start_engine(
            engine,
            self.current_voice,
        )

    def _start_engine(
        self,
        engine: Engine,
        voice: Voice,
    ) -> None:
        cuda = self.config.get_engine_cuda(
            engine.id
        )

        threading.Thread(
            target=self._start_engine_worker,
            args=(
                engine,
                voice,
                cuda,
            ),
            daemon=True,
        ).start()

    def _start_engine_worker(
        self,
        engine: Engine,
        voice: Voice,
        cuda: bool,
    ) -> None:
        manager = self.engine_manager

        if manager is None:
            return

        try:
            manager.start(
                engine,
                cuda,
            )

            manager.load_voice(
                voice
            )

        except Exception as exc:
            GLib.idle_add(
                self._engine_start_failed,
                str(exc),
            )
            return

        GLib.idle_add(
            self._engine_started
        )

    def _engine_started(
        self,
    ) -> bool:
        self.loading = False

        if self.window is not None:
            self.window.set_controls_busy(
                False
            )

        return GLib.SOURCE_REMOVE

    def _engine_start_failed(
        self,
        error: str,
    ) -> bool:
        self.loading = False

        if self.engine_manager is not None:
            self.engine_manager.stop()

        if self.window is not None:
            self.window.set_controls_busy(
                False
            )

        self.show_error(
            "TTS engine error",
            error,
        )

        return GLib.SOURCE_REMOVE

    # ------------------------------------------------------------------
    # Voice
    # ------------------------------------------------------------------

    def voice_changed(
        self,
        voice: Voice,
    ) -> None:
        if self.busy or self.loading:
            return

        if self.current_engine is None:
            return

        self.current_voice = voice

        self.config.set_engine_voice(
            self.current_engine.id,
            voice.id,
        )

        self.loading = True

        if self.window is not None:
            self.window.set_controls_busy(
                True
            )

        threading.Thread(
            target=self._load_voice_worker,
            args=(voice,),
            daemon=True,
        ).start()

    def _load_voice_worker(
        self,
        voice: Voice,
    ) -> None:
        manager = self.engine_manager

        if manager is None:
            GLib.idle_add(
                self._voice_load_failed,
                "TTS engine manager is not available.",
            )
            return

        try:
            manager.load_voice(
                voice
            )
        except Exception as exc:
            GLib.idle_add(
                self._voice_load_failed,
                str(exc),
            )
            return

        GLib.idle_add(
            self._voice_loaded
        )

    def _voice_loaded(
        self,
    ) -> bool:
        self.loading = False

        if self.window is not None:
            self.window.set_controls_busy(
                False
            )

        return GLib.SOURCE_REMOVE

    def _voice_load_failed(
        self,
        error: str,
    ) -> bool:
        self.loading = False

        if self.window is not None:
            self.window.set_controls_busy(
                False
            )

        self.show_error(
            "Voice loading failed",
            error,
        )

        return GLib.SOURCE_REMOVE

    # ------------------------------------------------------------------
    # Speech
    # ------------------------------------------------------------------

    def speak(
        self,
        text: str,
        voice: Voice,
    ) -> bool:
        if (
            self.busy
            or self.loading
            or self.current_voice is None
        ):
            return False

        if voice.id != self.current_voice.id:
            return False

        if self.engine_manager is None:
            return False

        try:
            accepted = (
                self.engine_manager.speak(
                    text
                )
            )
        except Exception as exc:
            self._engine_error(
                str(exc)
            )
            return False

        if not accepted:
            return False

        self.busy = True

        if self.window is not None:
            self.window.set_controls_busy(
                True
            )

        return True

    def _speak_finished(self) -> None:
        GLib.idle_add(
            self._speak_finished_ui
        )

    def _speak_finished_ui(
        self,
    ) -> bool:
        self.busy = False

        if self.window is not None:
            self.window.set_controls_busy(
                False
            )

        return GLib.SOURCE_REMOVE

    def _engine_error(
        self,
        error: str,
    ) -> None:
        GLib.idle_add(
            self._engine_error_ui,
            error,
        )

    def _engine_error_ui(
        self,
        error: str,
    ) -> bool:
        self.busy = False
        self.loading = False

        if self.window is not None:
            self.window.set_controls_busy(
                False
            )

        print(
            f"TTS engine error: {error}",
            flush=True,
        )

        return GLib.SOURCE_REMOVE

    # ------------------------------------------------------------------
    # Errors
    # ------------------------------------------------------------------

    def show_error(
        self,
        title: str,
        message: str,
    ) -> None:
        dialog = Gtk.AlertDialog()

        dialog.set_message(title)
        dialog.set_detail(message)

        parent = (
            self.window.window
            if self.window is not None
            else None
        )

        dialog.show(parent)

        print(
            f"{title}: {message}",
            flush=True,
        )

    # ------------------------------------------------------------------
    # Quit
    # ------------------------------------------------------------------

    def quit_application(self) -> None:
        if self.shutting_down:
            return

        self.quit()


def main() -> int:
    app = RokTTSApplication()

    return app.run(None)