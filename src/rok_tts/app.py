from __future__ import annotations

import ctypes
import threading
from pathlib import Path

# gtk4-layer-shell must be loaded before GTK/PyGObject.
ctypes.CDLL("libgtk4-layer-shell.so")

import gi

gi.require_version("Gtk", "4.0")
gi.require_version("Gdk", "4.0")

from gi.repository import Gio, GLib, Gtk

from .audio import PipeWirePlayer
from .config import Config
from .piper import PiperEngine, VoiceModel
from .window import TTSWindow


APP_ID = "com.roktts.RokTTS"

PROJECT_ROOT = Path(__file__).resolve().parents[2]
VOICES_DIR = PROJECT_ROOT / "voices"


class RokTTSApplication(Gtk.Application):
    def __init__(self) -> None:
        super().__init__(
            application_id=APP_ID,
            flags=Gio.ApplicationFlags.FLAGS_NONE,
        )

        self.config = Config.load()

        self.piper: PiperEngine | None = None
        self.player: PipeWirePlayer | None = None

        self.window: TTSWindow | None = None
        self.voices: list[VoiceModel] = []

        self.busy = False
        self.loading_voice = False
        self.shutting_down = False

    # ------------------------------------------------------------------
    # Application lifecycle
    # ------------------------------------------------------------------

    def do_activate(self) -> None:
        if self.shutting_down:
            return

        if self.piper is None:
            try:
                self._initialize_backend()

            except Exception as exc:
                self._show_startup_error(
                    str(exc)
                )
                return

        if self.window is None:
            self.voices = self.piper.discover_voices()

            if not self.voices:
                self.show_error(
                    "No voices found",
                    f"No Piper voice models were found in:\n"
                    f"{VOICES_DIR}",
                )
                return

            selected_voice = (
                self._get_saved_voice()
            )

            self.window = TTSWindow(
                application=self,
                config=self.config,
                voices=self.voices,
                selected_voice=selected_voice,
                on_quit=self.quit_application,
                on_speak=self.speak,
                on_voice_changed=self.voice_changed,
            )

            # Load the initial voice.
            assert selected_voice is not None

            self._load_voice(
                selected_voice
            )

            self.window.show()

            return

        # Existing application:
        #
        # hidden  -> show
        # visible -> hide
        if self.window.visible:
            self.window.hide()
        else:
            self.window.show()

    def _initialize_backend(self) -> None:
        self.piper = PiperEngine(
            VOICES_DIR,
            use_cuda=self.config.cuda,
        )

        self.player = PipeWirePlayer()

    def do_shutdown(self) -> None:
        self.shutting_down = True

        if self.player is not None:
            self.player.close()

        if self.piper is not None:
            self.piper.unload()

        Gtk.Application.do_shutdown(self)

    # ------------------------------------------------------------------
    # Voice selection/loading
    # ------------------------------------------------------------------

    def _get_saved_voice(
        self,
    ) -> VoiceModel | None:
        if not self.voices:
            return None

        if self.config.voice is not None:
            for voice in self.voices:
                if voice.name == self.config.voice:
                    return voice

        return self.voices[0]

    def voice_changed(
        self,
        voice: VoiceModel,
    ) -> None:
        self.config.set_voice(
            voice.name
        )

        self._load_voice(
            voice
        )

    def _load_voice(
        self,
        voice: VoiceModel,
    ) -> None:
        if self.piper is None:
            return

        self.loading_voice = True

        threading.Thread(
            target=self._load_voice_worker,
            args=(voice,),
            daemon=True,
        ).start()

    def _load_voice_worker(
        self,
        voice: VoiceModel,
    ) -> None:
        assert self.piper is not None

        try:
            self.piper.load(
                voice
            )

        except Exception as exc:
            GLib.idle_add(
                self._voice_load_failed,
                voice,
                str(exc),
            )
            return

        GLib.idle_add(
            self._voice_loaded,
            voice,
        )

    def _voice_loaded(
        self,
        voice: VoiceModel,
    ) -> bool:
        self.loading_voice = False

        return GLib.SOURCE_REMOVE

    def _voice_load_failed(
        self,
        voice: VoiceModel,
        error: str,
    ) -> bool:
        self.loading_voice = False

        if self.config.cuda:
            self.show_error(
                "CUDA is not available",
                "CUDA is enabled in config.json, "
                "but Piper could not initialize CUDA.\n\n"
                'Set "cuda": false in config.json '
                "to use CPU synthesis.\n\n"
                f"Details:\n{error}",
            )
        else:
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
        voice: VoiceModel,
    ) -> bool:
        if self.busy:
            return False

        if self.loading_voice:
            return False

        if self.piper is None:
            return False

        if self.player is None:
            return False

        if not self.piper.is_loaded(
            voice.name
        ):
            return False

        self.busy = True

        threading.Thread(
            target=self._speak_worker,
            args=(text, voice),
            daemon=True,
        ).start()

        return True

    def _speak_worker(
        self,
        text: str,
        voice: VoiceModel,
    ) -> None:
        assert self.piper is not None
        assert self.player is not None

        try:
            started = False

            for chunk in self.piper.synthesize(
                text,
                voice.name,
            ):
                if self.shutting_down:
                    return

                if not started:
                    self.player.start(
                        sample_rate=chunk.sample_rate,
                        sample_width=chunk.sample_width,
                        channels=chunk.sample_channels,
                    )

                    started = True

                self.player.write(
                    chunk.audio_int16_bytes
                )

            if started:
                self.player.finish()

            GLib.idle_add(
                self._synthesis_finished
            )

        except Exception as exc:
            self.player.stop()

            GLib.idle_add(
                self._synthesis_failed,
                str(exc),
            )

    def _synthesis_finished(
        self,
    ) -> bool:
        self.busy = False

        return GLib.SOURCE_REMOVE

    def _synthesis_failed(
        self,
        error: str,
    ) -> bool:
        self.busy = False

        print(
            f"Synthesis error: {error}",
            flush=True,
        )

        return GLib.SOURCE_REMOVE

    # ------------------------------------------------------------------
    # Error dialog
    # ------------------------------------------------------------------

    def _show_startup_error(
        self,
        error: str,
    ) -> None:
        if self.config.cuda:
            self.show_error(
                "CUDA is not available",
                "CUDA is enabled in config.json, "
                "but CUDA could not be initialized.\n\n"
                'Set "cuda": false in config.json '
                "to use CPU synthesis.\n\n"
                f"Details:\n{error}",
            )
        else:
            self.show_error(
                "Could not start Rok TTS",
                error,
            )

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