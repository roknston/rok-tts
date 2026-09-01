from __future__ import annotations

import ctypes
from typing import Callable

ctypes.CDLL("libgtk4-layer-shell.so")

import gi

gi.require_version("Gtk", "4.0")
gi.require_version("Gdk", "4.0")
gi.require_version("Gtk4LayerShell", "1.0")

from gi.repository import Gdk, Gtk
from gi.repository import Gtk4LayerShell as LayerShell

from .config import Config
from .engine import Engine, Voice


POPUP_WIDTH = 750
POPUP_HEIGHT = 140
BOTTOM_MARGIN = 30


class TTSWindow:
    def __init__(
        self,
        application: Gtk.Application,
        config: Config,
        engines: list[Engine],
        selected_engine: Engine | None,
        voices: list[Voice],
        selected_voice: Voice | None,
        on_quit: Callable[[], None],
        on_speak: Callable[
            [str, Voice],
            bool,
        ],
        on_engine_changed: Callable[
            [Engine],
            None,
        ],
        on_voice_changed: Callable[
            [Voice],
            None,
        ],
    ) -> None:
        self.application = application
        self.config = config

        self.engines = engines
        self.voices = voices

        self.current_engine = selected_engine
        self.current_voice = selected_voice

        self.on_quit = on_quit
        self.on_speak = on_speak
        self.on_engine_changed = on_engine_changed
        self.on_voice_changed = on_voice_changed

        self.window: Gtk.ApplicationWindow | None = None
        self.text_view: Gtk.TextView | None = None

        self.engine_dropdown: Gtk.DropDown | None = None
        self.voice_dropdown: Gtk.DropDown | None = None

        self.send_button: Gtk.Button | None = None
        self.close_button: Gtk.Button | None = None

        self._updating_selection = False

        self.create()

    # ------------------------------------------------------------------
    # Window creation
    # ------------------------------------------------------------------

    def create(self) -> None:
        self.window = Gtk.ApplicationWindow(
            application=self.application,
            title="Rok TTS",
        )

        self.window.set_default_size(
            POPUP_WIDTH,
            POPUP_HEIGHT,
        )

        LayerShell.init_for_window(
            self.window
        )

        LayerShell.set_namespace(
            self.window,
            "rok-tts",
        )

        LayerShell.set_layer(
            self.window,
            LayerShell.Layer.TOP,
        )

        LayerShell.set_anchor(
            self.window,
            LayerShell.Edge.BOTTOM,
            True,
        )

        LayerShell.set_margin(
            self.window,
            LayerShell.Edge.BOTTOM,
            BOTTOM_MARGIN,
        )

        LayerShell.set_exclusive_zone(
            self.window,
            0,
        )

        LayerShell.set_keyboard_mode(
            self.window,
            LayerShell.KeyboardMode.NONE,
        )

        self.window.set_decorated(False)

        root = Gtk.Box(
            orientation=Gtk.Orientation.VERTICAL,
            spacing=6,
        )

        root.set_margin_top(8)
        root.set_margin_bottom(8)
        root.set_margin_start(10)
        root.set_margin_end(10)

        root.add_css_class("popup")

        # --------------------------------------------------------------
        # Top row
        # --------------------------------------------------------------

        top = Gtk.Box(
            orientation=Gtk.Orientation.HORIZONTAL,
            spacing=6,
        )

        engine_label = Gtk.Label(
            label="Engine"
        )

        self.engine_dropdown = (
            Gtk.DropDown.new_from_strings(
                [
                    engine.name
                    for engine in self.engines
                ]
            )
        )

        self.engine_dropdown.set_hexpand(True)

        engine_index = 0

        if self.current_engine is not None:
            for index, engine in enumerate(
                self.engines
            ):
                if engine.id == self.current_engine.id:
                    engine_index = index
                    break

        self.engine_dropdown.set_selected(
            engine_index
        )

        self.engine_dropdown.connect(
            "notify::selected",
            self._engine_changed,
        )

        voice_label = Gtk.Label(
            label="Voice"
        )

        self.voice_dropdown = (
            Gtk.DropDown.new_from_strings(
                [
                    voice.name
                    for voice in self.voices
                ]
            )
        )

        self.voice_dropdown.set_hexpand(True)

        voice_index = 0

        if self.current_voice is not None:
            for index, voice in enumerate(
                self.voices
            ):
                if voice.id == self.current_voice.id:
                    voice_index = index
                    break

        self.voice_dropdown.set_selected(
            voice_index
        )

        self.voice_dropdown.connect(
            "notify::selected",
            self._voice_changed,
        )

        self.close_button = Gtk.Button()

        self.close_button.set_icon_name(
            "window-close-symbolic"
        )

        self.close_button.set_tooltip_text(
            "Quit"
        )

        self.close_button.connect(
            "clicked",
            lambda _button: self.on_quit(),
        )

        top.append(engine_label)
        top.append(self.engine_dropdown)
        top.append(voice_label)
        top.append(self.voice_dropdown)
        top.append(self.close_button)

        # --------------------------------------------------------------
        # Text input
        # --------------------------------------------------------------

        input_box = Gtk.Box(
            orientation=Gtk.Orientation.HORIZONTAL,
            spacing=6,
        )

        text_frame = Gtk.Frame()

        self.text_view = Gtk.TextView()

        self.text_view.set_wrap_mode(
            Gtk.WrapMode.WORD_CHAR
        )

        self.text_view.set_vexpand(True)
        self.text_view.set_hexpand(True)

        self.text_view.set_left_margin(6)
        self.text_view.set_right_margin(6)
        self.text_view.set_top_margin(4)
        self.text_view.set_bottom_margin(4)

        text_frame.set_child(
            self.text_view
        )

        self.send_button = Gtk.Button()

        self.send_button.set_icon_name(
            "go-up-symbolic"
        )

        self.send_button.set_tooltip_text(
            "Speak"
        )

        self.send_button.connect(
            "clicked",
            lambda _button: self.submit(),
        )

        input_box.append(text_frame)
        input_box.append(self.send_button)

        root.append(top)
        root.append(input_box)

        self.window.set_child(root)

        # --------------------------------------------------------------
        # Keyboard
        # --------------------------------------------------------------

        controller = Gtk.EventControllerKey.new()

        controller.connect(
            "key-pressed",
            self._key_pressed,
        )

        self.text_view.add_controller(
            controller
        )

        self.window.connect(
            "close-request",
            self._close_requested,
        )

        self._add_css()

    # ------------------------------------------------------------------
    # CSS
    # ------------------------------------------------------------------

    def _add_css(self) -> None:
        css = Gtk.CssProvider()

        css.load_from_string(
            """
            .popup {
                background: alpha(#1e1e2e, 0.96);
                border: 1px solid alpha(#ffffff, 0.12);
                border-radius: 12px;
                padding: 2px;
            }

            textview {
                background: transparent;
            }

            button {
                min-width: 34px;
                min-height: 34px;
            }
            """
        )

        display = Gdk.Display.get_default()

        if display is not None:
            Gtk.StyleContext.add_provider_for_display(
                display,
                css,
                Gtk.STYLE_PROVIDER_PRIORITY_APPLICATION,
            )

    # ------------------------------------------------------------------
    # Engine selection
    # ------------------------------------------------------------------

    def _engine_changed(
        self,
        dropdown: Gtk.DropDown,
        _param: object,
    ) -> None:
        if self._updating_selection:
            return

        index = dropdown.get_selected()

        if index >= len(self.engines):
            return

        engine = self.engines[index]

        self.current_engine = engine

        self.on_engine_changed(
            engine
        )

    # ------------------------------------------------------------------
    # Voice selection
    # ------------------------------------------------------------------

    def _voice_changed(
        self,
        dropdown: Gtk.DropDown,
        _param: object,
    ) -> None:
        if self._updating_selection:
            return

        index = dropdown.get_selected()

        if index >= len(self.voices):
            return

        voice = self.voices[index]

        self.current_voice = voice

        self.on_voice_changed(
            voice
        )

    def set_voices(
        self,
        voices: list[Voice],
        selected_voice: Voice | None,
    ) -> None:
        self.voices = voices
        self.current_voice = selected_voice

        if self.voice_dropdown is None:
            return

        self._updating_selection = True

        try:
            self.voice_dropdown.set_model(
                Gtk.StringList.new(
                    [
                        voice.name
                        for voice in voices
                    ]
                )
            )

            selected_index = 0

            if selected_voice is not None:
                for index, voice in enumerate(
                    voices
                ):
                    if voice.id == selected_voice.id:
                        selected_index = index
                        break

            self.voice_dropdown.set_selected(
                selected_index
            )

        finally:
            self._updating_selection = False

    # ------------------------------------------------------------------
    # Submit
    # ------------------------------------------------------------------

    def submit(self) -> None:
        if self.text_view is None:
            return

        buffer = self.text_view.get_buffer()

        text = buffer.get_text(
            buffer.get_start_iter(),
            buffer.get_end_iter(),
            False,
        ).strip()

        if not text:
            if self.config.hide_on_enter:
                self.hide()

            return

        if self.current_voice is None:
            return

        accepted = self.on_speak(
            text,
            self.current_voice,
        )

        if not accepted:
            return

        buffer.set_text("")

        if self.config.hide_on_enter:
            self.hide()

    # ------------------------------------------------------------------
    # Keyboard
    # ------------------------------------------------------------------

    def _key_pressed(
        self,
        _controller: Gtk.EventControllerKey,
        keyval: int,
        _keycode: int,
        state: Gdk.ModifierType,
    ) -> bool:
        if keyval == Gdk.KEY_Escape:
            self.hide()
            return True

        if keyval in (
            Gdk.KEY_Return,
            Gdk.KEY_KP_Enter,
        ):
            if state & Gdk.ModifierType.SHIFT_MASK:
                return False

            self.submit()
            return True

        return False

    # ------------------------------------------------------------------
    # Controls
    # ------------------------------------------------------------------

    def set_controls_busy(
        self,
        busy: bool,
    ) -> None:
        if self.engine_dropdown is not None:
            self.engine_dropdown.set_sensitive(
                not busy
            )

        if self.voice_dropdown is not None:
            self.voice_dropdown.set_sensitive(
                not busy
            )

        if self.send_button is not None:
            self.send_button.set_sensitive(
                not busy
            )

    # ------------------------------------------------------------------
    # Visibility
    # ------------------------------------------------------------------

    @property
    def visible(self) -> bool:
        if self.window is None:
            return False

        return self.window.get_visible()

    def show(self) -> None:
        if self.window is None:
            return

        if self.text_view is not None:
            self.text_view.get_buffer().set_text("")

        LayerShell.set_keyboard_mode(
            self.window,
            LayerShell.KeyboardMode.EXCLUSIVE,
        )

        self.window.set_visible(True)
        self.window.present()

        if self.text_view is not None:
            self.text_view.grab_focus()

    def hide(self) -> None:
        if self.window is None:
            return

        LayerShell.set_keyboard_mode(
            self.window,
            LayerShell.KeyboardMode.NONE,
        )

        self.window.set_visible(False)

    # ------------------------------------------------------------------
    # Closing
    # ------------------------------------------------------------------

    def _close_requested(
        self,
        _window: Gtk.Window,
    ) -> bool:
        self.on_quit()
        return True