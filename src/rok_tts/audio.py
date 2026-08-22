from __future__ import annotations

import ctypes
import os
import signal
import subprocess
from typing import Any


SINK_NAME = "rok_tts"
SINK_DESCRIPTION = "Rok-TTS"

MIC_NAME = "rok_tts_mic"
MIC_DESCRIPTION = "Rok-TTS Microphone"

PW_PLAY = "pw-play"
PW_LOOPBACK = "pw-loopback"


def _child_setup() -> None:
    """
    Linux-only child-process setup.

    If the Python parent dies unexpectedly, tell the PipeWire child
    process to terminate too. This prevents stale Rok-TTS nodes from
    remaining after a crash.
    """
    if not sys_platform_linux():
        return

    libc = ctypes.CDLL("libc.so.6")

    # prctl(PR_SET_PDEATHSIG, SIGTERM)
    PR_SET_PDEATHSIG = 1

    libc.prctl(
        PR_SET_PDEATHSIG,
        signal.SIGTERM,
    )


def sys_platform_linux() -> bool:
    return os.name == "posix" and os.path.exists("/proc")


class PipeWirePlayer:
    def __init__(self) -> None:
        self._play_process: subprocess.Popen[bytes] | None = None
        self._sink_process: subprocess.Popen[bytes] | None = None
        self._mic_process: subprocess.Popen[bytes] | None = None

        self._create_audio_routing()

    # ------------------------------------------------------------------
    # Setup
    # ------------------------------------------------------------------

    def _create_audio_routing(self) -> None:
        try:
            self._create_virtual_sink()
            self._create_microphone()

        except Exception:
            self.close()
            raise

    def _create_virtual_sink(self) -> None:
        """
        Create:

            Rok-TTS
              |
              └── monitor
        """

        capture_props = (
            "{"
            f'"node.name":"{SINK_NAME}",'
            f'"node.description":"{SINK_DESCRIPTION}",'
            '"media.class":"Audio/Sink",'
            '"audio.position":["FL","FR"]'
            "}"
        )

        playback_props = (
            "{"
            '"audio.position":["FL","FR"],'
            '"node.passive":true'
            "}"
        )

        self._sink_process = self._start_loopback(
            name=SINK_NAME,
            channels=2,
            capture_props=capture_props,
            playback_props=playback_props,
        )

    def _create_microphone(self) -> None:
        """
        Capture the Rok-TTS sink monitor and expose it as:

            Rok-TTS Microphone
        """

        capture_props = (
            "{"
            '"stream.capture.sink":true,'
            f'"target.object":"{SINK_NAME}",'
            '"node.passive":true,'
            '"node.dont-reconnect":true'
            "}"
        )

        playback_props = (
            "{"
            f'"node.name":"{MIC_NAME}",'
            f'"node.description":"{MIC_DESCRIPTION}",'
            '"media.class":"Audio/Source",'
            '"audio.position":["FL","FR"],'
            '"node.virtual":true,'
            '"node.passive":true'
            "}"
        )

        self._mic_process = self._start_loopback(
            name=MIC_NAME,
            channels=2,
            capture_props=capture_props,
            playback_props=playback_props,
        )

    def _start_loopback(
        self,
        *,
        name: str,
        channels: int,
        capture_props: str,
        playback_props: str,
    ) -> subprocess.Popen[bytes]:
        command = [
            PW_LOOPBACK,
            "--name",
            name,
            "--channels",
            str(channels),
            "--channel-map",
            "[ FL FR ]",
            "--latency",
            "10",
            "--capture-props",
            capture_props,
            "--playback-props",
            playback_props,
        ]

        return subprocess.Popen(
            command,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=None,
            preexec_fn=_child_setup,
        )

    # ------------------------------------------------------------------
    # Piper playback
    # ------------------------------------------------------------------

    def start(
        self,
        sample_rate: int,
        sample_width: int,
        channels: int,
    ) -> None:
        self.stop()

        if sample_width != 2:
            raise ValueError(
                f"Expected 16-bit audio, got "
                f"{sample_width * 8}-bit"
            )

        self._play_process = subprocess.Popen(
            [
                PW_PLAY,
                "--raw",
                "--format=s16",
                f"--rate={sample_rate}",
                f"--channels={channels}",
                f"--target={SINK_NAME}",
                "-",
            ],
            stdin=subprocess.PIPE,
            stderr=None,
            preexec_fn=_child_setup,
        )

    def write(self, audio: bytes) -> None:
        process = self._play_process

        if process is None:
            raise RuntimeError(
                "Playback has not been started"
            )

        if process.poll() is not None:
            self._play_process = None

            raise RuntimeError(
                "pw-play exited unexpectedly"
            )

        assert process.stdin is not None

        try:
            process.stdin.write(audio)
            process.stdin.flush()

        except BrokenPipeError as exc:
            self.stop()

            raise RuntimeError(
                "PipeWire playback pipe closed"
            ) from exc

    def finish(self) -> None:
        process = self._play_process

        if process is None:
            return

        self._play_process = None

        if process.stdin is not None:
            try:
                process.stdin.close()
            except BrokenPipeError:
                pass

        process.wait()

    def stop(self) -> None:
        process = self._play_process

        if process is None:
            return

        self._play_process = None

        if process.poll() is None:
            process.terminate()

            try:
                process.wait(timeout=1)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()

    # ------------------------------------------------------------------
    # Shutdown
    # ------------------------------------------------------------------

    def close(self) -> None:
        self.stop()

        self._stop_process(
            self._mic_process
        )
        self._mic_process = None

        self._stop_process(
            self._sink_process
        )
        self._sink_process = None

    @staticmethod
    def _stop_process(
        process: subprocess.Popen[bytes] | None,
    ) -> None:
        if process is None:
            return

        if process.poll() is None:
            process.terminate()

            try:
                process.wait(timeout=1)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()