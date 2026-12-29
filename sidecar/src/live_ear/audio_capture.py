"""3-backend audio capture bridge for Ableton Live.

Backends (in priority order):
1. `m4l_tap`: Companion LiveEar_Audio_Tap.amxd running on Master or Resampling track
   (http://127.0.0.1:3351) — zero virtual audio drivers, optional bar-synced playback.
2. `clip_file`: Resolves the on-disk WAV/AIFF sample path of any Live audio clip or
   Simpler device via Producer Pal's REST API.
3. `loopback`: Optional macOS CoreAudio loopback capture (e.g. BlackHole) via `sounddevice`.
"""

from __future__ import annotations

import importlib.util
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import httpx

from .client import ProducerPalClient
from .config import Settings


class AudioCaptureError(RuntimeError):
    """Raised when audio capture cannot complete."""


@dataclass
class CaptureResult:
    ok: bool
    backend: str
    file_path: str
    duration_ms: int | None = None
    bars: float | None = None
    bpm: float | None = None
    note: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_bars_duration_ms(
    bars: float,
    bpm: float,
    time_signature: str = "4/4",
    tail_ms: int = 250,
) -> int:
    """Compute recording duration in milliseconds for ``bars`` at ``bpm``."""
    try:
        num_str, den_str = time_signature.split("/", 1)
        numerator = float(num_str)
        denominator = float(den_str)
    except ValueError:
        numerator, denominator = 4.0, 4.0

    # Ableton BPM is quarter-notes per minute.
    quarter_notes_per_bar = numerator * (4.0 / denominator)
    ms_per_quarter = 60_000.0 / max(20.0, bpm)
    return int(round(bars * quarter_notes_per_bar * ms_per_quarter)) + max(0, tail_ms)


class AudioCaptureBridge:
    """Captures audio from Live via M4L Audio Tap, on-disk clip files, or loopback."""

    def __init__(
        self,
        ppal: ProducerPalClient,
        settings: Settings | None = None,
        tap_client: httpx.AsyncClient | None = None,
    ) -> None:
        self.ppal = ppal
        self.settings = settings or ppal.settings
        self._external_tap = tap_client is not None
        self._tap = tap_client or httpx.AsyncClient(
            base_url=self.settings.audio_tap_url,
            timeout=max(60.0, self.settings.request_timeout_seconds),
        )

    async def aclose(self) -> None:
        if not self._external_tap:
            await self._tap.aclose()

    async def tap_health(self) -> dict[str, Any]:
        try:
            resp = await self._tap.get("/health", timeout=2.0)
            if resp.status_code == 200:
                return {"reachable": True, **resp.json()}
            return {"reachable": False, "status": resp.status_code}
        except httpx.HTTPError as exc:
            return {"reachable": False, "error": str(exc)}

    async def resolve_clip_audio_file(
        self,
        *,
        clip_path: str | None = None,
        device_path: str | None = None,
    ) -> CaptureResult:
        """Resolve an audio file directly from a Live audio clip or Simpler device."""
        if device_path:
            dev = await self.ppal.read_device(device_path, include=["sample"])
            sample_file = dev.get("sampleFile")
            if not sample_file:
                raise AudioCaptureError(
                    f"Device `{device_path}` has no sampleFile (only Simpler exposes sample paths)."
                )
            return CaptureResult(
                ok=True,
                backend="clip_file",
                file_path=str(sample_file),
                note=f"Resolved from device {device_path}",
            )

        target_path = clip_path
        if not target_path:
            sel = await self.ppal.read_selection()
            target_path = sel.get("selectedClipPath") or (
                sel.get("selectedClip", {}).get("path")
                if isinstance(sel.get("selectedClip"), dict)
                else None
            )
            if not target_path:
                raise AudioCaptureError(
                    "No clip_path provided and no clip is currently selected in Ableton Live."
                )

        clip = await self.ppal.read_clip(path=target_path, include=["sample", "timing"])
        sample_file = clip.get("sampleFile")
        if not sample_file:
            raise AudioCaptureError(
                f"Clip `{target_path}` has no sampleFile (it may be a MIDI clip — "
                "use the M4L Audio Tap backend to record live audio instead)."
            )
        return CaptureResult(
            ok=True,
            backend="clip_file",
            file_path=str(sample_file),
            note=f"Resolved from clip {target_path}",
        )

    async def capture_from_tap(
        self,
        *,
        bars: float | None = None,
        duration_ms: int | None = None,
        sync_playback: bool = False,
        start_time: str | None = None,
        scene_path: str | None = None,
        tail_ms: int = 250,
        filename: str | None = None,
    ) -> CaptureResult:
        """Record synchronized live audio via LiveEar_Audio_Tap.amxd."""
        bpm: float | None = None
        if bars is not None:
            live_set = await self.ppal.read_live_set(include=[])
            bpm = float(live_set.get("tempo", 120.0))
            time_sig = str(live_set.get("timeSignature", "4/4"))
            rec_ms = compute_bars_duration_ms(bars, bpm, time_sig, tail_ms=tail_ms)
        else:
            rec_ms = int(duration_ms or 4000)

        rec_ms = max(250, min(120_000, rec_ms))
        self.settings.capture_dir.mkdir(parents=True, exist_ok=True)
        stamp = filename or f"live_capture_{int(time.time())}.wav"
        if not stamp.endswith(".wav"):
            stamp += ".wav"
        output_path = (self.settings.capture_dir / stamp).resolve()

        started_playback = False
        try:
            if sync_playback:
                if scene_path:
                    await self.ppal.call_tool(
                        "ppal-playback", {"action": "play-scene", "path": scene_path}
                    )
                else:
                    play_args: dict[str, Any] = {"action": "play-arrangement"}
                    if start_time:
                        play_args["startTime"] = start_time
                    await self.ppal.call_tool("ppal-playback", play_args)
                started_playback = True

            resp = await self._tap.post(
                "/capture",
                json={"durationMs": rec_ms, "outputPath": str(output_path)},
                timeout=(rec_ms / 1000.0) + 15.0,
            )
            if resp.status_code >= 400:
                raise AudioCaptureError(
                    f"LiveEar Audio Tap error ({resp.status_code}): {resp.text}"
                )
            body = resp.json()
            if not body.get("ok"):
                raise AudioCaptureError(f"LiveEar Audio Tap failed: {body}")

            return CaptureResult(
                ok=True,
                backend="m4l_tap",
                file_path=str(body.get("path") or output_path),
                duration_ms=rec_ms,
                bars=bars,
                bpm=bpm,
            )
        except httpx.HTTPError as exc:
            raise AudioCaptureError(
                f"Cannot reach LiveEar_Audio_Tap.amxd at {self.settings.audio_tap_url}. "
                "Drop audio-tap/LiveEar_Audio_Tap.amxd onto Ableton's Main or Resampling track."
            ) from exc
        finally:
            if started_playback:
                try:
                    await self.ppal.call_tool("ppal-playback", {"action": "stop"})
                except Exception:
                    pass

    def capture_from_loopback(
        self,
        *,
        duration_ms: int = 4000,
        device_name: str | None = None,
        sample_rate: int = 48000,
        filename: str | None = None,
    ) -> CaptureResult:
        """Fallback loopback recorder (e.g. BlackHole 2ch) via sounddevice."""
        if importlib.util.find_spec("sounddevice") is None:
            raise AudioCaptureError(
                "Optional package 'sounddevice' is not installed. "
                "Use LiveEar_Audio_Tap.amxd or install `pip install sounddevice`."
            )

        import numpy as np
        import sounddevice as sd  # type: ignore[import-not-found]
        from scipy.io import wavfile

        self.settings.capture_dir.mkdir(parents=True, exist_ok=True)
        stamp = filename or f"loopback_{int(time.time())}.wav"
        if not stamp.endswith(".wav"):
            stamp += ".wav"
        output_path = (self.settings.capture_dir / stamp).resolve()

        frames = int(round((duration_ms / 1000.0) * sample_rate))
        recording = sd.rec(
            frames,
            samplerate=sample_rate,
            channels=2,
            dtype="float32",
            device=device_name,
        )
        sd.wait()
        wavfile.write(str(output_path), sample_rate, np.asarray(recording, dtype=np.float32))
        return CaptureResult(
            ok=True,
            backend="loopback",
            file_path=str(output_path),
            duration_ms=duration_ms,
        )
