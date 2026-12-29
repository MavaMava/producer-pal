"""Tests for AudioCaptureBridge (bar math, M4L Audio Tap, and clip file resolution)."""

import json
from pathlib import Path

import httpx
import pytest

from live_ear.audio_capture import AudioCaptureBridge, compute_bars_duration_ms
from live_ear.client import ProducerPalClient
from live_ear.config import Settings


def test_compute_bars_duration_ms() -> None:
    # 4 bars of 4/4 at 120 BPM = 16 quarter notes = 8000 ms + 250ms tail
    assert compute_bars_duration_ms(4.0, 120.0, "4/4", tail_ms=250) == 8250
    # 4 bars of 3/4 at 120 BPM = 12 quarter notes = 6000 ms
    assert compute_bars_duration_ms(4.0, 120.0, "3/4", tail_ms=0) == 6000
    # 2 bars of 6/8 at 120 BPM = 6 quarter notes = 3000 ms
    assert compute_bars_duration_ms(2.0, 120.0, "6/8", tail_ms=0) == 3000


@pytest.mark.asyncio
async def test_capture_from_tap_syncs_playback(tmp_path: Path) -> None:
    ppal_calls: list[tuple[str, dict]] = []

    def ppal_handler(request: httpx.Request) -> httpx.Response:
        tool = request.url.path.split("/")[-1]
        body = json.loads(request.content.decode() or "{}")
        ppal_calls.append((tool, body))
        if tool == "ppal-read-live-set":
            return httpx.Response(200, json={"result": {"tempo": 120, "timeSignature": "4/4"}, "isError": False})
        if tool == "ppal-playback":
            return httpx.Response(200, json={"result": {"ok": True}, "isError": False})
        return httpx.Response(404, json={"error": "unknown"})

    tap_calls: list[dict] = []

    def tap_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(200, json={"ok": True, "recording": False})
        if request.url.path == "/capture":
            payload = json.loads(request.content.decode())
            tap_calls.append(payload)
            return httpx.Response(
                200,
                json={"ok": True, "path": payload["outputPath"], "durationMs": payload["durationMs"], "bytes": 4096},
            )
        return httpx.Response(404)

    settings = Settings(capture_dir=tmp_path)
    ppal = ProducerPalClient(
        settings=settings,
        http_client=httpx.AsyncClient(base_url="http://ppal", transport=httpx.MockTransport(ppal_handler)),
    )
    bridge = AudioCaptureBridge(
        ppal,
        settings=settings,
        tap_client=httpx.AsyncClient(base_url="http://tap", transport=httpx.MockTransport(tap_handler)),
    )

    health = await bridge.tap_health()
    assert health["reachable"] is True

    result = await bridge.capture_from_tap(bars=2.0, sync_playback=True, start_time="5|1", tail_ms=0)
    assert result.ok is True
    assert result.backend == "m4l_tap"
    assert result.duration_ms == 4000
    assert tap_calls[0]["durationMs"] == 4000

    # Verify play-arrangement happened before stop
    playback_actions = [args["action"] for tool, args in ppal_calls if tool == "ppal-playback"]
    assert playback_actions == ["play-arrangement", "stop"]

    await bridge.aclose()
    await ppal.aclose()


@pytest.mark.asyncio
async def test_resolve_clip_audio_file_from_selection() -> None:
    def ppal_handler(request: httpx.Request) -> httpx.Response:
        tool = request.url.path.split("/")[-1]
        if tool == "ppal-select":
            return httpx.Response(200, json={"result": {"selectedClipPath": "t2/s0"}, "isError": False})
        if tool == "ppal-read-clip":
            return httpx.Response(
                200,
                json={"result": {"path": "t2/s0", "sampleFile": "/Users/test/vocal.wav"}, "isError": False},
            )
        return httpx.Response(404)

    ppal = ProducerPalClient(
        http_client=httpx.AsyncClient(base_url="http://ppal", transport=httpx.MockTransport(ppal_handler))
    )
    bridge = AudioCaptureBridge(ppal)
    res = await bridge.resolve_clip_audio_file()
    assert res.ok is True
    assert res.backend == "clip_file"
    assert res.file_path == "/Users/test/vocal.wav"
    await bridge.aclose()
    await ppal.aclose()
