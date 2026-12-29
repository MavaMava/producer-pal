"""End-to-end tests for ProducerPalClient caching, Audio+Context Fusion, and MCP server wiring."""

import json
from pathlib import Path

import httpx
import numpy as np
import pytest
from scipy.io import wavfile

from live_ear.audio_capture import AudioCaptureBridge
from live_ear.client import ProducerPalClient
from live_ear.config import Settings
from live_ear.fusion import build_mix_brief
from live_ear.pruner import ContextPruner
from live_ear.server import LiveEarContext, create_server


@pytest.mark.asyncio
async def test_client_caches_reads_and_invalidates_on_write() -> None:
    call_counts: dict[str, int] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        tool = request.url.path.split("/")[-1]
        call_counts[tool] = call_counts.get(tool, 0) + 1
        assert request.headers.get("x-producer-pal-notation") == "midi-json"
        if tool == "ppal-read-device":
            return httpx.Response(
                200,
                json={"result": {"path": "t0/d0", "name": "EQ Eight", "parameters": []}, "isError": False},
            )
        if tool == "ppal-update-device":
            return httpx.Response(200, json={"result": {"ok": True}, "isError": False})
        return httpx.Response(404)

    client = ProducerPalClient(
        http_client=httpx.AsyncClient(base_url="http://ppal", transport=httpx.MockTransport(handler))
    )

    await client.read_device("t0/d0")
    await client.read_device("t0/d0")
    assert call_counts["ppal-read-device"] == 1  # second call served from cache

    # Mutating device invalidates cache
    await client.call_tool("ppal-update-device", {"path": "t0/d0", "params": {"Gain": 0.5}})
    await client.read_device("t0/d0")
    assert call_counts["ppal-read-device"] == 2
    await client.aclose()


@pytest.mark.asyncio
async def test_fusion_build_mix_brief_and_server_tools(tmp_path: Path) -> None:
    sr = 44100
    t = np.arange(sr * 2) / sr
    sig = 0.4 * np.sin(2 * np.pi * 440.0 * t)
    wav_path = tmp_path / "mix.wav"
    wavfile.write(str(wav_path), sr, (np.stack([sig, sig], axis=1) * 32767).astype(np.int16))

    def ppal_handler(request: httpx.Request) -> httpx.Response:
        tool = request.url.path.split("/")[-1]
        if tool == "ppal-read-live-set":
            return httpx.Response(
                200,
                json={
                    "result": {
                        "name": "Fusion Test Set",
                        "tempo": 124,
                        "timeSignature": "4/4",
                        "tracks": [{"path": "t0", "name": "Lead", "type": "midi", "mixer": {"gainDb": -4.0, "pan": 0}}],
                    },
                    "isError": False,
                },
            )
        if tool == "ppal-select":
            return httpx.Response(200, json={"result": {"selectedTrackPath": "t0"}, "isError": False})
        if tool == "ppal-read-track":
            return httpx.Response(
                200,
                json={
                    "result": {
                        "path": "t0",
                        "name": "Lead",
                        "type": "midi",
                        "mixer": {"gainDb": -4.0, "pan": 0},
                        "devices": [{"name": "Wavetable"}],
                    },
                    "isError": False,
                },
            )
        return httpx.Response(200, json={"tools": [{"name": "ppal-read-live-set", "title": "Read Live Set"}]})

    settings = Settings(capture_dir=tmp_path)
    ppal = ProducerPalClient(
        settings=settings,
        http_client=httpx.AsyncClient(base_url="http://ppal", transport=httpx.MockTransport(ppal_handler)),
    )
    capture = AudioCaptureBridge(ppal, settings=settings)
    pruner = ContextPruner()

    brief = await build_mix_brief(
        ppal=ppal,
        pruner=pruner,
        capture=capture,
        audio_path=str(wav_path),
        include_session=True,
    )
    assert brief["audio_file"] == str(wav_path.resolve())
    assert "Audio DSP Report" in brief["brief_markdown"]
    assert "Fusion Test Set | 124 BPM" in brief["brief_markdown"]
    assert brief["blueprint_stats"]["pruned_chars"] > 0

    # Verify MCP server registers all 10 lean tools
    mcp, _ = create_server(LiveEarContext(settings=settings, ppal=ppal, capture=capture))
    tools = await mcp.list_tools()
    tool_names = {t.name for t in tools}
    assert tool_names == {
        "live_status",
        "live_blueprint",
        "live_device_params",
        "live_tools",
        "live_call",
        "capture_audio",
        "analyze_audio_file",
        "inspect_mix",
        "audio_to_midi",
        "separate_audio_stems",
    }

    await capture.aclose()
    await ppal.aclose()
