"""LiveEar Hybrid MCP Server.

Exposes a lean, token-efficient MCP toolset (~10 focused tools instead of 22+ verbose
schemas) combining:
- Aggressive context pruning, delta diffs, and mutation-aware caching over Producer Pal
- Local DSP analysis (LUFS, true peak, 7-band EQ balance, stereo/sub phase, BPM, key)
- Audio capture via companion LiveEar_Audio_Tap.amxd or Live clip paths
- Audio + Context Fusion (and optional Gemini Flash multimodal mix critique)
- Direct passthrough (`live_call`) to any upstream Producer Pal REST tool
"""

from __future__ import annotations

import functools
import inspect
import json
from typing import Any, Callable

try:
    from mcp.server import MCPServer
except ImportError:  # pragma: no cover - compatibility with mcp 1.x
    from mcp.server.fastmcp import FastMCP as MCPServer  # type: ignore[no-redef]

from mcp.types import CallToolResult, TextContent

from .audio_capture import AudioCaptureBridge
from .cache import SessionCache
from .client import ProducerPalClient
from .config import Settings
from .dsp import (
    analyze_audio,
    dsp_capabilities,
    separate_stems,
    transcribe_audio_to_midi,
)
from .fusion import build_mix_brief, critique_mix_multimodal
from .pruner import ContextPruner, prune_device_params

_INSTRUCTIONS = """\
LiveEar is a token-efficient, audio-aware hybrid bridge to Ableton Live 12 + Producer Pal.

Workflow guidelines:
1. Start with `live_blueprint` (not raw JSON dumps) to orient yourself with minimal tokens.
   Pass `since_last=True` on follow-up turns for compact diffs.
2. Use `live_device_params` with `param_search` instead of reading entire device trees.
3. Before making mixing, EQ, or loudness suggestions, call `inspect_mix` or `analyze_audio_file`
   so decisions are grounded in measured LUFS, true peak, 7-band balance, and phase correlation.
4. Use `live_call` to invoke any upstream Producer Pal tool (`ppal-create-clip`, `ppal-update-track`,
   `ppal-update-device`, `ppal-playback`, etc.); cache invalidation happens automatically.
"""


def _tool_error(exc: Exception) -> CallToolResult:
    """Return an explicit MCP error result so clients see the real message instead of a generic wrapper."""
    message = str(exc).strip() or exc.__class__.__name__
    return CallToolResult(
        content=[TextContent(type="text", text=message)],
        isError=True,
    )


def _register_safe_tool(mcp: MCPServer) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Decorator that registers an async MCP tool and surfaces detailed exceptions to the client."""
    tool_kwargs: dict[str, Any] = {}
    if "structured_output" in inspect.signature(mcp.tool).parameters:
        tool_kwargs["structured_output"] = False

    def decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
        @functools.wraps(fn)
        async def wrapped(*args: Any, **kwargs: Any) -> str | CallToolResult:
            try:
                return await fn(*args, **kwargs)
            except Exception as exc:
                return _tool_error(exc)

        # Keep return annotation compatible with MCPServer/FastMCP schema inspection.
        wrapped.__annotations__ = {
            **getattr(fn, "__annotations__", {}),
            "return": str | CallToolResult,
        }
        return mcp.tool(**tool_kwargs)(wrapped)

    return decorator


class LiveEarContext:
    """Shared stateful services for a LiveEar MCP server instance."""

    def __init__(
        self,
        settings: Settings | None = None,
        ppal: ProducerPalClient | None = None,
        capture: AudioCaptureBridge | None = None,
    ) -> None:
        self.settings = settings or Settings.from_env()
        self.cache = ppal.cache if ppal else SessionCache(default_ttl=self.settings.cache_ttl_seconds)
        self.ppal = ppal or ProducerPalClient(settings=self.settings, cache=self.cache)
        self.pruner = ContextPruner()
        self.capture = capture or AudioCaptureBridge(self.ppal, settings=self.settings)

    async def aclose(self) -> None:
        await self.capture.aclose()
        await self.ppal.aclose()


def create_server(ctx: LiveEarContext | None = None) -> tuple[MCPServer, LiveEarContext]:
    """Create and configure the LiveEar MCP server."""
    state = ctx or LiveEarContext()
    mcp = MCPServer("live-ear", instructions=_INSTRUCTIONS)
    safe_tool = _register_safe_tool(mcp)

    @safe_tool
    async def live_status() -> str:
        """Check connection to Producer Pal, LiveEar Audio Tap, cache stats, and local DSP engines."""
        ppal_ok = False
        ppal_info: Any = None
        try:
            tools = await state.ppal.list_tools()
            ppal_ok = True
            ppal_info = {"tool_count": len(tools), "url": state.settings.ppal_base_url}
        except Exception as exc:
            ppal_info = {"error": str(exc), "url": state.settings.ppal_base_url}

        tap_info = await state.capture.tap_health()
        return json.dumps(
            {
                "producer_pal": {"reachable": ppal_ok, **ppal_info},
                "audio_tap": {"url": state.settings.audio_tap_url, **tap_info},
                "cache": state.cache.stats(),
                "dsp_capabilities": dsp_capabilities(),
            },
            indent=2,
        )

    @safe_tool
    async def live_blueprint(
        scope: str = "focused",
        track_path: str | None = None,
        since_last: bool = False,
        refresh: bool = False,
    ) -> str:
        """Return a token-pruned Markdown blueprint of the Ableton Live Set.

        Args:
            scope: 'focused' (selected/target track + roster), 'overview' (tracks + scenes), or 'track' (single track only).
            track_path: Optional track path like 't0', 'rt0', 'mt'. Defaults to currently selected track.
            since_last: If True, returns only the line-by-line delta since the last blueprint.
            refresh: If True, bypasses the local TTL cache and fetches fresh state from Live.
        """
        include_set = ["tracks", "mixer"] if scope != "overview" else ["tracks", "scenes", "mixer"]
        live_set = await state.ppal.read_live_set(include=include_set, bypass_cache=refresh)
        selection = await state.ppal.read_selection()

        target_track = track_path or selection.get("selectedTrackPath") or (
            selection.get("selectedTrack", {}).get("path")
            if isinstance(selection.get("selectedTrack"), dict)
            else None
        )
        focused = None
        if target_track and scope in ("focused", "track"):
            focused = await state.ppal.read_track(
                target_track,
                include=["devices", "mixer", "routings", "session-clips", "arrangement-clips"],
                bypass_cache=refresh,
            )

        bp = state.pruner.render_blueprint(
            live_set=live_set,
            selection=selection,
            focused_track=focused,
            scope=scope,
            since_last=since_last,
        )
        footer = (
            f"\n\n<!-- pruned: {bp.pruned_chars} chars vs {bp.raw_chars} raw "
            f"({bp.reduction_pct}% saved) | cache hit_rate={state.cache.stats()['hit_rate']} -->"
        )
        return bp.markdown + footer

    @safe_tool
    async def live_device_params(
        device_path: str,
        param_search: str | None = None,
        max_params: int = 40,
        refresh: bool = False,
    ) -> str:
        """Read cached, filtered parameters for an Ableton device (e.g. 't0/d0', 't1/inst')."""
        dev = await state.ppal.read_device(
            device_path,
            include=["param-values", "sample"],
            param_search=param_search,
            bypass_cache=refresh,
        )
        return prune_device_params(dev, search=param_search, max_params=max_params)

    @safe_tool
    async def live_tools() -> str:
        """List available upstream Producer Pal tool names (compact directory for `live_call`)."""
        tools = await state.ppal.list_tools()
        lines = [f"- `{t['name']}`: {t.get('title', '')}" for t in tools if isinstance(t, dict)]
        return "\n".join(lines) if lines else "No upstream tools returned."

    @safe_tool
    async def live_call(
        tool_name: str,
        arguments: dict[str, Any] | None = None,
        notation: str | None = None,
        timeout_ms: int | None = None,
    ) -> str:
        """Call any upstream Producer Pal REST tool with automatic cache invalidation.

        Examples:
            tool_name="ppal-create-clip", arguments={"path": "t0/s0", "length": "4bar", "notes": [...]}
            tool_name="ppal-update-device", arguments={"path": "t0/d1", "params": {"Cutoff": 0.65}}
            tool_name="ppal-playback", arguments={"action": "play-arrangement", "startTime": "1|1"}
        """
        resp = await state.ppal.call_tool(
            tool_name,
            arguments or {},
            notation=notation,
            timeout_ms=timeout_ms,
        )
        payload: dict[str, Any] = {"result": resp.result}
        if resp.warnings:
            payload["warnings"] = resp.warnings
        return json.dumps(payload, separators=(",", ":"))

    @safe_tool
    async def capture_audio(
        backend: str = "auto",
        bars: float | None = None,
        duration_ms: int | None = None,
        sync_playback: bool = False,
        start_time: str | None = None,
        scene_path: str | None = None,
        clip_path: str | None = None,
        device_path: str | None = None,
        loopback_device: str | None = None,
    ) -> str:
        """Capture audio from Ableton Live via M4L Audio Tap, on-disk clip path, or loopback.

        Args:
            backend: 'auto' (prefers m4l_tap, falls back to clip_file), 'm4l_tap', 'clip_file', or 'loopback'.
            bars: Number of bars to capture (auto-calculated from Live's current BPM & time signature).
            duration_ms: Explicit capture duration in milliseconds (ignored if `bars` is set).
            sync_playback: If True (with m4l_tap), starts Live playback before recording and stops after.
            start_time: Arrangement start position when sync_playback=True (e.g. '1|1', 'loc:Chorus').
            scene_path: Optional scene to play when sync_playback=True (e.g. 's0').
            clip_path: Audio clip path for 'clip_file' backend (e.g. 't2/s0' or 't2[1|1]').
            device_path: Simpler device path for 'clip_file' backend (e.g. 't1/inst').
            loopback_device: Optional audio device name (e.g. 'BlackHole 2ch') for 'loopback' backend.
        """
        chosen = backend
        if chosen == "auto":
            if clip_path or device_path:
                chosen = "clip_file"
            else:
                health = await state.capture.tap_health()
                chosen = "m4l_tap" if health.get("reachable") else "clip_file"

        if chosen == "m4l_tap":
            res = await state.capture.capture_from_tap(
                bars=bars,
                duration_ms=duration_ms,
                sync_playback=sync_playback,
                start_time=start_time,
                scene_path=scene_path,
            )
        elif chosen == "clip_file":
            res = await state.capture.resolve_clip_audio_file(
                clip_path=clip_path,
                device_path=device_path,
            )
        elif chosen == "loopback":
            res = state.capture.capture_from_loopback(
                duration_ms=duration_ms or 4000,
                device_name=loopback_device,
            )
        else:
            raise ValueError(f"Unknown backend '{backend}'. Use auto, m4l_tap, clip_file, or loopback.")

        return json.dumps(res.to_dict(), indent=2)

    @safe_tool
    async def analyze_audio_file(
        file_path: str,
        output_format: str = "markdown",
    ) -> str:
        """Run local DSP analysis (LUFS, True Peak, stereo/sub phase, 7-band EQ, BPM, key, diagnostics)."""
        report = analyze_audio(file_path)
        if output_format == "json":
            return json.dumps(report.to_dict(), indent=2)
        return report.to_markdown()

    @safe_tool
    async def inspect_mix(
        question: str = "Critique loudness, tonal balance, low-end phase, and mix clarity.",
        audio_path: str | None = None,
        clip_path: str | None = None,
        bars: float | None = 4.0,
        sync_playback: bool = False,
        start_time: str | None = None,
        include_session: bool = True,
        ask_multimodal: bool = False,
    ) -> str:
        """Audio + Context Fusion: captures/reads audio, runs local DSP, and pairs with pruned session blueprint.

        Set `ask_multimodal=True` (with GEMINI_API_KEY configured) to also send the raw audio +
        blueprint to Gemini Flash for direct auditory mixing feedback.
        """
        brief = await build_mix_brief(
            ppal=state.ppal,
            pruner=state.pruner,
            capture=state.capture,
            audio_path=audio_path,
            clip_path=clip_path,
            bars=bars,
            sync_playback=sync_playback,
            start_time=start_time,
            include_session=include_session,
        )
        if ask_multimodal:
            critique = await critique_mix_multimodal(
                brief=brief,
                question=question,
                settings=state.settings,
            )
            return json.dumps(critique, indent=2)
        return brief["brief_markdown"]

    @safe_tool
    async def audio_to_midi(
        file_path: str,
        bpm: float | None = None,
        write_to_clip_path: str | None = None,
        clip_length: str | None = None,
    ) -> str:
        """Transcribe an audio file to Producer Pal `midi-json` notes (requires optional `basic-pitch`).

        If `write_to_clip_path` (e.g. 't0/s0') is provided, automatically creates the MIDI clip in Live.
        """
        effective_bpm = bpm
        if effective_bpm is None:
            try:
                live_set = await state.ppal.read_live_set(include=[])
                effective_bpm = float(live_set.get("tempo", 120.0))
            except Exception:
                effective_bpm = 120.0

        result = transcribe_audio_to_midi(file_path, bpm=effective_bpm)
        if result.get("ok") and write_to_clip_path:
            clip_args: dict[str, Any] = {
                "path": write_to_clip_path,
                "notes": result["notes"],
            }
            if clip_length:
                clip_args["length"] = clip_length
            created = await state.ppal.call_tool(
                "ppal-create-clip", clip_args, notation="midi-json"
            )
            result["created_clip"] = created.result
        return json.dumps(result, indent=2)

    @safe_tool
    async def separate_audio_stems(
        file_path: str,
        model: str = "htdemucs",
        output_dir: str | None = None,
    ) -> str:
        """Separate an audio file into drums/bass/vocals/other stems via Demucs."""
        target_dir = output_dir or str(state.settings.capture_dir / "stems")
        result = separate_stems(file_path, target_dir, model=model)
        return json.dumps(result, indent=2)

    return mcp, state


def main() -> None:
    mcp, _ = create_server()
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
