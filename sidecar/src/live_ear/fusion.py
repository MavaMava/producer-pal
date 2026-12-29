"""Audio + Context Fusion: combines local DSP reports, pruned Live blueprints,
and optional multimodal LLM critique (Gemini Flash) in a single turn.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

from .audio_capture import AudioCaptureBridge
from .client import ProducerPalClient
from .config import Settings
from .dsp import AudioAnalysisReport, analyze_audio
from .pruner import BlueprintResult, ContextPruner


async def build_mix_brief(
    *,
    ppal: ProducerPalClient,
    pruner: ContextPruner,
    capture: AudioCaptureBridge,
    audio_path: str | None = None,
    clip_path: str | None = None,
    bars: float | None = None,
    sync_playback: bool = False,
    start_time: str | None = None,
    include_session: bool = True,
) -> dict[str, Any]:
    """Fuse local audio DSP analysis with a pruned Ableton session blueprint."""
    resolved_audio: str
    capture_meta: dict[str, Any] = {}

    if audio_path:
        resolved_audio = str(Path(audio_path).expanduser().resolve())
        capture_meta = {"backend": "file", "file_path": resolved_audio}
    elif clip_path:
        cap = await capture.resolve_clip_audio_file(clip_path=clip_path)
        resolved_audio = cap.file_path
        capture_meta = cap.to_dict()
    else:
        # Prefer M4L Audio Tap if reachable, else fall back to selected audio clip file.
        health = await capture.tap_health()
        if health.get("reachable"):
            cap = await capture.capture_from_tap(
                bars=bars or 4.0,
                sync_playback=sync_playback,
                start_time=start_time,
            )
            resolved_audio = cap.file_path
            capture_meta = cap.to_dict()
        else:
            cap = await capture.resolve_clip_audio_file()
            resolved_audio = cap.file_path
            capture_meta = cap.to_dict()

    report: AudioAnalysisReport = analyze_audio(resolved_audio)

    blueprint: BlueprintResult | None = None
    if include_session:
        live_set = await ppal.read_live_set(include=["tracks", "mixer"])
        selection = await ppal.read_selection()
        sel_track_path = selection.get("selectedTrackPath") or (
            selection.get("selectedTrack", {}).get("path")
            if isinstance(selection.get("selectedTrack"), dict)
            else None
        )
        focused = (
            await ppal.read_track(
                sel_track_path,
                include=["devices", "mixer", "routings", "session-clips"],
            )
            if sel_track_path
            else None
        )
        blueprint = pruner.render_blueprint(
            live_set=live_set,
            selection=selection,
            focused_track=focused,
            scope="focused",
        )

    sections = [report.to_markdown()]
    if blueprint is not None:
        sections.append("")
        sections.append(blueprint.markdown)

    return {
        "audio_file": resolved_audio,
        "capture": capture_meta,
        "dsp": report.to_dict(),
        "blueprint_stats": (
            {
                "raw_chars": blueprint.raw_chars,
                "pruned_chars": blueprint.pruned_chars,
                "reduction_pct": blueprint.reduction_pct,
            }
            if blueprint
            else None
        ),
        "brief_markdown": "\n".join(sections),
    }


async def critique_mix_multimodal(
    *,
    brief: dict[str, Any],
    question: str,
    settings: Settings,
) -> dict[str, Any]:
    """Optionally send the captured WAV + DSP report + pruned blueprint to Gemini Flash."""
    if not settings.gemini_api_key:
        return {
            "ok": False,
            "reason": "GEMINI_API_KEY is not set; returning local DSP + blueprint brief only.",
            "brief_markdown": brief["brief_markdown"],
        }
    try:
        has_genai = importlib.util.find_spec("google.genai") is not None
    except ModuleNotFoundError:
        has_genai = False
    if not has_genai:
        return {
            "ok": False,
            "reason": "Package `google-genai` not installed (`pip install -e '.[multimodal]'`).",
            "brief_markdown": brief["brief_markdown"],
        }

    from google import genai  # type: ignore[import-not-found]
    from google.genai import types  # type: ignore[import-not-found]

    audio_bytes = Path(brief["audio_file"]).read_bytes()
    client = genai.Client(api_key=settings.gemini_api_key)
    prompt = (
        "You are an expert mixing and mastering engineer working inside Ableton Live 12.\n"
        "Listen to the attached audio AND cross-reference the exact DSP metrics and session "
        "blueprint below. Give concise, concrete Ableton-specific recommendations "
        "(exact track paths, EQ frequencies/dB, dynamics, stereo/sub fixes, arrangement).\n\n"
        f"User question: {question}\n\n"
        f"{brief['brief_markdown']}"
    )
    response = client.models.generate_content(
        model=settings.gemini_model,
        contents=[
            types.Part.from_bytes(data=audio_bytes, mime_type="audio/wav"),
            prompt,
        ],
    )
    return {
        "ok": True,
        "model": settings.gemini_model,
        "critique": response.text,
        "dsp": brief["dsp"],
        "audio_file": brief["audio_file"],
    }
