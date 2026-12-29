"""Aggressive Context Pruner & Session Blueprint generator.

Compresses verbose Ableton Live JSON payloads from Producer Pal into compact,
token-efficient Markdown blueprints and tracks incremental deltas between turns.
"""

from __future__ import annotations

import difflib
import json
from dataclasses import dataclass
from typing import Any


@dataclass
class BlueprintResult:
    markdown: str
    raw_chars: int
    pruned_chars: int
    is_diff: bool = False

    @property
    def reduction_pct(self) -> float:
        if self.raw_chars <= 0:
            return 0.0
        return round((1.0 - (self.pruned_chars / self.raw_chars)) * 100.0, 1)


def _fmt_db(value: Any) -> str:
    if value is None:
        return "0dB"
    if isinstance(value, (int, float)):
        return f"{value:+.1f}dB" if value != 0 else "0dB"
    return str(value)


def _fmt_pan(value: Any) -> str:
    if value is None or value == 0:
        return "C"
    if isinstance(value, (int, float)):
        if abs(value) < 0.01:
            return "C"
        side = "R" if value > 0 else "L"
        pct = int(round(abs(value) * 100)) if abs(value) <= 1.0 else int(round(abs(value)))
        return f"{pct}{side}"
    return str(value)


def _fmt_track_line(track: dict[str, Any], *, selected_path: str | None = None) -> str:
    path = track.get("path") or track.get("id") or "?"
    name = track.get("name") or "Untitled"
    kind = track.get("type") or ("midi" if track.get("hasMidiInput") else "audio")
    marker = "*" if selected_path and path == selected_path else " "

    flags: list[str] = []
    state = track.get("state")
    if state and state != "active":
        flags.append(str(state))
    if track.get("isArmed") or track.get("arm"):
        flags.append("ARM")
    if track.get("muted"):
        flags.append("M")
    if track.get("soloed"):
        flags.append("S")

    mixer = track.get("mixer") if isinstance(track.get("mixer"), dict) else {}
    gain = mixer.get("gainDb", track.get("gainDb"))
    pan = mixer.get("pan", track.get("pan"))
    mix_str = f"{_fmt_db(gain)}/{_fmt_pan(pan)}"

    devices = track.get("devices") or []
    if devices:
        dev_names = [
            (d.get("name") or d.get("type") or "?") + (" [off]" if d.get("deactivated") else "")
            for d in devices[:8]
            if isinstance(d, dict)
        ]
        if len(devices) > 8:
            dev_names.append(f"+{len(devices) - 8}")
        dev_str = " -> ".join(dev_names)
    else:
        dev_count = track.get("deviceCount")
        dev_str = f"{dev_count} devs" if dev_count else "no devs"

    flag_str = f" [{','.join(flags)}]" if flags else ""
    return f"{marker} `{path}` **{name}** ({kind}) {mix_str}{flag_str} | {dev_str}"


def _fmt_clip_line(clip: dict[str, Any]) -> str:
    path = clip.get("path") or clip.get("id") or "?"
    name = clip.get("name") or "Clip"
    length = clip.get("length") or clip.get("arrangementLength") or "?"
    playing = " [PLAYING]" if clip.get("playing") else ""
    sample = clip.get("sampleFile")
    sample_hint = f" sample=`{sample.split('/')[-1]}`" if isinstance(sample, str) and sample else ""
    note_count = clip.get("noteCount")
    if note_count is None and isinstance(clip.get("notes"), list):
        note_count = len(clip["notes"])
    notes_hint = f" notes={note_count}" if note_count is not None else ""
    return f"  - `{path}` {name} ({length}){playing}{notes_hint}{sample_hint}"


def prune_device_params(
    device_data: dict[str, Any],
    *,
    search: str | None = None,
    max_params: int = 40,
) -> str:
    """Render a compact parameter table for a Live device."""
    name = device_data.get("name") or device_data.get("type") or "Device"
    path = device_data.get("path") or device_data.get("id") or "?"
    params = device_data.get("parameters") or device_data.get("params") or []

    if search:
        needle = search.lower()
        params = [
            p for p in params
            if isinstance(p, dict) and needle in str(p.get("name", "")).lower()
        ]

    total = len(params)
    shown = params[:max_params]
    lines = [f"### Device `{path}`: **{name}** ({total} params)"]

    if sample := device_data.get("sampleFile"):
        lines.append(f"- sampleFile: `{sample}`")

    for p in shown:
        if not isinstance(p, dict):
            continue
        pid = p.get("id", "?")
        pname = p.get("name", "?")
        val = p.get("str") or p.get("displayValue") or p.get("value")
        lo = p.get("min")
        hi = p.get("max")
        rng = f" [{lo}..{hi}]" if lo is not None and hi is not None else ""
        lines.append(f"- `{pid}` {pname} = **{val}**{rng}")

    if total > max_params:
        lines.append(
            f"... ({total - max_params} more params omitted; pass `param_search` to filter)"
        )
    return "\n".join(lines)


class ContextPruner:
    """Stateful pruner that turns Live JSON into concise Markdown & diffs."""

    def __init__(self) -> None:
        self._last_snapshot: dict[str, str] = {}

    def render_blueprint(
        self,
        *,
        live_set: dict[str, Any],
        selection: dict[str, Any] | None = None,
        focused_track: dict[str, Any] | None = None,
        scope: str = "focused",
        since_last: bool = False,
        max_tracks: int = 32,
    ) -> BlueprintResult:
        """Build an ultra-compact Markdown blueprint of the Live Set."""
        raw_payload = {
            "live_set": live_set,
            "selection": selection,
            "focused_track": focused_track,
        }
        raw_chars = len(json.dumps(raw_payload, separators=(",", ":")))

        tempo = live_set.get("tempo", "?")
        sig = live_set.get("timeSignature", "4/4")
        scale = live_set.get("scale") or live_set.get("scaleName") or "none"
        playing = "PLAYING" if live_set.get("isPlaying") else "STOPPED"
        name = live_set.get("name") or "Live Set"

        selected_track_path = None
        selected_scene = None
        selected_clip = None
        selected_device = None
        if isinstance(selection, dict):
            selected_track_path = selection.get("selectedTrackPath") or (
                selection.get("selectedTrack", {}).get("path")
                if isinstance(selection.get("selectedTrack"), dict)
                else None
            )
            selected_scene = selection.get("selectedScenePath") or (
                selection.get("selectedScene", {}).get("path")
                if isinstance(selection.get("selectedScene"), dict)
                else None
            )
            selected_clip = selection.get("selectedClipPath") or (
                selection.get("selectedClip", {}).get("path")
                if isinstance(selection.get("selectedClip"), dict)
                else None
            )
            selected_device = selection.get("selectedDevicePath") or (
                selection.get("selectedDevice", {}).get("path")
                if isinstance(selection.get("selectedDevice"), dict)
                else None
            )

        lines: list[str] = [
            f"# {name} | {tempo} BPM | {sig} | Scale: {scale} | {playing}"
        ]

        sel_parts = [
            p
            for p in (
                f"track=`{selected_track_path}`" if selected_track_path else None,
                f"scene=`{selected_scene}`" if selected_scene else None,
                f"clip=`{selected_clip}`" if selected_clip else None,
                f"device=`{selected_device}`" if selected_device else None,
            )
            if p
        ]
        if sel_parts:
            lines.append("Selection: " + ", ".join(sel_parts))

        # Focused track deep view
        if isinstance(focused_track, dict) and focused_track:
            lines.append("")
            lines.append("## Focused Track")
            lines.append(_fmt_track_line(focused_track, selected_path=selected_track_path))

            routings = focused_track.get("routings")
            if isinstance(routings, dict) and routings:
                inp = routings.get("input") or routings.get("inputRouting")
                out = routings.get("output") or routings.get("outputRouting")
                lines.append(f"  Routing: in={inp} -> out={out}")

            s_clips = focused_track.get("sessionClips") or []
            a_clips = focused_track.get("arrangementClips") or []
            if s_clips:
                lines.append(f"  Session clips ({len(s_clips)}):")
                for c in s_clips[:12]:
                    if isinstance(c, dict):
                        lines.append(_fmt_clip_line(c))
            if a_clips:
                lines.append(f"  Arrangement clips ({len(a_clips)}):")
                for c in a_clips[:12]:
                    if isinstance(c, dict):
                        lines.append(_fmt_clip_line(c))

        # Compact track roster
        tracks = live_set.get("tracks") or []
        return_tracks = live_set.get("returnTracks") or []
        if tracks and scope in ("focused", "overview"):
            lines.append("")
            lines.append(f"## Tracks ({len(tracks)})")
            for t in tracks[:max_tracks]:
                if isinstance(t, dict):
                    lines.append(_fmt_track_line(t, selected_path=selected_track_path))
            if len(tracks) > max_tracks:
                lines.append(f"... (+{len(tracks) - max_tracks} more tracks)")

        if return_tracks and scope in ("focused", "overview"):
            lines.append("")
            lines.append(f"## Returns ({len(return_tracks)})")
            for rt in return_tracks:
                if isinstance(rt, dict):
                    lines.append(_fmt_track_line(rt, selected_path=selected_track_path))

        scenes = live_set.get("scenes") or []
        if scenes and scope == "overview":
            scene_labels = [
                f"`{s.get('path', f's{i}')}` {s.get('name') or 'Untitled'}"
                for i, s in enumerate(scenes[:16])
                if isinstance(s, dict)
            ]
            if len(scenes) > 16:
                scene_labels.append(f"+{len(scenes) - 16} more")
            lines.append("")
            lines.append("## Scenes: " + " | ".join(scene_labels))

        full_md = "\n".join(lines)
        cache_key = f"{scope}:{selected_track_path or 'all'}"
        prev = self._last_snapshot.get(cache_key)
        self._last_snapshot[cache_key] = full_md

        if since_last and prev is not None:
            if prev == full_md:
                diff_md = "_No session changes since last blueprint._"
                return BlueprintResult(
                    markdown=diff_md,
                    raw_chars=raw_chars,
                    pruned_chars=len(diff_md),
                    is_diff=True,
                )
            diff_lines = [
                line
                for line in difflib.unified_diff(
                    prev.splitlines(),
                    full_md.splitlines(),
                    lineterm="",
                    n=0,
                )
                if not line.startswith(("---", "+++", "@@"))
            ]
            diff_md = "## Session Delta\n" + "\n".join(diff_lines)
            return BlueprintResult(
                markdown=diff_md,
                raw_chars=raw_chars,
                pruned_chars=len(diff_md),
                is_diff=True,
            )

        return BlueprintResult(
            markdown=full_md,
            raw_chars=raw_chars,
            pruned_chars=len(full_md),
            is_diff=False,
        )
