"""Tests for aggressive ContextPruner and device parameter pruning."""

from live_ear.pruner import ContextPruner, prune_device_params


def _sample_live_set() -> dict:
    return {
        "name": "Midnight Techno",
        "tempo": 132,
        "timeSignature": "4/4",
        "scale": "F Minor",
        "isPlaying": True,
        "tracks": [
            {
                "id": "1",
                "path": "t0",
                "name": "Kick",
                "type": "midi",
                "state": "active",
                "mixer": {"gainDb": -3.2, "pan": 0.0},
                "devices": [
                    {"name": "Drum Rack", "type": "drum-rack"},
                    {"name": "EQ Eight", "type": "audio-effect"},
                    {"name": "Glue Compressor", "type": "audio-effect"},
                ],
                "extraVerboseMetadata": {"a": [1, 2, 3] * 20},
            },
            {
                "id": "2",
                "path": "t1",
                "name": "Sub Bass",
                "type": "midi",
                "state": "muted",
                "mixer": {"gainDb": -6.0, "pan": -0.15},
                "devices": [
                    {"name": "Operator", "type": "instrument"},
                    {"name": "Saturator", "type": "audio-effect", "deactivated": True},
                ],
                "extraVerboseMetadata": {"b": [4, 5, 6] * 20},
            },
        ],
        "returnTracks": [
            {
                "id": "10",
                "path": "rt0",
                "name": "A-Reverb",
                "type": "return",
                "mixer": {"gainDb": -8.0, "pan": 0.0},
                "devices": [{"name": "Hybrid Reverb"}],
            }
        ],
        "scenes": [
            {"path": "s0", "name": "Intro"},
            {"path": "s1", "name": "Drop"},
        ],
    }


def test_blueprint_pruning_and_delta_diff() -> None:
    pruner = ContextPruner()
    live_set = _sample_live_set()
    selection = {"selectedTrackPath": "t0", "selectedScenePath": "s1"}
    focused_track = {
        **live_set["tracks"][0],
        "routings": {"input": "All Ins", "output": "Master"},
        "sessionClips": [
            {"path": "t0/s0", "name": "4x4 Kick", "length": "4bar", "playing": True, "noteCount": 16}
        ],
    }

    bp1 = pruner.render_blueprint(
        live_set=live_set,
        selection=selection,
        focused_track=focused_track,
        scope="focused",
    )
    assert "# Midnight Techno | 132 BPM | 4/4 | Scale: F Minor | PLAYING" in bp1.markdown
    assert "* `t0` **Kick**" in bp1.markdown
    assert "Saturator [off]" in bp1.markdown
    assert bp1.reduction_pct > 40.0
    assert bp1.is_diff is False

    # Identical second call with since_last=True collapses to no-change message
    bp2 = pruner.render_blueprint(
        live_set=live_set,
        selection=selection,
        focused_track=focused_track,
        scope="focused",
        since_last=True,
    )
    assert bp2.is_diff is True
    assert "No session changes" in bp2.markdown

    # Mutate tempo -> compact diff shows only the changed header line
    live_set_changed = {**live_set, "tempo": 135}
    bp3 = pruner.render_blueprint(
        live_set=live_set_changed,
        selection=selection,
        focused_track=focused_track,
        scope="focused",
        since_last=True,
    )
    assert bp3.is_diff is True
    assert "135 BPM" in bp3.markdown
    assert "Sub Bass" not in bp3.markdown


def test_prune_device_params_filtering_and_limit() -> None:
    device = {
        "path": "t1/d0",
        "name": "EQ Eight",
        "parameters": [
            {"id": str(i), "name": f"Band {i} Freq" if i % 2 == 0 else f"Band {i} Gain", "str": f"{i} Hz", "min": 0, "max": 1}
            for i in range(60)
        ],
    }

    filtered = prune_device_params(device, search="freq", max_params=5)
    assert "EQ Eight" in filtered
    assert "Band 0 Freq" in filtered
    assert "Band 1 Gain" not in filtered
    assert "25 more params omitted" in filtered
