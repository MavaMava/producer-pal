"""Tests for local DSP analysis engine (LUFS, true peak, stereo/phase, BPM, key, 24-bit WAV)."""

from pathlib import Path
import wave

import numpy as np
from scipy.io import wavfile

from live_ear.dsp import analyze_audio, dsp_capabilities, transcribe_audio_to_midi


def _write_wav_float(path: Path, sr: int, stereo: np.ndarray) -> Path:
    pcm16 = np.clip(stereo, -1.0, 1.0)
    wavfile.write(str(path), sr, (pcm16 * 32767.0).astype(np.int16))
    return path


def _write_wav_24bit(path: Path, sr: int, stereo: np.ndarray) -> Path:
    clipped = np.clip(stereo, -1.0, 0.999999)
    ints = np.round(clipped * 0x7FFFFF).astype(np.int32).reshape(-1)
    # Pack 24-bit little-endian signed integers
    b0 = (ints & 0xFF).astype(np.uint8)
    b1 = ((ints >> 8) & 0xFF).astype(np.uint8)
    b2 = ((ints >> 16) & 0xFF).astype(np.uint8)
    packed = np.stack([b0, b1, b2], axis=1).tobytes()
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(stereo.shape[1])
        wf.setsampwidth(3)
        wf.setframerate(sr)
        wf.writeframes(packed)
    return path


def test_clean_stereo_sine_metrics(tmp_path: Path) -> None:
    sr = 48000
    t = np.arange(sr * 3) / sr
    amp = 0.5  # -6.02 dBFS
    sig = amp * np.sin(2.0 * np.pi * 1000.0 * t)
    stereo = np.stack([sig, sig], axis=1)

    wav_path = _write_wav_float(tmp_path / "sine_1k.wav", sr, stereo)
    report = analyze_audio(wav_path)

    assert report.sample_rate == sr
    assert report.channels == 2
    assert abs(report.sample_peak_dbfs - (-6.02)) < 0.2
    assert abs(report.true_peak_dbtp - (-6.02)) < 0.3
    assert report.stereo_correlation > 0.99
    assert report.clipped_samples == 0
    assert abs(report.dc_offset) < 1e-3
    assert "Audio DSP Report" in report.to_markdown()


def test_24bit_wav_out_of_phase_sub_triggers_diagnostic(tmp_path: Path) -> None:
    sr = 44100
    t = np.arange(sr * 2) / sr
    sub = 0.4 * np.sin(2.0 * np.pi * 60.0 * t)
    # Inverted right channel => -1.0 sub phase correlation!
    stereo = np.stack([sub, -sub], axis=1)

    wav_path = _write_wav_24bit(tmp_path / "sub_phase_24bit.wav", sr, stereo)
    report = analyze_audio(wav_path)

    assert report.low_end_correlation < -0.9
    assert any("Low-end (<120 Hz) phase correlation" in d for d in report.diagnostics)


def test_clipping_and_bpm_and_key_detection(tmp_path: Path) -> None:
    sr = 44100
    dur = 4.0
    n = int(sr * dur)
    t = np.arange(n) / sr

    # A Minor triad (A3=220, C4=261.63, E4=329.63, A4=440) pulsed at 120 BPM (0.5s beats)
    chord = (
        0.35 * np.sin(2 * np.pi * 220.0 * t)
        + 0.25 * np.sin(2 * np.pi * 261.63 * t)
        + 0.25 * np.sin(2 * np.pi * 329.63 * t)
        + 0.20 * np.sin(2 * np.pi * 440.0 * t)
    )
    beat_phase = (t % 0.5)
    env = np.exp(-beat_phase * 14.0)
    pulsed = chord * env

    # Intentionally clip a few samples to verify clipping diagnostic
    pulsed[100:120] = 1.0
    stereo = np.stack([pulsed, pulsed], axis=1)

    wav_path = _write_wav_float(tmp_path / "amin_120bpm.wav", sr, stereo)
    report = analyze_audio(wav_path)

    assert report.clipped_samples >= 20
    assert any("Digital clipping" in d for d in report.diagnostics)
    assert report.estimated_bpm is not None
    assert abs(report.estimated_bpm - 120.0) < 4.0
    assert report.estimated_key in ("A Minor", "C Major")


def test_capabilities_and_optional_transcribe_graceful_fallback(tmp_path: Path) -> None:
    caps = dsp_capabilities()
    assert caps["core_dsp_lufs_eq_stereo_bpm_key"] is True

    wav_path = _write_wav_float(tmp_path / "short.wav", 44100, np.zeros((4410, 2)))
    if not caps["basic_pitch_audio_to_midi"]:
        res = transcribe_audio_to_midi(wav_path)
        assert res["ok"] is False
        assert "basic-pitch" in res["error"]
        assert "transcribe-onnx" in res["error"]


def test_bpm_falls_back_to_scipy_when_librosa_subprocess_crashes(monkeypatch) -> None:
    import subprocess
    from live_ear import dsp

    sr = 44100
    t = np.arange(sr * 4) / sr
    pulsed = np.sin(2 * np.pi * 220.0 * t) * np.exp(-(t % 0.5) * 14.0)

    monkeypatch.setattr(dsp, "_has_module", lambda name: name == "librosa")
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *args, **kwargs: subprocess.CompletedProcess(args[0], returncode=-11, stdout="", stderr="Segmentation fault"),
    )

    bpm = dsp._estimate_bpm(pulsed, sr)
    assert bpm is not None
    assert abs(bpm - 120.0) < 4.0
