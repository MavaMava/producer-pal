"""Local DSP Engine for Ableton Live audio analysis, transcription, and stem splitting.

Core analysis (ITU-R BS.1770 LUFS, True Peak, 7-band spectral balance, stereo/phase
correlation, sub-bass mono check, BPM, musical key, and mix diagnostics) runs locally
using NumPy + SciPy with zero cloud calls. Optional extras unlock librosa, basic-pitch
(audio-to-MIDI), and demucs (stem separation).
"""

from __future__ import annotations

import importlib.util
import math
import subprocess
import sys
import tempfile
import wave
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy import signal
from scipy.io import wavfile

EPS = 1e-12

# Krumhansl-Schmuckler tonal hierarchy profiles (C through B)
_MAJOR_PROFILE = np.array(
    [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88],
    dtype=np.float64,
)
_MINOR_PROFILE = np.array(
    [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17],
    dtype=np.float64,
)
_NOTE_NAMES = ("C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B")

_EQ_BANDS: tuple[tuple[str, float, float], ...] = (
    ("sub_20_60hz", 20.0, 60.0),
    ("bass_60_250hz", 60.0, 250.0),
    ("low_mid_250_500hz", 250.0, 500.0),
    ("mid_500_2khz", 500.0, 2000.0),
    ("upper_mid_2_6khz", 2000.0, 6000.0),
    ("presence_6_12khz", 6000.0, 12000.0),
    ("air_12_20khz", 12000.0, 20000.0),
)


@dataclass
class AudioAnalysisReport:
    file_path: str
    sample_rate: int
    channels: int
    duration_seconds: float
    integrated_lufs: float
    short_term_max_lufs: float
    sample_peak_dbfs: float
    true_peak_dbtp: float
    rms_dbfs: float
    crest_factor_db: float
    clipped_samples: int
    dc_offset: float
    stereo_correlation: float
    low_end_correlation: float
    stereo_width: float
    mid_side_ratio_db: float
    spectral_centroid_hz: float
    spectral_rolloff_hz: float
    band_balance_db: dict[str, float]
    estimated_bpm: float | None
    estimated_key: str | None
    key_confidence: float | None
    diagnostics: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_markdown(self) -> str:
        bands = " | ".join(
            f"{k.split('_')[0]}:{v:+.1f}dB" for k, v in self.band_balance_db.items()
        )
        lines = [
            f"### Audio DSP Report (`{Path(self.file_path).name}`)",
            f"- **Format:** {self.sample_rate} Hz, {self.channels}ch, {self.duration_seconds:.2f}s",
            (
                f"- **Loudness:** {self.integrated_lufs:.1f} LUFS (3s max: {self.short_term_max_lufs:.1f} LUFS) | "
                f"True Peak: {self.true_peak_dbtp:.1f} dBTP | Sample Peak: {self.sample_peak_dbfs:.1f} dBFS | "
                f"RMS: {self.rms_dbfs:.1f} dBFS | Crest: {self.crest_factor_db:.1f} dB"
            ),
            (
                f"- **Stereo/Phase:** corr={self.stereo_correlation:+.2f} | "
                f"sub(<120Hz) corr={self.low_end_correlation:+.2f} | "
                f"width={self.stereo_width:.2f} | M/S={self.mid_side_ratio_db:+.1f} dB"
            ),
            (
                f"- **Spectrum:** centroid={self.spectral_centroid_hz:.0f} Hz | "
                f"rolloff(85%)={self.spectral_rolloff_hz:.0f} Hz"
            ),
            f"- **7-Band Balance (rel. to Mid):** {bands}",
            (
                f"- **Musical:** BPM≈{self.estimated_bpm or '?'} | "
                f"Key≈{self.estimated_key or '?'} "
                f"(conf={self.key_confidence:.2f})"
                if self.key_confidence is not None
                else f"- **Musical:** BPM≈{self.estimated_bpm or '?'} | Key≈{self.estimated_key or '?'}"
            ),
        ]
        if self.diagnostics:
            lines.append("- **Mix Diagnostics:**")
            for flag in self.diagnostics:
                lines.append(f"  - {flag}")
        else:
            lines.append("- **Mix Diagnostics:** No major technical issues flagged.")
        return "\n".join(lines)


def _load_wav_24bit(path: Path) -> tuple[int, np.ndarray]:
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())

    if sampwidth != 3:
        raise ValueError(f"Expected 24-bit WAV, got {sampwidth * 8}-bit")

    raw_bytes = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
    # Sign-extend 24-bit little-endian integer into 32-bit signed integer.
    shifted = (
        raw_bytes[:, 0].astype(np.int32)
        | (raw_bytes[:, 1].astype(np.int32) << 8)
        | (raw_bytes[:, 2].astype(np.int32) << 16)
    )
    signed = np.where(shifted >= 0x800000, shifted - 0x1000000, shifted)
    audio = signed.astype(np.float64) / float(0x800000)
    return sr, audio.reshape(-1, n_channels)


def load_audio(path: str | Path) -> tuple[int, np.ndarray]:
    """Load an audio file as float64 array with shape ``(samples, channels)`` in [-1, 1]."""
    file_path = Path(path).expanduser().resolve()
    if not file_path.exists():
        raise FileNotFoundError(f"Audio file not found: {file_path}")

    # Prefer soundfile when installed (handles WAV/AIFF/FLAC/OGG seamlessly).
    if importlib.util.find_spec("soundfile") is not None:
        import soundfile as sf  # type: ignore[import-not-found]

        data, sr = sf.read(str(file_path), dtype="float64", always_2d=True)
        return int(sr), np.asarray(data, dtype=np.float64)

    suffix = file_path.suffix.lower()
    if suffix == ".wav":
        # Check for 24-bit PCM which scipy.io.wavfile does not decode directly.
        try:
            with wave.open(str(file_path), "rb") as wf:
                if wf.getsampwidth() == 3:
                    return _load_wav_24bit(file_path)
        except wave.Error:
            pass

        sr, data = wavfile.read(str(file_path))
        arr = np.asarray(data)
        if arr.ndim == 1:
            arr = arr[:, np.newaxis]
        if np.issubdtype(arr.dtype, np.integer):
            info = np.iinfo(arr.dtype)
            scale = float(max(abs(info.min), info.max))
            if arr.dtype == np.uint8:
                arr = (arr.astype(np.float64) - 128.0) / 128.0
            else:
                arr = arr.astype(np.float64) / scale
        else:
            arr = arr.astype(np.float64)
        return int(sr), arr

    if importlib.util.find_spec("librosa") is not None:
        import librosa  # type: ignore[import-not-found]

        y, sr = librosa.load(str(file_path), sr=None, mono=False)
        arr = np.asarray(y, dtype=np.float64)
        arr = arr[:, np.newaxis] if arr.ndim == 1 else arr.T
        return int(sr), arr

    raise ValueError(
        f"Unsupported audio format '{suffix}' without soundfile/librosa installed. "
        "Use WAV or install optional extras: pip install -e '.[analysis]'"
    )


def _k_weighting_sos(sr: int) -> np.ndarray:
    """ITU-R BS.1770-4 K-weighting cascade (pre-filter shelf + RLB high-pass)."""
    # Stage 1: high-shelf (+4 dB around 1681.97 Hz)
    f0 = 1681.974450955533
    g_db = 3.999843853973347
    q = 0.7071752369554196
    k = math.tan(math.pi * f0 / sr)
    vh = 10.0 ** (g_db / 20.0)
    vb = vh ** 0.4996667741545416
    a0 = 1.0 + k / q + k * k
    b_shelf = np.array(
        [
            (vh + vb * k / q + k * k) / a0,
            2.0 * (k * k - vh) / a0,
            (vh - vb * k / q + k * k) / a0,
        ]
    )
    a_shelf = np.array([1.0, 2.0 * (k * k - 1.0) / a0, (1.0 - k / q + k * k) / a0])

    # Stage 2: RLB high-pass (~38.14 Hz)
    f0_hp = 38.13547087602444
    q_hp = 0.5003270373238773
    k_hp = math.tan(math.pi * f0_hp / sr)
    a0_hp = 1.0 + k_hp / q_hp + k_hp * k_hp
    b_hp = np.array([1.0, -2.0, 1.0]) / a0_hp
    a_hp = np.array(
        [
            1.0,
            2.0 * (k_hp * k_hp - 1.0) / a0_hp,
            (1.0 - k_hp / q_hp + k_hp * k_hp) / a0_hp,
        ]
    )

    return np.vstack(
        [
            np.concatenate([b_shelf, a_shelf]),
            np.concatenate([b_hp, a_hp]),
        ]
    )


def _compute_lufs(audio: np.ndarray, sr: int) -> tuple[float, float]:
    """Compute ITU-R BS.1770 integrated LUFS and 3-second max short-term LUFS."""
    if audio.shape[0] < max(16, int(0.1 * sr)):
        rms = float(np.sqrt(np.mean(audio**2) + EPS))
        db = 20.0 * math.log10(rms)
        return round(db, 2), round(db, 2)

    sos = _k_weighting_sos(sr)
    filtered = signal.sosfilt(sos, audio, axis=0)
    # Sum channel energies (L+R weights = 1.0)
    power = np.sum(filtered**2, axis=1)

    # 400ms gating blocks with 75% overlap (100ms hop)
    block_len = max(1, int(round(0.4 * sr)))
    hop = max(1, int(round(0.1 * sr)))
    if len(power) < block_len:
        mean_p = float(np.mean(power))
        lufs = -0.691 + 10.0 * math.log10(max(mean_p, EPS))
        return round(lufs, 2), round(lufs, 2)

    cumsum = np.concatenate(([0.0], np.cumsum(power)))
    starts = np.arange(0, len(power) - block_len + 1, hop)
    block_means = (cumsum[starts + block_len] - cumsum[starts]) / block_len
    block_lufs = -0.691 + 10.0 * np.log10(np.maximum(block_means, EPS))

    # Absolute gate (-70 LUFS) then relative gate (-10 dB below ungated average)
    abs_mask = block_lufs > -70.0
    if not np.any(abs_mask):
        integrated = -70.0
    else:
        rel_thresh = -0.691 + 10.0 * math.log10(max(float(np.mean(block_means[abs_mask])), EPS)) - 10.0
        rel_mask = abs_mask & (block_lufs > rel_thresh)
        gated_mean = float(np.mean(block_means[rel_mask])) if np.any(rel_mask) else float(np.mean(block_means[abs_mask]))
        integrated = -0.691 + 10.0 * math.log10(max(gated_mean, EPS))

    # Short-term 3-second max
    st_len = max(1, int(round(3.0 * sr)))
    if len(power) >= st_len:
        st_starts = np.arange(0, len(power) - st_len + 1, hop)
        st_means = (cumsum[st_starts + st_len] - cumsum[st_starts]) / st_len
        st_max = -0.691 + 10.0 * math.log10(max(float(np.max(st_means)), EPS))
    else:
        st_max = integrated

    return round(float(integrated), 2), round(float(st_max), 2)


def _estimate_true_peak_dbtp(audio: np.ndarray) -> float:
    """Estimate inter-sample true peak via 4x polyphase oversampling."""
    if audio.shape[0] < 8:
        peak = float(np.max(np.abs(audio)))
    else:
        # Cap length to 30s slices if huge, though polyphase on typical captures is fast.
        oversampled = signal.resample_poly(audio, up=4, down=1, axis=0)
        peak = float(np.max(np.abs(oversampled)))
    return round(20.0 * math.log10(max(peak, EPS)), 2)


def _stereo_metrics(audio: np.ndarray, sr: int) -> tuple[float, float, float, float]:
    """Return (correlation, low_end_correlation, stereo_width, mid_side_ratio_db)."""
    if audio.shape[1] < 2:
        return 1.0, 1.0, 0.0, 60.0

    left, right = audio[:, 0], audio[:, 1]
    denom = float(np.sqrt(np.sum(left**2) * np.sum(right**2))) + EPS
    corr = float(np.clip(np.sum(left * right) / denom, -1.0, 1.0))

    mid = 0.5 * (left + right)
    side = 0.5 * (left - right)
    mid_rms = float(np.sqrt(np.mean(mid**2) + EPS))
    side_rms = float(np.sqrt(np.mean(side**2) + EPS))
    ms_ratio_db = 20.0 * math.log10(mid_rms / max(side_rms, EPS))
    width = float(np.clip(side_rms / (mid_rms + side_rms + EPS) * 2.0, 0.0, 1.0))

    # Low-end (<120 Hz) mono compatibility check
    nyq = 0.5 * sr
    low_corr = corr
    if nyq > 150.0 and audio.shape[0] > 64:
        sos_lp = signal.butter(4, 120.0 / nyq, btype="lowpass", output="sos")
        l_low = signal.sosfilt(sos_lp, left)
        r_low = signal.sosfilt(sos_lp, right)
        denom_low = float(np.sqrt(np.sum(l_low**2) * np.sum(r_low**2))) + EPS
        if denom_low > 1e-9:
            low_corr = float(np.clip(np.sum(l_low * r_low) / denom_low, -1.0, 1.0))

    return (
        round(corr, 3),
        round(low_corr, 3),
        round(width, 3),
        round(float(np.clip(ms_ratio_db, -60.0, 60.0)), 2),
    )


def _spectral_metrics(mono: np.ndarray, sr: int) -> tuple[float, float, dict[str, float]]:
    """Return (centroid_hz, rolloff_85_hz, 7-band energy relative to mid band in dB)."""
    nperseg = min(4096, max(256, len(mono)))
    freqs, psd = signal.welch(mono, fs=sr, nperseg=nperseg)
    psd = np.maximum(psd, EPS)

    mag = np.sqrt(psd)
    centroid = float(np.sum(freqs * mag) / np.sum(mag))

    cum_energy = np.cumsum(psd)
    rolloff_idx = int(np.searchsorted(cum_energy, 0.85 * cum_energy[-1]))
    rolloff = float(freqs[min(rolloff_idx, len(freqs) - 1)])

    raw_band_db: dict[str, float] = {}
    for label, f_lo, f_hi in _EQ_BANDS:
        mask = (freqs >= f_lo) & (freqs < min(f_hi, sr * 0.5))
        if np.any(mask):
            energy = float(np.trapezoid(psd[mask], freqs[mask]))
            raw_band_db[label] = 10.0 * math.log10(max(energy, EPS))
        else:
            raw_band_db[label] = -120.0

    ref = raw_band_db.get("mid_500_2khz", 0.0)
    rel_bands = {k: round(v - ref, 2) for k, v in raw_band_db.items()}
    return round(centroid, 1), round(rolloff, 1), rel_bands


def _estimate_bpm_librosa_subprocess(mono: np.ndarray, sr: int, timeout_s: float = 25.0) -> float | None:
    """Run librosa.beat.beat_track in an isolated subprocess.

    Isolating librosa prevents a corrupted numba JIT cache from segfaulting the
    long-running MCP server process. Returns None on any crash or timeout so the
    caller can fall back cleanly to the pure-SciPy estimator.
    """
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".npy", delete=False) as tf:
            tmp_path = Path(tf.name)
        np.save(str(tmp_path), mono.astype(np.float32))
        script = (
            "import sys, numpy as np, librosa; "
            "y = np.load(sys.argv[1]); sr = int(sys.argv[2]); "
            "tempo, _ = librosa.beat.beat_track(y=y, sr=sr); "
            "print(float(np.atleast_1d(tempo)[0]))"
        )
        proc = subprocess.run(
            [sys.executable, "-c", script, str(tmp_path), str(sr)],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        if proc.returncode != 0:
            return None
        lines = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
        if not lines:
            return None
        bpm_val = float(lines[-1])
        return round(bpm_val, 1) if bpm_val > 0 else None
    except (OSError, ValueError, subprocess.SubprocessError):
        return None
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


def _estimate_bpm_scipy(mono: np.ndarray, sr: int) -> float | None:
    """Pure-SciPy spectral-flux onset envelope + autocorrelation tempo estimator."""
    hop = 512
    nperseg = 1024
    _, _, zxx = signal.stft(mono, fs=sr, nperseg=nperseg, noverlap=nperseg - hop)
    mag = np.abs(zxx)
    flux = np.maximum(0.0, np.diff(mag, axis=1)).sum(axis=0)
    if len(flux) < 32 or float(np.std(flux)) < 1e-9:
        return None

    flux = flux - np.mean(flux)
    ac = np.correlate(flux, flux, mode="full")[len(flux) - 1 :]
    fps = sr / float(hop)
    min_lag = max(1, int(round(fps * 60.0 / 185.0)))
    max_lag = min(len(ac) - 1, int(round(fps * 60.0 / 62.0)))
    if max_lag <= min_lag:
        return None

    window = ac[min_lag : max_lag + 1]
    best_idx = int(np.argmax(window))
    if window[best_idx] <= 0:
        return None
    best_lag = min_lag + best_idx
    bpm = 60.0 * fps / best_lag
    return round(float(bpm), 1)


def _estimate_bpm(mono: np.ndarray, sr: int) -> float | None:
    """Estimate tempo via isolated librosa subprocess (if installed) with SciPy fallback."""
    if len(mono) < sr * 2:
        return None

    if _has_module("librosa"):
        bpm = _estimate_bpm_librosa_subprocess(mono, sr)
        if bpm is not None:
            return bpm

    return _estimate_bpm_scipy(mono, sr)


def _estimate_key(mono: np.ndarray, sr: int) -> tuple[str | None, float | None]:
    """Estimate musical key (Major/Minor) via pitch-class chroma + Krumhansl profiles."""
    if len(mono) < sr:
        return None, None

    nfft = 8192
    nperseg = min(nfft, len(mono))
    freqs, psd = signal.welch(mono, fs=sr, nperseg=nperseg, nfft=nfft)
    valid = (freqs >= 55.0) & (freqs <= 4200.0)
    freqs_v = freqs[valid]
    mag_v = np.sqrt(np.maximum(psd[valid], EPS))

    if len(freqs_v) == 0 or float(np.sum(mag_v)) < 1e-8:
        return None, None

    midi_notes = 69.0 + 12.0 * np.log2(freqs_v / 440.0)
    pitch_classes = np.round(midi_notes).astype(int) % 12
    chroma = np.zeros(12, dtype=np.float64)
    for pc in range(12):
        chroma[pc] = float(np.sum(mag_v[pitch_classes == pc]))

    if float(np.std(chroma)) < 1e-9:
        return None, None

    best_key = None
    best_corr = -2.0
    for root in range(12):
        maj_prof = np.roll(_MAJOR_PROFILE, root)
        min_prof = np.roll(_MINOR_PROFILE, root)
        c_maj = float(np.corrcoef(chroma, maj_prof)[0, 1])
        c_min = float(np.corrcoef(chroma, min_prof)[0, 1])
        if c_maj > best_corr:
            best_corr = c_maj
            best_key = f"{_NOTE_NAMES[root]} Major"
        if c_min > best_corr:
            best_corr = c_min
            best_key = f"{_NOTE_NAMES[root]} Minor"

    return best_key, round(max(0.0, best_corr), 3)


def _diagnose_mix(
    *,
    integrated_lufs: float,
    true_peak_dbtp: float,
    crest_factor_db: float,
    clipped_samples: int,
    stereo_corr: float,
    low_end_corr: float,
    band_balance: dict[str, float],
    dc_offset: float,
) -> list[str]:
    flags: list[str] = []
    if clipped_samples > 0:
        flags.append(f"Digital clipping detected ({clipped_samples} samples at >= 0 dBFS).")
    if true_peak_dbtp > -1.0:
        flags.append(
            f"True peak is {true_peak_dbtp:.1f} dBTP (above -1.0 dBTP streaming headroom ceiling)."
        )
    if integrated_lufs > -7.5:
        flags.append(
            f"Very loud master ({integrated_lufs:.1f} LUFS); check for limiter distortion/pumping."
        )
    elif integrated_lufs < -24.0:
        flags.append(
            f"Low integrated loudness ({integrated_lufs:.1f} LUFS); fine for raw stems, quiet for a mix bus."
        )
    if crest_factor_db < 6.0 and integrated_lufs > -24.0:
        flags.append(
            f"Tight crest factor ({crest_factor_db:.1f} dB) — dynamics may be over-compressed."
        )
    if stereo_corr < 0.0:
        flags.append(
            f"Negative overall stereo correlation ({stereo_corr:+.2f}) — severe phase cancellation in mono."
        )
    if low_end_corr < 0.65:
        flags.append(
            f"Low-end (<120 Hz) phase correlation is {low_end_corr:+.2f} — consider Utility Bass Mono below 120 Hz."
        )
    if abs(dc_offset) > 0.01:
        flags.append(f"DC offset detected ({dc_offset:+.4f}) — add Utility with DC filter enabled.")

    low_mid = band_balance.get("low_mid_250_500hz", 0.0)
    if low_mid > 4.5:
        flags.append(
            f"Low-mid buildup (250–500 Hz is {low_mid:+.1f} dB vs mid) — inspect for muddiness."
        )
    upper_mid = band_balance.get("upper_mid_2_6khz", 0.0)
    if upper_mid > 4.0:
        flags.append(
            f"Upper-mid prominence (2–6 kHz is {upper_mid:+.1f} dB vs mid) — check for harshness/sibilance."
        )
    return flags


def analyze_audio(file_path: str | Path) -> AudioAnalysisReport:
    """Run full local DSP analysis on an audio file."""
    resolved = Path(file_path).expanduser().resolve()
    sr, audio = load_audio(resolved)
    n_samples, n_channels = audio.shape
    duration = n_samples / float(sr) if sr > 0 else 0.0
    mono = np.mean(audio, axis=1)

    sample_peak = float(np.max(np.abs(audio))) if n_samples else 0.0
    sample_peak_dbfs = round(20.0 * math.log10(max(sample_peak, EPS)), 2)
    true_peak_dbtp = _estimate_true_peak_dbtp(audio)
    rms = float(np.sqrt(np.mean(audio**2) + EPS)) if n_samples else EPS
    rms_dbfs = round(20.0 * math.log10(rms), 2)
    crest_factor_db = round(sample_peak_dbfs - rms_dbfs, 2)
    clipped_samples = int(np.sum(np.abs(audio) >= 0.9999))
    dc_offset = round(float(np.mean(mono)), 5) if n_samples else 0.0

    integrated_lufs, short_term_max = _compute_lufs(audio, sr)
    stereo_corr, low_corr, width, ms_ratio_db = _stereo_metrics(audio, sr)
    centroid, rolloff, band_balance = _spectral_metrics(mono, sr)
    bpm = _estimate_bpm(mono, sr)
    key, key_conf = _estimate_key(mono, sr)

    diagnostics = _diagnose_mix(
        integrated_lufs=integrated_lufs,
        true_peak_dbtp=true_peak_dbtp,
        crest_factor_db=crest_factor_db,
        clipped_samples=clipped_samples,
        stereo_corr=stereo_corr,
        low_end_corr=low_corr,
        band_balance=band_balance,
        dc_offset=dc_offset,
    )

    return AudioAnalysisReport(
        file_path=str(resolved),
        sample_rate=sr,
        channels=n_channels,
        duration_seconds=round(duration, 3),
        integrated_lufs=integrated_lufs,
        short_term_max_lufs=short_term_max,
        sample_peak_dbfs=sample_peak_dbfs,
        true_peak_dbtp=true_peak_dbtp,
        rms_dbfs=rms_dbfs,
        crest_factor_db=crest_factor_db,
        clipped_samples=clipped_samples,
        dc_offset=dc_offset,
        stereo_correlation=stereo_corr,
        low_end_correlation=low_corr,
        stereo_width=width,
        mid_side_ratio_db=ms_ratio_db,
        spectral_centroid_hz=centroid,
        spectral_rolloff_hz=rolloff,
        band_balance_db=band_balance,
        estimated_bpm=bpm,
        estimated_key=key,
        key_confidence=key_conf,
        diagnostics=diagnostics,
    )


def transcribe_audio_to_midi(
    file_path: str | Path,
    *,
    bpm: float = 120.0,
    onset_threshold: float = 0.5,
    frame_threshold: float = 0.3,
    min_note_ms: float = 60.0,
) -> dict[str, Any]:
    """Transcribe audio to Producer Pal `midi-json` notes using Spotify basic-pitch.

    Falls back with an actionable install message if `basic-pitch` is not installed.
    """
    resolved = Path(file_path).expanduser().resolve()
    if not resolved.exists():
        raise FileNotFoundError(f"Audio file not found: {resolved}")

    if not _has_module("basic_pitch"):
        return {
            "ok": False,
            "error": (
                "Optional package 'basic-pitch' is not installed. "
                "On macOS Apple Silicon / Python 3.12, install with ONNX Runtime: "
                "`pip install '.[transcribe-onnx]' && pip install --no-deps basic-pitch==0.4.0`."
            ),
            "file_path": str(resolved),
        }

    from basic_pitch.inference import predict  # type: ignore[import-not-found]

    _, _, note_events = predict(
        str(resolved),
        onset_threshold=onset_threshold,
        frame_threshold=frame_threshold,
        minimum_note_length=min_note_ms,
    )

    beats_per_sec = bpm / 60.0
    notes = [
        {
            "pitch": int(pitch),
            "start": round(float(start_s) * beats_per_sec, 4),
            "duration": round(max(0.05, float(end_s - start_s) * beats_per_sec), 4),
            "velocity": int(max(1, min(127, round(float(amp) * 127)))),
        }
        for start_s, end_s, pitch, amp, *_ in sorted(note_events, key=lambda e: e[0])
    ]
    return {
        "ok": True,
        "file_path": str(resolved),
        "bpm_used": bpm,
        "note_count": len(notes),
        "notes": notes,
    }


def separate_stems(
    file_path: str | Path,
    output_dir: str | Path,
    *,
    model: str = "htdemucs",
) -> dict[str, Any]:
    """Separate an audio file into stems (drums, bass, vocals, other) via Demucs."""
    resolved = Path(file_path).expanduser().resolve()
    if not resolved.exists():
        raise FileNotFoundError(f"Audio file not found: {resolved}")

    if importlib.util.find_spec("demucs") is None:
        return {
            "ok": False,
            "error": (
                "Optional package 'demucs' is not installed. "
                "Install with `pip install demucs` to enable local stem separation."
            ),
            "file_path": str(resolved),
        }

    out_dir = Path(output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, "-m", "demucs", "-n", model, "-o", str(out_dir), str(resolved)]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        return {
            "ok": False,
            "error": f"demucs exited with {proc.returncode}: {proc.stderr.strip()}",
            "file_path": str(resolved),
        }

    stem_folder = out_dir / model / resolved.stem
    stems = {p.stem: str(p) for p in sorted(stem_folder.glob("*.wav"))} if stem_folder.exists() else {}
    return {
        "ok": True,
        "model": model,
        "file_path": str(resolved),
        "output_dir": str(stem_folder),
        "stems": stems,
    }


def _has_module(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except ModuleNotFoundError:
        return False


def dsp_capabilities() -> dict[str, bool]:
    """Report which local DSP capabilities are available in this Python environment."""
    return {
        "core_dsp_lufs_eq_stereo_bpm_key": True,
        "soundfile": _has_module("soundfile"),
        "librosa": _has_module("librosa"),
        "basic_pitch_audio_to_midi": _has_module("basic_pitch"),
        "demucs_stem_separation": _has_module("demucs"),
        "sounddevice_loopback": _has_module("sounddevice"),
        "gemini_multimodal": _has_module("google.genai"),
    }
