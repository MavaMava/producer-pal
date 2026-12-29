"""Runtime configuration for the LiveEar sidecar."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    """Configuration loaded from environment variables."""

    ppal_base_url: str = "http://127.0.0.1:3350"
    audio_tap_url: str = "http://127.0.0.1:3351"
    ppal_notation: str = "midi-json"
    cache_ttl_seconds: float = 30.0
    capture_dir: Path = Path.cwd() / "captures"
    request_timeout_seconds: float = 30.0
    gemini_api_key: str | None = None
    gemini_model: str = "gemini-2.5-flash"

    @classmethod
    def from_env(cls) -> Settings:
        capture_raw = os.environ.get("LIVE_EAR_CAPTURE_DIR")
        capture_dir = (
            Path(capture_raw).expanduser().resolve()
            if capture_raw
            else Path(__file__).resolve().parents[2] / "captures"
        )
        return cls(
            ppal_base_url=os.environ.get("PPAL_BASE_URL", cls.ppal_base_url).rstrip("/"),
            audio_tap_url=os.environ.get("LIVE_EAR_TAP_URL", cls.audio_tap_url).rstrip("/"),
            ppal_notation=os.environ.get("PPAL_NOTATION", cls.ppal_notation),
            cache_ttl_seconds=float(
                os.environ.get("LIVE_EAR_CACHE_TTL", str(cls.cache_ttl_seconds))
            ),
            capture_dir=capture_dir,
            request_timeout_seconds=float(
                os.environ.get("LIVE_EAR_TIMEOUT", str(cls.request_timeout_seconds))
            ),
            gemini_api_key=os.environ.get("GEMINI_API_KEY") or None,
            gemini_model=os.environ.get("LIVE_EAR_GEMINI_MODEL", cls.gemini_model),
        )
