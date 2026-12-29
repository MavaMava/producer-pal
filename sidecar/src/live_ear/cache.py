"""Mutation-aware TTL cache for Ableton Live session metadata and device maps.

Reduces redundant Live Object Model (LOM) round-trips and keeps repeated device
parameter / drum-map / track-index lookups near-instant.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Callable


@dataclass
class _CacheEntry:
    value: Any
    expires_at: float
    tags: frozenset[str]


class SessionCache:
    """In-memory TTL cache with tag-based invalidation on Live mutations."""

    def __init__(
        self,
        default_ttl: float = 30.0,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self._default_ttl = default_ttl
        self._clock = clock or time.monotonic
        self._store: dict[str, _CacheEntry] = {}
        self.hits = 0
        self.misses = 0

    def get(self, key: str) -> Any | None:
        entry = self._store.get(key)
        if entry is None:
            self.misses += 1
            return None
        if self._clock() >= entry.expires_at:
            self._store.pop(key, None)
            self.misses += 1
            return None
        self.hits += 1
        return entry.value

    def set(
        self,
        key: str,
        value: Any,
        *,
        ttl: float | None = None,
        tags: set[str] | frozenset[str] | None = None,
    ) -> None:
        duration = self._default_ttl if ttl is None else ttl
        self._store[key] = _CacheEntry(
            value=value,
            expires_at=self._clock() + max(0.0, duration),
            tags=frozenset(tags or ()),
        )

    def invalidate_tag(self, tag: str) -> int:
        """Remove all entries carrying ``tag``. Returns number of removed keys."""
        to_delete = [k for k, entry in self._store.items() if tag in entry.tags]
        for key in to_delete:
            del self._store[key]
        return len(to_delete)

    def invalidate_tags(self, tags: set[str] | list[str] | tuple[str, ...]) -> int:
        tag_set = set(tags)
        to_delete = [
            k for k, entry in self._store.items() if entry.tags.intersection(tag_set)
        ]
        for key in to_delete:
            del self._store[key]
        return len(to_delete)

    def clear(self) -> None:
        self._store.clear()

    def stats(self) -> dict[str, Any]:
        now = self._clock()
        active = sum(1 for entry in self._store.values() if now < entry.expires_at)
        total = self.hits + self.misses
        return {
            "active_entries": active,
            "hits": self.hits,
            "misses": self.misses,
            "hit_rate": round(self.hits / total, 3) if total else 0.0,
        }


# Maps Producer Pal write tools to the cache tags they invalidate.
MUTATION_INVALIDATION_MAP: dict[str, tuple[str, ...]] = {
    "ppal-update-live-set": ("live_set",),
    "ppal-create-track": ("live_set", "tracks"),
    "ppal-update-track": ("live_set", "tracks"),
    "ppal-create-scene": ("live_set", "scenes"),
    "ppal-update-scene": ("live_set", "scenes"),
    "ppal-create-clip": ("tracks", "clips"),
    "ppal-update-clip": ("tracks", "clips"),
    "ppal-create-device": ("tracks", "devices"),
    "ppal-update-device": ("devices",),
    "ppal-delete": ("live_set", "tracks", "scenes", "clips", "devices"),
    "ppal-duplicate": ("live_set", "tracks", "scenes", "clips", "devices"),
    "ppal-live-api": ("live_set", "tracks", "scenes", "clips", "devices"),
}


def tags_for_tool_mutation(tool_name: str, args: dict[str, Any] | None = None) -> tuple[str, ...]:
    """Return cache tags invalidated by calling ``tool_name``."""
    base = list(MUTATION_INVALIDATION_MAP.get(tool_name, ()))
    if args:
        path = args.get("path")
        if isinstance(path, str) and path.strip():
            # Also invalidate specific track/device scope tags when targeted.
            for part in path.split(","):
                root = part.strip().split("/")[0].split("[")[0]
                if root:
                    base.append(f"path:{root}")
    return tuple(dict.fromkeys(base))
