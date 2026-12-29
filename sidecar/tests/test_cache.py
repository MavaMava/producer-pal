"""Tests for mutation-aware SessionCache."""

from live_ear.cache import SessionCache, tags_for_tool_mutation


def test_ttl_expiry_and_stats() -> None:
    now = [100.0]
    cache = SessionCache(default_ttl=10.0, clock=lambda: now[0])

    assert cache.get("k1") is None
    cache.set("k1", {"tempo": 128}, tags={"live_set"})
    assert cache.get("k1") == {"tempo": 128}

    now[0] = 111.0
    assert cache.get("k1") is None

    stats = cache.stats()
    assert stats["hits"] == 1
    assert stats["misses"] == 2
    assert stats["active_entries"] == 0


def test_tag_invalidation_on_mutations() -> None:
    cache = SessionCache(default_ttl=60.0)
    cache.set("live_set:tracks", {"tracks": []}, tags={"live_set", "tracks"})
    cache.set("device:t0/d0", {"params": []}, tags={"devices", "path:t0"})
    cache.set("device:t1/d0", {"params": []}, tags={"devices", "path:t1"})

    tags = tags_for_tool_mutation("ppal-update-device", {"path": "t0/d0"})
    assert "devices" in tags
    assert "path:t0" in tags

    removed = cache.invalidate_tags(tags)
    assert removed == 2
    assert cache.get("live_set:tracks") is not None
    assert cache.get("device:t0/d0") is None
