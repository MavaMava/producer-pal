"""Async HTTP client for Producer Pal's local REST API (localhost:3350)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import httpx

from .cache import SessionCache, tags_for_tool_mutation
from .config import Settings


class ProducerPalError(RuntimeError):
    """Raised when Producer Pal returns an error or is unreachable."""


@dataclass
class ToolResponse:
    """Normalized response from POST /api/tools/<tool_name>."""

    result: Any
    warnings: list[str]
    appended: list[str]


class ProducerPalClient:
    """Thin, cache-aware async client for Producer Pal's REST API."""

    def __init__(
        self,
        settings: Settings | None = None,
        cache: SessionCache | None = None,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self.settings = settings or Settings.from_env()
        self.cache = cache or SessionCache(default_ttl=self.settings.cache_ttl_seconds)
        self._external_client = http_client is not None
        self._client = http_client or httpx.AsyncClient(
            base_url=self.settings.ppal_base_url,
            timeout=self.settings.request_timeout_seconds,
        )

    async def aclose(self) -> None:
        if not self._external_client:
            await self._client.aclose()

    def _headers(
        self,
        *,
        notation: str | None = None,
        small_model_mode: bool | None = None,
        live_api: bool | None = None,
    ) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        effective_notation = notation or self.settings.ppal_notation
        if effective_notation:
            headers["x-producer-pal-notation"] = effective_notation
        if small_model_mode is not None:
            headers["x-producer-pal-small-model-mode"] = (
                "true" if small_model_mode else "false"
            )
        if live_api is not None:
            headers["x-producer-pal-live-api"] = "true" if live_api else "false"
        return headers

    async def list_tools(self) -> list[dict[str, Any]]:
        """GET /api/tools — discover currently enabled Producer Pal tools."""
        cached = self.cache.get("ppal:tools")
        if cached is not None:
            return cached
        try:
            resp = await self._client.get("/api/tools", headers=self._headers())
        except httpx.HTTPError as exc:
            raise ProducerPalError(
                f"Cannot reach Producer Pal at {self.settings.ppal_base_url}. "
                "Ensure Ableton Live 12 is running with Producer_Pal.amxd loaded."
            ) from exc
        if resp.status_code >= 400:
            raise ProducerPalError(
                f"Producer Pal /api/tools failed ({resp.status_code}): {resp.text}"
            )
        tools = resp.json().get("tools", [])
        self.cache.set("ppal:tools", tools, ttl=120.0, tags={"tools"})
        return tools

    async def call_tool(
        self,
        tool_name: str,
        args: dict[str, Any] | None = None,
        *,
        timeout_ms: int | None = None,
        notation: str | None = None,
        live_api: bool | None = None,
        cache_key: str | None = None,
        cache_ttl: float | None = None,
        cache_tags: set[str] | None = None,
        bypass_cache: bool = False,
    ) -> ToolResponse:
        """Invoke a Producer Pal tool via REST API with optional caching."""
        payload = args or {}

        if cache_key and not bypass_cache:
            cached = self.cache.get(cache_key)
            if cached is not None:
                return cached

        params: dict[str, str] = {"format": "json"}
        if timeout_ms is not None:
            params["timeoutMs"] = str(max(1, min(55_000, timeout_ms)))

        try:
            resp = await self._client.post(
                f"/api/tools/{tool_name}",
                params=params,
                headers=self._headers(notation=notation, live_api=live_api),
                content=json.dumps(payload),
            )
        except httpx.HTTPError as exc:
            raise ProducerPalError(
                f"Cannot reach Producer Pal at {self.settings.ppal_base_url} "
                f"calling {tool_name}: {exc}"
            ) from exc

        if resp.status_code == 504:
            raise ProducerPalError(f"Producer Pal timed out calling {tool_name}: {resp.text}")
        if resp.status_code >= 400:
            raise ProducerPalError(
                f"Producer Pal error ({resp.status_code}) on {tool_name}: {resp.text}"
            )

        body = resp.json()
        if body.get("isError"):
            raise ProducerPalError(f"{tool_name} failed: {body.get('result')}")

        tool_resp = ToolResponse(
            result=body.get("result"),
            warnings=list(body.get("warnings") or []),
            appended=list(body.get("appended") or []),
        )

        # Invalidate affected cache entries if this tool mutated Live state.
        invalidation_tags = tags_for_tool_mutation(tool_name, payload)
        if invalidation_tags:
            self.cache.invalidate_tags(invalidation_tags)

        if cache_key:
            self.cache.set(
                cache_key,
                tool_resp,
                ttl=cache_ttl,
                tags=cache_tags,
            )

        return tool_resp

    async def read_live_set(
        self,
        include: list[str] | None = None,
        *,
        bypass_cache: bool = False,
    ) -> dict[str, Any]:
        inc = sorted(include or ["tracks", "scenes", "mixer"])
        key = f"live_set:{','.join(inc)}"
        resp = await self.call_tool(
            "ppal-read-live-set",
            {"include": inc},
            cache_key=key,
            cache_tags={"live_set", "tracks", "scenes"},
            bypass_cache=bypass_cache,
        )
        return resp.result if isinstance(resp.result, dict) else {"raw": resp.result}

    async def read_selection(self) -> dict[str, Any]:
        resp = await self.call_tool("ppal-select", {})
        return resp.result if isinstance(resp.result, dict) else {"raw": resp.result}

    async def read_track(
        self,
        path: str,
        include: list[str] | None = None,
        *,
        bypass_cache: bool = False,
    ) -> dict[str, Any]:
        inc = sorted(include or ["devices", "mixer", "session-clips", "arrangement-clips"])
        root = path.split("/")[0].split("[")[0]
        key = f"track:{path}:{','.join(inc)}"
        resp = await self.call_tool(
            "ppal-read-track",
            {"path": path, "include": inc},
            cache_key=key,
            cache_tags={"tracks", f"path:{root}"},
            bypass_cache=bypass_cache,
        )
        return resp.result if isinstance(resp.result, dict) else {"raw": resp.result}

    async def read_device(
        self,
        path: str,
        include: list[str] | None = None,
        *,
        param_search: str | None = None,
        bypass_cache: bool = False,
    ) -> dict[str, Any]:
        inc = sorted(include or ["param-values"])
        args: dict[str, Any] = {"path": path, "include": inc}
        if param_search:
            args["paramSearch"] = param_search
        root = path.split("/")[0]
        key = f"device:{path}:{','.join(inc)}:{param_search or ''}"
        resp = await self.call_tool(
            "ppal-read-device",
            args,
            cache_key=key,
            cache_ttl=60.0,
            cache_tags={"devices", f"path:{root}"},
            bypass_cache=bypass_cache,
        )
        return resp.result if isinstance(resp.result, dict) else {"raw": resp.result}

    async def read_clip(
        self,
        path: str | None = None,
        *,
        clip_id: str | None = None,
        include: list[str] | None = None,
    ) -> dict[str, Any]:
        args: dict[str, Any] = {"include": include or ["sample", "timing"]}
        if path:
            args["path"] = path
        if clip_id:
            args["id"] = clip_id
        resp = await self.call_tool("ppal-read-clip", args)
        return resp.result if isinstance(resp.result, dict) else {"raw": resp.result}
