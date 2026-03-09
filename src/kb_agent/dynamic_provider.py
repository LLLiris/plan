from __future__ import annotations

import json
import os
from dataclasses import dataclass
from datetime import datetime
from datetime import timezone
from typing import Any
from urllib import parse
from urllib import request


@dataclass
class DynamicFetchResult:
    ok: bool
    source: str
    requested_at: str
    data: dict[str, Any]
    error: str | None = None


class MCPDynamicProvider:
    def __init__(self, cfg: dict[str, Any]) -> None:
        dynamic_cfg = cfg.get("dynamic_data", {})
        self.enabled = bool(dynamic_cfg.get("enabled", False))
        self.base_url = str(dynamic_cfg.get("base_url", "")).strip().rstrip("/")
        self.timeout_seconds = int(dynamic_cfg.get("timeout_seconds", 8))
        self.endpoints = dynamic_cfg.get("endpoints", {})
        self.headers_cfg = dynamic_cfg.get("headers", {})
        self.endpoint_query_keys = dynamic_cfg.get("endpoint_query_keys", {})

    def _resolve_headers(self) -> dict[str, str]:
        headers: dict[str, str] = {}
        for key, value in self.headers_cfg.items():
            raw = str(value)
            if raw.startswith("${") and raw.endswith("}"):
                env_name = raw[2:-1].strip()
                raw = os.getenv(env_name, "")
            if raw:
                headers[str(key)] = raw
        return headers

    def _pick_params(self, endpoint_key: str, raw_params: dict[str, Any]) -> dict[str, str]:
        allowed_keys = self.endpoint_query_keys.get(endpoint_key, [])
        return {
            str(k): str(v)
            for k, v in raw_params.items()
            if k in allowed_keys and str(v).strip()
        }

    def _fetch_endpoint(self, endpoint_key: str, params: dict[str, str] | None = None) -> DynamicFetchResult:
        now = datetime.now(timezone.utc).isoformat()
        if not self.enabled:
            return DynamicFetchResult(
                ok=False,
                source=f"mcp.{endpoint_key}",
                requested_at=now,
                data={},
                error="dynamic_data.disabled",
            )

        endpoint = str(self.endpoints.get(endpoint_key, "")).strip()
        if not self.base_url or not endpoint:
            return DynamicFetchResult(
                ok=False,
                source=f"mcp.{endpoint_key}",
                requested_at=now,
                data={},
                error="dynamic_data.config_missing",
            )

        qs = parse.urlencode(params or {})
        url = f"{self.base_url}{endpoint}"
        if qs:
            url = f"{url}?{qs}"

        req = request.Request(url=url, method="GET", headers=self._resolve_headers())

        try:
            with request.urlopen(req, timeout=self.timeout_seconds) as resp:
                raw = resp.read().decode("utf-8")
                payload = json.loads(raw) if raw else {}
                if not isinstance(payload, dict):
                    payload = {"value": payload}
                return DynamicFetchResult(
                    ok=True,
                    source=url,
                    requested_at=now,
                    data=payload,
                )
        except Exception as exc:
            return DynamicFetchResult(
                ok=False,
                source=url,
                requested_at=now,
                data={},
                error=str(exc),
            )

    def fetch_market_snapshot(self, platform: str, store_no: str | None = None) -> DynamicFetchResult:
        raw_params = {
            "platform": platform,
            "store_no": store_no or "",
        }
        params = self._pick_params("market_snapshot", raw_params)
        return self._fetch_endpoint("market_snapshot", params=params)

    def fetch_trade_stat_agg(self, store_no: str, stat_type: str = "24hour") -> DynamicFetchResult:
        raw_params = {
            "storeNo": store_no,
            "statType": stat_type,
        }
        params = self._pick_params("trade_stat_agg", raw_params)
        return self._fetch_endpoint("trade_stat_agg", params=params)

    def fetch_trade_stat_ranking(
        self,
        store_no: str,
        stat_type: str = "24hour",
        page_num: int = 1,
        page_size: int = 10,
        sort_field: str = "tradeVolume",
        sort_order: str = "desc",
    ) -> DynamicFetchResult:
        raw_params = {
            "pageNum": page_num,
            "pageSize": page_size,
            "storeNo": store_no,
            "statType": stat_type,
            "sortField": sort_field,
            "sortOrder": sort_order,
        }
        params = self._pick_params("trade_stat_ranking", raw_params)
        return self._fetch_endpoint("trade_stat_ranking", params=params)
