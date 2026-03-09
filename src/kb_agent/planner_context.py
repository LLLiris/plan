from __future__ import annotations

from dataclasses import asdict
from typing import Any

from .dynamic_provider import MCPDynamicProvider
from .vector_store import ChromaStore


class PlannerContextBuilder:
    def __init__(
        self,
        store: ChromaStore,
        dynamic_provider: MCPDynamicProvider,
        schema_configs: list[dict[str, Any]],
        top_k: int = 5,
    ) -> None:
        self.store = store
        self.dynamic_provider = dynamic_provider
        self.schema_configs = schema_configs
        self.top_k = top_k

    def build(
        self,
        user_goal: str,
        platform: str,
        store_no: str | None = None,
        collections: list[str] | None = None,
    ) -> dict[str, Any]:
        target_collections = collections or [s.get("collection", "") for s in self.schema_configs]
        target_collections = [c for c in target_collections if c]

        static_evidence: list[dict[str, Any]] = []
        static_errors: list[dict[str, str]] = []
        for collection in target_collections:
            try:
                result = self.store.query(collection_name=collection, query_text=user_goal, top_k=self.top_k)
                docs = result.get("documents", [[]])[0]
                metas = result.get("metadatas", [[]])[0]
                dists = result.get("distances", [[]])[0]
            except Exception as exc:
                static_errors.append(
                    {
                        "collection": collection,
                        "error": str(exc),
                    }
                )
                continue

            for i, doc in enumerate(docs):
                static_evidence.append(
                    {
                        "source_type": "static",
                        "collection": collection,
                        "rank": i + 1,
                        "distance": dists[i] if i < len(dists) else None,
                        "metadata": metas[i] if i < len(metas) else {},
                        "content": doc,
                    }
                )

        summary_snapshot = self.dynamic_provider.fetch_market_snapshot(
            platform=platform,
            store_no=store_no,
        )

        trade_agg_snapshot = None
        trade_ranking_snapshot = None
        if store_no:
            trade_agg_snapshot = self.dynamic_provider.fetch_trade_stat_agg(store_no=store_no)
            trade_ranking_snapshot = self.dynamic_provider.fetch_trade_stat_ranking(store_no=store_no)

        return {
            "goal": user_goal,
            "platform": platform,
            "store_no": store_no,
            "static_evidence": static_evidence,
            "static_errors": static_errors,
            "dynamic_snapshot": {
                "summary": asdict(summary_snapshot),
                "trade_stat_agg": asdict(trade_agg_snapshot) if trade_agg_snapshot else None,
                "trade_stat_ranking": asdict(trade_ranking_snapshot) if trade_ranking_snapshot else None,
            },
            "constraints": {
                "grounded_only": True,
                "citation_required": True,
                "no_unverified_claims": True,
            },
        }
