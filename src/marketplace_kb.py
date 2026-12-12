"""Marketplace knowledge-base workflow for seller, buyer, and order handoff notes."""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Iterable

class InfraiError(RuntimeError):
    def __init__(self, code: str, detail: Any, status: int):
        super().__init__(f"{code}: {detail}")
        self.code, self.detail, self.status = code, detail, status


class InfraiClient:
    def __init__(self, api_key: str | None = None, base_url: str = "https://api.infrai.cc"):
        from openai import OpenAI

        self.api_key = api_key or os.environ["INFRAI_API_KEY"]
        self.base_url = base_url.rstrip("/")
        self.embedding_client = OpenAI(api_key=self.api_key, base_url="https://api.infrai.cc/v1")

    def _post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        body = json.dumps(payload).encode("utf-8")
        for attempt in range(4):
            request = urllib.request.Request(
                self.base_url + path,
                data=body,
                method="POST",
                headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
            )
            try:
                with urllib.request.urlopen(request, timeout=30) as response:
                    status, raw, headers = response.status, response.read(), response.headers
            except urllib.error.HTTPError as exc:
                status, raw, headers = exc.code, exc.read(), exc.headers
            except urllib.error.URLError as exc:
                if attempt == 3:
                    raise RuntimeError(f"transport error: {exc}") from exc
                time.sleep(2**attempt)
                continue
            envelope = json.loads(raw.decode("utf-8"))
            if not envelope.get("ok"):
                error = envelope.get("error") or {"code": "REQUEST_FAILED"}
                raise InfraiError(error.get("code", "REQUEST_FAILED"), error, status)
            if status == 429:
                retry_after = headers.get("Retry-After")
                time.sleep(float(retry_after) if retry_after else 2**attempt)
                continue
            return envelope["data"]
        raise RuntimeError("request retry budget exhausted")

    def create_collection(self, collection: str, dimension: int) -> dict[str, Any]:
        return self._post("/v1/vector/collection/create", {"collection": collection, "dimension": dimension, "metric": "cosine", "metadata": {}})

    def upsert(self, collection: str, vectors: list[dict[str, Any]]) -> dict[str, Any]:
        return self._post("/v1/vector/upsert", {"collection": collection, "vectors": vectors})

    def query(self, collection: str, embedding: list[float], top_k: int = 5) -> dict[str, Any]:
        return self._post("/v1/vector/query", {"collection": collection, "embedding": embedding, "top_k": top_k, "filter": {}, "include_metadata": True})

    def rerank(self, query: str, candidates: list[str], top_k: int = 3) -> dict[str, Any]:
        return self._post("/v1/ai/rerank", {"query": query, "candidates": candidates, "top_k": top_k, "model": "auto", "vendor": "cohere"})

    def embed(self, text: str) -> list[float]:
        result = self.embedding_client.embeddings.create(input=text, model="text-embedding-3-small")
        return list(result.data[0].embedding)


@dataclass(frozen=True)
class HandoffRequest:
    buyer_update: str
    order_id: str


def prepare_handoff(client: InfraiClient, request: HandoffRequest, collection: str = "marketplace-kb") -> dict[str, Any]:
    embedding = client.embed(request.buyer_update)
    matches = client.query(collection, embedding, top_k=5)
    records = matches.get("matches", matches.get("results", []))
    texts = [item.get("metadata", {}).get("text", "") for item in records]
    ranked = client.rerank(request.buyer_update, texts, top_k=3) if texts else {"results": []}
    return {"order_id": request.order_id, "buyer_update": request.buyer_update, "handoff_notes": ranked.get("results", []), "source_count": len(texts)}


def sample_request() -> HandoffRequest:
    return HandoffRequest(order_id="ORD-1042", buyer_update="Buyer asks when the replacement seller asset will ship.")


if __name__ == "__main__":
    result = prepare_handoff(InfraiClient(), sample_request())
    print(json.dumps(result, indent=2))
