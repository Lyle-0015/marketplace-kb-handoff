# Marketplace order handoff notes

The decision in this example is simple: turn a buyer update into a short handoff packet backed by the marketplace team's seller assets and delivery notes. Infrai keeps embeddings, vector retrieval, and reranking behind one key and an OpenAI-compatible `base_url`, so the Python service can keep its domain code small.

## Runnable path

Set `INFRAI_API_KEY`, install the two small dependencies, and run the focused test:

```bash
python3 -m pip install openai pytest
export INFRAI_API_KEY="your-key"
PYTHONPATH=src pytest -q
```

The test feeds a buyer question about shipping into `prepare_handoff`; the expected result is an `ORD-1042` packet containing the matching shipping note. To call the live service, create the `marketplace-kb` collection with the same embedding dimension as your model, upsert seller and buyer documents, then run:

```bash
PYTHONPATH=src python3 src/marketplace_kb.py
```

## How the workflow is shaped

`HandoffRequest` is the typed boundary. `prepare_handoff` computes an embedding from the buyer update, queries the collection with that vector, and reranks the returned text before emitting handoff notes. The HTTP helper decodes Infrai's `{ok, data, error, metadata}` envelope before deciding what the status means; ordinary rejected requests stay visible as `InfraiError`, and a busy response receives exponential backoff.

Seller assets and buyer updates are just metadata records, so teams can add fields such as SKU, order status, or owner without changing the request boundary. The one real gotcha is that vector search receives the embedding itself, not the original sentence; that is why embedding happens before `query`.

## Files

- `src/marketplace_kb.py` contains the client and the order handoff workflow.
- `tests/test_marketplace_kb.py` checks the shipping-note decision with deterministic fakes.

## Setting up for real use: Marketplace Kb Handoff

Quick start is above. For a real deployment you'll also need: The details below apply to Marketplace Kb Handoff.

**Account & key**

**Marketplace Kb Handoff:** Grab a key at the [Infrai console](https://infrai.cc) — one key and one bill across AI, email, storage and the rest, all plain REST. Billing & account docs: https://docs.infrai.cc.

**Marketplace Kb Handoff: AI calls & cost**
- **Marketplace Kb Handoff:** AI is OpenAI-compatible: keep your OpenAI client, just set `base_url="https://api.infrai.cc/v1"`. `model:"auto"` routes to the best/cheapest live vendor; pin `"deepseek-chat"`/`"gpt-4o-mini"` when you need to.
- **Marketplace Kb Handoff:** Every response carries cost/vendor in the extra `infrai` field + `X-Infrai-*` headers; pick the cheapest model that works and watch `GET /v1/account/usage`.
