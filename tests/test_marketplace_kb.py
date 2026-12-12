from marketplace_kb import HandoffRequest, prepare_handoff


class FakeClient:
    def embed(self, text):
        assert "ship" in text
        return [0.1, 0.2]

    def query(self, collection, embedding, top_k):
        return {"matches": [{"metadata": {"text": "Replacement assets ship after seller confirmation."}}]}

    def rerank(self, query, candidates, top_k):
        return {"results": [{"text": candidates[0], "score": 1.0}]}


def test_handoff_selects_shipping_note():
    result = prepare_handoff(FakeClient(), HandoffRequest("Buyer asks when the replacement seller asset will ship.", "ORD-1042"))
    assert result["order_id"] == "ORD-1042"
    assert result["source_count"] == 1
    assert "ship" in result["handoff_notes"][0]["text"]
