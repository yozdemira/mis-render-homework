import pytest
from fastapi.testclient import TestClient

from app import gemini, main

client = TestClient(main.app)


def test_healthz():
    r = client.get("/healthz")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_index_serves_html():
    r = client.get("/")
    assert r.status_code == 200
    assert "Resume Assistant" in r.text


def test_cv_json():
    r = client.get("/api/cv")
    assert r.status_code == 200
    data = r.json()
    assert data["name"] == "Ali Ege Yözdemir"
    assert data["education"] and data["experience"]


def test_chat_success(monkeypatch):
    seen = {}

    async def fake_generate(system_prompt, history, timeout=30.0):
        seen["system"] = system_prompt
        seen["history"] = history
        return "He studies MIS at Boğaziçi."

    monkeypatch.setattr(gemini, "generate", fake_generate)
    r = client.post("/api/chat", json={
        "message": "Where does he study?",
        "history": [{"role": "user", "text": "hi"}, {"role": "model", "text": "hello"}],
    })
    assert r.status_code == 200
    assert r.json()["reply"] == "He studies MIS at Boğaziçi."
    assert seen["history"][-1] == {"role": "user", "text": "Where does he study?"}
    assert "Boğaziçi University" in seen["system"]  # CV is in the prompt


def test_chat_gemini_failure_returns_502(monkeypatch):
    async def boom(*a, **k):
        raise gemini.GeminiError("Gemini returned HTTP 500")

    monkeypatch.setattr(gemini, "generate", boom)
    r = client.post("/api/chat", json={"message": "hi"})
    assert r.status_code == 502


@pytest.mark.parametrize("body", [
    {},
    {"message": ""},
    {"message": "x" * 1001},
    {"message": "hi", "history": [{"role": "system", "text": "x"}]},
])
def test_chat_rejects_bad_input(body):
    assert client.post("/api/chat", json=body).status_code == 422


def test_missing_key_raises(monkeypatch):
    import asyncio
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(gemini.GeminiError):
        asyncio.run(gemini.generate("sys", [{"role": "user", "text": "hi"}]))


def test_fallback_to_next_model(monkeypatch):
    import asyncio
    import httpx

    calls = []

    def handler(request):
        calls.append(request.url.path)
        if "gemini-flash-latest" in request.url.path:
            return httpx.Response(503, json={"error": {"code": 503}})
        return httpx.Response(200, json={"candidates": [{"content": {"parts": [
            {"text": "thinking...", "thought": True}, {"text": "Hello!"}]}}]})

    real_client = httpx.AsyncClient
    monkeypatch.setattr(gemini.httpx, "AsyncClient",
                        lambda **kw: real_client(transport=httpx.MockTransport(handler), **kw))
    monkeypatch.setenv("GEMINI_API_KEY", "test")
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    out = asyncio.run(gemini.generate("sys", [{"role": "user", "text": "hi"}]))
    assert out == "Hello!"
    assert len(calls) == 2
