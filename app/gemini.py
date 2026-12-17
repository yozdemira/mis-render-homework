"""Minimal Google Gemini (AI Studio) client over REST.

The API key is read from the GEMINI_API_KEY environment variable and is only
ever sent in a request header -- never logged, never returned to the browser.

If a model is overloaded (503), rate-limited (429), retired (404) or times out,
the next model in the fallback chain is tried so the chatbot keeps answering.
"""
import os

import httpx

API_BASE = "https://generativelanguage.googleapis.com/v1beta"
DEFAULT_MODELS = ["gemini-flash-latest", "gemini-flash-lite-latest", "gemini-3.5-flash-lite"]
RETRYABLE = {404, 429, 500, 503, 504}


class GeminiError(Exception):
    """Raised when Gemini cannot produce an answer."""


def _models() -> list[str]:
    preferred = os.getenv("GEMINI_MODEL")
    chain = ([preferred] if preferred else []) + DEFAULT_MODELS
    return list(dict.fromkeys(chain))  # de-duplicate, keep order


def _extract_text(data: dict) -> str:
    try:
        parts = data["candidates"][0]["content"]["parts"]
    except (KeyError, IndexError, TypeError):
        return ""
    return "".join(p.get("text", "") for p in parts if not p.get("thought")).strip()


async def generate(system_prompt: str, history: list[dict], timeout: float = 20.0) -> str:
    """Send a chat history to Gemini and return the reply text.

    history items look like {"role": "user"|"model", "text": "..."}.
    """
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise GeminiError("GEMINI_API_KEY is not configured on the server.")

    payload = {
        "systemInstruction": {"parts": [{"text": system_prompt}]},
        "contents": [
            {"role": turn["role"], "parts": [{"text": turn["text"]}]} for turn in history
        ],
        "generationConfig": {"temperature": 0.4, "maxOutputTokens": 2048},
    }
    last_error = "no model tried"
    async with httpx.AsyncClient(timeout=timeout) as client:
        for model in _models():
            url = f"{API_BASE}/models/{model}:generateContent"
            try:
                resp = await client.post(url, json=payload, headers={"x-goog-api-key": api_key})
            except httpx.HTTPError as exc:
                last_error = f"{model}: {exc.__class__.__name__}"
                continue
            if resp.status_code == 200:
                text = _extract_text(resp.json())
                if text:
                    return text
                last_error = f"{model}: empty answer"
                continue
            last_error = f"{model}: HTTP {resp.status_code}"
            if resp.status_code not in RETRYABLE:
                break  # e.g. 400/403 -- bad key or request, other models won't help
    raise GeminiError(f"The AI service is busy right now, please try again. ({last_error})")
