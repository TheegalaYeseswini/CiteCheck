"""Minimal client for a local llama.cpp server /completion endpoint."""
import json
from urllib.error import URLError
from urllib.request import Request, urlopen


class LlamaCppClient:
    def __init__(self, base_url: str = "http://127.0.0.1:18080", timeout: float = 300, api_key: str | None = None):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.api_key = api_key

    def complete(self, prompt: str, max_tokens: int = 256) -> tuple[str, dict]:
        request = Request(
            f"{self.base_url}/completion",
            data=json.dumps({
                "prompt": prompt,
                "n_predict": max_tokens,
                "temperature": 0.0,
                "seed": 2026,
                "cache_prompt": True,
                "stream": False,
            }).encode("utf-8"),
            headers={"Content-Type": "application/json", **({"Authorization": f"Bearer {self.api_key}"} if self.api_key else {})},
            method="POST",
        )
        try:
            with urlopen(request, timeout=self.timeout) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except URLError as exc:
            raise RuntimeError(f"could not reach local llama.cpp server at {self.base_url}: {exc}") from exc
        content = payload.get("content")
        if not isinstance(content, str):
            raise RuntimeError("llama.cpp response did not contain generated content")
        timings = payload.get("timings") if isinstance(payload.get("timings"), dict) else {}
        return content, timings
