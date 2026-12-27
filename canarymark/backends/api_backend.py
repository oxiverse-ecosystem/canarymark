"""OpenAI-compatible black-box API backend (OpenAI, vLLM, Ollama, OpenRouter...)."""

from __future__ import annotations

import os
from typing import Sequence

import requests


class APIBackend:
    """Minimal chat/completions client for auditing closed-source models."""

    def __init__(self, model: str, base_url: str | None = None,
                 api_key: str | None = None, temperature: float = 0.7,
                 max_tokens: int = 128, timeout: float = 60.0):
        self.model = model
        self.base_url = (base_url or os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")).rstrip("/")
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "")
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout = timeout

    def generate(self, prompts: Sequence[str], max_new_tokens: int | None = None,
                 temperature: float | None = None, n: int = 1,
                 top_p: float = 0.95) -> list[list[str]]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        out: list[list[str]] = []
        for prompt in prompts:
            body = {
                "model": self.model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": self.temperature if temperature is None else temperature,
                "max_tokens": self.max_tokens if max_new_tokens is None else max_new_tokens,
                "top_p": top_p,
                "n": n,
            }
            resp = requests.post(f"{self.base_url}/chat/completions", json=body,
                                 headers=headers, timeout=self.timeout)
            resp.raise_for_status()
            data = resp.json()
            out.append([choice["message"]["content"] or "" for choice in data["choices"]])
        return out
