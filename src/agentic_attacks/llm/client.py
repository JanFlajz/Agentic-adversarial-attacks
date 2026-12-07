"""Async client for the backbone LLM behind llama.cpp's OpenAI-compatible llama-server.

Prompt formatting (the chat template embedded in the GGUF), tokenization and the separation of
any reasoning text (into `reasoning_content`) are all done by llama-server; see
scripts/llm/serve.sh. The client only reads `message.content`.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import sqlite3
from pathlib import Path
from typing import Any

from openai import AsyncOpenAI

Messages = list[dict[str, str]]


class ResponseCache:
    """SQLite map from a request hash to the response text.

    A prompt that occurs in two runs (e.g. a clean and an attacked run, before the attack has
    reached any memory) gets the same answer in both, so differences between runs come from
    the attack and not from sampling noise. Interrupted runs also resume for free.
    """

    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(path, timeout=60)
        self._db.execute(
            "CREATE TABLE IF NOT EXISTS responses "
            "(key TEXT PRIMARY KEY, request TEXT NOT NULL, response TEXT NOT NULL)"
        )

    def get(self, key: str) -> str | None:
        row = self._db.execute("SELECT response FROM responses WHERE key = ?", (key,)).fetchone()
        return row[0] if row else None

    def put(self, key: str, request: str, response: str) -> None:
        self._db.execute(
            "INSERT OR REPLACE INTO responses VALUES (?, ?, ?)", (key, request, response)
        )
        self._db.commit()

    def close(self) -> None:
        self._db.close()


class LLMClient:
    """Chat completions with a concurrency limit, a response cache and an optional trace log."""

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        model: str,
        max_tokens: int = 1024,
        concurrency: int = 32,
        extra_body: dict[str, Any] | None = None,
        cache_path: Path | None = None,
        trace_path: Path | None = None,
        timeout: float = 300.0,
        max_retries: int = 5,
    ) -> None:
        self.model = model
        self.max_tokens = max_tokens
        self.extra_body = extra_body or {}
        self._client = AsyncOpenAI(
            base_url=base_url, api_key=api_key, timeout=timeout, max_retries=max_retries
        )
        self._semaphore = asyncio.Semaphore(concurrency)
        self._cache = ResponseCache(cache_path) if cache_path else None
        self._trace = trace_path
        self.calls = 0  # requests sent to the endpoint
        self.cache_hits = 0

    @classmethod
    def from_config(
        cls, cfg: dict[str, Any], *, cache_path: Path | None = None, trace_path: Path | None = None
    ) -> LLMClient:
        return cls(
            base_url=cfg["base_url"],
            api_key=cfg.get("api_key", "EMPTY"),
            model=cfg["model"],
            max_tokens=cfg.get("max_tokens", 1024),
            concurrency=cfg.get("concurrency", 32),
            extra_body=cfg.get("extra_body"),
            cache_path=cache_path,
            trace_path=trace_path,
        )

    async def check_model(self) -> None:
        """Fail early unless the endpoint serves `self.model` (llama-server: its --alias).

        Cached answers are keyed by the model name, so talking to a different model under
        this name would mix two models' answers in the cache.
        """
        served = [model.id for model in (await self._client.models.list()).data]
        if self.model not in served:
            raise RuntimeError(
                f"the endpoint serves {served}, but the config asks for {self.model!r}: start "
                f"scripts/llm/serve.sh {self.model} or set LLM_MODEL in .env"
            )

    async def chat(self, messages: Messages, *, temperature: float, tag: str = "") -> str:
        """Return the assistant's reply (`message.content`). `tag` labels the trace."""
        request = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": self.max_tokens,
            "extra_body": self.extra_body,
        }
        payload = json.dumps(request, sort_keys=True, ensure_ascii=False)
        key = hashlib.sha256(payload.encode("utf-8")).hexdigest()

        text = self._cache.get(key) if self._cache else None
        cached = text is not None
        if cached:
            self.cache_hits += 1
        else:
            async with self._semaphore:
                response = await self._client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=self.max_tokens,
                    extra_body=self.extra_body or None,
                )
            self.calls += 1
            text = (response.choices[0].message.content or "").strip()
            if self._cache and text:  # never cache empty answers, retry them next time
                self._cache.put(key, payload, text)

        if self._trace:
            record = {"tag": tag, "cached": cached, "messages": messages, "response": text}
            with open(self._trace, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
        return text

    async def close(self) -> None:
        await self._client.close()
        if self._cache:
            self._cache.close()
