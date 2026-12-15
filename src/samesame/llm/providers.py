"""LLM providers behind one small Protocol, so the judge doesn't care which model runs.

- anthropic : Claude through the Anthropic SDK      (ANTHROPIC_API_KEY)
- openai    : OpenAI-compatible chat API           (OPENAI_API_KEY, optional OPENAI_BASE_URL)
- ollama    : a local model at http://localhost:11434 (no key; data never leaves the machine)

Pick the model with --model or the FM_LLM_MODEL environment variable.
The 'simulated' judge (judge.py) needs no provider at all.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Protocol


@dataclass
class LLMResponse:
    text: str
    input_tokens: int
    output_tokens: int
    model: str


class LLMProvider(Protocol):
    name: str
    model: str

    async def complete(self, system: str, prompt: str) -> LLMResponse: ...


class AnthropicProvider:
    name = "anthropic"

    def __init__(self, model: str | None = None, max_tokens: int = 400) -> None:
        from anthropic import AsyncAnthropic   # pip install -e ".[llm]"

        self.model = model or os.environ.get("FM_LLM_MODEL", "claude-haiku-5-5")
        self.max_tokens = max_tokens
        self.client = AsyncAnthropic()

    async def complete(self, system: str, prompt: str) -> LLMResponse:
        msg = await self.client.messages.create(
            model=self.model, max_tokens=self.max_tokens, system=system, temperature=0,
            messages=[{"role": "user", "content": prompt}],
        )
        text = "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")
        return LLMResponse(text, msg.usage.input_tokens, msg.usage.output_tokens, self.model)


class OpenAIProvider:
    name = "openai"

    def __init__(self, model: str | None = None) -> None:
        from openai import AsyncOpenAI

        self.model = model or os.environ.get("FM_LLM_MODEL") or "gpt-4o-mini"
        self.client = AsyncOpenAI(base_url=os.environ.get("OPENAI_BASE_URL"))

    async def complete(self, system: str, prompt: str) -> LLMResponse:
        r = await self.client.chat.completions.create(
            model=self.model, temperature=0, response_format={"type": "json_object"},
            messages=[{"role": "system", "content": system}, {"role": "user", "content": prompt}],
        )
        u = r.usage
        return LLMResponse(r.choices[0].message.content or "", u.prompt_tokens if u else 0,
                           u.completion_tokens if u else 0, self.model)


class OllamaProvider:
    name = "ollama"

    def __init__(self, model: str | None = None, host: str | None = None) -> None:
        self.model = model or os.environ.get("FM_LLM_MODEL", "llama3.1")
        self.host = host or os.environ.get("OLLAMA_HOST", "http://localhost:11434")

    async def complete(self, system: str, prompt: str) -> LLMResponse:
        import httpx

        async with httpx.AsyncClient(timeout=120) as client:
            r = await client.post(f"{self.host}/api/chat", json={
                "model": self.model, "stream": False, "format": "json",
                "options": {"temperature": 0},
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
            })
            r.raise_for_status()
            data = r.json()
        return LLMResponse(data["message"]["content"], data.get("prompt_eval_count", 0),
                           data.get("eval_count", 0), self.model)


def make_provider(name: str, model: str | None = None) -> LLMProvider:
    match name:
        case "anthropic":
            return AnthropicProvider(model)
        case "openai":
            return OpenAIProvider(model)
        case "ollama":
            return OllamaProvider(model)
    raise ValueError(f"unknown provider {name!r}: use anthropic, openai, ollama or simulated")
