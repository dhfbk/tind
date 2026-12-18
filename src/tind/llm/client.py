"""Chat client for an OpenAI-compatible endpoint (vLLM, Ollama), with on-disk caching."""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass, field
from datetime import datetime

from openai import OpenAI

from tind.llm.cache import ResponseCache, request_key

logger = logging.getLogger(__name__)

# Below this many characters per prompt token the server almost certainly cut the prompt to fit its
# context window (Italian text is ~3-5 characters per token). Ollama does this silently.
MAX_CHARS_PER_TOKEN = 6


class TruncatedPromptError(RuntimeError):
    """The server read fewer prompt tokens than the prompt contains: its context window is too small."""


@dataclass(frozen=True)
class GenerationParams:
    temperature: float
    top_p: float
    max_tokens: int
    seed: int | None
    response_format: str  # json_schema | json_object | none
    extra_body: dict = field(default_factory=dict)


@dataclass
class ChatResult:
    content: str
    finish_reason: str | None
    cached: bool


class LLMClient:
    def __init__(self, base_url: str, api_key: str, model: str, cache: ResponseCache,
                 timeout: float = 600, max_retries: int = 3):
        self.model = model
        self.base_url = base_url
        self.cache = cache
        self._client = OpenAI(base_url=base_url, api_key=api_key, timeout=timeout, max_retries=max_retries)

    def chat(self, messages: list[dict], params: GenerationParams, json_schema: dict | None = None) -> ChatResult:
        """One chat completion; served from the cache when the identical request was already answered.

        API errors are raised (after the client's own retries) and never cached.
        """
        request = {"model": self.model, "messages": messages, "params": asdict(params), "json_schema": json_schema}
        key = request_key(request)
        hit = self.cache.get(key)
        if hit is not None:
            return ChatResult(hit["content"], hit.get("finish_reason"), cached=True)

        kwargs: dict = {
            "model": self.model,
            "messages": messages,
            "temperature": params.temperature,
            "top_p": params.top_p,
            "max_tokens": params.max_tokens,
        }
        if params.seed is not None:
            kwargs["seed"] = params.seed
        if params.response_format == "json_schema" and json_schema is not None:
            kwargs["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "output", "schema": json_schema, "strict": True},
            }
        elif params.response_format == "json_object":
            kwargs["response_format"] = {"type": "json_object"}
        if params.extra_body:
            kwargs["extra_body"] = params.extra_body

        response = self._client.chat.completions.create(**kwargs)
        choice = response.choices[0]
        content = choice.message.content or ""
        usage = response.usage.model_dump() if response.usage else None
        prompt_chars = sum(len(m["content"]) for m in messages)
        prompt_tokens = (usage or {}).get("prompt_tokens") or 0
        if prompt_tokens and prompt_chars / prompt_tokens > MAX_CHARS_PER_TOKEN:
            # Not cached: once the server's context window is enlarged, the same request must be redone.
            raise TruncatedPromptError(
                f"the server read only {prompt_tokens} prompt tokens for {prompt_chars} characters: "
                "the prompt was probably truncated (enlarge the context window: num_ctx in Ollama, "
                "max_model_len in vLLM)")
        self.cache.put(key, {
            "request": request,
            "content": content,
            "finish_reason": choice.finish_reason,
            "usage": usage,
            "created": datetime.now().isoformat(timespec="seconds"),
        })
        return ChatResult(content, choice.finish_reason, cached=False)
