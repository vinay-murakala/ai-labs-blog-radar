

import os
from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv(Path(__file__).resolve().parent / ".env")

DEFAULT_BASE_URL = os.getenv("LLM_BASE_URL") or "http://localhost:1234/v1"
_is_local = "localhost" in DEFAULT_BASE_URL or "127.0.0.1" in DEFAULT_BASE_URL
_fallback_model = "qwen/qwen3.5-9b" if _is_local else "openai/gpt-oss-20b"
DEFAULT_MODEL = os.getenv("LLM_MODEL") or _fallback_model
api_key = os.getenv("api_key") or os.getenv("LLM_API_KEY") or "lm-studio"

client = OpenAI(
    base_url=DEFAULT_BASE_URL,
    api_key=api_key,
    timeout=120.0 if _is_local else 60.0,
    max_retries=0 if _is_local else 2,
)


def llm_call(system_prompt: str, user_prompt: str, model: str = DEFAULT_MODEL) -> str:
    """Send a chat completion request to the configured OpenAI-compatible endpoint."""
    kwargs: dict = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": 0,
        "max_tokens": 4096,
    }
    if "gpt-oss" in model:
        kwargs["reasoning_effort"] = "low"

    completion = client.chat.completions.create(**kwargs)
    return completion.choices[0].message.content or ""

