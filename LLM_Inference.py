

import os
from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv(Path(__file__).resolve().parent / ".env")

DEFAULT_BASE_URL = os.getenv("LLM_BASE_URL") or "http://localhost:1234/v1"
DEFAULT_MODEL = os.getenv("LLM_MODEL") or "qwen/qwen3.5-9b"
api_key = os.getenv("api_key") or os.getenv("LLM_API_KEY") or "lm-studio"

client = OpenAI(
    base_url=DEFAULT_BASE_URL,
    api_key=api_key,
    timeout=120.0,
    max_retries=0,
)


def llm_call(system_prompt: str, user_prompt: str, model: str = DEFAULT_MODEL) -> str:
    """Send a chat completion request to the configured OpenAI-compatible endpoint."""
    completion = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0,
        max_tokens=2048,
    )
    return completion.choices[0].message.content or ""

