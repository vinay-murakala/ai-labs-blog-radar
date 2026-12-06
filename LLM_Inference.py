

from __future__ import annotations

import os
from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI

ENV_PATH = Path(__file__).resolve().parent / ".env"


def get_config_value(key: str, default: str = "") -> str:
    """Read a config value from env vars (.env) or Streamlit Cloud secrets."""
    val = os.getenv(key)
    if val:
        return val
    try:
        import streamlit as st

        if key in st.secrets:
            return str(st.secrets[key])
    except Exception:
        pass
    return default


def _resolve_config() -> tuple[str, str, str]:
    load_dotenv(ENV_PATH, override=True)
    base_url = get_config_value("LLM_BASE_URL", "http://localhost:1234/v1")
    is_local = "localhost" in base_url or "127.0.0.1" in base_url
    fallback_model = "qwen/qwen3.5-9b" if is_local else "openai/gpt-oss-20b"
    model = get_config_value("LLM_MODEL", fallback_model)
    key = get_config_value("api_key") or get_config_value("LLM_API_KEY") or "lm-studio"
    return base_url, key, model


def _build_client(base_url: str, key: str) -> OpenAI:
    is_local = "localhost" in base_url or "127.0.0.1" in base_url
    return OpenAI(
        base_url=base_url,
        api_key=key,
        timeout=120.0 if is_local else 60.0,
        max_retries=0 if is_local else 2,
    )


DEFAULT_BASE_URL, api_key, DEFAULT_MODEL = _resolve_config()
client = _build_client(DEFAULT_BASE_URL, api_key)
_client_cfg = (DEFAULT_BASE_URL, api_key)


def _get_client() -> tuple[OpenAI, str]:
    global client, _client_cfg, DEFAULT_BASE_URL, api_key, DEFAULT_MODEL
    base_url, key, model = _resolve_config()
    if (base_url, key) != _client_cfg:
        client = _build_client(base_url, key)
        _client_cfg = (base_url, key)
    DEFAULT_BASE_URL, api_key, DEFAULT_MODEL = base_url, key, model
    return client, model


def llm_call(system_prompt: str, user_prompt: str, model: str | None = None) -> str:
    """Send a chat completion request to the configured OpenAI-compatible endpoint."""
    active_client, default_model = _get_client()
    chosen_model = model or default_model
    kwargs: dict = {
        "model": chosen_model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": 0,
        "max_tokens": 4096,
    }
    if "gpt-oss" in chosen_model:
        kwargs["reasoning_effort"] = "low"

    completion = active_client.chat.completions.create(**kwargs)
    return completion.choices[0].message.content or ""

