

from __future__ import annotations

import json
import os
import re
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Callable
from urllib.parse import urlparse

from dotenv import load_dotenv
from tavily import TavilyClient

from LLM_Inference import get_config_value, llm_call

load_dotenv(Path(__file__).resolve().parent / ".env")

MAX_CHARS_PER_SOURCE = 3500
MAX_CHARS_PER_LLM_BATCH = 4500
MAX_SOURCES_PER_LLM_BATCH = 2

BLOG_SOURCES = {
    "OpenAI": "https://openai.com/blog",
    "Anthropic News": "https://www.anthropic.com/news",
    "Anthropic Engineering": "https://www.anthropic.com/engineering",
    "Anthropic Research": "https://www.anthropic.com/research",
    "Google DeepMind": "https://deepmind.google/blog",
    "Meta AI": "https://ai.meta.com/blog",
    "Mistral AI": "https://mistral.ai/news",
    "NVIDIA": "https://blogs.nvidia.com",
    "NVIDIA Technical": "https://developer.nvidia.com/blog",
    "Hugging Face": "https://huggingface.co/blog",
    "Together AI": "https://www.together.ai/blog",
    "Cohere": "https://cohere.com/blog",
    "Apple ML": "https://machinelearning.apple.com",
    "Allen AI": "https://allenai.org/blog",
    "Uber Engineering": "https://www.uber.com/en-US/blog/engineering",
}

SYSTEM_PROMPT = """You are a blog post extractor. Today is {today}.

I'll give you raw content extracted from AI company blog listing pages. 
Parse out individual blog posts and return them as a JSON array.

For each post, extract:
- "title": the blog post title
- "url": full URL to the blog post (construct from relative paths if needed)
- "published_date": the exact date or relative time shown (e.g. "Dec 06, 2026", "5 hours ago"), or "Unknown" if not visible
- "source": the company name

Rules:
- Only include posts published in the LAST {days} DAY(S) (on or after {cutoff_date}, up to {today})
- Exclude any post whose visible date is older than {cutoff_date}
- Skip posts with no clear title or URL
- Skip navigation links, footer links, category pages
- If a URL is relative (like /news/some-post), prepend the site's base URL
- Remove trailing metadata from titles (like "| OpenAI", "- Anthropic", etc.)

Return ONLY the JSON array. No other text."""


def _get_tavily_client() -> TavilyClient:
    api_key = get_config_value("TAVILY_API_KEY")
    if not api_key:
        raise RuntimeError("TAVILY_API_KEY is not set in .env, environment, or Streamlit secrets.")
    return TavilyClient(api_key=api_key)


def _batch_content(
    items: list[dict],
    max_chars: int = MAX_CHARS_PER_LLM_BATCH,
    max_items: int = MAX_SOURCES_PER_LLM_BATCH,
) -> list[list[dict]]:
    """Group extracted page contents into context-safe batches for local LLMs."""
    batches: list[list[dict]] = []
    current: list[dict] = []
    current_chars = 0

    for item in items:
        item_len = len(item["content"])
        if current and (len(current) >= max_items or current_chars + item_len > max_chars):
            batches.append(current)
            current = []
            current_chars = 0
        current.append(item)
        current_chars += item_len

    if current:
        batches.append(current)
    return batches


def _salvage_json_objects(text: str) -> list[dict]:
    """Recover complete JSON objects from a truncated JSON array response."""
    decoder = json.JSONDecoder()
    items: list[dict] = []
    idx = text.find("[")
    if idx == -1:
        idx = 0
    while idx < len(text):
        brace = text.find("{", idx)
        if brace == -1:
            break
        try:
            obj, end = decoder.raw_decode(text, brace)
            if isinstance(obj, dict):
                items.append(obj)
            idx = end
        except json.JSONDecodeError:
            idx = brace + 1
    return items


def _parse_llm_json(raw: str) -> list[dict]:
    """Extract and validate a JSON list of blog dicts from LLM output."""
    clean = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
    if clean.startswith("```"):
        clean = clean.split("\n", 1)[1] if "\n" in clean else clean[3:]
        clean = clean.rsplit("```", 1)[0].strip()

    parsed: object
    try:
        parsed = json.loads(clean)
    except json.JSONDecodeError:
        start = clean.find("[")
        end = clean.rfind("]")
        if start != -1 and end > start:
            try:
                parsed = json.loads(clean[start : end + 1])
            except json.JSONDecodeError:
                parsed = _salvage_json_objects(clean)
        else:
            parsed = _salvage_json_objects(clean)
        if not parsed:
            raise

    if not isinstance(parsed, list):
        return []

    valid: list[dict] = []
    for entry in parsed:
        if not isinstance(entry, dict):
            continue
        title = str(entry.get("title") or "").strip()
        url = str(entry.get("url") or "").strip()
        if not title or not url:
            continue
        valid.append({
            "title": title,
            "url": url,
            "published_date": str(entry.get("published_date") or "Unknown").strip() or "Unknown",
            "source": str(entry.get("source") or "Unknown").strip() or "Unknown",
        })
    return valid


_DATE_FORMATS = (
    "%b %d, %Y",
    "%B %d, %Y",
    "%b %d %Y",
    "%B %d %Y",
    "%Y-%m-%d",
    "%Y/%m/%d",
    "%d %b %Y",
    "%d %B %Y",
    "%m/%d/%Y",
)


def _is_within_days(published_date: str, now: datetime, days: int = 1) -> bool | None:
    """Return True if within the last `days` window, False if older, or None if undated."""
    raw = (published_date or "").strip()
    lower = raw.lower()
    if not lower or lower in {"unknown", "recent", "n/a", "none", "tbd"}:
        return None

    if lower in {"just now", "today", "moments ago", "yesterday"}:
        return True

    if re.search(r"\b\d+\s*(?:s|sec|secs|second|seconds|m|min|mins|minute|minutes)\s+ago\b", lower):
        return True
    if m := re.search(r"\b(\d+)\s*(?:h|hr|hrs|hour|hours)\s+ago\b", lower):
        return int(m.group(1)) <= days * 24
    if m := re.search(r"\b(\d+)\s*(?:d|day|days)\s+ago\b", lower):
        return int(m.group(1)) <= days
    if m := re.search(r"\b(\d+)\s*(?:w|wk|wks|week|weeks)\s+ago\b", lower):
        return int(m.group(1)) * 7 <= days
    if m := re.search(r"\b(\d+)\s*(?:mo|mon|month|months)\s+ago\b", lower):
        return int(m.group(1)) * 30 <= days
    if re.search(r"\b\d+\s*(?:y|yr|yrs|year|years)\s+ago\b", lower):
        return False

    cleaned = re.sub(r"(\d+)(st|nd|rd|th)\b", r"\1", raw, flags=re.IGNORECASE).strip()
    cleaned = re.sub(r"\s+", " ", cleaned)
    cutoff_date = now.date() - timedelta(days=days)
    max_date = now.date() + timedelta(days=1)

    if iso_match := re.search(r"\b(\d{4}-\d{2}-\d{2})\b", cleaned):
        parsed_date = datetime.strptime(iso_match.group(1), "%Y-%m-%d").date()
        return cutoff_date <= parsed_date <= max_date

    for fmt in _DATE_FORMATS:
        try:
            parsed_date = datetime.strptime(cleaned, fmt).date()
            return cutoff_date <= parsed_date <= max_date
        except ValueError:
            continue

    return None


def _parse_retry_delay(err_msg: str, default: float = 12.0) -> float:
    match = re.search(r"try again in\s+(\d+(?:\.\d+)?)s", err_msg, re.IGNORECASE)
    if match:
        return min(max(float(match.group(1)) + 1.0, 2.0), 60.0)
    return default


def fetch_blogs(
    extra_sources: dict[str, str] | None = None,
    selected_sources: dict[str, str] | None = None,
    on_progress: Callable[[str, float], None] | None = None,
    include_undated: bool = False,
    days: int = 1,
) -> list[dict]:
    """Extract blog posts published within the last `days` day(s) from company blog pages."""
    days = max(int(days), 1)
    today = datetime.now()
    cutoff = today - timedelta(days=days)

    sources = dict(BLOG_SOURCES if selected_sources is None else selected_sources)
    if extra_sources:
        sources.update(extra_sources)

    if not sources:
        return []

    tavily_client = _get_tavily_client()
    urls = list(sources.values())

    if on_progress:
        on_progress(f"Scraping {len(urls)} blog page(s) via Tavily...", 0.05)

    # Tavily extract supports up to 20 URLs per call
    all_content = []
    for i in range(0, len(urls), 20):
        batch = urls[i:i + 20]
        try:
            result = tavily_client.extract(urls=batch)
            for r in result.get("results", []):
                source_name = _url_to_source(r.get("url", ""), sources)
                raw = r.get("raw_content", "")
                cleaned = _strip_boilerplate(raw)
                all_content.append({
                    "source": source_name,
                    "url": r.get("url", ""),
                    "content": cleaned[:MAX_CHARS_PER_SOURCE],
                })
            failed = result.get("failed_results", [])
            if failed:
                print(f"[extract] Failed URLs: {[f.get('url','') for f in failed]}")
        except Exception as e:
            print(f"[extract] Error: {e}")

    print(f"[extract] Got content from {len(all_content)}/{len(urls)} blog pages")

    if not all_content:
        return []

    formatted_prompt = SYSTEM_PROMPT.format(
        today=today.strftime("%Y-%m-%d"),
        days=days,
        cutoff_date=cutoff.strftime("%Y-%m-%d"),
    )

    blogs: list[dict] = []
    seen_urls: set[str] = set()
    batches = _batch_content(all_content)
    last_error: Exception | None = None
    succeeded_batches = 0

    for idx, batch in enumerate(batches, start=1):
        batch_names = ", ".join(item["source"] for item in batch)
        progress_val = 0.15 + 0.85 * ((idx - 1) / len(batches))
        if on_progress:
            on_progress(
                f"Extracting posts with LLM: batch {idx}/{len(batches)} ({batch_names})...",
                progress_val,
            )

        extract_text = ""
        for item in batch:
            extract_text += f"\n--- SOURCE: {item['source']} (from {item['url']}) ---\n"
            extract_text += item["content"]
            extract_text += "\n"

        for attempt in range(3):
            try:
                llm_response = llm_call(
                    system_prompt=formatted_prompt,
                    user_prompt=f"Blog page contents:\n{extract_text}",
                )
                batch_blogs = _parse_llm_json(llm_response)
                succeeded_batches += 1
                for post in batch_blogs:
                    within_window = _is_within_days(post["published_date"], today, days=days)
                    if within_window is False or (within_window is None and not include_undated):
                        continue
                    if post["url"] not in seen_urls:
                        seen_urls.add(post["url"])
                        blogs.append(post)
                break
            except Exception as e:
                err_str = str(e)
                if attempt < 2 and ("429" in err_str or "rate_limit" in err_str.lower()):
                    wait_s = _parse_retry_delay(err_str)
                    if on_progress:
                        on_progress(
                            f"Rate limited on batch {idx}/{len(batches)} — waiting {wait_s:.0f}s...",
                            progress_val,
                        )
                    print(f"[llm] Batch {idx}/{len(batches)} rate limited, sleeping {wait_s:.1f}s")
                    time.sleep(wait_s)
                    continue
                last_error = e
                print(f"[llm] Batch {idx}/{len(batches)} error: {e}")
                break

    if on_progress:
        on_progress(f"Done: extracted {len(blogs)} post(s).", 1.0)

    if succeeded_batches == 0 and last_error is not None:
        raise RuntimeError(f"LLM extraction failed for all batches: {last_error}") from last_error

    print(f"[llm] Extracted {len(blogs)} blog posts across {succeeded_batches}/{len(batches)} batches")
    return blogs


def _strip_boilerplate(raw: str) -> str:
    """Strip nav headers, footers, image refs, and markdown noise to maximize blog post data."""
    lines = raw.split("\n")

    kept = []
    for line in lines:
        if line.startswith("*   [") and "](" in line:
            continue
        if re.match(r"^\s*\*\s*$", line):
            continue
        if line.startswith("!["):
            continue
        if "Skip to" in line:
            continue
        if line.startswith("*   *"):
            continue
        kept.append(line)

    text = "\n".join(kept)
    text = re.sub(r"\[!\[[^\]]*\]\([^)]*\)\s*", "[", text)
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)\s*", "", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _normalize_url(url: str) -> str:
    parsed = urlparse(url.strip())
    netloc = parsed.netloc.lower().removeprefix("www.")
    path = parsed.path.rstrip("/")
    return f"{netloc}{path}"


def _url_to_source(url: str, sources: dict[str, str]) -> str:
    norm_url = _normalize_url(url)
    best_match = ("Unknown", 0)
    for name, base_url in sources.items():
        norm_base = _normalize_url(base_url)
        if norm_base and norm_base in norm_url and len(norm_base) > best_match[1]:
            best_match = (name, len(norm_base))
    return best_match[0]
