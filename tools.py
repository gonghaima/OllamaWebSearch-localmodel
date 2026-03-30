"""
Tool implementations for the Ollama Web Search Agent.

Tools:
  - web_search   : DuckDuckGo HTML search (no API key needed)
  - fetch_page   : Download and clean a webpage's text
  - extract_links: Pull all <a href> links from a page
"""

import logging
import re
import time
from urllib.parse import urljoin, urlparse

import requests
from bs4 import BeautifulSoup

log = logging.getLogger(__name__)

# ── Shared HTTP session (connection pooling + shared headers) ─────────────────
SESSION = requests.Session()
SESSION.headers.update({
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0 Safari/537.36"
    ),
    "Accept-Language": "en-US,en;q=0.9",
})

TIMEOUT = 10  # seconds


# ── Helpers ───────────────────────────────────────────────────────────────────
def _clean_text(soup: BeautifulSoup) -> str:
    """Remove scripts/styles and return clean readable text."""
    for tag in soup(["script", "style", "noscript", "header",
                     "footer", "nav", "aside", "form", "iframe"]):
        tag.decompose()
    text = soup.get_text(separator="\n")
    # Collapse blank lines
    lines = [l.strip() for l in text.splitlines()]
    lines = [l for l in lines if l]
    return "\n".join(lines)


def _safe_get(url: str, **kwargs) -> requests.Response | None:
    """GET with error handling; returns None on failure."""
    try:
        r = SESSION.get(url, timeout=TIMEOUT, **kwargs)
        r.raise_for_status()
        return r
    except requests.exceptions.Timeout:
        log.warning("Timeout fetching %s", url)
        return None
    except requests.exceptions.TooManyRedirects:
        log.warning("Too many redirects: %s", url)
        return None
    except requests.exceptions.HTTPError as e:
        log.warning("HTTP %s for %s", e.response.status_code, url)
        return None
    except requests.exceptions.RequestException as e:
        log.warning("Request error for %s: %s", url, e)
        return None


# ── Tool: web_search ──────────────────────────────────────────────────────────
def web_search(query: str, max_results: int = 5) -> str:
    """
    Search DuckDuckGo (no API key required) and return formatted results.

    Returns a text block like:
        [1] Title
            URL: https://...
            Snippet: ...

        [2] ...
    """
    max_results = min(max(1, max_results), 10)
    log.debug("web_search: query=%r max_results=%d", query, max_results)

    url = "https://html.duckduckgo.com/html/"
    params = {"q": query, "kl": "us-en"}

    resp = _safe_get(url, params=params)
    if resp is None:
        return "[web_search ERROR] Could not reach DuckDuckGo."

    soup = BeautifulSoup(resp.text, "html.parser")
    results = []

    for i, result in enumerate(soup.select(".result"), start=1):
        if i > max_results:
            break

        title_el   = result.select_one(".result__title")
        url_el     = result.select_one(".result__url")
        snippet_el = result.select_one(".result__snippet")

        title   = title_el.get_text(strip=True)   if title_el   else "No title"
        href    = url_el.get_text(strip=True)      if url_el     else ""
        snippet = snippet_el.get_text(strip=True)  if snippet_el else "No snippet"

        # DuckDuckGo sometimes gives a relative-looking URL; normalise
        if href and not href.startswith("http"):
            href = "https://" + href

        results.append(f"[{i}] {title}\n    URL: {href}\n    Snippet: {snippet}")

    if not results:
        return f"[web_search] No results found for: {query!r}"

    return "\n\n".join(results)


# ── Tool: fetch_page ──────────────────────────────────────────────────────────
def fetch_page(url: str, max_chars: int = 4000) -> str:
    """
    Fetch a URL and return its cleaned text content.
    Strips nav/footer/ads and collapses whitespace.
    Truncates to max_chars to stay within the model's context.
    """
    max_chars = max(500, min(max_chars, 12000))
    log.debug("fetch_page: url=%r max_chars=%d", url, max_chars)

    if not url.startswith("http"):
        return f"[fetch_page ERROR] Invalid URL (must start with http/https): {url!r}"

    resp = _safe_get(url)
    if resp is None:
        return f"[fetch_page ERROR] Failed to fetch: {url}"

    content_type = resp.headers.get("Content-Type", "")
    if "text/html" not in content_type and "text/plain" not in content_type:
        return f"[fetch_page] Skipped non-HTML page ({content_type}): {url}"

    soup = BeautifulSoup(resp.text, "html.parser")
    text = _clean_text(soup)

    if not text.strip():
        return f"[fetch_page] Page returned empty content: {url}"

    if len(text) > max_chars:
        text = text[:max_chars] + f"\n\n[... truncated at {max_chars} chars ...]"

    return f"=== Content from {url} ===\n\n{text}"


# ── Tool: extract_links ───────────────────────────────────────────────────────
def extract_links(url: str, max_links: int = 20) -> str:
    """
    Extract all <a href> links from a page.
    Resolves relative URLs against the base URL.
    Returns a numbered list: [1] https://... — Link text
    """
    max_links = max(1, min(max_links, 50))
    log.debug("extract_links: url=%r max_links=%d", url, max_links)

    if not url.startswith("http"):
        return f"[extract_links ERROR] Invalid URL: {url!r}"

    resp = _safe_get(url)
    if resp is None:
        return f"[extract_links ERROR] Failed to fetch: {url}"

    soup  = BeautifulSoup(resp.text, "html.parser")
    base  = f"{urlparse(url).scheme}://{urlparse(url).netloc}"
    seen  = set()
    links = []

    for a in soup.find_all("a", href=True):
        href = a["href"].strip()
        text = a.get_text(strip=True) or "(no text)"

        # Skip anchors, javascript, mailto
        if href.startswith(("#", "javascript:", "mailto:", "tel:")):
            continue

        full = urljoin(base, href)

        if full in seen:
            continue
        seen.add(full)

        links.append(f"[{len(links)+1}] {full}  — {text[:80]}")
        if len(links) >= max_links:
            break

    if not links:
        return f"[extract_links] No links found on: {url}"

    return f"=== Links from {url} ===\n\n" + "\n".join(links)
