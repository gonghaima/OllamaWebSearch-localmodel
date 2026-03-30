"""
Ollama Web Search Agent
A tool-calling agent using mistral-nemo:12b with web search and page fetching capabilities.
"""

import json
import logging
from typing import Any

import ollama

from tools import web_search, fetch_page, extract_links
from config import MODEL, MAX_ITERATIONS, SYSTEM_PROMPT

# ── Logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


# ── Tool Registry ─────────────────────────────────────────────────────────────
TOOL_REGISTRY: dict[str, callable] = {
    "web_search":    web_search,
    "fetch_page":    fetch_page,
    "extract_links": extract_links,
}

TOOL_DEFINITIONS = [
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": (
                "Search the web using DuckDuckGo and return a list of relevant results "
                "(title, URL, snippet). Use this first to find URLs, then fetch_page to "
                "read the full content of a specific page."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The search query string, e.g. 'Python 3.13 new features'"
                    },
                    "max_results": {
                        "type": "integer",
                        "description": "Number of results to return (default 5, max 10)",
                        "default": 5
                    }
                },
                "required": ["query"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "fetch_page",
            "description": (
                "Fetch the full text content of a specific webpage URL. "
                "Use after web_search when you need to read the actual page content."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {
                        "type": "string",
                        "description": "Full URL of the page to fetch, e.g. 'https://example.com/article'"
                    },
                    "max_chars": {
                        "type": "integer",
                        "description": "Maximum characters to return (default 4000)",
                        "default": 4000
                    }
                },
                "required": ["url"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "extract_links",
            "description": (
                "Extract all hyperlinks from a webpage. Useful when you want to "
                "discover what pages are linked from a given URL."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {
                        "type": "string",
                        "description": "Full URL of the page to extract links from"
                    },
                    "max_links": {
                        "type": "integer",
                        "description": "Maximum number of links to return (default 20)",
                        "default": 20
                    }
                },
                "required": ["url"]
            }
        }
    }
]


# ── Tool Executor ─────────────────────────────────────────────────────────────
def execute_tool(name: str, args: dict[str, Any]) -> str:
    """Look up and call a tool by name, returning its string result."""
    if name not in TOOL_REGISTRY:
        return f"[ERROR] Unknown tool: '{name}'. Available: {list(TOOL_REGISTRY)}"

    log.info("  → Calling tool '%s' with args: %s", name, args)
    try:
        result = TOOL_REGISTRY[name](**args)
        log.info("  ← Tool '%s' returned %d chars", name, len(str(result)))
        return result
    except TypeError as e:
        return f"[ERROR] Bad arguments for tool '{name}': {e}"
    except Exception as e:
        return f"[ERROR] Tool '{name}' failed: {e}"


# ── Agent Loop ────────────────────────────────────────────────────────────────
def run_agent(user_query: str, verbose: bool = False) -> str:
    """
    Run the agentic loop:
      1. Send messages + tools to the model
      2. If the model calls tools → execute them, append results, repeat
      3. If the model returns a final text response → return it
    """
    if verbose:
        log.setLevel(logging.DEBUG)

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user",   "content": user_query},
    ]
    fetch_count = 0

    print(f"\n{'─'*60}")
    print(f"  Query: {user_query}")
    print(f"{'─'*60}")

    for iteration in range(1, MAX_ITERATIONS + 1):
        log.info("Iteration %d/%d — calling model...", iteration, MAX_ITERATIONS)

        try:
            response = ollama.chat(
                model=MODEL,
                messages=messages,
                tools=TOOL_DEFINITIONS,
            )
        except ollama.ResponseError as e:
            return f"[MODEL ERROR] {e}"

        message = response["message"]
        messages.append(message)  # keep history

        tool_calls = message.get("tool_calls") or []

        # ── No tool calls → final answer ──────────────────────────────────────
        if not tool_calls:
            final = message.get("content", "").strip()
            if final and fetch_count >= 3:
                return final
            elif final and fetch_count < 3:
                messages.append({
                    "role": "user",
                    "content": f"You've only read {fetch_count} page(s). Please fetch at least 3 different URLs before answering."
                })
                continue
            # Sometimes the model returns an empty message after tools — retry
            log.warning("Model returned empty content with no tool calls. Retrying...")
            messages.append({
                "role": "user",
                "content": "Please summarise the information you gathered and answer my question."
            })
            continue

        # ── Execute each tool call ────────────────────────────────────────────
        print(f"\n[Iteration {iteration}] Model wants to call {len(tool_calls)} tool(s):")

        for call in tool_calls:
            fn   = call["function"]
            name = fn["name"]
            args = fn.get("arguments", {})

            # Ollama may return args as a JSON string; normalise to dict
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    args = {}

            print(f"  • {name}({', '.join(f'{k}={v!r}' for k, v in args.items())})")

            if name == "fetch_page":
                fetch_count += 1

            result = execute_tool(name, args)

            # Append tool result so the model can see it
            messages.append({
                "role":    "tool",
                "content": result,
            })

    return "[AGENT] Max iterations reached without a final answer."


# ── CLI Entry Point ───────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys

    query = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else None

    if not query:
        print("Ollama Web Agent  (model: mistral-nemo:12b)")
        print("Type your question and press Enter. Ctrl+C to quit.\n")
        while True:
            try:
                query = input("You: ").strip()
                if not query:
                    continue
            except (KeyboardInterrupt, EOFError):
                print("\nBye!")
                break

            answer = run_agent(query)
            print(f"\nAssistant:\n{answer}\n")
    else:
        answer = run_agent(query)
        print(f"\nAnswer:\n{answer}")
