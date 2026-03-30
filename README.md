# Ollama Web Search Agent

A tool-calling agent that gives `mistral-nemo:12b` the ability to search the
web and read pages — no API keys required.

## Project Structure

```
ollama-web-agent/
├── agent.py          # Main agent loop
├── tools.py          # Tool implementations (search, fetch, links)
├── config.py         # Model name, iterations, system prompt
└── requirements.txt  # Python dependencies
```

## Quick Start

### 1. Prerequisites

- Python 3.11+
- Ollama running locally  https://ollama.com
- mistral-nemo:12b pulled:
  ```bash
  ollama pull mistral-nemo:12b
  ```

### 2. Install dependencies

```bash
cd ollama-web-agent
pip install -r requirements.txt
```

### 3. Run

Interactive REPL:
```bash
python3 agent.py
```

Single query via CLI:
```bash
python3 agent.py "What are the new features in Python 3.13?"
python3 agent.py "What is the current price of Bitcoin?"
```

## How It Works

The agent runs a loop:
1. Send messages + tool definitions to the model
2. Model decides to call tools (web_search, fetch_page, extract_links)
3. Execute tools, append results to message history
4. Repeat until model returns a final text answer (no more tool calls)
5. Max 8 iterations as a safety limit

## Available Tools

| Tool | Description |
|------|-------------|
| web_search | DuckDuckGo search, returns titles + URLs + snippets |
| fetch_page | Downloads and cleans a webpage's text content |
| extract_links | Lists all href links found on a page |

## Configuration (config.py)

- MODEL — Ollama model name (default: mistral-nemo:12b)
- MAX_ITERATIONS — max tool-call rounds (default: 8)
- SYSTEM_PROMPT — instructions given to the model
