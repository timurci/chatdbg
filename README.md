# Chat Debug — Local Hugging Face Token Inspector

A single-user, local-only web tool for inspecting exactly what a local
Hugging Face chat model saw and produced: the rendered chat-template
prompt, prompt/completion/total token counts, and a per-token view
(token id and decoded piece, with whitespace and special tokens made
visible) for both prompt and completion.

## Install

Requires Python 3.12 (via `uv`) and [`uv`](https://docs.astral.sh/uv/).

```bash
uv sync
```

## Run

Load one chat model at startup, then open the UI:

```bash
uv run chat-debug --model HuggingFaceTB/SmolLM2-135M-Instruct --device cpu --port 8000
# or: python -m chat_debug --model HuggingFaceTB/SmolLM2-135M-Instruct
# or: set the model via environment instead of the flag
CHAT_DEBUG_MODEL=HuggingFaceTB/SmolLM2-135M-Instruct uv run chat-debug
```

Then open <http://127.0.0.1:8000>.

Options:

- `--model` / `CHAT_DEBUG_MODEL`: Hugging Face model id or local path (required).
- `--host`: bind address (default `127.0.0.1`).
- `--port`: port (default `8000`).
- `--device {auto,cpu,cuda}`: `auto` uses CUDA when available, else CPU
  (default `auto`).

To switch models, stop the server and start it again with a different
`--model` (restart to switch). The model must provide a chat template;
models without one are rejected at startup.

## Tests

```bash
uv run pytest -q
```

The test suite uses fake runtimes/tokenizers only — no model download
and no GPU required.

## Known limitations (v1)

- Single-user, local-only; no auth, accounts, database, or persistence.
  Browser sessions live in memory only and are lost on page reload.
- One model loaded at startup; restart the server to switch models.
- Generations are serialized (one at a time) and returned only after
  completion — no streaming, logprobs, or timing.
- Chat models with a chat template only; no remote providers.
- Deferred ideas (mock tools, schema enforcement, streaming, persistence,
  model switching in the UI, …) are listed in `docs/ROADMAP.md`.
