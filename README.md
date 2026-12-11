# ChatDBG — Local Hugging Face Token Inspector

A single-user, local-only web tool for inspecting exactly what a local
Hugging Face chat model saw and produced: the rendered chat-template
prompt, prompt/completion/total token counts, and a per-token view
(token id and decoded piece, with whitespace and special tokens made
visible) for both prompt and completion.

## Run

```bash
uv run chatdbg --model HuggingFaceTB/SmolLM2-135M-Instruct --device cpu --port 8000
```

Then open <http://127.0.0.1:8000>.

Options:

- `--model` / `CHATDBG_MODEL`: Hugging Face model id or local path (required).
- `--host`: bind address (default `127.0.0.1`).
- `--port`: port (default `8000`).
- `--device {auto,cpu,cuda}`: `auto` uses CUDA when available, else CPU
  (default `auto`).
- `--data-dir` / `CHATDBG_DATA_DIR`: directory for persisted sessions
  (see “Session persistence” below).

The model must provide a chat template; models without one are rejected
at startup. To switch models, stop the server and restart it with a
different `--model`.

Generation defaults come from the loaded model's own
`generation_config.json` where it publishes values (for example sampling
settings or `max_new_tokens`): those values prefill the options panel and
apply to API requests that omit a field. Fields the model does not
publish — and per-field values that are invalid for this tool, which are
ignored with a startup warning — fall back to the built-in defaults
(256 new tokens, sampling on, temperature 0.7, top_p 0.9, top_k 0,
repetition penalty 1.0, no seed). All defaults remain visible and
editable; restart the server to pick up a different model's defaults.

## Session persistence

Sessions are saved automatically (debounced) to JSON files on the server,
so they survive a browser refresh and a server restart — provided the
data directory is retained. The complete state is restored verbatim on
load: the session list and order, the active session, the session
counter, and per session its name, system prompt, messages, tool
definitions, generation options, and last generation result. A save
status indicator in the header shows whether the latest edits are saved.

The data directory is resolved in this order:

1. `--data-dir` flag, then
2. `CHATDBG_DATA_DIR` environment variable, then
3. `$XDG_DATA_HOME/chatdbg`, or `~/.local/share/chatdbg` when
   `XDG_DATA_HOME` is unset.

File layout inside the data directory:

- `state.json` — `{"version": 1, "activeSessionId", "sessionCounter"}`.
- `sessions/session-<n>.json` — one file per session
  (`{"version": 1, "id", "name", "systemPrompt", "messages", "tools",
  "options", "result"}`).

Only version 1 files are loaded; unreadable or invalid session files are
skipped with a warning in the server log while the remaining sessions
still load. To back up your sessions, copy the data directory. To reset,
stop the server and delete the data directory; sessions are recreated
fresh on the next start.

When running in a container, mount a persistent volume at the data
directory (pass e.g. `--data-dir /data` or set `CHATDBG_DATA_DIR=/data`):
without a volume the directory lives on the container's ephemeral
filesystem and sessions are lost when the container is recreated.

## Mock tools

You can define tools per session in the Tools panel: click “Add tool”
(or “Edit” on a saved tool) to open a structured modal where you enter
the tool name and description and a list of parameter rows — each with
a name, a type (`string`, `integer`, `number`, `boolean`, or `array`),
a required flag, and a description, plus a regex `pattern` for string
parameters and a scalar item type for array parameters. The JSON
Schema sent to the model is generated deterministically from those
rows (and shown read-only in the modal); you never hand-write JSON
Schema. The generated definitions are passed to the model through the
chat template's `tools=` argument in the standard
`{"type": "function", "function": {...}}` shape — they are shown to the
model for observation only: nothing is executed, there is no mock result
and no follow-up generation round. If a model's chat template ignores
`tools=`, the rendered template will show no tool definitions, which is
itself the observable answer. Any tool calls parsed from the completion
are a heuristic display over the raw completion; the raw completion and
token views remain authoritative.
