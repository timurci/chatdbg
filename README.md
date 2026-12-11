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

## Mock tools

You can define tools per session (name, description, and parameters as a
JSON Schema) in the Tools panel. The definitions are passed to the model
through the chat template's `tools=` argument in the standard
`{"type": "function", "function": {...}}` shape — they are shown to the
model for observation only: nothing is executed, there is no mock result
and no follow-up generation round. If a model's chat template ignores
`tools=`, the rendered template will show no tool definitions, which is
itself the observable answer. Any tool calls parsed from the completion
are a heuristic display over the raw completion; the raw completion and
token views remain authoritative.
