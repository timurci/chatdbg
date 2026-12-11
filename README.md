# Chat Debug — Local Hugging Face Token Inspector

A single-user, local-only web tool for inspecting exactly what a local
Hugging Face chat model saw and produced: the rendered chat-template
prompt, prompt/completion/total token counts, and a per-token view
(token id and decoded piece, with whitespace and special tokens made
visible) for both prompt and completion.

## Run

```bash
uv run chat-debug --model HuggingFaceTB/SmolLM2-135M-Instruct --device cpu --port 8000
```

Then open <http://127.0.0.1:8000>.

Options:

- `--model` / `CHAT_DEBUG_MODEL`: Hugging Face model id or local path (required).
- `--host`: bind address (default `127.0.0.1`).
- `--port`: port (default `8000`).
- `--device {auto,cpu,cuda}`: `auto` uses CUDA when available, else CPU
  (default `auto`).

The model must provide a chat template; models without one are rejected
at startup. To switch models, stop the server and restart it with a
different `--model`.
