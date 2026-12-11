# Roadmap — deferred beyond v1 core

v1 (see `.work/spec.md` while planning) is core-only: local Hugging Face chat, rendered-template view, per-token segmentation/counts, session generation options, single-user web UI. Everything below was explicitly deferred from v1 because it needs its own decisions and does not block the core debug loop. Ordered roughly by likely value, not commitment.

## Mock tools

- Register tools declaratively (name, description, JSON-schema parameters) in the UI or config; the model emits a tool call, the tool is executed locally (canned/mock responses first — no real side effects), and the result is fed back as a tool message for another generation round.
- UI: show/edit registered tools, display each call (name, arguments), mock result returned, and the subsequent round's rendered template.
- Open decisions: tool-call format varies by model family (template-native vs prompted JSON) — pick supported formats; loop limits (max tool rounds); whether handlers ever run real code vs canned returns only; how special tokens in tool markup appear in the token view.

## Output schema enforcement

- Per-session JSON Schema for the model's reply: display schema, validate the completion, show pass/fail with validation errors.
- Enforcement levels to evaluate, weakest first: validate-only after generation; prompt + validate + one repair retry; constrained/guided decoding (e.g. via a guided-decoding backend integrated with transformers, such as outlines/xgrammar-style generation).
- Open decisions: validate-only vs true enforcement (they are very different machinery); behaviour for non-JSON outputs; retry limits; whether schema applies to tool-call arguments too once tools exist.

## Streaming generation

- Stream tokens to the UI as they are generated (e.g. SSE from a generator worker), keeping the final post-generation segmentation as the authoritative token view.
- Open decisions: transport (SSE vs WebSocket); cancelling an in-flight generation; interplay with the generation lock.

## Richer per-token diagnostics

- Per-token logprobs (top-k alternatives per position), generation latency, time-to-first-token, tokens/second, and finish reason directly from the generation config.
- Open decisions: how much logprob data to return/store per token; aligning logprobs with sliced prompt/completion ids for models with different output conventions.

## Model management in the UI

- Load/unload/switch Hugging Face models from the UI instead of restarting the server; optionally preload a small pool of configured models.
- Open decisions: GPU memory lifecycle and unload safety, load latency/error UX, concurrent-generation rules while a model is (un)loading.

## Session persistence and sharing

- Persist browser sessions across reloads (localStorage and/or server-side files), export/import a session as JSON, and name/duplicate sessions.
- Open decisions: storage location and format, migration/versioning of the exported JSON, size limits with token results.

## Comparison and batch debugging

- Run the same conversation under two option sets (or two models) side by side; diff rendered templates and token segmentations.

## Broader model/provider support

- Completion (non-chat) models without a chat template, additional local backends, or remote inference APIs — only if a concrete need appears; v1 is intentionally Hugging-Face-local only.
