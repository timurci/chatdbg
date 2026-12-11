.PHONY: check
check:
	uv run ruff check chat_debug tests
	uv run pytest -q
