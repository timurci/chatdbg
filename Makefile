.PHONY: check
check:
	uv run ruff check chatdbg tests
	uv run pytest -q
