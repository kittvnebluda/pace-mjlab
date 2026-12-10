.PHONY: sync
sync:
	uv sync --extra cu130 --group dev

# NVIDIA drivers older than 580 (CUDA 12.8)
.PHONY: sync-cu128
sync-cu128:
	uv sync --extra cu128 --group dev

.PHONY: sync-cpu
sync-cpu:
	uv sync --extra cpu --group dev

.PHONY: format
format:
	uv run ruff format
	uv run ruff check --fix

.PHONY: type
type:
	uv run ty check
	uv run pyright

.PHONY: stubs
stubs:
	uv run --no-sync pybind11-stubgen mujoco -o typings --ignore-all-errors

.PHONY: test
test:
	uv run pytest

.PHONY: check
check: format type
