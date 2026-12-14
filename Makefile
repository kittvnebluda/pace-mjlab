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

.PHONY: ssync
ssync:
	rsync -avhz \
		--exclude '/.git*' --exclude '/.venv/' --exclude '__pycache__/' --exclude '*.py[oc]' \
		--exclude '/.pytest_cache/' --exclude '/.ruff_cache/' --exclude '/typings/' \
		--exclude '/data/' --exclude '/logs/' --exclude '/tests/' --exclude '/scripts/' \
		--exclude '/MUJOCO_LOG.TXT' --exclude '/AGENTS.md' --exclude '/CLAUDE.md' --exclude '/TODO.md' \
		--exclude '/LICENSE' --exclude '/NOTICE' \
		./ ${SYNC_PATH}
