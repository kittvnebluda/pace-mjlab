set default-list := true

# README.md is required by the package build
sync_files := "src data pyproject.toml uv.lock .python-version README.md justfile"

# Install dependencies, CUDA 13.0
sync:
    uv sync --extra cu130 --group dev

# Install dependencies, NVIDIA drivers older than 580 (CUDA 12.8)
sync-cu128:
    uv sync --extra cu128 --group dev

# Install dependencies, CPU only
sync-cpu:
    uv sync --extra cpu --group dev

# Format and lint
format:
    uv run ruff format
    uv run ruff check --fix

# Type-check
type:
    uv run ty check
    uv run pyright

# Generate the MuJoCo type stubs
stubs:
    uv run --no-sync pybind11-stubgen mujoco -o typings --ignore-all-errors

# Run the full test suite
test:
    uv run pytest

# Format, lint and type-check
check: format type

# Copy the code to a server
ssync:
    rsync -avhz --delete --exclude '__pycache__/' {{ sync_files }} "${SYNC_PATH:?set it in .envrc}"
