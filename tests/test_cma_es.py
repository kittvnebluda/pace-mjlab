# Author: Grigorii Sizikov
# Licensed under the Apache License 2.0

from datetime import datetime
from pathlib import Path

from pace_mjlab.optim.cma_es import make_run_dir


def test_runs_in_the_same_second_get_their_own_directories(tmp_path: Path):
    now = datetime(2026, 12, 22, 16, 27, 45)
    dirs = [Path(make_run_dir(tmp_path / "logs", now)) for _ in range(3)]
    assert [d.name for d in dirs] == ["26_12_22_16-27-45", "26_12_22_16-27-45_1", "26_12_22_16-27-45_2"]
    assert all(d.is_dir() for d in dirs)
