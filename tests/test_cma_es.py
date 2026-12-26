# Author: Grigorii Sizikov
# Licensed under the Apache License 2.0

import csv
from datetime import datetime
from pathlib import Path
from typing import cast

import pytest
import torch

from pace_mjlab.optim.cma_es import CMAESOptimizer, make_run_dir
from pace_mjlab.optim.parameterization import PaceJointParams


def test_runs_in_the_same_second_get_their_own_directories(tmp_path: Path):
    now = datetime(2026, 12, 22, 16, 27, 45)
    dirs = [Path(make_run_dir(tmp_path / "logs", now)) for _ in range(3)]
    assert [d.name for d in dirs] == ["26_12_22_16-27-45", "26_12_22_16-27-45_1", "26_12_22_16-27-45_2"]
    assert all(d.is_dir() for d in dirs)


class _QuadraticLayout:
    """Two parameters in [-1, 3] x [0, 4]; the 'sim' output of a candidate is its parameters, no bias."""

    bounds = torch.tensor([[-1.0, 3.0], [0.0, 4.0]])

    def encoder_bias(self, sim_params: torch.Tensor) -> torch.Tensor:
        return torch.zeros_like(sim_params)

    def print_best(self, sim_params: torch.Tensor, index: int) -> None:
        pass

    def log(self, writer, sim_params: torch.Tensor, best_index: int, iteration: int) -> None:
        assert sim_params.shape[0] == POPULATION  # parameter histograms see the samples only


POPULATION = 6


def _run(opt: CMAESOptimizer, iterations: int, steps: int = 3) -> None:
    for _ in range(iterations):
        for _ in range(steps):
            opt.tell(opt.sim_params, torch.ones(1, 2))  # score = |params - (1, 1)|^2
        opt.evolve()


@pytest.fixture
def opt(tmp_path: Path) -> CMAESOptimizer:
    data = {"dof_pos": torch.zeros(3, 2), "des_dof_pos": torch.zeros(3, 2), "time": torch.zeros(3)}
    return CMAESOptimizer(
        params=cast(PaceJointParams, _QuadraticLayout()),
        population_size=POPULATION,
        log_dir=tmp_path,
        joint_order=["a", "b"],
        max_iteration=5,
        data=data,
        device="cpu",
        save_interval=2,
    )


def test_mean_runs_in_the_extra_env_and_is_not_told(opt: CMAESOptimizer, monkeypatch: pytest.MonkeyPatch):
    assert opt.sim_params.shape == (POPULATION + 1, 2)
    torch.testing.assert_close(opt.sim_params[-1], torch.tensor([1.0, 2.0]))  # the initial mean, mid-bounds
    told = []
    real_tell = opt.optimizer.tell
    monkeypatch.setattr(opt.optimizer, "tell", lambda solutions: (told.append(len(solutions)), real_tell(solutions)))

    _run(opt, 1)

    assert told == [POPULATION]
    assert opt.scores_buffer.shape == (5, POPULATION)
    torch.testing.assert_close(opt.mean_scores_buffer[0], torch.tensor(1.0))  # |(1, 2) - (1, 1)|^2
    assert not hasattr(opt, "sim_dof_pos_buffer")


def test_checkpoints_save_the_evaluated_mean_and_its_score(opt: CMAESOptimizer, tmp_path: Path):
    evaluated = []
    for _ in range(3):
        evaluated.append(opt.sim_params[-1].clone())
        _run(opt, 1)
    assert opt.finished() is False
    run_dir = Path(opt.writer.log_dir)

    for i in (0, 2):  # save_interval 2
        torch.testing.assert_close(torch.load(run_dir / f"mean_{i:03}.pt"), evaluated[i])
    assert not (run_dir / "best_trajectory.pt").exists()
    with (run_dir / "mean_scores.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert [int(r["iteration"]) for r in rows] == [0, 1, 2]
    assert [int(r["mean_saved"]) for r in rows] == [1, 0, 1]
    for r, mean in zip(rows, evaluated, strict=True):
        assert float(r["mean_score"]) == pytest.approx(float(((mean - 1.0) ** 2).sum()), rel=1e-5)
