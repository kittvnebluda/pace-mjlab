# Author: Grigorii Sizikov
# Licensed under the Apache License 2.0

import pytest
import torch

from pace_mjlab.config import aliengo_pace_cfg
from pace_mjlab.excitation import ExcitationTypes
from pace_mjlab.scripts.collect_data import SignalArgs, excitation_trajectory

DT = 0.002


@pytest.mark.parametrize("excitation", ["chirp", "step", "step_hip"])
def test_excitation_starts_at_center(excitation: ExcitationTypes) -> None:
    cfg = aliengo_pace_cfg()
    args = SignalArgs()
    t, trajectory = excitation_trajectory(cfg, excitation, args, DT, "cpu")
    center = torch.tensor({"chirp": cfg.chirp, "step": cfg.step, "step_hip": cfg.step_hip}[excitation].center)

    assert len(t) == len(trajectory) == int(args.duration / DT)
    torch.testing.assert_close(trajectory[0], center)
