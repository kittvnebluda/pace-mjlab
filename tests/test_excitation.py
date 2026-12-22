# Author: Grigorii Sizikov
# Licensed under the Apache License 2.0

import pytest
import torch

from pace_mjlab.config import aliengo_pace_cfg
from pace_mjlab.excitation import ExcitationTypes
from pace_mjlab.scripts.collect_data import SignalArgs, excitation_trajectory

DT = 0.002


@pytest.mark.parametrize("excitation", list(ExcitationTypes))
def test_excitation_starts_at_center(excitation: ExcitationTypes) -> None:
    cfg = aliengo_pace_cfg()
    args = SignalArgs()
    t, trajectory = excitation_trajectory(cfg, excitation, args, DT, "cpu")
    shapes = {
        ExcitationTypes.CHIRP: cfg.chirp,
        ExcitationTypes.STEP_THIGH_CALF: cfg.step_thigh_calf,
        ExcitationTypes.STEP_HIP: cfg.step_hip,
    }
    center = torch.tensor(shapes[excitation].center)

    assert len(t) == len(trajectory) == int(args.duration / DT)
    torch.testing.assert_close(trajectory[0], center)
