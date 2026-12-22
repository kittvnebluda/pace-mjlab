# Author: Grigorii Sizikov
# Licensed under the Apache License 2.0

import pytest

from pace_mjlab.robot import C_OMEGA, JOINT_ORDER, c_omega_per_joint


def test_c_omega_override_replaces_only_its_group():
    c_omega = c_omega_per_joint(JOINT_ORDER, {"calf": 1.0})
    for name, value in zip(JOINT_ORDER, c_omega.tolist(), strict=True):
        group = name.split("_")[1]
        assert value == pytest.approx(1.0 if group == "calf" else C_OMEGA[group])


def test_c_omega_unknown_group():
    with pytest.raises(ValueError, match="knee"):
        c_omega_per_joint(JOINT_ORDER, {"knee": 1.0})
