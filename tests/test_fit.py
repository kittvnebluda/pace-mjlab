# Author: Grigorii Sizikov
# Licensed under the Apache License 2.0

import pytest
import torch
from mjlab.utils.lab_api.math import euler_xyz_from_quat

from pace_mjlab.env_cfg import make_env
from pace_mjlab.scripts.fit import write_base_tilt


@pytest.fixture(scope="module")
def env():
    env = make_env(num_envs=2, device="cuda:0" if torch.cuda.is_available() else "cpu")
    env.reset()
    yield env
    env.close()


def test_write_base_tilt(env):
    robot = env.scene["robot"]
    pos_before = robot.data.root_link_pos_w.clone()

    write_base_tilt(robot, torch.tensor([0.05, -0.02, 1.2]))
    env.sim.forward()
    roll, pitch, yaw = euler_xyz_from_quat(robot.data.root_link_quat_w)
    torch.testing.assert_close(roll, torch.full((2,), 0.05, device=env.device))
    torch.testing.assert_close(pitch, torch.full((2,), -0.02, device=env.device))
    torch.testing.assert_close(yaw, torch.zeros(2, device=env.device))  # yaw is dropped
    # gravity in the trunk frame, the direction an IMU sees: roll > 0 tips it toward -y, pitch < 0 toward -x
    g_b = robot.data.projected_gravity_b
    assert (g_b[:, 1] < 0).all() and (g_b[:, 0] < 0).all()

    write_base_tilt(robot, None)
    env.sim.forward()
    torch.testing.assert_close(robot.data.root_link_quat_w, torch.tensor([[1.0, 0.0, 0.0, 0.0]] * 2, device=env.device))
    torch.testing.assert_close(robot.data.root_link_pos_w, pos_before)
