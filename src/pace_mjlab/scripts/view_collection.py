# Author: Grigorii Sizikov
# Licensed under the Apache License 2.0

"""Watch the data-collection excitation (chirp or steps) live on one robot in the viser viewer."""

from dataclasses import dataclass
from typing import Annotated, Any, cast

import torch
import tyro
from mjlab.entity import Entity
from mjlab.viewer import EnvProtocol, ViserPlayViewer

from pace_mjlab.config import aliengo_pace_cfg
from pace_mjlab.env_cfg import action_columns, make_env
from pace_mjlab.excitation import ExcitationTypes
from pace_mjlab.joint_properties import write_joint_state_to_sim
from pace_mjlab.scripts.collect_data import SignalArgs, apply_ground_truth, excitation_trajectory


@dataclass(kw_only=True)
class Args(SignalArgs):
    excitation: tyro.conf.Positional[ExcitationTypes]
    """Chirp (stage 1), or thigh/calf steps or hip steps (stage 2)."""
    device: Annotated[str, tyro.conf.arg(aliases=("-d",))] = "cuda"


class TrajectoryPolicy:
    """Feeds the excitation targets as actions, one per env step, and loops from the start pose at the end."""

    def __init__(
        self,
        robot: Entity,
        trajectory: torch.Tensor,
        bias: torch.Tensor,
        joint_ids: torch.Tensor,
        columns: torch.Tensor,
        action_dim: int,
    ) -> None:
        self.robot = robot
        self.trajectory = trajectory
        self.bias = bias
        self.joint_ids = joint_ids
        self.actions = torch.zeros(1, action_dim, device=trajectory.device)
        self.columns = columns
        self.step = 0

    def __call__(self, obs: Any) -> torch.Tensor:
        if self.step == len(self.trajectory):
            self.reset()
        self.actions[:, self.columns] = self.trajectory[self.step]
        self.step += 1
        return self.actions

    def reset(self) -> None:
        """Restart at the start pose of ``collect``; the viewer calls this after ``env.reset()``."""
        self.step = 0
        write_joint_state_to_sim(self.robot, self.trajectory[0].unsqueeze(0) + self.bias, self.joint_ids)


def main() -> None:
    args = tyro.cli(Args, config=(tyro.conf.EnumChoicesFromValues,))  # excitations by value, e.g. step_hip
    cfg = aliengo_pace_cfg()
    env = make_env(1, args.device)
    robot: Entity = env.scene["robot"]
    joint_ids = torch.tensor(robot.find_joints(cfg.joint_order, preserve_order=True)[0], device=env.device)

    env.reset()
    bias = apply_ground_truth(env, robot, cfg, joint_ids, args.excitation)
    t, trajectory = excitation_trajectory(cfg, args.excitation, args, env.physics_dt, env.device)
    policy = TrajectoryPolicy(
        robot,
        trajectory,
        bias,
        joint_ids,
        action_columns(env, cfg.joint_order),
        env.action_manager.total_action_dim,
    )
    policy.reset()
    print(f"[INFO]: {args.excitation}: {len(t)} steps, {args.duration:.1f} s per loop on {env.device}")
    # ManagerBasedRlEnv has what the viewer uses; it only differs from EnvProtocol in property and parameter names
    ViserPlayViewer(cast(EnvProtocol, env), policy).run()
    env.close()
