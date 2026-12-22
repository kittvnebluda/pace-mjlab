# Author: Grigorii Sizikov
# Licensed under the Apache License 2.0

"""Collect synthetic PACE data (chirp or steps) with the ground-truth parameters, as pace-sim2real does."""

import re
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import torch
import tyro
from mjlab.entity import Entity
from mjlab.envs import ManagerBasedRlEnv

from pace_mjlab import PROJECT_ROOT
from pace_mjlab.actuators import (
    actuator_groups,
    read_clip_active,
    read_clip_at_effort_limit,
    read_delayed_effort,
    write_pd_gains,
)
from pace_mjlab.config import PaceCfg, StepCfg, aliengo_pace_cfg
from pace_mjlab.env_cfg import action_columns, make_env
from pace_mjlab.excitation import ExcitationTypes, chirp, smoothstep, steps
from pace_mjlab.joint_properties import write_joint_properties_to_sim, write_joint_state_to_sim


@dataclass(kw_only=True)
class SignalArgs:
    min_frequency: float = 0.1
    """Minimum frequency of the chirp [Hz]."""
    max_frequency: float = 2.0
    """Maximum frequency of the chirp [Hz]."""
    duration: float = 20.0
    """Duration of the excitation signal [s]."""


@dataclass(kw_only=True)
class Args(SignalArgs):
    excitation: tyro.conf.Positional[ExcitationTypes] = ExcitationTypes.CHIRP
    num_envs: int = 1
    device: str = "cuda:0"
    plot: bool = False


def step_cfg(cfg: PaceCfg, excitation: ExcitationTypes) -> StepCfg:
    """The step settings of a step excitation."""
    if excitation == ExcitationTypes.STEP_THIGH_CALF:
        return cfg.step_thigh_calf
    if excitation == ExcitationTypes.STEP_HIP:
        return cfg.step_hip
    raise ValueError(f"{excitation} is not a step excitation")


def apply_ground_truth(
    env: ManagerBasedRlEnv, robot: Entity, cfg: PaceCfg, joint_ids: torch.Tensor, excitation: ExcitationTypes
) -> torch.Tensor:
    """Write the synthetic ground-truth parameters, and the step PD gains for steps; returns the encoder bias.

    The bias has shape (num_envs, len(joint_order)).
    """
    device = env.device
    truth = cfg.synthetic
    ones = torch.ones((env.num_envs, len(joint_ids)), device=device)
    bias = truth.encoder_bias * ones
    write_joint_properties_to_sim(
        env,
        robot,
        armature=truth.armature * ones,
        viscous_friction=truth.viscous_friction * ones,
        coulomb_friction=truth.coulomb_friction * ones,
        joint_ids=joint_ids,
    )
    for actuator, drive_joint_idx in actuator_groups(robot, joint_ids):
        actuator.update_time_lags(truth.delay)
        actuator.update_encoder_bias(bias[:, drive_joint_idx])
        actuator.reset()

    # PD gains of the recording, in joint_order; the steps use their own gains
    if excitation != ExcitationTypes.CHIRP:
        step = step_cfg(cfg, excitation)
        kp = torch.as_tensor(step.kp, dtype=torch.float, device=device).expand(len(joint_ids)).clone()
        kd = torch.as_tensor(step.kd, dtype=torch.float, device=device).expand(len(joint_ids)).clone()
        write_pd_gains(robot, kp, kd, joint_ids)
    return bias


def excitation_trajectory(
    cfg: PaceCfg, excitation: ExcitationTypes, signal_args: SignalArgs, dt: float, device: str
) -> tuple[torch.Tensor, torch.Tensor]:
    """Time and joint position targets in joint_order, shapes (num_steps,) and (num_steps, len(joint_order)).

    The excitation starts at its center: the chirp fades in (and out), the steps hold the center for one ``hold``
    before the first jump.
    """
    num_steps = int(signal_args.duration * (1 / dt))
    t = torch.linspace(0, signal_args.duration, steps=num_steps, device=device)
    if excitation == ExcitationTypes.CHIRP:
        shape = cfg.chirp
        fade = smoothstep(t / shape.fade) * smoothstep((signal_args.duration - t) / shape.fade)
        signal = fade * chirp(t, signal_args.min_frequency, signal_args.max_frequency, signal_args.duration)
    else:
        shape = step_cfg(cfg, excitation)
        signal = torch.where(t < shape.hold, torch.zeros_like(t), steps(t - shape.hold, shape.hold, shape.scales))
    center = torch.tensor(shape.center, device=device)
    amplitude = torch.tensor(shape.amplitude, device=device)
    return t, center.unsqueeze(0) + amplitude.unsqueeze(0) * signal.unsqueeze(-1)


def report_joint_limits(
    joint_order: list[str],
    position: torch.Tensor,
    hardware_limits: dict[str, tuple[float, float]],
    sim_limits: torch.Tensor,
) -> None:
    """Print each joint's position range against its hardware (URDF) and simulator limits, warn on violations.

    Recorded positions are in the encoder frame (q - bias).

    ``position`` holds the true joint positions, shape (num_steps, len(joint_order)); ``sim_limits`` has shape
    (len(joint_order), 2).
    """
    print(
        f"  {'joint':<16} {'q min':>7} {'q max':>7} {'URDF lo':>8} {'URDF hi':>8} {'margin':>7} {'sim lo':>8} {'sim hi':>8}"
    )
    violations = []
    for j, name in enumerate(joint_order):
        matches = [limits for pattern, limits in hardware_limits.items() if re.fullmatch(pattern, name)]
        if len(matches) != 1:
            raise ValueError(f"joint {name} must match exactly one joint_limits pattern, matches {len(matches)}")
        low, high = matches[0]
        q_min, q_max = position[:, j].min().item(), position[:, j].max().item()
        margin = min(q_min - low, high - q_max)
        print(
            f"  {name:<16} {q_min:+7.3f} {q_max:+7.3f} {low:+8.3f} {high:+8.3f} {margin:+7.3f}"
            f" {sim_limits[j, 0].item():+8.3f} {sim_limits[j, 1].item():+8.3f}"
        )
        if margin < 0:
            violations.append((name, -margin))
    for name, excess in violations:
        print(f"[WARN]: {name} exceeds its URDF limit by {excess:.3f} rad")


def report_envelope_coverage(
    robot: Entity,
    joint_ids: torch.Tensor,
    joint_order: list[str],
    velocity: torch.Tensor,
    clip_active: torch.Tensor,
    clip_at_limit: torch.Tensor,
) -> None:
    """Print, per joint, how much of the recording exercised each branch of the torque-speed envelope.

    ``velocity``, ``clip_active`` and ``clip_at_limit`` have shape (num_steps, len(joint_order)).
    """
    on_line_buffer = clip_active & ~clip_at_limit
    print(
        f"  {'joint':<16} {'peak |qd|':>9} {'corner':>7} {'on speed line':>14} {'|qd| on line':>13} {'at effort limit':>15}"
    )
    for actuator, drive_joint_idx in actuator_groups(robot, joint_ids):
        assert (
            actuator.velocity_limit_motor is not None
            and actuator.saturation_effort is not None
            and actuator.force_limit is not None
        )
        corner_speed = actuator.velocity_limit_motor[0] * (1 - actuator.force_limit[0] / actuator.saturation_effort[0])
        for j, col in enumerate(drive_joint_idx.tolist()):
            speed = velocity[:, col].abs()
            on_line = on_line_buffer[:, col]
            at_limit = clip_at_limit[:, col]
            line_speeds = speed[on_line]
            speed_range = f"{line_speeds.min().item():.1f}-{line_speeds.max().item():.1f}" if on_line.any() else "-"
            print(
                f"  {joint_order[col]:<16} {speed.max().item():9.2f} {corner_speed[j].item():7.2f}"
                f" {int(on_line.sum()):6d} ({on_line.float().mean().item():5.1%}) {speed_range:>13}"
                f" {int(at_limit.sum()):7d} ({at_limit.float().mean().item():5.1%})"
            )
    print("  speeds in rad/s; corner: speed above which the torque-speed line is below the effort limit")


def plot_trajectories(
    t: torch.Tensor, position: torch.Tensor, target: torch.Tensor, joint_order: list[str], plot_dir: Path
) -> None:
    """Plot each joint's encoder-frame position against its target, save it to ``plot_dir/<joint>.png`` and show it.

    ``position`` and ``target`` have shape (num_steps, len(joint_order)).
    """
    plot_dir.mkdir(parents=True, exist_ok=True)
    time = t.cpu().numpy()
    for i, name in enumerate(joint_order):
        plt.figure()
        plt.plot(time, position[:, i].cpu().numpy(), label=f"{name} pos")
        plt.plot(time, target[:, i].cpu().numpy(), label=f"{name} target", linestyle="dashed")
        plt.title(f"Joint {name} Trajectory")
        plt.xlabel("Time [s]")
        plt.ylabel("Joint position [rad]")
        plt.grid()
        plt.legend()
        plt.tight_layout()
        plt.savefig(plot_dir / f"{name}.png")
        plt.show()
    print(f"[INFO]: Saved plots to {plot_dir}")


def main() -> None:
    args = tyro.cli(Args, config=(tyro.conf.EnumChoicesFromValues,))  # excitations by value, e.g. step_hip
    cfg = aliengo_pace_cfg()
    env = make_env(args.num_envs, args.device)
    device = env.device
    robot: Entity = env.scene["robot"]

    joint_order = cfg.joint_order
    joint_ids = torch.tensor(robot.find_joints(joint_order, preserve_order=True)[0], device=device)
    columns = action_columns(env, joint_order)
    num_joints = len(joint_order)

    env.reset()
    bias = apply_ground_truth(env, robot, cfg, joint_ids, args.excitation)

    # PD gains of the recording, in joint_order
    kp = torch.zeros(num_joints, device=device)
    kd = torch.zeros(num_joints, device=device)
    for actuator, drive_joint_idx in actuator_groups(robot, joint_ids):
        assert actuator.stiffness is not None and actuator.damping is not None
        kp[drive_joint_idx] = actuator.stiffness[0]
        kd[drive_joint_idx] = actuator.damping[0]

    # Create the excitation signal for each joint, in joint_order
    sample_rate = 1 / env.physics_dt  # Hz
    t, trajectory = excitation_trajectory(cfg, args.excitation, args, env.physics_dt, device)
    num_steps = len(t)

    # spawn in the excitation's start pose (its center), so the recording is the excitation only
    write_joint_state_to_sim(robot, trajectory[0].unsqueeze(0) + bias, joint_ids)

    pos_buffer = torch.zeros(num_steps, num_joints, device=device)
    target_pos_buffer = torch.zeros(num_steps, num_joints, device=device)
    vel_buffer = torch.zeros(num_steps, num_joints, device=device)
    tau_buffer = torch.zeros(num_steps, num_joints, device=device)
    clip_active_buffer = torch.zeros(num_steps, num_joints, dtype=torch.bool, device=device)
    clip_at_limit_buffer = torch.zeros_like(clip_active_buffer)
    actions = torch.zeros(env.num_envs, env.action_manager.total_action_dim, device=device)
    with torch.inference_mode():
        for counter in range(num_steps):
            pos_buffer[counter] = robot.data.joint_pos[0, joint_ids] - bias[0]
            vel_buffer[counter] = robot.data.joint_vel[0, joint_ids]
            actions[:, columns] = trajectory[counter]
            env.step(actions)
            target_pos_buffer[counter] = robot.data.joint_pos_target[0, joint_ids]
            # torque applied during this step (synthetic tau_est), and whether the envelope clipped the PD torque
            tau_buffer[counter] = read_delayed_effort(robot, joint_ids)[0]
            clip_active_buffer[counter] = read_clip_active(robot, joint_ids)[0]
            clip_at_limit_buffer[counter] = read_clip_at_effort_limit(robot, joint_ids)[0]
            if (counter + 1) % 400 == 0:
                print(f"[INFO]: Step {(counter + 1) / sample_rate} seconds")
    env.close()

    print(f"[INFO]: {args.excitation}: envelope coverage per joint")
    report_envelope_coverage(robot, joint_ids, joint_order, vel_buffer, clip_active_buffer, clip_at_limit_buffer)

    print("[INFO]: joint position range vs limits [rad]")
    joint_limits = robot.data.joint_pos_limits[0, joint_ids]
    report_joint_limits(joint_order, pos_buffer + bias[0], cfg.joint_limits, joint_limits)

    data_dir = PROJECT_ROOT / "data" / cfg.robot_name
    data_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "time": t.cpu(),
            "dof_pos": pos_buffer.cpu(),
            "des_dof_pos": target_pos_buffer.cpu(),
            "dof_vel": vel_buffer.cpu(),
            "tau_est": tau_buffer.cpu(),
            "clip_active": clip_active_buffer.cpu(),
            "clip_at_effort_limit": clip_at_limit_buffer.cpu(),
            "kp": kp.cpu(),
            "kd": kd.cpu(),
            "excitation": args.excitation,
            "joint_order": joint_order,
        },
        data_dir / f"{args.excitation}_data.pt",
    )
    print(f"[INFO]: Saved {data_dir / f'{args.excitation}_data.pt'}")

    plot_path = PROJECT_ROOT / "logs" / "data_collection" / cfg.robot_name / args.excitation
    if args.plot:
        plot_trajectories(t, pos_buffer, target_pos_buffer, joint_order, plot_path)
