# Author: Grigorii Sizikov
# Licensed under the Apache License 2.0

"""Fit PACE parameters with CMA-ES: stage 1 on chirp data, stage 2 (motor constants) on step data.

Several recordings are played back to back in one evaluation: each starts from its measured first pose, with the
delay buffers cleared, its own PD gains and its base tilted to the measured roll and pitch (level if not recorded).
"""

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import torch
import tyro
from mjlab.entity import Entity
from mjlab.utils.lab_api.math import quat_from_euler_xyz

from pace_mjlab import PROJECT_ROOT
from pace_mjlab.actuators import read_delayed_effort, write_c_omega, write_pd_gains
from pace_mjlab.config import CMAESOptimizerCfg, aliengo_pace_cfg
from pace_mjlab.env_cfg import action_columns, make_env
from pace_mjlab.optim import CMAESOptimizer
from pace_mjlab.optim.parameterization import EnvelopeParams, PaceJointParams
from pace_mjlab.recording import find_recordings, load_recording
from pace_mjlab.robot import c_omega_per_joint


@dataclass
class Args:
    stage: Literal[1, 2] = 1
    """1: PACE parameters on chirp data, 2: motor constants on step data."""
    stage1_run: Path | None = None
    """Stage 2: stage-1 run directory whose latest mean_*.pt is frozen."""
    num_envs: int = 4096
    """CMA-ES population size, one candidate per env; the fit runs one more env for the CMA-ES mean."""
    data: list[Path] | None = None
    """Folders or files to fit; a folder stands for all recordings directly in it. A recording is a .pt or a real-robot
    .csv (.csv.part if interrupted) with a <stem>.toml sidecar. Default chirp_data.pt (stage 1), or
    step_thigh_calf_data.pt and step_hip_data.pt (stage 2)."""
    c_omega: dict[str, float] = field(default_factory=dict)
    """Stage 1: back-EMF constant per joint group (hip, thigh, calf) in place of the robot default [V s/rad], e.g.
    ``--c-omega calf 1.0`` raises the knee no-load speed from 27 / 1.45 = 18.6 to 27 rad/s, so that fast chirps do not
    reach a speed line the real motor does not have. Stage 2 fits c_omega itself."""
    cmaes: CMAESOptimizerCfg = field(default_factory=CMAESOptimizerCfg)
    device: str = "cuda:0"


def write_base_tilt(robot: Entity, imu_rpy: torch.Tensor | None) -> None:
    """Tilt the fixed base to the roll and pitch of ``imu_rpy`` [rad], or level it if None.

    The base hangs from a mocap body, so only its orientation changes; yaw is dropped, as it does not turn gravity in
    the base frame. The IMU site has the trunk's orientation, so roll and pitch apply to the trunk as measured.
    """
    mocap_id = robot.data.indexing.mocap_id
    if mocap_id is None:
        raise ValueError("The robot's base is not a mocap body, so it cannot be tilted.")
    pos = robot.data.data.mocap_pos[:, mocap_id]
    roll, pitch = (0.0, 0.0) if imu_rpy is None else (float(imu_rpy[0]), float(imu_rpy[1]))
    angles = torch.tensor([roll, pitch, 0.0], device=pos.device)
    quat = quat_from_euler_xyz(angles[0:1], angles[1:2], angles[2:3]).expand(pos.shape[0], 4)
    # explicit env ids: with None, mjlab's write_mocap_pose assigns (N, 1, 7) slices into (N, 7)
    env_ids = torch.arange(pos.shape[0], device=pos.device)
    robot.write_mocap_pose_to_sim(torch.cat([pos, quat], dim=-1), env_ids)


def main() -> None:
    args = tyro.cli(Args)
    if args.c_omega and args.stage != 1:
        raise ValueError("--c-omega is for stage 1; stage 2 fits c_omega.")
    cfg = aliengo_pace_cfg()
    env = make_env(args.num_envs + 1, args.device)  # the candidates, then the mean
    device = env.device
    robot: Entity = env.scene["robot"]

    joint_order = cfg.joint_order
    sim_joint_ids = torch.tensor(robot.find_joints(joint_order, preserve_order=True)[0], device=device)
    columns = action_columns(env, joint_order)

    if args.stage == 1:
        params = PaceJointParams(cfg.bounds_params.to(device), joint_order)
        data_files = [PROJECT_ROOT / "data" / cfg.data_dir]
        log_dir = PROJECT_ROOT / "logs" / "pace" / cfg.robot_name
        tau_weight = 0.0
    else:
        if args.stage1_run is None:
            raise ValueError("Stage 2 needs --stage1-run.")
        means = sorted(args.stage1_run.glob("mean_*.pt"), key=lambda p: int(re.findall(r"\d+", p.stem)[0]))
        print(f"[INFO]: Stage 1 parameters frozen from {means[-1]}")
        params = EnvelopeParams(
            cfg.envelope.bounds_params.to(device),
            cfg.envelope.groups,
            joint_order,
            torch.load(means[-1]).float(),
        )
        data_files = [PROJECT_ROOT / "data" / d for d in cfg.envelope.data_dirs]
        log_dir = PROJECT_ROOT / "logs" / "pace" / cfg.robot_name / "stage2"
        tau_weight = cfg.envelope.lam

    if args.data is not None:
        data_files = find_recordings(args.data)

    print(f"[INFO]: Fitting {', '.join(str(f) for f in data_files)}")

    recordings = [load_recording(f) for f in data_files]
    for data_file, recording in zip(data_files, recordings, strict=True):
        if list(recording.get("joint_order", joint_order)) != joint_order:
            raise ValueError(f"{data_file} has joint order {recording['joint_order']}, expected {joint_order}")
        if "imu_rpy" in recording:
            roll, pitch = (float(a) for a in recording["imu_rpy"][:2])
            print(f"[INFO]: {data_file.name}: base roll {roll:+.4f} rad, pitch {pitch:+.4f} rad")
        else:
            print(f"[INFO]: {data_file.name}: no imu_rpy, base level")
    # the recordings back to back; the torque term of the loss (stage 2) needs the torque estimate
    keys = ["time", "des_dof_pos", "dof_pos"] + (["tau_est"] if tau_weight else [])
    data = {key: torch.cat([recording[key] for recording in recordings]) for key in keys}
    lengths = [len(recording["time"]) for recording in recordings]
    first_samples = [sum(lengths[:i]) for i in range(len(recordings))]

    target_dof_pos = data["des_dof_pos"].to(device)
    measured_dof_pos = data["dof_pos"].to(device)
    measured_tau = data["tau_est"].to(device) if tau_weight else None

    time_steps = target_dof_pos.shape[0]
    sim_dt = env.physics_dt

    def start_recording(index: int) -> None:
        """Gains of recording ``index``, its base tilt and measured first pose, with the delay buffers cleared."""
        recording = recordings[index]
        write_base_tilt(robot, recording.get("imu_rpy"))
        # PD gains used during the recording, if stored (older chirp files keep the actuator config gains)
        if "kp" in recording:
            write_pd_gains(robot, recording["kp"].to(device), recording["kd"].to(device), sim_joint_ids)
        initial_dof_pos = measured_dof_pos[first_samples[index], :].unsqueeze(0).repeat(env.num_envs, 1)
        opt.update_simulator(env, robot, sim_joint_ids, initial_dof_pos)

    opt = CMAESOptimizer(
        params=params,
        population_size=args.num_envs,
        log_dir=log_dir,
        joint_order=joint_order,
        max_iteration=args.cmaes.max_iteration,
        data=data,
        device=device,
        epsilon=args.cmaes.epsilon,
        sigma=args.cmaes.sigma,
        save_interval=args.cmaes.save_interval,
        save_optimization_process=args.cmaes.save_optimization_process,
        tau_weight=tau_weight,
    )

    env.reset()
    if args.c_omega:  # actuator resets keep it
        c_omega = c_omega_per_joint(joint_order, args.c_omega).to(device)
        write_c_omega(robot, c_omega.unsqueeze(0).repeat(env.num_envs, 1), sim_joint_ids)
        print(f"[INFO]: c_omega {args.c_omega} V s/rad in place of the robot defaults")
    actions = torch.zeros(env.num_envs, env.action_manager.total_action_dim, device=device)
    counter = 0
    while True:
        if counter in first_samples:
            start_recording(first_samples.index(counter))
        with torch.inference_mode():
            opt.tell(
                robot.data.joint_pos[:, sim_joint_ids],
                measured_dof_pos[counter, :].unsqueeze(0).repeat(env.num_envs, 1),
            )
            actions[:, columns] = target_dof_pos[counter, :]
            env.step(actions)
            if measured_tau is not None:
                opt.tell_torque(read_delayed_effort(robot, sim_joint_ids), measured_tau[counter, :].unsqueeze(0))
            counter += 1
            if counter % 400 == 0:
                print(
                    f"[INFO]: Step {counter * sim_dt:.1f} / {time_steps * sim_dt:.1f} seconds"
                    f" ({counter / time_steps * 100:.1f} %)",
                    flush=True,
                )
            if counter >= time_steps:
                print("[INFO]: Reached the end of the trajectory, exiting.")
                counter = 0
                opt.evolve()
                if opt.finished():
                    break
                env.reset()
    opt.close()
    env.close()
