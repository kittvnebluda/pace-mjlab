# Author: Grigorii Sizikov
# Licensed under the Apache License 2.0

"""Load PACE recordings: ``.pt`` files from ``collect`` or ``.csv`` files from the real-robot recorder.

A ``.csv`` recording has a header row and one row per control tick: ``time``, then ``dof_pos/<joint>``,
``des_dof_pos/<joint>``, ``dof_vel/<joint>`` and ``tau_est/<joint>`` per joint. Its sidecar ``<stem>.toml`` holds
``excitation``, ``joint_order``, ``kp`` and ``kd``, and optionally ``imu_rpy``, the base roll, pitch and yaw [rad]
at the run start (recordings from 2026-12-23 on); other keys are ignored.
"""

import csv
import tomllib
from pathlib import Path
from typing import Any

import numpy as np
import torch

from pace_mjlab.excitation import ExcitationTypes

JOINT_SIGNALS = ("dof_pos", "des_dof_pos", "dof_vel", "tau_est")
"""Per-joint signals of a recording, each (num_steps, len(joint_order))."""


PARTIAL_SUFFIX = ".csv.part"
"""A recording the real-robot recorder was still writing when it died, with its sidecar ``<stem>.toml``."""

RECORDING_SUFFIXES = (".pt", ".csv", PARTIAL_SUFFIX)
"""File name endings :func:`load_recording` reads."""


def find_recordings(paths: list[Path]) -> list[Path]:
    """``paths`` with each folder replaced by the recordings directly in it, sorted by name; files are kept as given."""
    files: list[Path] = []
    for path in paths:
        if not path.is_dir():
            files.append(path)
            continue
        found = sorted(p for p in path.iterdir() if p.is_file() and p.name.endswith(RECORDING_SUFFIXES))
        if not found:
            raise FileNotFoundError(f"No recordings ({', '.join(RECORDING_SUFFIXES)}) in {path}")
        files.extend(found)
    return files


def load_recording(path: Path) -> dict[str, Any]:
    """The recording at ``path`` in the dict shape ``collect`` saves; ``.csv`` is read with its ``.toml`` sidecar.

    ``<stem>.csv.part`` (an interrupted recording) is read up to its last complete row, with ``<stem>.toml``.
    """
    if path.name.endswith(PARTIAL_SUFFIX):
        return load_csv_recording(path, sidecar=path.with_name(path.name.removesuffix(PARTIAL_SUFFIX) + ".toml"))
    if path.suffix == ".csv":
        return load_csv_recording(path)
    return torch.load(path)


def load_csv_recording(path: Path, sidecar: Path | None = None) -> dict[str, Any]:
    """A real-robot ``.csv`` recording and its sidecar (default ``<stem>.toml``), columns selected by header name.

    Returns float32 tensors ``time`` (N,), ``dof_pos``, ``des_dof_pos``, ``dof_vel``, ``tau_est`` (N, 12), ``kp``,
    ``kd`` (12,), ``imu_rpy`` (3,) if the sidecar has it, and ``excitation`` and ``joint_order``.
    """
    sidecar = path.with_suffix(".toml") if sidecar is None else sidecar
    if not sidecar.is_file():
        raise FileNotFoundError(f"{path} needs its sidecar {sidecar}")
    with sidecar.open("rb") as f:
        meta = tomllib.load(f)
    missing_keys = [key for key in ("excitation", "joint_order", "kp", "kd") if key not in meta]
    if missing_keys:
        raise ValueError(f"{sidecar} misses keys {missing_keys}")
    joint_order = [str(name) for name in meta["joint_order"]]
    if "imu_rpy" in meta and len(meta["imu_rpy"]) != 3:
        raise ValueError(f"{sidecar}: imu_rpy has {len(meta['imu_rpy'])} values, expected roll, pitch, yaw")
    for key in ("kp", "kd"):
        if len(meta[key]) != len(joint_order):
            raise ValueError(f"{sidecar}: {key} has {len(meta[key])} values, joint_order has {len(joint_order)}")

    with path.open(newline="") as f:
        header = next(csv.reader(f))
    index = {name.strip(): i for i, name in enumerate(header)}
    wanted = ["time"] + [f"{signal}/{joint}" for signal in JOINT_SIGNALS for joint in joint_order]
    missing_columns = [name for name in wanted if name not in index]
    if missing_columns:
        raise ValueError(f"{path} misses columns {missing_columns}")

    lines = path.read_text().splitlines(keepends=True)[1:]
    if path.name.endswith(PARTIAL_SUFFIX) and lines and not lines[-1].endswith("\n"):
        lines = lines[:-1]  # the row being written when the recorder died
    if not lines:
        raise ValueError(f"{path} has no rows")
    values = np.loadtxt(lines, delimiter=",", dtype=np.float32, ndmin=2).reshape(len(lines), -1)
    if values.shape[1] != len(header):
        raise ValueError(f"{path} has {values.shape[1]} values per row, header has {len(header)} columns")

    def columns(names: list[str]) -> torch.Tensor:
        return torch.from_numpy(np.ascontiguousarray(values[:, [index[name] for name in names]]))

    recording: dict[str, Any] = {"time": columns(["time"])[:, 0]}
    for signal in JOINT_SIGNALS:
        recording[signal] = columns([f"{signal}/{joint}" for joint in joint_order])
    recording["kp"] = torch.tensor(meta["kp"], dtype=torch.float32)
    recording["kd"] = torch.tensor(meta["kd"], dtype=torch.float32)
    if "imu_rpy" in meta:
        recording["imu_rpy"] = torch.tensor(meta["imu_rpy"], dtype=torch.float32)
    recording["excitation"] = ExcitationTypes(meta["excitation"])
    recording["joint_order"] = joint_order
    return recording
