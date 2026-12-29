# Author: Grigorii Sizikov
# Licensed under the Apache License 2.0

from pathlib import Path

import pytest
import torch

from pace_mjlab.excitation import ExcitationTypes
from pace_mjlab.recording import JOINT_SIGNALS, find_recordings, load_recording
from pace_mjlab.robot import JOINT_ORDER


def _write_recording(tmp_path: Path, signals: tuple[str, ...] = JOINT_SIGNALS, extra_toml: str = "") -> Path:
    """Two ticks, columns shuffled (tau_est first), value of signal s, joint j, tick i = 100 s + j + i / 10."""
    names = [f"{signal}/{joint}" for signal in reversed(signals) for joint in JOINT_ORDER]
    rows = [
        [str(i * 0.002)]
        + [str(100 * JOINT_SIGNALS.index(n.split("/")[0]) + JOINT_ORDER.index(n.split("/")[1]) + i / 10) for n in names]
        for i in range(2)
    ]
    csv_path = tmp_path / "chirp_0.csv"
    csv_path.write_text("\n".join(",".join(row) for row in [["time", *names], *rows]) + "\n")
    kp = ", ".join(["60.0"] * len(JOINT_ORDER))
    kd = ", ".join(["2.0"] * len(JOINT_ORDER))
    joints = ", ".join(f'"{joint}"' for joint in JOINT_ORDER)
    csv_path.with_suffix(".toml").write_text(
        f'excitation = "chirp"\nduration = 20.0\njoint_order = [{joints}]\nkp = [{kp}]\nkd = [{kd}]\n' + extra_toml
    )
    return csv_path


def test_load_csv_recording(tmp_path: Path) -> None:
    recording = load_recording(_write_recording(tmp_path))

    torch.testing.assert_close(recording["time"], torch.tensor([0.0, 0.002]))
    for s, signal in enumerate(JOINT_SIGNALS):
        expected = 100 * s + torch.arange(len(JOINT_ORDER)).float() + torch.tensor([[0.0], [0.1]])
        assert recording[signal].dtype == torch.float32
        torch.testing.assert_close(recording[signal], expected)
    torch.testing.assert_close(recording["kp"], torch.full((len(JOINT_ORDER),), 60.0))
    torch.testing.assert_close(recording["kd"], torch.full((len(JOINT_ORDER),), 2.0))
    assert recording["excitation"] == ExcitationTypes.CHIRP
    assert recording["joint_order"] == list(JOINT_ORDER)
    assert "imu_rpy" not in recording  # older sidecars have no orientation


def test_load_csv_recording_imu_rpy(tmp_path: Path) -> None:
    recording = load_recording(_write_recording(tmp_path, extra_toml="imu_rpy = [0.04, -0.01, 1.5]  # comment\n"))
    torch.testing.assert_close(recording["imu_rpy"], torch.tensor([0.04, -0.01, 1.5]))


def test_load_csv_recording_missing_column(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="misses columns"):
        load_recording(_write_recording(tmp_path, signals=("dof_pos", "des_dof_pos", "dof_vel")))


def test_load_partial_recording_drops_the_cut_row(tmp_path: Path) -> None:
    csv_path = _write_recording(tmp_path)
    part = tmp_path / "chirp_0.csv.part"
    text = csv_path.read_text()
    part.write_text(text + text.splitlines()[-1][:20])  # a third row cut while written
    csv_path.unlink()

    recording = load_recording(part)
    torch.testing.assert_close(recording["time"], torch.tensor([0.0, 0.002]))


def test_find_recordings_expands_folders(tmp_path: Path) -> None:
    folder = tmp_path / "train"
    folder.mkdir()
    for name in ("step_1.csv", "chirp_1.csv.part", "chirp_1.toml", "chirp_0.csv", "chirp_0.toml", "sim.pt"):
        (folder / name).touch()
    single = tmp_path / "extra.csv"

    expected = [folder / name for name in ("chirp_0.csv", "chirp_1.csv.part", "sim.pt", "step_1.csv")]
    assert find_recordings([folder, single]) == [*expected, single]


def test_find_recordings_empty_folder(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="No recordings"):
        find_recordings([tmp_path])
