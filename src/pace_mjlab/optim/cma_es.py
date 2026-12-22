# © 2025 ETH Zurich, Robotic Systems Lab
# Author: Filip Bjelonic
# Licensed under the Apache License 2.0
# Ported to mjlab from pace-sim2real: the simulator writes take the env and the entity; type fixes.

from __future__ import annotations

import os
from datetime import datetime

import cmaes
import torch
from torch.utils.tensorboard import SummaryWriter as TensorboardSummaryWriter

from .parameterization import EnvelopeParams, PaceJointParams


def make_run_dir(root: str | os.PathLike, now: datetime) -> str:
    """Create and return a new run directory ``root/YY_MM_DD_hh-mm-ss``, with ``_1``, ``_2``, ... appended if taken.

    Each name is claimed by creating it, so fits started in the same second never share a directory.
    """
    os.makedirs(root, exist_ok=True)
    base = os.path.join(root, now.strftime("%y_%m_%d_%H-%M-%S"))
    path, n = base, 0
    while True:
        try:
            os.mkdir(path)
            return path
        except FileExistsError:
            n += 1
            path = f"{base}_{n}"


class CMAESOptimizer:
    def __init__(
        self,
        params: PaceJointParams | EnvelopeParams,
        population_size,
        log_dir,
        joint_order,
        max_iteration,
        data,
        device,
        epsilon=None,
        sigma=0.5,
        save_interval=10,
        save_optimization_process=False,
        tau_weight=0.0,
    ):

        self.joint_order = joint_order
        self.max_iteration = max_iteration
        self.epsilon = epsilon
        self.save_interval = save_interval
        self.device = device
        self.save_optimization_process = save_optimization_process
        self.params_layout = params
        self.tau_weight = tau_weight  # lambda of the torque term, 0 for PACE's position-only loss
        bounds = params.bounds
        assert bounds is not None
        self._timer_start = datetime.now()  # timer for logging purposes

        log_dir = make_run_dir(log_dir, datetime.now())
        self.writer = TensorboardSummaryWriter(log_dir=log_dir)
        torch.save(
            {
                "bounds": bounds,
                "joint_order": joint_order,
                "dof_pos": data["dof_pos"],
                "des_dof_pos": data["des_dof_pos"],
                "time": data["time"],
            },
            log_dir + "/config.pt",
        )

        self.bounds = bounds

        bounds_normalized = torch.ones_like(bounds)
        bounds_normalized[:, 0] *= -1
        mean_normalized = torch.zeros_like(bounds[:, 0])

        self.optimizer = cmaes.CMA(
            mean=mean_normalized.cpu().numpy(),
            sigma=sigma,
            bounds=bounds_normalized.cpu().numpy(),
            seed=0,
            population_size=population_size,
        )

        self.scores_counter = 0
        self.iteration_counter = 0

        self.scores = torch.zeros(population_size, device=device)
        self.scores_buffer = torch.zeros((max_iteration, population_size), device=device)
        self.sim_dof_pos_buffer = torch.zeros(
            (population_size, data["dof_pos"].shape[0], len(joint_order)), device=device
        )

        self.params = torch.zeros((population_size, bounds.shape[0]), device=device)
        self.sim_params = torch.zeros_like(self.params)
        if save_optimization_process:
            self.sim_params_buffer = torch.zeros((max_iteration, population_size, bounds.shape[0]), device=device)

        self._reset_population()
        print("CMA-ES optimizer initialized.")
        print("Current iteration: ", self.iteration_counter)

    def ask(self):
        return self.optimizer.ask()

    def tell(self, sim_dof_pos, real_dof_pos):
        self.scores += torch.sum(
            torch.square(sim_dof_pos - real_dof_pos - self.params_layout.encoder_bias(self.sim_params)), dim=1
        )
        self.sim_dof_pos_buffer[:, self.scores_counter, :] = sim_dof_pos
        self.scores_counter += 1

    def tell_torque(self, sim_tau, real_tau):
        """Torque term of the loss, lambda * (tau_est - tau_sim)^2 per sample; call once per tell."""
        self.scores += self.tau_weight * torch.sum(torch.square(real_tau - sim_tau), dim=1)

    def evolve(self):
        self.scores /= self.scores_counter
        self.scores_buffer[self.iteration_counter, :] = self.scores
        if self.save_optimization_process:
            self.sim_params_buffer[self.iteration_counter, :, :] = self.sim_params
        solutions = []
        for i in range(self.optimizer.population_size):
            solutions.append((self.params[i].cpu().numpy(), self.scores[i].item()))
        self.optimizer.tell(solutions)
        if self.save_interval > 0 and self.iteration_counter % self.save_interval == 0:
            self.save_checkpoint(
                self._params_to_sim_params(torch.tensor(self.optimizer._mean, device=self.device)),
                self.iteration_counter,
            )
        self._print_iteration()

        self._reset_population()

        self.scores = torch.zeros_like(self.scores)
        self.scores_counter = 0
        self.iteration_counter += 1
        print("CMA-ES optimizer iteration: ", self.iteration_counter)

    def finished(self):
        finished = self.max_iteration <= self.iteration_counter
        diff_score = (
            self.scores_buffer[self.iteration_counter - 1, :].max()
            - self.scores_buffer[self.iteration_counter - 1, :].min()
        ) / self.scores_buffer[self.iteration_counter - 1, :].min()
        finished = finished or (self.epsilon is not None and diff_score < self.epsilon)
        if finished:
            print("CMA-ES optimization finished.")
            self.save_checkpoint(
                self._params_to_sim_params(torch.tensor(self.optimizer._mean, device=self.device)),
                self.iteration_counter - 1,
                finished=True,
            )
        return finished

    def _reset_population(self):
        for i in range(self.optimizer.population_size):
            self.params[i, :] = torch.tensor(self.optimizer.ask(), device=self.device)
        self.sim_params = self._params_to_sim_params(self.params)

    def update_simulator(self, env, entity, joint_ids, initial_position):
        self.params_layout.apply(env, entity, joint_ids, initial_position, self.sim_params)

    def _print_iteration(self):
        min_score = torch.min(self.scores)
        max_score = torch.max(self.scores)
        min_index = torch.argmin(self.scores)
        print("Max score: ", max_score.item())
        print("Min score: ", min_score.item(), " at index: ", min_index.item())
        self.params_layout.print_best(self.sim_params, int(min_index.item()))
        print(f"Elapsed time: {(datetime.now() - self._timer_start).total_seconds():.1f} seconds")
        self._timer_start = datetime.now()
        self._log()

    def _params_to_sim_params(self, params):
        sim_params = (params + 1.0) / 2.0  # change range from 0 to 1
        sim_params = self.bounds[:, 0] + sim_params * (
            self.bounds[:, 1] - self.bounds[:, 0]
        )  # range from lower to upper bound
        return sim_params

    def get_best_sim_params(self):
        best_params = torch.tensor(self.optimizer._mean)
        return self._params_to_sim_params(best_params)

    def _log(self):
        min_score, min_score_index = torch.min(self.scores, dim=0)
        max_score, _ = torch.max(self.scores, dim=0)
        self.params_layout.log(self.writer, self.sim_params, int(min_score_index.item()), self.iteration_counter)

        self.writer.add_scalar("0_Episode/score", min_score.item(), self.iteration_counter)
        self.writer.add_scalar("0_Episode/max_score", max_score.item(), self.iteration_counter)
        self.writer.add_scalar("0_Episode/diff_score", (max_score - min_score) / min_score, self.iteration_counter)

    def save_checkpoint(self, mean, iteration, finished=False):
        min_index = torch.argmin(self.scores_buffer[iteration, :])
        best_traj = self.sim_dof_pos_buffer[min_index].detach().clone()
        best_traj = best_traj.cpu()
        torch.save(best_traj, os.path.join(self.writer.log_dir, "best_trajectory.pt"))
        torch.save(mean, os.path.join(self.writer.log_dir, "mean_" + f"{iteration:03}" + ".pt"))
        if finished and self.save_optimization_process:
            torch.save(
                {
                    "params_buffer": self.sim_params_buffer,
                    "scores_buffer": self.scores_buffer,
                },
                os.path.join(self.writer.log_dir, "progress.pt"),
            )

    def close(self):
        self.writer.close()
