import math
import random
from dataclasses import dataclass
from typing import Callable, List, Sequence, Tuple

import numpy as np


@dataclass
class PSOResult:
    best_position: np.ndarray
    best_score: float
    best_iteration: int
    history: List[float]


class ParticleSwarmOptimizer:
    """
    Minimal Particle Swarm Optimizer for continuous spaces.

    The optimizer minimizes the provided objective function.
    """

    def __init__(
        self,
        objective_fn: Callable[[np.ndarray], float],
        bounds: Sequence[Tuple[float, float]],
        num_particles: int = 16,
        num_iterations: int = 40,
        inertia_weight: float = 0.7,
        cognitive_coeff: float = 1.5,
        social_coeff: float = 1.5,
        seed: int | None = 42,
        velocity_clamp: float | None = None,
        early_stopping_rounds: int | None = 10,
        early_stopping_tol: float = 1e-6,
    ) -> None:
        self.objective_fn = objective_fn
        self.bounds = np.array(bounds, dtype=float)
        self.num_particles = int(num_particles)
        self.num_iterations = int(num_iterations)
        self.w = float(inertia_weight)
        self.c1 = float(cognitive_coeff)
        self.c2 = float(social_coeff)
        self.rng = np.random.default_rng(seed)
        self.velocity_clamp = velocity_clamp
        self.early_stopping_rounds = early_stopping_rounds
        self.early_stopping_tol = early_stopping_tol

        if self.bounds.ndim != 2 or self.bounds.shape[1] != 2:
            raise ValueError("bounds must be a sequence of (low, high) pairs")

        self.dim = self.bounds.shape[0]

    def _initialize(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        low = self.bounds[:, 0]
        high = self.bounds[:, 1]

        positions = self.rng.uniform(low, high, size=(self.num_particles, self.dim))
        # Start with small random velocities relative to search range
        vel_scale = (high - low) * 0.1
        velocities = self.rng.uniform(-vel_scale, vel_scale, size=(self.num_particles, self.dim))

        personal_best_pos = positions.copy()
        personal_best_scores = np.array([np.inf] * self.num_particles, dtype=float)

        # Evaluate initial positions
        for i in range(self.num_particles):
            personal_best_scores[i] = self.objective_fn(positions[i])

        global_best_idx = int(np.argmin(personal_best_scores))
        global_best_pos = personal_best_pos[global_best_idx].copy()
        global_best_score = float(personal_best_scores[global_best_idx])

        return positions, velocities, personal_best_pos, personal_best_scores, global_best_pos, global_best_score

    def optimize(self) -> PSOResult:
        (
            positions,
            velocities,
            personal_best_pos,
            personal_best_scores,
            global_best_pos,
            global_best_score,
        ) = self._initialize()

        best_iter = 0
        history: list[float] = [global_best_score]
        no_improve_iters = 0

        for it in range(1, self.num_iterations + 1):
            r1 = self.rng.random(size=(self.num_particles, self.dim))
            r2 = self.rng.random(size=(self.num_particles, self.dim))

            # Velocity update
            cognitive = self.c1 * r1 * (personal_best_pos - positions)
            social = self.c2 * r2 * (global_best_pos - positions)
            velocities = self.w * velocities + cognitive + social

            if self.velocity_clamp is not None:
                v_max = float(self.velocity_clamp)
                np.clip(velocities, -v_max, v_max, out=velocities)

            # Position update and boundary handling
            positions += velocities
            low = self.bounds[:, 0]
            high = self.bounds[:, 1]
            np.clip(positions, low, high, out=positions)

            # Evaluate and update personal/global bests
            for i in range(self.num_particles):
                score = self.objective_fn(positions[i])
                if score < personal_best_scores[i]:
                    personal_best_scores[i] = score
                    personal_best_pos[i] = positions[i].copy()

            current_best_idx = int(np.argmin(personal_best_scores))
            current_best_score = float(personal_best_scores[current_best_idx])
            if current_best_score + self.early_stopping_tol < global_best_score:
                global_best_score = current_best_score
                global_best_pos = personal_best_pos[current_best_idx].copy()
                best_iter = it
                no_improve_iters = 0
            else:
                no_improve_iters += 1

            history.append(global_best_score)

            if (
                self.early_stopping_rounds is not None
                and no_improve_iters >= int(self.early_stopping_rounds)
            ):
                break

        return PSOResult(
            best_position=global_best_pos,
            best_score=global_best_score,
            best_iteration=best_iter,
            history=history,
        )
