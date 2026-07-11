"""Minimal runtime support for the FGACDE reference implementation."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Callable

import numpy as np


@dataclass
class OptimizationResult:
    """Result of one optimisation run."""

    best_fitness: float
    best_position: np.ndarray
    convergence_curve: list[float]
    convergence_fes: list[int]
    total_fes: int
    wall_time: float = 0.0


class BaseAlgorithm(ABC):
    """Base class providing evaluation accounting and deterministic state."""

    def __init__(
        self,
        dim: int,
        lb: np.ndarray | list[float],
        ub: np.ndarray | list[float],
        pop_size: int,
        max_fes: int,
        seed: int,
    ) -> None:
        if dim <= 0:
            raise ValueError(f"dim must be positive, got {dim}")
        if pop_size <= 0:
            raise ValueError(f"pop_size must be positive, got {pop_size}")
        if max_fes <= 0:
            raise ValueError(f"max_fes must be positive, got {max_fes}")

        self.dim = dim
        self.lb = np.asarray(lb, dtype=float)
        self.ub = np.asarray(ub, dtype=float)
        self.pop_size = pop_size
        self.max_fes = max_fes
        self.seed = seed
        self.rng = np.random.RandomState(seed)
        self._fes: int = 0
        self._convergence: list[float] = []
        self._convergence_fes: list[int] = []
        self._best_fitness: float = np.inf
        self._best_position: np.ndarray | None = None

    @abstractmethod
    def optimize(self, func: Callable[[np.ndarray], float]) -> OptimizationResult:
        """Run the optimiser on ``func``."""
        ...

    def _evaluate(self, func: Callable[[np.ndarray], float], x: np.ndarray) -> float:
        fitness = func(x)
        self._fes += 1
        if fitness < self._best_fitness:
            self._best_fitness = fitness
            self._best_position = x.copy()
        return fitness

    def _record_convergence(self) -> None:
        self._convergence.append(self._best_fitness)
        self._convergence_fes.append(self._fes)

    def _init_population(self) -> np.ndarray:
        return self.rng.uniform(
            self.lb, self.ub, size=(self.pop_size, self.dim)
        )

    def _reset_state(self) -> None:
        self._fes = 0
        self._convergence = []
        self._convergence_fes = []
        self._best_fitness = np.inf
        self._best_position = None
        self.rng = np.random.RandomState(self.seed)

    @property
    def name(self) -> str:
        """Return the public algorithm name."""
        return self.__class__.__name__

    def get_params(self) -> dict:
        """Return the run parameters used by this instance."""
        return {
            "name": self.name,
            "dim": self.dim,
            "pop_size": self.pop_size,
            "max_fes": self.max_fes,
            "seed": self.seed,
        }

    def __repr__(self) -> str:
        return (
            f"{self.name}(dim={self.dim}, pop_size={self.pop_size}, "
            f"max_fes={self.max_fes}, seed={self.seed})"
        )
