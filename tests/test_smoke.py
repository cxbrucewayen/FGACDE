"""Smoke tests for the standalone FGACDE release."""

from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fgacde import FGACDE


def sphere(x: np.ndarray) -> float:
    return float(np.dot(x, x))


def run_sphere(seed: int):
    dim = 4
    optimiser = FGACDE(
        dim=dim,
        lb=np.full(dim, -5.0),
        ub=np.full(dim, 5.0),
        pop_size=12,
        max_fes=96,
        seed=seed,
    )
    return optimiser.optimize(sphere)


def test_public_name_and_result_structure() -> None:
    result = run_sphere(seed=11)
    assert FGACDE.__name__ == "FGACDE"
    assert np.isfinite(result.best_fitness)
    assert result.best_position.shape == (4,)
    assert len(result.convergence_curve) == len(result.convergence_fes)
    assert result.convergence_fes[-1] == result.total_fes


def test_evaluation_budget_is_exact() -> None:
    dim = 3
    max_fes = 73
    result = FGACDE(
        dim=dim,
        lb=np.full(dim, -2.0),
        ub=np.full(dim, 2.0),
        pop_size=10,
        max_fes=max_fes,
        seed=5,
    ).optimize(sphere)
    assert result.total_fes == max_fes
    assert max(result.convergence_fes) == max_fes


def test_every_evaluated_candidate_respects_bounds() -> None:
    dim = 5
    lb = np.full(dim, -0.25)
    ub = np.full(dim, 0.25)
    seen: list[np.ndarray] = []

    def bounded_objective(x: np.ndarray) -> float:
        candidate = np.asarray(x, dtype=float)
        assert np.all(candidate >= lb)
        assert np.all(candidate <= ub)
        seen.append(candidate.copy())
        return float(np.dot(candidate, candidate))

    max_fes = 121
    result = FGACDE(
        dim=dim,
        lb=lb,
        ub=ub,
        pop_size=14,
        max_fes=max_fes,
        seed=17,
    ).optimize(bounded_objective)
    assert len(seen) == max_fes
    assert result.total_fes == max_fes


def test_same_seed_repeats_and_different_seed_changes() -> None:
    first = run_sphere(seed=23)
    repeated = run_sphere(seed=23)
    changed = run_sphere(seed=24)

    assert first.best_fitness == repeated.best_fitness
    assert np.array_equal(first.best_position, repeated.best_position)
    assert first.convergence_curve == repeated.convergence_curve
    assert first.convergence_fes == repeated.convergence_fes

    assert not np.array_equal(first.best_position, changed.best_position)
    assert first.convergence_curve != changed.convergence_curve


def test_zero_fitness_range_has_no_nan() -> None:
    dim = 4

    def constant_objective(x: np.ndarray) -> float:
        return 1.0

    result = FGACDE(
        dim=dim,
        lb=np.full(dim, -1.0),
        ub=np.full(dim, 1.0),
        pop_size=10,
        max_fes=80,
        seed=31,
    ).optimize(constant_objective)

    assert result.total_fes == 80
    assert result.best_fitness == 1.0
    assert np.all(np.isfinite(result.best_position))
    assert np.all(np.isfinite(np.asarray(result.convergence_curve)))
