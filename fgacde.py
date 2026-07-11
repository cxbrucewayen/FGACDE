"""FGACDE: Fitness-Gap Adaptive Crossover Differential Evolution.

The implementation combines fitness-gap-weighted mutation, Gram--Schmidt
basis-projection crossover (GBPX), progress-scheduled success-history
adaptation, an external archive, and midpoint boundary reflection. The
Gram--Schmidt construction used by GBPX is adopted and adapted from the work
of Takahama and Sakai cited by the accompanying paper.
"""

from __future__ import annotations

import time
from typing import Callable

import numpy as np

try:
    from .base import BaseAlgorithm, OptimizationResult
except ImportError:  # Support direct use from an unpacked repository.
    from base import BaseAlgorithm, OptimizationResult


class FGACDE(BaseAlgorithm):
    """Fitness-Gap Adaptive Crossover Differential Evolution.

    Parameters
    ----------
    dim : int
        Search space dimensionality.
    lb : array-like of shape (dim,)
        Lower bounds.
    ub : array-like of shape (dim,)
        Upper bounds.
    pop_size : int, optional
        Population size. Defaults to max(4, 10*dim).
    max_fes : int, default 10_000
        Maximum function evaluations.
    seed : int, default 42
        Random seed.
    H : int, default 5
        Size of the success-history memory for F and CR.
    """

    def __init__(
        self,
        dim: int,
        lb,
        ub,
        pop_size: int | None = None,
        max_fes: int = 10_000,
        seed: int = 42,
        H: int = 5,
    ) -> None:
        if pop_size is None:
            pop_size = max(4, 10 * dim)
        super().__init__(dim=dim, lb=lb, ub=ub, pop_size=pop_size, max_fes=max_fes, seed=seed)
        self.H = H

    def optimize(self, func: Callable[[np.ndarray], float]) -> OptimizationResult:
        self._reset_state()
        t0 = time.perf_counter()

        NP = self.pop_size
        D = self.dim
        H = self.H

        # Initialise the population and evaluate within the budget.
        pop = self._init_population()
        costs = np.empty(NP, dtype=float)
        for i in range(NP):
            if self._fes >= self.max_fes:
                break
            costs[i] = self._evaluate(func, pop[i])

        # Success-history memories.
        M_F = np.full(H, 0.5)
        M_CR = np.full(H, 0.5)
        k_mem = 0

        # Successful direction buffer in first-in-first-out order.
        Ld = min(D, NP)
        D_succ: list[np.ndarray] = []
        D_succ_delta: list[float] = []

        # Replaced parent positions used as difference donors.
        archive: list[np.ndarray] = []

        self._record_convergence()

        while self._fes < self.max_fes:
            rank = np.argsort(costs)
            f_best_val = costs[rank[0]]
            f_worst_val = costs[rank[-1]]
            f_range = f_worst_val - f_best_val + 1e-300

            S_F: list[float] = []
            S_CR: list[float] = []
            S_delta: list[float] = []
            new_D: list[np.ndarray] = []
            new_D_delta: list[float] = []

            for i in range(NP):
                if self._fes >= self.max_fes:
                    break

                x = pop[i]

                # Sample F_i from a Cauchy distribution centred on memory.
                r_idx = self.rng.randint(0, H)
                F_i = M_F[r_idx] + 0.1 * np.tan(np.pi * (self.rng.random() - 0.5))
                for _ in range(20):
                    if F_i > 0.01:
                        break
                    F_i = M_F[r_idx] + 0.1 * np.tan(np.pi * (self.rng.random() - 0.5))
                if F_i <= 0.01:
                    F_i = 0.5
                F_i = min(F_i, 1.0)

                # Sample CR_i from a Gaussian distribution centred on memory.
                CR_i = float(np.clip(M_CR[r_idx] + 0.1 * self.rng.randn(), 0.0, 1.0))

                # Select a guide from a progress-dependent elite pool.
                progress = self._fes / self.max_fes
                p_rate = max(2 / NP, 0.25 * (1 - progress) ** 2 + 0.05)
                p_size = max(2, round(p_rate * NP))
                pbest_pool = rank[:p_size]
                pbest_idx = pbest_pool[self.rng.randint(0, len(pbest_pool))]
                x_pbest = pop[pbest_idx]

                # Select r1 from the population with r1 != i.
                cands_r1 = np.delete(np.arange(NP), i)
                r1 = cands_r1[self.rng.randint(0, len(cands_r1))]
                x_r1 = pop[r1]

                # Select r2 from the population and archive with distinct indices.
                n_arch = len(archive)
                pool_size = NP + n_arch
                r2 = self.rng.randint(0, pool_size)
                max_tries = pool_size * 3 + 10
                tries = 0
                while (r2 == i or r2 == r1) and tries < max_tries:
                    r2 = self.rng.randint(0, pool_size)
                    tries += 1
                if r2 < NP:
                    x_r2 = pop[r2]
                else:
                    x_r2 = archive[r2 - NP]

                # Scale elite attraction by the normalised fitness gap.
                phi_i = np.clip((costs[i] - f_best_val) / f_range, 0.0, 1.0)
                v = x + F_i * (x_pbest - x) * (1.0 + 0.5 * phi_i) + F_i * (x_r1 - x_r2)

                # Return violated mutant coordinates by midpoint reflection.
                lo_mask = v < self.lb
                hi_mask = v > self.ub
                v[lo_mask] = (x[lo_mask] + self.lb[lo_mask]) / 2.0
                v[hi_mask] = (x[hi_mask] + self.ub[hi_mask]) / 2.0

                # Use GBPX after the successful direction buffer is ready.
                n_succ = len(D_succ)
                use_gbpx = False
                if n_succ >= 2:
                    p_ob = min(0.85, n_succ / Ld)
                    if self.rng.random() < p_ob:
                        use_gbpx = True

                if use_gbpx:
                    # Form a Gram--Schmidt basis from two successful directions.
                    best_d_idx = int(np.argmax(D_succ_delta))
                    d1 = D_succ[best_d_idx]
                    norm_d1 = np.linalg.norm(d1)

                    if norm_d1 > 1e-300:
                        e1 = d1 / norm_d1
                        dots_abs = np.array([abs(np.dot(D_succ[kk], e1)) for kk in range(n_succ)],
                                            dtype=float)
                        dots_abs[best_d_idx] = np.inf
                        min_dot_idx = int(np.argmin(dots_abs))
                        d2 = D_succ[min_dot_idx]
                        d2_orth = d2 - np.dot(d2, e1) * e1
                        norm_d2_orth = np.linalg.norm(d2_orth)
                        has_e2 = norm_d2_orth > 1e-300
                        e2 = d2_orth / norm_d2_orth if has_e2 else np.zeros(D)

                        diff_v = v - x
                        comp1 = float(np.dot(diff_v, e1))
                        comp2 = float(np.dot(diff_v, e2)) if has_e2 else 0.0
                        if has_e2:
                            residual = diff_v - comp1 * e1 - comp2 * e2
                        else:
                            residual = diff_v - comp1 * e1

                        j0 = self.rng.randint(0, D)
                        accept1 = self.rng.random() <= CR_i
                        accept2 = (self.rng.random() <= CR_i) if has_e2 else False
                        accept_r = self.rng.random() <= CR_i * 0.3

                        if has_e2:
                            z = x + (comp1 * e1 if accept1 else 0.0) + \
                                (comp2 * e2 if accept2 else 0.0) + \
                                (residual if accept_r else 0.0)
                        else:
                            z = x + (comp1 * e1 if accept1 else 0.0) + \
                                (residual if accept_r else 0.0)
                        z[j0] = v[j0]
                    else:
                        # Fall back to binomial crossover for a degenerate basis.
                        j0 = self.rng.randint(0, D)
                        mask = self.rng.random(D) <= CR_i
                        mask[j0] = True
                        z = np.where(mask, v, x)
                else:
                    j0 = self.rng.randint(0, D)
                    mask = self.rng.random(D) <= CR_i
                    mask[j0] = True
                    z = np.where(mask, v, x)

                # Keep the evaluated trial inside the search box.
                z = np.clip(z, self.lb, self.ub)

                z_cost = self._evaluate(func, z)
                if z_cost < costs[i]:
                    delta_f = costs[i] - z_cost
                    if len(archive) < NP:
                        archive.append(pop[i].copy())
                    else:
                        rep_idx = self.rng.randint(0, NP)
                        archive[rep_idx] = pop[i].copy()

                    S_F.append(F_i)
                    S_CR.append(CR_i)
                    S_delta.append(delta_f)

                    step_vec = z - pop[i]
                    new_D.append(step_vec.copy())
                    new_D_delta.append(delta_f)

                    pop[i] = z
                    costs[i] = z_cost

            for nd_vec, nd_delta in zip(new_D, new_D_delta):
                if len(D_succ) < Ld:
                    D_succ.append(nd_vec)
                    D_succ_delta.append(nd_delta)
                else:
                    D_succ.pop(0)
                    D_succ_delta.pop(0)
                    D_succ.append(nd_vec)
                    D_succ_delta.append(nd_delta)

            # Update one memory entry when the generation has successes.
            if S_F:
                s_delta_arr = np.array(S_delta, dtype=float)
                w = s_delta_arr / (s_delta_arr.sum() + 1e-300)
                s_F_arr = np.array(S_F, dtype=float)
                s_CR_arr = np.array(S_CR, dtype=float)

                progress_now = self._fes / self.max_fes
                c_lr = 0.1 + 0.2 * progress_now
                lehmer_F = np.sum(w * s_F_arr ** 2) / (np.sum(w * s_F_arr) + 1e-300)
                mean_CR = np.sum(w * s_CR_arr)
                M_F[k_mem] = (1 - c_lr) * M_F[k_mem] + c_lr * lehmer_F
                M_CR[k_mem] = (1 - c_lr) * M_CR[k_mem] + c_lr * mean_CR
                k_mem = (k_mem + 1) % H

            self._record_convergence()

        return OptimizationResult(
            best_fitness=self._best_fitness,
            best_position=self._best_position.copy() if self._best_position is not None else np.zeros(D),
            convergence_curve=self._convergence,
            convergence_fes=self._convergence_fes,
            total_fes=self._fes,
            wall_time=time.perf_counter() - t0,
        )
