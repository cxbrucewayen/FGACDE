"""Run FGACDE on a fixed-seed sphere objective."""

from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fgacde import FGACDE


def sphere(x: np.ndarray) -> float:
    """Return the squared Euclidean norm of ``x``."""
    return float(np.dot(x, x))


def main() -> None:
    dim = 5
    optimiser = FGACDE(
        dim=dim,
        lb=np.full(dim, -5.0),
        ub=np.full(dim, 5.0),
        max_fes=500,
        seed=42,
    )
    result = optimiser.optimize(sphere)
    print(f"best_fitness={result.best_fitness:.12g}")
    print(f"best_position={result.best_position.tolist()}")
    print(f"total_fes={result.total_fes}")


if __name__ == "__main__":
    main()
