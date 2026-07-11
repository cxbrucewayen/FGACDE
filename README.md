# FGACDE

FGACDE is the original Python reference implementation of Fitness-Gap
Adaptive Crossover Differential Evolution described in the accompanying
paper. This compact release contains the optimiser, its minimal runtime
support, a fixed-seed example, and smoke tests. It is not the complete
multi-method benchmark platform and does not include the CEC or UAV data used
to produce the paper tables.

## Requirements

- Python 3.10 or later
- NumPy
- pytest for the included smoke tests

## Installation

From an extracted copy of this directory, create a clean environment and
install the declared dependencies.

Windows PowerShell:

```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe examples\quick_start.py
.\.venv\Scripts\python.exe -m pytest -q
```

On systems where `python3` is Python 3.10 or later:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python examples/quick_start.py
.venv/bin/python -m pytest -q
```

## Quick start

```python
import numpy as np

from fgacde import FGACDE


def sphere(x: np.ndarray) -> float:
    return float(np.dot(x, x))


dim = 5
optimiser = FGACDE(
    dim=dim,
    lb=np.full(dim, -5.0),
    ub=np.full(dim, 5.0),
    max_fes=500,
    seed=42,
)
result = optimiser.optimize(sphere)
print(result.best_fitness)
print(result.best_position)
print(result.total_fes)
```

The result object contains the best objective value and vector, the
generation-level convergence values and their evaluation checkpoints, the
total number of objective evaluations, and measured wall time.

## Algorithm components

| Paper component | Implementation role |
| --- | --- |
| Fitness-gap weighting | Scales the current-to-pbest attraction by the clipped normalised fitness gap. |
| Gram--Schmidt basis-projection crossover (GBPX) | Recombines a mutant along up to two successful directions and a residual component. |
| Progress-scheduled memory learning rate | Increases the successful-parameter memory update rate with the consumed evaluation budget. |
| External archive | Reuses replaced parents as difference-vector donors. |

The Gram--Schmidt construction in GBPX is adopted and adapted from the
rotation-invariant crossover of Tetsuyuki Takahama and Setsuko Sakai cited in
the accompanying paper. No third-party source code is included in this
release.

## Parameters and bounds

`dim`, `lb`, and `ub` define the box-constrained objective. `pop_size` defaults
to `max(4, 10 * dim)`, `max_fes` defaults to 10,000, `seed` defaults to 42,
and the success-history length `H` defaults to 5. The objective must accept a
one-dimensional NumPy array and return one scalar value. Midpoint reflection
handles mutant bound violations, followed by a final numerical safety clip.

## Reproducibility scope

With the same supported Python and NumPy environment, parameters, objective,
and seed, repeated calls reproduce the same objective values, vectors, and
convergence checkpoints. The release is sufficient to inspect and run the
algorithm on user-supplied continuous objectives. Rebuilding the paper's full
CEC and UAV tables additionally requires the benchmark definitions, UAV
scenarios, competitor implementations, run protocol, and aggregation scripts,
which are outside this minimal release.

## Citation

Use the metadata in `CITATION.cff`. The record deliberately omits a paper DOI
and named authors while the manuscript remains under double-blind review.

## License

The implementation is supplied under the review-only notice in `LICENSE`.
That notice does not grant an open-source licence. A permissive licence can be
added only by the verified rights holders.

## Issues

During double-blind review, report issues through the manuscript submission
channel so that author identity is not disclosed.
