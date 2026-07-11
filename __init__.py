"""Public exports for the FGACDE reference implementation."""

try:
    from .base import OptimizationResult
    from .fgacde import FGACDE
except ImportError:  # Support direct use from an unpacked repository.
    from base import OptimizationResult
    from fgacde import FGACDE

__all__ = ["FGACDE", "OptimizationResult"]
