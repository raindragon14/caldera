"""Default configuration constants and domain exceptions for caldera."""

from __future__ import annotations

DEFAULT_ALPHA_GRID: tuple[float, ...] = (0.03, 0.06, 0.12, 0.24, 0.42, 0.65, 0.90)
DEFAULT_GAMMA: float = 0.75
DEFAULT_N_FOLDS: int = 3

TYLER_TOL: float = 1e-6
TYLER_MAX_ITER: int = 500
WEISZFELD_TOL: float = 1e-8
WEISZFELD_MAX_ITER: int = 500

NORM_EPS: float = 1e-12
ACTIVE_EPS: float = 1e-14
MAD_EPS: float = 1e-12
SCALE_EPS: float = 1e-15
QUADRATIC_EPS: float = 1e-30

ALLOWED_CORS_ORIGINS: tuple[str, ...] = (
    "https://reihanpandanarang.my.id",
    "https://caldera.reihanpandanarang.my.id",
)


class DegenerateColumnScaleError(ValueError):
    """Raised when an input column has zero or non-finite robust scale."""
