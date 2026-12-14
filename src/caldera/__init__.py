"""caldera: Projection-Screened Regularized Tyler's M-Estimator (TRTM)."""

from caldera.config import DegenerateColumnScaleError
from caldera.estimator import TRTM, TRTMOr, TRTMResult

__version__ = "0.1.0"

__all__ = [
    "TRTM",
    "TRTMOr",
    "TRTMResult",
    "DegenerateColumnScaleError",
    "__version__",
]
