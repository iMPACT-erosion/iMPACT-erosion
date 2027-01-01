"""Compatibility shim re-exporting from iMPACTools.lhs for archived notebooks."""

from pathlib import Path
import sys

_ROOT = str(Path(__file__).resolve().parents[2])
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from iMPACTools.lhs import (  # noqa: E402,F401
    cLHS,
    cLHS_numba,
    compute_percentiles,
    objective_function,
    preprocess_data,
)

__all__ = [
    "preprocess_data",
    "cLHS",
    "compute_percentiles",
    "objective_function",
    "cLHS_numba",
]
