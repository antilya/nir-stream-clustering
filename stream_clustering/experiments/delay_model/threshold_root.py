from collections.abc import Iterable
from math import isfinite


def measure_threshold(points: Iterable[tuple[float | None, float | None]]) -> dict:
    """Measure a single downward crossing on a grid ordered by nominal quota.

    Each point holds the realized precision and the mean gain of its paired runs.
    Only the local crossing is interpolated. A zero point is a threshold only
    when it is the sole zero and its neighboring gains have the required signs.
    """
    grid = list(points)
    if len(grid) < 2:
        return _undefined("insufficient_grid")
    precisions, gains = [], []
    for precision, gain in grid:
        if precision is None or gain is None:
            return _undefined("unsupported_grid_point")
        if not 0 <= precision <= 1 or not isfinite(gain):
            raise ValueError("grid points need finite gains and precision in [0, 1]")
        precisions.append(float(precision))
        gains.append(float(gain))
    if len(set(precisions)) != len(precisions):
        return _undefined("duplicate_realized_precision")
    if any(left > right for left, right in zip(precisions, precisions[1:])):
        return _undefined("nonincreasing_realized_precision")

    signed = [index for index, gain in enumerate(gains) if gain]
    if not signed:
        return _undefined("all_gains_zero")
    crossings = [
        (left, right) for left, right in zip(signed, signed[1:])
        if (gains[left] > 0) != (gains[right] > 0)
    ]
    if not crossings:
        status = "unbracketed_zero_gain" if len(signed) < len(grid) else "no_sign_crossing"
        return _undefined(status)
    if len(crossings) > 1:
        return _undefined("multiple_sign_crossings")

    left, right = crossings[0]
    if gains[left] < 0:
        return _undefined("upward_sign_crossing")
    zeros_between = right - left - 1
    if len(grid) - len(signed) != zeros_between:
        return _undefined("unbracketed_zero_gain")
    if zeros_between > 1:
        return _undefined("zero_gain_plateau")

    lo, hi = precisions[left], precisions[right]
    positive, negative = gains[left], gains[right]
    if zeros_between:
        threshold = precisions[left + 1]
    else:
        scale = max(positive, -negative)
        relative_positive = positive / scale
        threshold = lo + (hi - lo) * (relative_positive / (relative_positive - negative / scale))
    return {
        "status": "unique_downward_crossing",
        "threshold": threshold,
        "bracket": [lo, hi],
        "gain_bracket": [positive, negative],
        "method": "observed_zero" if zeros_between else "piecewise_linear",
    }


def _undefined(status: str) -> dict:
    return {"status": status, "threshold": None, "bracket": None, "gain_bracket": None, "method": None}
