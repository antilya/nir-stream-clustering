from collections.abc import Iterable
from fractions import Fraction


GridPoint = tuple[Fraction | int | float, Fraction | int | float | None]
_INPUT_KEYS = ("data_sha256", "embeddings_sha256")
_CONDITION_KEYS = ("B", "config", "order")


def predict_threshold(coefficients: dict, exposure: dict, *, class_count: int) -> dict:
    if type(class_count) is not int or class_count < 0:
        raise ValueError("class_count must be a nonnegative integer")

    c, b = coefficients["c"], coefficients["b"]
    S, W = exposure["S0"], exposure["W0"]
    harm = c * S if c is not None and S is not None else None
    benefit = b * W if b is not None and W is not None else None
    total = None
    balance = None
    if c is None or b is None:
        status = "undefined_calibration"
    else:
        total = c * exposure["error_window_sum"] - b * exposure["correct_window_sum"]
        if harm is None or benefit is None:
            status = "missing_exposure_category"
        elif harm > 0 and benefit > 0:
            balance = harm / (harm + benefit)
            status = "positive_conditional_balance"
        elif harm == benefit == 0:
            status = "both_effects_zero"
        else:
            status = "no_positive_harm_benefit_balance"

    return {
        "G": total / class_count if total is not None and class_count else None,
        "predicted_total_gain": total,
        "c": c,
        "b": b,
        "cS": harm,
        "bW": benefit,
        "conditional_balance_p": balance,
        "balance_status": status,
    }


def _grid(points: Iterable[GridPoint]) -> dict[Fraction, Fraction | None]:
    grid = {}
    for precision, gain in points:
        p = Fraction(str(precision))
        if not 0 <= p <= 1 or p in grid:
            raise ValueError("grid precision must be unique and in [0, 1]")
        grid[p] = Fraction(str(gain)) if gain is not None else None
    return grid


def _boundary(grid: dict[Fraction, Fraction | None]) -> tuple[dict, Fraction | None]:
    points = sorted(grid.items())
    brackets, roots = [], []
    for (left, before), (right, after) in zip(points, points[1:]):
        if before is None or after is None or before * after >= 0:
            continue
        root = left + (right - left) * before / (before - after)
        roots.append(root)
        brackets.append({
            "bracket": [float(left), float(right)],
            "exact_bracket": [list(x.as_integer_ratio()) for x in (left, right)],
            "direction": "benefit_to_harm" if before > 0 else "harm_to_benefit",
            "interpolated": float(root),
        })

    threshold = None
    if not grid:
        status = "empty_grid"
    elif None in grid.values():
        status = "undefined_gain"
    elif 0 in grid.values():
        status = "zero_gain_on_grid"
    elif not roots:
        status = "no_two_sided_boundary"
    elif len(roots) > 1:
        status = "multiple_sign_boundaries"
    else:
        status = "single_sign_boundary"
        threshold = roots[0]
    return {
        "status": status,
        "threshold": float(threshold) if threshold is not None else None,
        "crossings": brackets,
    }, threshold


def compare_quota_boundaries(
    source_points: Iterable[GridPoint], target_points: Iterable[GridPoint],
) -> dict:
    source = _grid(source_points)
    target = _grid(target_points)
    source_measured, source_root = _boundary(source)
    target_measured, target_root = _boundary(target)
    endpoints = {p: gain for p, gain in source.items() if p in (0, 1)}
    if len(endpoints) == 2:
        endpoint_line, model_root = _boundary(endpoints)
    else:
        endpoint_line = {"status": "missing_endpoints", "threshold": None, "crossings": []}
        model_root = None

    model_error = transfer_error = model_in_bracket = None
    if model_root is not None and target_root is not None:
        model_error = float(abs(model_root - target_root))
        lower, upper = (Fraction(*x) for x in target_measured["crossings"][0]["exact_bracket"])
        model_in_bracket = lower <= model_root <= upper
    if source_root is not None and target_root is not None:
        transfer_error = float(abs(source_root - target_root))
    return {
        "source_endpoint_line": endpoint_line,
        "source_measured": source_measured,
        "target_measured": target_measured,
        "model_absolute_error": model_error,
        "transfer_absolute_error": transfer_error,
        "model_in_target_bracket": model_in_bracket,
    }


def _identity(report: dict) -> dict:
    return {key: report[key] for key in (*_CONDITION_KEYS, *_INPUT_KEYS)}


def _quota_curve(reports: Iterable[dict], identity: dict) -> dict[Fraction, dict]:
    points = {}
    for report in reports:
        if report["delays"] != [0, 1] or _identity(report) != identity:
            raise ValueError("quota reports must match the baseline inputs, budget, and order")
        for row in report["points"]:
            precision = Fraction(*row["nominal_precision"])
            if precision in points:
                raise ValueError(f"duplicate quota point: {precision}")
            phases = row["phases"]
            if (
                len(phases) != precision.denominator
                or {phase["phase"] for phase in phases} != set(range(len(phases)))
            ):
                raise ValueError(f"incomplete quota phases: {precision}")
            points[precision] = {
                "nominal_precision": list(precision.as_integer_ratio()),
                "mean_gain": row["mean_gain"],
                "precision_available": all(
                    phase[arm]["precision"]["precision"] is not None
                    for phase in phases for arm in ("m0", "m1")
                ),
            }
    if not {Fraction(0), Fraction(1, 2), Fraction(1)} <= points.keys():
        raise ValueError("each quota curve needs p=0, 1/2, and 1")
    return points


def _usable_gains(curve: dict[Fraction, dict]) -> Iterable[GridPoint]:
    return ((p, row["mean_gain"] if row["precision_available"] else None) for p, row in curve.items())


def compare_wcep_thresholds(
    calibration: dict, exposure: dict, *,
    source_reports: Iterable[dict], target_reports: Iterable[dict],
) -> dict:
    try:
        source, target = _identity(calibration), _identity(exposure)
        if calibration["complete"] is not True:
            raise ValueError("threshold forecast requires a complete calibration")
        if source["data_sha256"] == target["data_sha256"]:
            raise ValueError("threshold comparison requires two different streams")
        condition = {key: source[key] for key in _CONDITION_KEYS}
        if condition != {key: target[key] for key in _CONDITION_KEYS}:
            raise ValueError("threshold comparison requires the same budget, config, and order")

        baseline = exposure["exposure"]["1"]
        forecast = predict_threshold(calibration["coefficients"]["1"], baseline, class_count=exposure["classes"])
        source_curve = _quota_curve(source_reports, source)
        target_curve = _quota_curve(target_reports, target)
        comparison = compare_quota_boundaries(_usable_gains(source_curve), _usable_gains(target_curve))
    except (KeyError, TypeError, ZeroDivisionError) as error:
        raise ValueError("invalid threshold input report") from error

    return {
        **condition,
        "m": 1,
        "source": {key: source[key] for key in _INPUT_KEYS},
        "target": {key: target[key] for key in _INPUT_KEYS},
        "target_baseline_exposure": baseline,
        "forecast": forecast,
        "quota_boundaries": {
            "coordinate": "nominal_precision",
            "interpolation": "piecewise_linear",
            "source_points": [row for _, row in sorted(source_curve.items())],
            "target_points": [row for _, row in sorted(target_curve.items())],
            **comparison,
        },
    }
