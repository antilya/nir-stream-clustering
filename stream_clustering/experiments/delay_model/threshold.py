from collections.abc import Iterable
from fractions import Fraction

from ...datasets.data import _WCEP_DATASET_FILES
from .threshold_inference import (
    H4_BLOCK_DAYS, H4_REPLICATES, H4_SEED, conditional_balance, summarize_h4,
)


_INPUT_KEYS = ("data_sha256", "embeddings_sha256")
_CONDITION_KEYS = ("B", "config", "order")


def predict_threshold(coefficients: dict, exposure: dict, *, class_count: int) -> dict:
    if type(class_count) is not int or class_count < 0:
        raise ValueError("class_count must be a nonnegative integer")

    c, b = coefficients["c"], coefficients["b"]
    S, W = exposure["S0"], exposure["W0"]
    harm = c * S if c is not None and S is not None else None
    benefit = b * W if b is not None and W is not None else None
    balance, status = conditional_balance(c, b, S, W)
    total = (c * exposure["error_window_sum"] - b * exposure["correct_window_sum"]
             if c is not None and b is not None else None)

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


def _identity(report: dict) -> dict:
    return {key: report[key] for key in (*_CONDITION_KEYS, *_INPUT_KEYS)}


def _quota_curve(reports: Iterable[dict], identity: dict) -> tuple[dict[Fraction, dict], tuple[str, str] | None]:
    points, calendars = {}, set()
    calendar_missing = False
    for report in reports:
        if report["delays"] != [0, 1] or _identity(report) != identity:
            raise ValueError("quota reports must match the baseline inputs, budget, and order")
        start, end = report.get("start_day"), report.get("end_day")
        if start and end:
            calendars.add((start, end))
        else:
            calendar_missing = True
        for row in report["points"]:
            precision = Fraction(*row["nominal_precision"])
            if not 0 <= precision <= 1:
                raise ValueError(f"quota precision must be in [0, 1]: {precision}")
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
                "temporal": row.get("temporal"),
            }
    if not {Fraction(0), Fraction(1, 2), Fraction(1)} <= points.keys():
        raise ValueError("each quota curve needs p=0, 1/2, and 1")
    if len(calendars) > 1:
        raise ValueError("quota report calendars must match within each stream")
    calendar = calendars.pop() if calendars and not calendar_missing else None
    return points, calendar


def compare_wcep_thresholds(
    calibration: dict, exposure: dict, *,
    source_reports: Iterable[dict], target_reports: Iterable[dict],
    block_days: int = H4_BLOCK_DAYS, replicates: int = H4_REPLICATES, seed: int = H4_SEED,
) -> dict:
    try:
        source, target = _identity(calibration), _identity(exposure)
        if calibration["complete"] is not True:
            raise ValueError("threshold forecast requires a complete calibration")
        if source["data_sha256"] == target["data_sha256"]:
            raise ValueError("threshold comparison requires two different streams")
        if (source["data_sha256"] == _WCEP_DATASET_FILES["WCEP19"].data_sha256
                or target["data_sha256"] == _WCEP_DATASET_FILES["WCEP18"].data_sha256):
            raise ValueError("H4 requires calibration on WCEP18 and evaluation on WCEP19")
        condition = {key: source[key] for key in _CONDITION_KEYS}
        if condition != {key: target[key] for key in _CONDITION_KEYS}:
            raise ValueError("threshold comparison requires the same budget, config, and order")

        baseline = exposure["exposure"]["1"]
        forecast = predict_threshold(calibration["coefficients"]["1"], baseline, class_count=exposure["classes"])
        source_curve, source_calendar = _quota_curve(source_reports, source)
        target_curve, target_calendar = _quota_curve(target_reports, target)
        source_points = [row for _, row in sorted(source_curve.items())]
        target_points = [row for _, row in sorted(target_curve.items())]
        h4 = summarize_h4(
            calibration, exposure, source_points, target_points,
            source_calendar=source_calendar, target_calendar=target_calendar,
            block_days=block_days, replicates=replicates, seed=seed,
        )
    except (KeyError, TypeError, ZeroDivisionError) as error:
        raise ValueError("invalid threshold input report") from error

    return {
        **condition,
        "m": 1,
        "source": {key: source[key] for key in _INPUT_KEYS},
        "target": {key: target[key] for key in _INPUT_KEYS},
        "target_baseline_exposure": baseline,
        "forecast": forecast,
        "h4": h4,
    }
