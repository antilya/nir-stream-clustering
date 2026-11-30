from collections import Counter
from datetime import date
from math import isclose

import numpy as np

from ..experiment import CONTROLLED_DAILY_FIELDS
from .threshold_root import measure_threshold


H4_BLOCK_DAYS = 14
H4_REPLICATES = 2000
H4_SEED = 20261031
H4_TOLERANCE = 0.1
_EXPOSURE_FIELDS = ("error_window_sum", "correct_window_sum", "error", "correct")
_EFFECT_COLUMNS = len(_EXPOSURE_FIELDS)


def conditional_balance(c, b, S, W) -> tuple[float | None, str]:
    if c is None or b is None:
        return None, "undefined_calibration"
    if S is None or W is None:
        return None, "missing_exposure_category"
    harm, benefit = c * S, b * W
    if harm == benefit == 0:
        return None, "both_effects_zero"
    if harm < 0 or benefit < 0:
        return None, "no_positive_harm_benefit_balance"
    status = "positive_conditional_balance" if harm and benefit else "boundary_conditional_balance"
    return harm / (harm + benefit), status


def _calendar_dates(calendar: tuple[str, str]) -> tuple[date, int]:
    start, end = map(date.fromisoformat, calendar)
    days = (end - start).days + 1
    if days < 1:
        raise ValueError("H4 stream calendar ends before it starts")
    return start, days


def _day_offset(day: str, calendar: tuple[date, int]) -> int:
    start, days = calendar
    offset = (date.fromisoformat(day) - start).days
    if not 0 <= offset < days:
        raise ValueError("H4 result lies outside its stream calendar")
    return offset


def _daily_matrix(rows: dict, fields: tuple[str, ...], calendar: tuple[date, int]) -> np.ndarray:
    daily = np.zeros((calendar[1], len(fields)), dtype=np.int64)
    for day, row in rows.items():
        daily[_day_offset(day, calendar)] = [row[field] for field in fields]
    return daily


def _calibration_daily(calibration: dict, calendar: tuple[date, int]) -> np.ndarray:
    daily = np.zeros((calendar[1], _EFFECT_COLUMNS), dtype=np.int64)
    columns = {"error": (0, 2), "correct": (1, 3)}
    cases = [row for row in calibration["cases"] if row["m"] == 1]
    if "case_count" in calibration and len(cases) != calibration["case_count"]:
        raise ValueError("H4 requires every m=1 calibration case")
    if len({row["move_index"] for row in cases}) != len(cases):
        raise ValueError("H4 calibration contains duplicate m=1 cases")
    for row in cases:
        day = _day_offset(row["day"], calendar)
        window, gain = columns[row["category"]]
        daily[day, window] += row["baseline_window"]
        daily[day, gain] += row["own_gain"]
    return daily


def _ratio(numerator, denominator) -> float | None:
    return float(numerator / denominator) if denominator else None


def _forecast(source_totals: np.ndarray, target_totals: np.ndarray) -> tuple[float | None, str]:
    source_error_window, source_correct_window, error_gain, correct_gain = source_totals[:_EFFECT_COLUMNS]
    target_error_window, target_correct_window, errors, correct = target_totals[:_EFFECT_COLUMNS]
    return conditional_balance(
        _ratio(error_gain, source_error_window), _ratio(-correct_gain, source_correct_window),
        _ratio(target_error_window, errors), _ratio(target_correct_window, correct),
    )


def _measure(totals: np.ndarray) -> tuple[dict, list[dict]]:
    points = []
    for classes, gains, correct0, errors0, correct1, errors1 in totals[_EFFECT_COLUMNS:].reshape(
        -1, len(CONTROLLED_DAILY_FIELDS),
    ):
        points.append({
            "mean_gain": _ratio(gains, classes),
            "realized_precision_m0": _ratio(correct0, correct0 + errors0),
            "realized_precision_m1": _ratio(correct1, correct1 + errors1),
            "clear_transfers_m0": int(correct0 + errors0),
            "clear_transfers_m1": int(correct1 + errors1),
        })
    measured = measure_threshold(
        (point["realized_precision_m0"], point["mean_gain"] if point["clear_transfers_m1"] else None)
        for point in points
    )
    return measured, points


def _block_totals(daily: np.ndarray, block_days: int, replicates: int, rng) -> np.ndarray:
    days, fields = daily.shape
    offsets = np.arange(0, days, block_days)
    starts = rng.integers(0, days - block_days + 1, (replicates, len(offsets)))
    lengths = np.minimum(block_days, days - offsets)
    prefix = np.vstack((np.zeros(fields, dtype=daily.dtype), np.cumsum(daily, axis=0)))
    # One set of blocks supplies every statistic and policy variant in this stream.
    return (prefix[starts + lengths] - prefix[starts]).sum(axis=1)


def _interval(estimate: float | None, draws: list[float | None], *, domain: tuple[float, float]) -> dict:
    defined = [value for value in draws if value is not None]
    missing = len(draws) - len(defined)
    ci95 = conditional = None
    if len(defined) >= 2:
        conditional = np.quantile(defined, [0.025, 0.975]).tolist()
        if estimate is not None:
            # Bound each percentile over every possible assignment of undefined draws.
            ci95 = [
                float(np.quantile(defined + [domain[0]] * missing, 0.025)),
                float(np.quantile(defined + [domain[1]] * missing, 0.975)),
            ] if missing else conditional
    return {"ci95": ci95, "conditional_ci95": conditional,
            "defined_replicates": len(defined), "undefined_replicates": missing}


def _signed_error(estimate: float | None, measured: float | None) -> float | None:
    return estimate - measured if estimate is not None and measured is not None else None


def _absolute_error_difference(forecast_error: float | None, transfer_error: float | None) -> float | None:
    if forecast_error is None or transfer_error is None:
        return None
    return abs(forecast_error) - abs(transfer_error)


def _tolerance_status(estimate: float | None, interval: list[float] | None) -> str:
    if estimate is None or interval is None:
        return "indeterminate"
    lower, upper = interval
    # Keep the inclusive boundary despite floating-point subtraction in the error.
    limit = H4_TOLERANCE + 1e-12
    if -limit <= lower and upper <= limit:
        return "confirmed"
    if upper < -limit or lower > limit:
        return "outside_tolerance"
    return "indeterminate"


def _direct_status(difference: float | None) -> str:
    if difference is None:
        return "indeterminate"
    if isclose(difference, 0, abs_tol=1e-12, rel_tol=0):
        return "equal"
    return "forecast_closer" if difference < 0 else "direct_transfer_closer"


def summarize_h4(
    calibration: dict, exposure: dict, source_curve: list[dict], target_curve: list[dict], *,
    source_calendar: tuple[str, str] | None, target_calendar: tuple[str, str] | None,
    block_days: int, replicates: int, seed: int,
) -> dict:
    if type(replicates) is not int or replicates < 2:
        raise ValueError("H4 requires at least two bootstrap replicates")
    if type(seed) is not int or seed < 0:
        raise ValueError("H4 bootstrap seed must be a nonnegative integer")
    if type(block_days) is not int or block_days < 1:
        raise ValueError("H4 block length must be a positive integer")

    missing = []
    if calibration.get("cases") is None:
        missing.append("source_paired_effects")
    if "1" not in (exposure.get("temporal") or {}) or not all(exposure.get(k) for k in ("start_day", "end_day")):
        missing.append("target_exposure")
    for name, calendar, curve in (("source", source_calendar, source_curve), ("target", target_calendar, target_curve)):
        if calendar is None or any(point["temporal"] is None for point in curve):
            missing.append(f"{name}_controlled_precision")
    if missing:
        return {"status": "missing_temporal_data", "missing_temporal_reports": missing}

    calibration_calendar = (calibration.get("start_day"), calibration.get("end_day"))
    if any(calibration_calendar) and calibration_calendar != source_calendar:
        raise ValueError("H4 calibration and source precision calendars differ")
    if (exposure["start_day"], exposure["end_day"]) != target_calendar:
        raise ValueError("H4 exposure and target precision calendars differ")
    source_dates, target_dates = _calendar_dates(source_calendar), _calendar_dates(target_calendar)
    if block_days >= min(source_dates[1], target_dates[1]):
        raise ValueError("H4 block length must be shorter than both stream calendars")

    source_daily, target_daily = (
        np.column_stack([effects, *(
            _daily_matrix(point["temporal"], CONTROLLED_DAILY_FIELDS, dates) for point in curve
        )])
        for effects, curve, dates in (
            (_calibration_daily(calibration, source_dates), source_curve, source_dates),
            (_daily_matrix(exposure["temporal"]["1"], _EXPOSURE_FIELDS, target_dates), target_curve, target_dates),
        )
    )
    source_totals, target_totals = source_daily.sum(axis=0), target_daily.sum(axis=0)
    source_root, source_points = _measure(source_totals)
    target_root, target_points = _measure(target_totals)
    predicted_p, prediction_status = _forecast(source_totals, target_totals)
    forecast_error = _signed_error(predicted_p, target_root["threshold"])
    transfer_error = _signed_error(source_root["threshold"], target_root["threshold"])
    difference = _absolute_error_difference(forecast_error, transfer_error)

    source_seed, target_seed = np.random.SeedSequence(seed).spawn(2)
    source_draws = _block_totals(source_daily, block_days, replicates, np.random.default_rng(source_seed))
    target_draws = _block_totals(target_daily, block_days, replicates, np.random.default_rng(target_seed))
    estimates = {"source": source_root["threshold"], "target": target_root["threshold"],
                 "forecast_error": forecast_error, "transfer_error": transfer_error, "difference": difference}
    draws = {key: [] for key in estimates}
    statuses = {key: Counter() for key in ("source_measured", "target_measured", "forecast")}
    for source_draw, target_draw in zip(source_draws, target_draws):
        measured_source, _ = _measure(source_draw)
        measured_target, _ = _measure(target_draw)
        prediction, status = _forecast(source_draw, target_draw)
        statuses["source_measured"][measured_source["status"]] += 1
        statuses["target_measured"][measured_target["status"]] += 1
        statuses["forecast"][status] += 1
        source_p, target_p = measured_source["threshold"], measured_target["threshold"]
        forecast_delta = _signed_error(prediction, target_p)
        transfer_delta = _signed_error(source_p, target_p)
        draws["source"].append(source_p)
        draws["target"].append(target_p)
        draws["forecast_error"].append(forecast_delta)
        draws["transfer_error"].append(transfer_delta)
        draws["difference"].append(_absolute_error_difference(forecast_delta, transfer_delta))

    intervals = {key: _interval(estimates[key], values, domain=(0, 1) if key in ("source", "target") else (-1, 1))
                 for key, values in draws.items()}
    tolerance = _tolerance_status(forecast_error, intervals["forecast_error"]["ci95"])
    comparison = _direct_status(difference)
    status = "indeterminate"
    if tolerance == "outside_tolerance":
        status = "not_supported"
    elif tolerance == "confirmed" and comparison != "indeterminate":
        status = "supported" if comparison == "forecast_closer" else "not_supported"

    for root, curve, points, name in (
        (source_root, source_curve, source_points, "source"), (target_root, target_curve, target_points, "target"),
    ):
        root.update(intervals[name], points=[{**point, "nominal_precision": quota["nominal_precision"]}
                                            for point, quota in zip(points, curve)])
    return {
        "status": status,
        "coordinate": "realized_m0_precision_pooled_across_quota_phases",
        "precision_scope": "unambiguous existing-cluster transfers before detection for classes with at least three articles",
        "source_measured": source_root,
        "target_measured": target_root,
        "forecast": {"threshold": predicted_p, "status": prediction_status},
        "forecast_error": {"estimate": forecast_error, "direction": "forecast_minus_target_measured",
                           **intervals["forecast_error"]},
        "transfer_error": {"estimate": transfer_error, "direction": "source_measured_minus_target_measured",
                           **intervals["transfer_error"]},
        "tolerance": {"limit": H4_TOLERANCE, "status": tolerance},
        "direct_comparison": {"status": comparison, "absolute_error_difference": difference,
                              "direction": "absolute_forecast_error_minus_absolute_transfer_error",
                              **intervals["difference"]},
        "bootstrap": {
            "method": "non-circular moving calendar-day blocks, shared within stream and independent across streams",
            "interval_method": "percentile bounds with undefined draws at the domain limits for each tail",
            "block_days": block_days,
            "replicates": replicates,
            "seed": seed,
            "source_calendar": {"start_day": source_calendar[0], "end_day": source_calendar[1]},
            "target_calendar": {"start_day": target_calendar[0], "end_day": target_calendar[1]},
            "status_counts": {key: dict(counts) for key, counts in statuses.items()},
        },
    }
