from collections import Counter
from datetime import date
from hashlib import sha256

import numpy as np

from ..exposure import summarize_exposure
from ..threshold import predict_threshold


def forecast_h5(baseline: dict, coefficients: dict, *, delay: int) -> dict:
    classes = {row["class_id"] for row in baseline["classes"]}
    exposure = summarize_exposure(baseline, delay=delay, classes=classes)
    prediction = predict_threshold(coefficients, exposure, class_count=len(classes))
    return {
        "features": {
            "K": len(classes),
            **exposure,
            "excluded_outside_cohort": sum(
                transfer["class_id"] not in classes for transfer in baseline["transfers"]
            ),
        },
        "forecast": {
            "G": prediction["G"],
            "T": prediction["predicted_total_gain"],
            "c": prediction["c"],
            "b": prediction["b"],
        },
    }


def pair_h5(
    before: list[dict], after: list[dict], *, start_day: str, end_day: str,
) -> dict:
    start = date.fromisoformat(start_day)
    days = (date.fromisoformat(end_day) - start).days + 1
    if days < 1:
        raise ValueError("invalid article calendar")
    before_by_id = {row["class_id"]: row for row in before}
    after_by_id = {row["class_id"]: row for row in after}
    if (
        len(before_by_id) != len(before) or len(after_by_id) != len(after)
        or before_by_id.keys() != after_by_id.keys()
    ):
        raise ValueError("paired class IDs differ or repeat")

    gains, counts = [0] * days, [0] * days
    for class_id, row in before_by_id.items():
        other = after_by_id[class_id]
        if row["total_count"] != other["total_count"] or row["first_day"] != other["first_day"]:
            raise ValueError("paired class metadata differ")
        offset = (date.fromisoformat(row["first_day"]) - start).days
        if not 0 <= offset < days:
            raise ValueError("class first day outside article calendar")
        gains[offset] += row["delay"] - other["delay"]
        counts[offset] += 1

    total = sum(gains)
    return {
        "class_count": len(before),
        "total_gain": total,
        "G": total / len(before) if before else None,
        "daily_gain": gains,
        "daily_class_count": counts,
        "calendar_days": days,
        "start_day": start_day,
        "end_day": end_day,
    }


def _paired_bootstrap(pairs: dict[str, dict], *, days: int, block_days: int) -> dict:
    if block_days > days:
        return {"available": False, "block_days": block_days, "reason": "calendar_shorter_than_block"}
    replicates, seed = 2000, 20261019
    block_count = (days + block_days - 1) // block_days
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, days - block_days + 1, (replicates, block_count))
    lengths = np.minimum(block_days, days - block_days * np.arange(block_count))
    ends = starts + lengths
    samples = (starts[:, :, None] + np.arange(block_days)).reshape(replicates, -1)[:, :days]
    conditions = {}
    for case_id, pair in pairs.items():
        # Prefix sums cover the same draws, including the truncated final block.
        gain_prefix = np.cumsum([0, *pair["daily_gain"]], dtype=np.int64)
        count_prefix = np.cumsum([0, *pair["daily_class_count"]], dtype=np.int64)
        totals = (gain_prefix[ends] - gain_prefix[starts]).sum(axis=1)
        denominators = (count_prefix[ends] - count_prefix[starts]).sum(axis=1)
        undefined = int(np.count_nonzero(denominators == 0))
        conditions[case_id] = {
            "G": pair["G"],
            "ci95": None if undefined else np.quantile(totals / denominators, [0.025, 0.975]).tolist(),
            "undefined_replicates": undefined,
            "resampled_denominators": denominators.tolist(),
        }
    return {
        "conditions": conditions,
        "block_days": block_days,
        "replicates": replicates,
        "seed": seed,
        "draws_sha256": sha256(samples.astype("<i8", copy=False).tobytes()).hexdigest(),
    }


def _classify(predicted: float | None, actual: float | None, ci95: list[float] | None) -> dict:
    informative = actual is not None and abs(actual) >= 1 and ci95 is not None and (
        ci95[0] > 0 or ci95[1] < 0
    )
    if not informative:
        status = "uninformative"
    elif predicted in (None, 0):
        status = "no_sign_prediction"
    else:
        status = "sign_match" if (predicted > 0) == (actual > 0) else "sign_mismatch"
    return {
        "informative": informative, "status": status,
        "predicted_G": predicted, "actual_G": actual, "ci95": ci95,
    }


def summarize_h5(
    pairs: dict[str, dict], predictions: dict[str, dict], *, start_day: str, end_day: str,
) -> dict:
    days = (date.fromisoformat(end_day) - date.fromisoformat(start_day)).days + 1
    if days < 1 or any(
        (pair["start_day"], pair["end_day"]) != (start_day, end_day) for pair in pairs.values()
    ):
        raise ValueError("condition article calendars differ")

    primary = _paired_bootstrap(pairs, days=days, block_days=14)
    intervals = primary.get("conditions", {})
    decisions = {
        case_id: _classify(forecast["forecast"]["G"], pairs[case_id]["G"],
                           intervals.get(case_id, {}).get("ci95"))
        for case_id, forecast in predictions.items()
    }
    measured = [
        (row["predicted_G"], row["actual_G"]) for row in decisions.values()
        if row["predicted_G"] is not None and row["actual_G"] is not None
    ]
    nonzero = [(predicted, actual) for predicted, actual in measured if predicted != 0]
    count = len(measured)
    return {
        "primary": decisions,
        "primary_status_counts": dict(Counter(row["status"] for row in decisions.values())),
        "informative_conditions": sum(row["informative"] for row in decisions.values()),
        "forecast_accuracy": {
            "conditions": count,
            "mae": sum(abs(predicted - actual) for predicted, actual in measured) / count if count else None,
            "zero_mae": sum(abs(actual) for _, actual in measured) / count if count else None,
            "nonzero_predictions": len(nonzero),
            "nonzero_sign_matches": sum(
                actual != 0 and (predicted > 0) == (actual > 0) for predicted, actual in nonzero
            ),
        },
        "bootstrap": {
            "primary": primary,
            "sensitivity": {
                str(length): _paired_bootstrap(pairs, days=days, block_days=length)
                for length in (7, 28)
            },
            "method": "Conditional paired moving-day blocks of the full article calendar",
            "simultaneous_coverage": False,
        },
    }
