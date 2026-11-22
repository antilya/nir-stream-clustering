from collections import defaultdict
from statistics import linear_regression


_CATEGORIES = ("error", "correct")
_WINDOWS = ("baseline_window", "actual_window")
_GAINS = ("own_gain", "other_gain", "total_gain")
_IDENTITY = ("move_index", "row_id", "class_id")


def _other_class_gains(row: dict) -> dict:
    return {
        label: gain for label, gain in row["changed_class_gains"].items()
        if label != row["class_id"] and gain != 0
    }


def _window_summary(cases: list[dict], window: str) -> dict:
    by_duration = defaultdict(list)
    for row in cases:
        by_duration[row[window]].append(row)

    relation = []
    for duration, members in sorted(by_duration.items()):
        relation.append({
            "duration": duration,
            "episodes": len(members),
            **{f"mean_{gain}": sum(row[gain] for row in members) / len(members) for gain in _GAINS},
        })
    own_gain_fit = None
    if len(by_duration) > 1:
        slope, intercept = linear_regression(
            [row[window] for row in cases], [row["own_gain"] for row in cases],
        )
        own_gain_fit = {"slope": slope, "intercept": intercept}

    zero_cases = by_duration.get(0, [])
    other_effects = 0
    nonzero = []
    for row in zero_cases:
        other_gains = _other_class_gains(row)
        if row["own_gain"] or other_gains:
            nonzero.append({
                **{key: row[key] for key in (*_IDENTITY, *_GAINS)},
                "other_class_gains": other_gains,
            })
            other_effects += bool(other_gains)
    return {
        "by_duration": relation,
        "descriptive_own_gain_fit": own_gain_fit,
        "zero_window": {
            "episodes": len(zero_cases),
            "nonzero_own_gain_episodes": sum(row["own_gain"] != 0 for row in nonzero),
            "nonzero_other_class_episodes": other_effects,
            "nonzero_total_gain_episodes": sum(row["total_gain"] != 0 for row in nonzero),
            "nonzero_effect_cases": nonzero,
        },
    }


def _other_class_summary(cases: list[dict]) -> dict:
    effects = []
    for row in cases:
        gains = _other_class_gains(row)
        if gains:
            effects.append({
                **{key: row[key] for key in _IDENTITY},
                "other_class_gains": gains,
            })
    totals = defaultdict(int)
    positive = negative = 0
    for effect in effects:
        for label, gain in effect["other_class_gains"].items():
            totals[label] += gain
            positive += max(0, gain)
            negative += min(0, gain)
    return {
        "episodes_with_other_class_effects": len(effects),
        "affected_classes": len(totals),
        "positive_gain_sum": positive,
        "negative_gain_sum": negative,
        "net_gain_sum": positive + negative,
        "net_gain_by_class": dict(sorted(totals.items())),
        "cases": effects,
    }


def summarize_single_effects(report: dict) -> dict:
    """Summarize signed discovery-delay gains from a saved paired-effects report."""
    try:
        delays = report["delays"]
        cases = {(delay, category): [] for delay in delays for category in _CATEGORIES}
        for row in report["cases"]:
            cases[row["m"], row["category"]].append(row)

        by_delay = {}
        for delay in delays:
            groups = {}
            for category in _CATEGORIES:
                selected = cases[delay, category]
                groups[category] = {
                    "episodes": len(selected),
                    "mean_actual_minus_baseline_window": (
                        sum(row["actual_window"] - row["baseline_window"] for row in selected) / len(selected)
                        if selected else None
                    ),
                    **{window: _window_summary(selected, window) for window in _WINDOWS},
                    "other_class_effects": _other_class_summary(selected),
                }
            by_delay[str(delay)] = groups

        return {
            **{key: report[key] for key in (
                "B", "order", "config", "data_sha256", "embeddings_sha256", "delays",
                "complete", "case_count", "branch_count",
            )},
            "gain_definition": "baseline_delay_minus_delayed_delay",
            "by_delay": by_delay,
        }
    except (AttributeError, KeyError, TypeError) as error:
        raise ValueError("invalid paired-effects report") from error
