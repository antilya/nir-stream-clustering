from collections.abc import Iterable
from statistics import mean, stdev

from ..delay_model.exposure import _observed_window


_MATCH_FIELDS = ("order", "B", "config", "data_sha256", "embeddings_sha256")


def _class_population(result: dict) -> dict[str, tuple[str, int]]:
    return {row["class_id"]: (row["first_day"], row["total_count"]) for row in result["classes"]}


def _window_statistics(result: dict, classes: set[str], *, virtual_delay: int | None) -> dict:
    end_time = result["end_time"]
    windows = {"S": [], "W": []}
    censored = dict.fromkeys(windows, 0)
    for transfer in result["transfers"]:
        if not transfer["eligible"] or transfer["class_id"] not in classes:
            continue
        if not (transfer["error"] or transfer["correct"]):
            continue
        symbol = "S" if transfer["error"] else "W"
        admission = (
            transfer["virtual_delay_times"][str(virtual_delay)]
            if virtual_delay is not None else transfer["include_time"]
        )
        duration, incomplete = _observed_window(transfer, admission_time=admission, end_time=end_time)
        windows[symbol].append(duration)
        censored[symbol] += incomplete

    return {
        symbol: {
            "observed_mean": mean(durations) if durations else None,
            "sample_sd": stdev(durations) if len(durations) > 1 else None,
            "episodes": len(durations),
            "zero_windows": durations.count(0),
            "administratively_censored": censored[symbol],
        }
        for symbol, durations in windows.items()
    }


def _mean_difference(current: dict, reference: dict) -> float | None:
    a, b = current["observed_mean"], reference["observed_mean"]
    return a - b if a is not None and b is not None else None


def compare_exposure_runs(baseline: dict, delayed_runs: Iterable[dict]) -> dict:
    """Compare model windows from m=0 and the corresponding delayed WCEP runs."""
    if baseline["m"] != 0:
        raise ValueError("exposure diagnostics require an m=0 baseline")
    binding = {field: baseline[field] for field in _MATCH_FIELDS}
    reference = baseline["result"]
    population = _class_population(reference)
    classes = set(population)
    comparisons = {}
    for run in delayed_runs:
        delay = run["m"]
        if type(delay) is not int or delay <= 0 or delay not in reference["virtual_delays"]:
            raise ValueError("delayed run requires a matching positive virtual delay in the baseline")
        if delay in comparisons:
            raise ValueError(f"duplicate delayed run for m={delay}")
        if any(run[field] != value for field, value in binding.items()):
            raise ValueError("baseline and delayed run must use the same inputs, order, budget, and config")
        actual = run["result"]
        if (
            actual["end_time"] != reference["end_time"]
            or actual["end_day"] != reference["end_day"]
            or _class_population(actual) != population
        ):
            raise ValueError("baseline and delayed run must cover the same stream and class population")
        virtual = _window_statistics(reference, classes, virtual_delay=delay)
        measured = _window_statistics(actual, classes, virtual_delay=None)
        comparisons[delay] = {
            "baseline": virtual,
            "actual": measured,
            "actual_minus_baseline_mean": {
                symbol: _mean_difference(measured[symbol], virtual[symbol]) for symbol in ("S", "W")
            },
        }

    if not comparisons:
        raise ValueError("at least one delayed run is required")
    delays = sorted(comparisons)
    w_changes = []
    for before, after in zip(delays, delays[1:]):
        w_changes.append({
            "from_m": before,
            "to_m": after,
            **{
                f"{arm}_mean_change": _mean_difference(comparisons[after][arm]["W"], comparisons[before][arm]["W"])
                for arm in ("baseline", "actual")
            },
        })
    return {
        **binding,
        "classes": len(classes),
        "unit": "global article arrivals",
        "scope": "Each run's unambiguous transfers of classes not yet detected, with at least three articles per class.",
        "by_delay": {str(delay): comparisons[delay] for delay in delays},
        "W_changes": w_changes,
    }
