def _observed_window(
    transfer: dict, *, admission_time: int | None, end_time: int,
) -> tuple[int, bool]:
    endpoints = (
        transfer["cancel_time"],
        transfer["discovery_time"],
        transfer["memory_expiry_time"],
        admission_time,
    )
    observed = [time for time in endpoints if time is not None and time <= end_time]
    duration = min(observed, default=end_time) - transfer["start"]
    if duration < 0:
        raise ValueError("window ends before transfer")
    return duration, not observed


def exposure_window(transfer: dict, *, delay: int, end_time: int) -> int:
    duration, _ = _observed_window(
        transfer, admission_time=transfer["virtual_delay_times"][str(delay)], end_time=end_time,
    )
    return duration


def summarize_exposure(
    result: dict, *, delay: int, classes: set[str] | None = None,
) -> dict:
    return _summarize_exposure(result, delay=delay, classes=classes, daily=None)


def summarize_exposure_series(result: dict, *, classes: set[str] | None = None) -> dict:
    """Summarize each virtual delay and retain sums and counts by transfer day."""
    days = [row["day"] for row in result["days"]]
    if not days:
        raise ValueError("exposure series requires a nonempty stream calendar")

    exposure, temporal = {}, {}
    for delay in result["virtual_delays"]:
        daily = {}
        exposure[str(delay)] = _summarize_exposure(result, delay=delay, classes=classes, daily=daily)
        temporal[str(delay)] = daily
    return {
        "start_day": min(days),
        "end_day": max(days),
        "exposure": exposure,
        "temporal": temporal,
    }


def _summarize_exposure(
    result: dict, *, delay: int, classes: set[str] | None, daily: dict[str, dict[str, int]] | None,
) -> dict:
    if type(delay) is not int or delay not in result["virtual_delays"]:
        raise ValueError("delay was not tracked in the baseline")

    counts = dict.fromkeys(("error", "correct", "ambiguous"), 0)
    durations = dict.fromkeys(("error", "correct"), 0)
    zeros = durations.copy()
    end_time = result["end_time"]
    for transfer in result["transfers"]:
        if not transfer["eligible"] or (
            classes is not None and transfer["class_id"] not in classes
        ):
            continue
        if not (transfer["error"] or transfer["correct"]):
            counts["ambiguous"] += 1
            continue
        category = "error" if transfer["error"] else "correct"
        duration = exposure_window(transfer, delay=delay, end_time=end_time)
        counts[category] += 1
        durations[category] += duration
        zeros[category] += duration == 0
        if daily is not None:
            day = daily.setdefault(transfer["day"], {
                "error": 0, "correct": 0, "error_window_sum": 0, "correct_window_sum": 0,
            })
            day[category] += 1
            day[f"{category}_window_sum"] += duration

    errors, correct = counts["error"], counts["correct"]
    clear = errors + correct
    return {
        "eligible": clear + counts["ambiguous"],
        "clear": clear,
        **counts,
        "error_window_sum": durations["error"],
        "correct_window_sum": durations["correct"],
        "S0": durations["error"] / errors if errors else None,
        "W0": durations["correct"] / correct if correct else None,
        "p0": correct / clear if clear else None,
        "error_zero_windows": zeros["error"],
        "correct_zero_windows": zeros["correct"],
    }
