def exposure_window(transfer: dict, *, delay: int, end_time: int) -> int:
    endpoints = (
        transfer["cancel_time"],
        transfer["discovery_time"],
        transfer["memory_expiry_time"],
        transfer["virtual_delay_times"][str(delay)],
    )
    stop = end_time
    for time in endpoints:
        if time is not None and time < stop:
            stop = time
    duration = stop - transfer["start"]
    if duration < 0:
        raise ValueError("window ends before transfer")
    return duration


def summarize_exposure(
    result: dict, *, delay: int, classes: set[str] | None = None,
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
