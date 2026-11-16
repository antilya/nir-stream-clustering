"""Statistics for the WCEP18 pilot, based on the saved stream results."""

from datetime import date, timedelta

import numpy as np


def select_low_budget(
    request_times: list[int], *, window: int = 100, end_time: int | None = None,
) -> dict:
    """Use the floor of median positive demand in the unlimited baseline."""
    if type(window) is not int or window < 1:
        raise ValueError("window must be a positive integer")
    if not request_times:
        raise ValueError("no requests: a binding positive budget cannot be selected")
    if any(not isinstance(t, (int, np.integer)) or isinstance(t, bool) or t < 0
           for t in request_times):
        raise ValueError("request times must be nonnegative arrival indices")
    latest = max(request_times)
    last = latest if end_time is None else end_time
    if not isinstance(last, (int, np.integer)) or isinstance(last, bool) or last < latest:
        raise ValueError("invalid last arrival index")

    counts = np.bincount(request_times, minlength=last + 1)
    cumulative = np.concatenate(([0], np.cumsum(counts)))
    right = np.arange(1, len(counts) + 1)
    demand = cumulative[right] - cumulative[np.maximum(0, right - window)]
    positive = demand[demand > 0]
    maximum = int(positive.max())
    if maximum < 2:
        raise ValueError("no positive budget can bind the observed request windows")
    median = float(np.median(positive))
    budget = max(1, min(int(np.floor(median)), maximum - 1))
    return {
        "budget": budget,
        "window": window,
        "median_positive_demand": median,
        "maximum_demand": maximum,
        "calibration_windows_above_budget": int((demand > budget).sum()),
        "requests": len(request_times),
        "last_arrival_index": int(last),
        "actual_binding_requires_verification": True,
    }


def _calendar(run: dict) -> tuple[list[date], np.ndarray]:
    records = run["days"]
    if not records:
        raise ValueError("at least one daily record is required")
    recorded_days = [date.fromisoformat(row["day"]) for row in records]
    if len(set(recorded_days)) != len(recorded_days):
        raise ValueError("duplicate daily records")
    start, end = min(recorded_days), max(recorded_days)
    days = [start + timedelta(days=i) for i in range((end - start).days + 1)]
    values = np.zeros((len(days), 3), dtype=np.int64)
    for day, row in zip(recorded_days, records):
        counts = [row["articles"], row["errors"], row.get("flagged_errors", 0)]
        if any(not isinstance(x, (int, np.integer)) or x < 0 for x in counts):
            raise ValueError("daily counts must be nonnegative integers")
        if counts[2] > counts[1]:
            raise ValueError("flagged errors must be a subset of errors")
        # Repeated transfers are separate events and may outnumber arrivals.
        values[(day - start).days] = counts
    if values[:, 0].sum() == 0:
        raise ValueError("article exposure must be positive")
    return days, values


def _classes(run: dict) -> dict[str, dict]:
    rows = run["classes"]
    classes = {str(row["class_id"]): row for row in rows}
    if not classes:
        raise ValueError("at least one eligible class is required")
    if len(classes) != len(rows):
        raise ValueError("duplicate class ID")
    for row in classes.values():
        total, delay = row["total_count"], row["delay"]
        if total < 3 or not np.isfinite(delay) or not 0 <= delay <= total:
            raise ValueError("invalid class count or detection delay")
        date.fromisoformat(row["first_day"])
    return classes


def _ambiguous_count(run: dict) -> int:
    return sum(
        bool(transfer.get("eligible", False) and transfer.get("ambiguous_target", False))
        for transfer in run.get("transfers", ())
    )


def _wait_summary(waits: list[float], censored: int) -> dict:
    values = np.asarray(waits, dtype=float)
    return {
        "observed_mean": float(values.mean()) if waits else None,
        "sample_sd": float(values.std(ddof=1)) if len(waits) > 1 else None,
        "quartiles": np.quantile(values, [0.25, 0.5, 0.75]).tolist() if waits else None,
        "episodes": len(waits),
        "administratively_censored": censored,
        "complete_mean_identified": bool(waits) and censored == 0,
        "interpretation": "observed lower bound" if censored else "complete observed waits",
        "unit": "global article arrivals",
    }


def _rate_summary(cancellations: int, exposure: float) -> dict:
    return {
        "estimate": float(cancellations / exposure) if exposure > 0 else None,
        "cancellations": cancellations,
        "observed_time": float(exposure),
    }


def summarize_run(run: dict) -> dict:
    """Summarize an evaluator result, including waits and cancellation exposure.

    Cancellation exposure follows the ID until the next departure or the end
    of the stream. Actual and virtual memory waits may end earlier at discovery,
    expiry, or the corresponding admission time.
    """
    _, daily = _calendar(run)
    classes = _classes(run)
    end = run["end_time"]
    if not np.isfinite(end) or end < 0:
        raise ValueError("invalid end of observation")

    transfers = run.get("transfers", ())
    delays = set(run.get("virtual_delays", ()))
    for transfer in transfers:
        try:
            delays.update(int(key) for key in transfer.get("virtual_delay_times", {}))
        except (ValueError, TypeError) as error:
            raise ValueError("invalid virtual delay") from error
    if any(type(m) is not int or m < 1 for m in delays):
        raise ValueError("virtual delays must be positive integers")
    virtual = {str(m): {"S": [], "W": []} for m in sorted(delays)}
    virtual_censored = {m: {"S": 0, "W": 0} for m in virtual}
    waits, censored = [], 0
    cancellations = zero_time = error_episodes = 0
    exposure = before_exposure = after_exposure = 0.0
    before_events = after_events = unknown_window_events = unknown_window_episodes = 0

    for transfer in transfers:
        start = transfer["start"]
        if not np.isfinite(start) or not 0 <= start <= end:
            raise ValueError("transfer starts outside the observed stream")
        cancel = transfer.get("cancel_time")
        include = transfer.get("include_time")
        discovery = transfer.get("discovery_time")
        expiry = transfer.get("memory_expiry_time")
        review_exit = transfer.get("review_window_exit_time")
        virtual_times = transfer.get("virtual_delay_times", {})
        endpoints = (cancel, include, discovery, expiry, review_exit, *virtual_times.values())
        if any(t is not None and (not np.isfinite(t) or not start <= t <= end) for t in endpoints):
            raise ValueError("transfer endpoint outside the observed stream")
        correct, error = transfer.get("correct", False), transfer.get("error", False)
        if correct and error:
            raise ValueError("a transfer cannot be both correct and erroneous")
        if not transfer.get("eligible", False) or not (correct or error):
            continue

        if error:
            error_episodes += 1
            stop = end if cancel is None else cancel
            observed = stop - start
            exposure += observed
            cancellations += cancel is not None
            zero_time += cancel is not None and observed == 0
            if "review_window_exit_time" not in transfer:
                unknown_window_episodes += 1
                unknown_window_events += cancel is not None
            else:
                boundary = end if review_exit is None else review_exit
                before_exposure += min(stop, boundary) - start
                after_exposure += max(0, stop - boundary)
                if cancel is not None:
                    if review_exit is None or cancel < boundary:
                        before_events += 1
                    elif cancel > boundary:
                        after_events += 1
                    else:
                        cancel_index = transfer.get("cancel_event_index")
                        exit_index = transfer.get("review_window_exit_event_index")
                        if cancel_index is None or exit_index is None:
                            unknown_window_events += 1
                        elif cancel_index < exit_index:
                            before_events += 1
                        else:
                            after_events += 1

        fixed_endpoints = [t for t in (cancel, discovery, expiry) if t is not None]
        if correct:
            endpoints = fixed_endpoints if include is None else [*fixed_endpoints, include]
            waits.append(min(endpoints, default=end) - start)
            censored += not endpoints
        symbol = "S" if error else "W"
        for m, record in virtual.items():
            # An absent clock is uninstrumented, while a clock with value None
            # may be censored if none of its other endpoints were observed.
            if m not in virtual_times:
                continue
            elapsed = virtual_times[m]
            endpoints = fixed_endpoints if elapsed is None else [*fixed_endpoints, elapsed]
            record[symbol].append(min(endpoints, default=end) - start)
            virtual_censored[m][symbol] += not endpoints

    articles, errors, flagged = map(int, daily.sum(axis=0))
    ambiguous = _ambiguous_count(run)
    issues = []
    if zero_time:
        issues.append("zero_time_cancellations")
    if after_exposure > 0:
        issues.append("positive_exposure_outside_review_window")
    if unknown_window_episodes or unknown_window_events:
        issues.append("incomplete_review_window_observation")
    detected = sum(bool(row.get("detected")) for row in classes.values())
    detected_known = all("detected" in row for row in classes.values())
    return {
        "articles": articles,
        "errors": errors,
        "flagged_errors": flagged,
        "ambiguous_transfers": ambiguous,
        "error_rate_scope": "unambiguously erroneous transfers",
        "error_rate_per_1000": 1000 * errors / articles,
        "possible_error_rate_bounds_per_1000": [
            1000 * errors / articles, 1000 * (errors + ambiguous) / articles,
        ],
        "classes": len(classes),
        "detected_classes": detected if detected_known else None,
        "detected_fraction": detected / len(classes) if detected_known else None,
        "mean_delay": float(np.mean([row["delay"] for row in classes.values()])),
        "quality": run.get("quality"),
        "lambda": {
            **_rate_summary(cancellations, exposure),
            "episodes": error_episodes,
            "right_censored": error_episodes - cancellations,
            "zero_time_cancellations": zero_time,
            "unit": "per global article arrival",
            "interpretation": "descriptive cancellations per observed time",
            "before_review_end": _rate_summary(before_events, before_exposure),
            "after_review_end": _rate_summary(after_events, after_exposure),
            "episodes_with_unknown_review_window": unknown_window_episodes,
            "unclassified_review_window_cancellations": unknown_window_events,
            "exponential_assumption": {"verified": False, "structural_issues": issues},
        },
        "W": _wait_summary(waits, censored),
        "virtual_waits": {
            m: {symbol: _wait_summary(values, virtual_censored[m][symbol])
                for symbol, values in record.items()}
            for m, record in virtual.items()
        },
    }


def _interval(values: np.ndarray) -> tuple[list[float] | None, int]:
    missing = int(np.count_nonzero(~np.isfinite(values)))
    return (None, missing) if missing else (np.quantile(values, [0.025, 0.975]).tolist(), 0)


def _decision(rate_rows: list[dict], delta: float, interval: list[float] | None) -> dict:
    imprecise = [
        row for row in rate_rows
        if row["relative_half_width"] is None or row["relative_half_width"] > 0.20
    ]
    if not imprecise:
        frequency = "adequate_precision"
    elif any(row["errors"] < 100 for row in imprecise):
        frequency = "insufficient_events"
    else:
        frequency = "insufficient_precision"

    if interval is None:
        delay = "inconclusive"
    elif -1 < interval[0] and interval[1] < 1:
        delay = "below_minimum"
    elif abs(delta) >= 1 and (interval[0] > 0 or interval[1] < 0):
        delay = "preliminary_effect"
    else:
        delay = "inconclusive"

    if imprecise:
        combined = frequency
    elif delay == "preliminary_effect":
        combined = "preliminary_continue"
    else:
        combined = delay
    return {"frequency": frequency, "delay": delay, "combined": combined}


def _paired_daily(high: dict, low: dict) -> np.ndarray:
    days, high_daily = _calendar(high)
    low_days, low_daily = _calendar(low)
    if days != low_days or not np.array_equal(high_daily[:, 0], low_daily[:, 0]):
        raise ValueError("paired runs must have identical calendars and article exposure")
    high_classes, low_classes = _classes(high), _classes(low)
    if high_classes.keys() != low_classes.keys():
        raise ValueError("paired runs must contain the same classes")

    # Store the full class delay difference on its first day, preserving
    # classes whose observation crosses a block boundary.
    daily = np.zeros((len(days), 5), dtype=float)
    daily[:, :3] = np.column_stack((high_daily[:, 0], high_daily[:, 1], low_daily[:, 1]))
    for class_id, high_row in high_classes.items():
        low_row = low_classes[class_id]
        if any(high_row[key] != low_row[key] for key in ("first_day", "total_count")):
            raise ValueError("class metadata must match between paired runs")
        offset = (date.fromisoformat(high_row["first_day"]) - days[0]).days
        if not 0 <= offset < len(days):
            raise ValueError("class first day is outside the calendar")
        daily[offset, 3] += 1
        daily[offset, 4] += low_row["delay"] - high_row["delay"]
    return daily


def _paired_bootstrap(
    daily: np.ndarray, ambiguities: tuple[int, int], *, block_days: int, replicates: int, seed: int,
) -> dict:
    day_count = len(daily)
    block_count = (day_count + block_days - 1) // block_days
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, day_count - block_days + 1, (replicates, block_count))
    lengths = np.minimum(block_days, day_count - block_days * np.arange(block_count))
    # Use the same blocks for both budgets and every comparison statistic.
    prefix = np.vstack((np.zeros(daily.shape[1]), np.cumsum(daily, axis=0)))
    totals = (prefix[starts + lengths] - prefix[starts]).sum(axis=1)
    values = np.full((replicates, 3), np.nan)
    np.divide(1000 * totals[:, 1:3], totals[:, [0]], out=values[:, :2], where=totals[:, [0]] > 0)
    np.divide(totals[:, 4], totals[:, 3], out=values[:, 2], where=totals[:, 3] > 0)

    articles, high_errors, low_errors, class_count, delay_sum = daily.sum(axis=0)
    rate_rows = []
    for i, (errors, ambiguous) in enumerate(zip((high_errors, low_errors), ambiguities)):
        rate = float(1000 * errors / articles)
        interval, missing = _interval(values[:, i])
        rate_rows.append({
            "errors": int(errors),
            "rate_per_1000": rate,
            "ci95": interval,
            "ambiguous_transfers": ambiguous,
            "scope": "unambiguously erroneous transfers",
            "possible_error_rate_bounds_per_1000": [
                rate, float(1000 * (errors + ambiguous) / articles),
            ],
            "relative_half_width": (
                (interval[1] - interval[0]) / (2 * rate)
                if interval is not None and rate > 0 else None
            ),
            "count_guide_100_reached": int(errors) >= 100,
            "undefined_replicates": missing,
        })
    delta = float(delay_sum / class_count)
    interval, missing = _interval(values[:, 2])
    return {
        "method": "paired non-circular moving blocks of calendar-day results",
        "block_days": block_days,
        "replicates": replicates,
        "seed": seed,
        "high_rate": rate_rows[0],
        "low_rate": rate_rows[1],
        "delay_difference": {
            "estimate": delta,
            "ci95": interval,
            "undefined_replicates": missing,
            "direction": "low B minus high B",
        },
        "decision": _decision(rate_rows, delta, interval),
    }


def compare_runs(
    high: dict, low: dict, *, block_days: int = 14, replicates: int = 2000,
    seed: int = 20261019, sensitivity: tuple[int, ...] = (7, 28),
) -> dict:
    """Compare the immediate-inclusion runs of one order at different budgets."""
    daily = _paired_daily(high, low)
    if type(block_days) is not int or not 1 <= block_days < len(daily):
        raise ValueError("block length must be a positive integer shorter than the calendar")
    if type(replicates) is not int or replicates < 2:
        raise ValueError("at least two bootstrap replicates are required")
    ambiguities = (_ambiguous_count(high), _ambiguous_count(low))
    primary = _paired_bootstrap(
        daily, ambiguities, block_days=block_days, replicates=replicates, seed=seed,
    )
    alternatives, skipped = [], []
    for length in dict.fromkeys(sensitivity):
        if length == block_days:
            continue
        if type(length) is not int or not 1 <= length < len(daily):
            skipped.append(length)
            continue
        alternatives.append(_paired_bootstrap(
            daily, ambiguities, block_days=length, replicates=replicates, seed=seed,
        ))
    primary["block_sensitivity"] = alternatives
    primary["skipped_block_lengths"] = skipped
    primary["block_sensitive"] = any(item["decision"] != primary["decision"] for item in alternatives)
    return primary
