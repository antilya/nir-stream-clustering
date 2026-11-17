from collections import Counter

import numpy as np


def summarize_transfer_precision(
    transfers: list[dict], *, classes: set[str] | None = None,
) -> dict:
    correct = error = ambiguous = 0
    for transfer in transfers:
        if not transfer["eligible"] or (
            classes is not None and transfer["class_id"] not in classes
        ):
            continue
        if transfer["correct"]:
            correct += 1
        elif transfer["error"]:
            error += 1
        else:
            ambiguous += 1

    clear = correct + error
    return {
        "transfers": clear + ambiguous,
        "correct": correct,
        "error": error,
        "ambiguous": ambiguous,
        "precision": correct / clear if clear else None,
    }


def summarize_h1(
    labels: dict[int, str],
    order: list[int],
    baseline_transfers: list[dict],
    class_gains: list[dict],
) -> dict:
    error_rows = {
        transfer["row_id"]
        for transfer in baseline_transfers
        if transfer["eligible"] and transfer["error"]
    }
    class_sizes = Counter()
    early_errors = set()
    for row_id in order:
        label = labels[row_id]
        class_sizes[label] += 1
        if class_sizes[label] <= 3 and row_id in error_rows:
            early_errors.add(label)

    selected = [row for row in class_gains if row["class_id"] in early_errors]
    classes = len(selected)
    articles = sum(class_sizes[row["class_id"]] for row in selected)
    improved = sum(row["gain"] > 0 for row in selected)
    worsened = sum(row["gain"] < 0 for row in selected)
    return {
        "classes": classes,
        "class_share": classes / len(class_sizes) if classes else 0.0,
        "article_share": articles / len(order) if classes else 0.0,
        "mean_gain": sum(row["gain"] for row in selected) / classes if classes else None,
        "improved": improved,
        "worsened": worsened,
        "unchanged": classes - improved - worsened,
        "class_gains": selected,
    }


def compare_h2_order(low: dict, high: dict, *, seed: int | None) -> dict:
    low_gains = {row["class_id"]: row["gain"] for row in low["class_gains"]}
    high_gains = {row["class_id"]: row["gain"] for row in high["class_gains"]}
    common = []
    for class_id in sorted(low_gains.keys() & high_gains.keys()):
        gain_low = low_gains[class_id]
        gain_high = high_gains[class_id]
        common.append({
            "class_id": class_id,
            "gain_low": gain_low,
            "gain_high": gain_high,
            "difference": gain_low - gain_high,
        })
    return {
        "order": "original" if seed is None else f"seed{seed}",
        "seed": seed,
        "low": low,
        "high": high,
        "common": {
            "classes": len(common),
            "difference_low_minus_high": (
                sum(row["difference"] for row in common) / len(common) if common else None
            ),
            "class_gains": common,
        },
    }


def _class_bootstrap(samples: list[dict[str, int]], seed: int) -> dict:
    labels = sorted({label for row in samples for label in row})
    counts = np.array([[label in row for row in samples] for label in labels], dtype=np.int64)
    gains = np.array([[row.get(label, 0) for row in samples] for label in labels], dtype=np.int64)
    probabilities = np.full(len(labels), 1 / len(labels))
    rng = np.random.default_rng(seed)
    resamples, batch_size = 20_000, 1000
    estimates = []
    invalid = 0
    for _ in range(resamples // batch_size):
        weights = rng.multinomial(len(labels), probabilities, size=batch_size)
        denominators = weights @ counts
        valid = (denominators > 0).all(axis=1)
        invalid += batch_size - int(np.count_nonzero(valid))
        means = (weights[valid] @ gains) / denominators[valid]
        estimates.extend(means.mean(axis=1))

    interval = np.quantile(estimates, [0.025, 0.975]).tolist() if estimates else None
    return {
        "ci95": None if invalid else interval,
        "conditional_ci95": interval,
        "resamples": resamples,
        "unique_classes": len(labels),
        "seed": seed,
        "invalid_resamples": invalid,
    }


def _summarize_orders(orders: list[dict], group: str, metric: str, seed: int) -> dict:
    samples = [
        {row["class_id"]: row[metric] for row in order[group]["class_gains"]}
        for order in orders
    ]
    means = [sum(row.values()) / len(row) for row in samples if row]
    empty_orders = len(samples) - len(means)
    complete = bool(means) and empty_orders == 0
    return {
        "mean_of_order_means": sum(means) / len(means) if complete else None,
        "empty_orders": empty_orders,
        "class_bootstrap": _class_bootstrap(samples, seed) if complete else None,
    }


def summarize_h2(orders: list[dict]) -> dict:
    return {
        "high": _summarize_orders(orders, "high", "gain", seed=20261105),
        "low": _summarize_orders(orders, "low", "gain", seed=20261106),
        "common_difference": _summarize_orders(orders, "common", "difference", seed=20261107),
    }


def _gain_per_percentage_point(deltas: list[tuple[float, float]]) -> float | None:
    precision_sum_squares = sum(dp * dp for dp, _ in deltas)
    if not precision_sum_squares:
        return None
    return sum(dp * dg for dp, dg in deltas) / precision_sum_squares / 100


def _within_budget(points: list[tuple[float | None, float | None]]) -> dict:
    complete = [(p, g) for p, g in points if p is not None and g is not None]
    slope = None
    if len(complete) >= 2:
        # Center on the first point first so identical precisions stay exactly equal.
        first_p, first_g = complete[0]
        shifted = [(p - first_p, g - first_g) for p, g in complete]
        mean_p = sum(p for p, _ in shifted) / len(shifted)
        mean_g = sum(g for _, g in shifted) / len(shifted)
        slope = _gain_per_percentage_point([(p - mean_p, g - mean_g) for p, g in shifted])
    return {"orders_with_data": len(complete), "gain_per_percentage_point": slope}


def _natural_precision_relationship(orders: list[dict], *, common: bool) -> dict:
    comparisons = [order["common"] for order in orders] if common else orders
    points = {
        budget: [
            (order[budget]["m0"]["precision"], order[budget]["mean_gain"])
            for order in comparisons
        ]
        for budget in ("low", "high")
    }
    differences = []
    complete = []
    for order, (p_low, g_low), (p_high, g_high) in zip(
        orders, points["low"], points["high"], strict=True,
    ):
        dp = p_low - p_high if p_low is not None and p_high is not None else None
        dg = g_low - g_high if g_low is not None and g_high is not None else None
        differences.append({
            "order": order["order"],
            "seed": order["seed"],
            "precision_low_minus_high": dp,
            "gain_low_minus_high": dg,
        })
        if dp is not None and dg is not None:
            complete.append((dp, dg))

    return {
        "paired_across_budgets": {
            "gain_per_percentage_point": _gain_per_percentage_point(complete),
            "orders_with_lower_gain_at_higher_precision": sum(dp * dg < 0 for dp, dg in complete),
            "orders_with_higher_gain_at_higher_precision": sum(dp * dg > 0 for dp, dg in complete),
            "orders_with_equal_precision": sum(dp == 0 for dp, _ in complete),
            "orders_with_equal_gain_at_different_precision": sum(dp != 0 and dg == 0 for dp, dg in complete),
            "orders_without_paired_data": len(orders) - len(complete),
            "order_differences": differences,
        },
        "within_budgets": {budget: _within_budget(values) for budget, values in points.items()},
    }


def summarize_h3(orders: list[dict]) -> dict:
    """Relate delay gain to realized transfer precision measured at m=0.

    Within-order budget differences remove order-level intercepts. All slopes are
    descriptive because repeat orders contain the same articles and classes.
    """
    return {
        "precision_delay": 0,
        "all_classes": _natural_precision_relationship(orders, common=False),
        "common_classes": _natural_precision_relationship(orders, common=True),
    }
