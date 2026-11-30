from collections.abc import Iterable
from dataclasses import asdict
from itertools import chain
from statistics import fmean

from ...core.engine import EngineConfig
from ...core.vectors import NormalizedEmbeddings
from ...datasets.data import WCEPDataset, order_rows
from ..experiment import WCEP_CONFIG, WCEP_LOW_BUDGET, _class_gains, _run_wcep
from ..h1_h3_analysis import summarize_h1, summarize_transfer_precision


ROBUSTNESS_BUDGETS = (None, 5, WCEP_LOW_BUDGET, 20, 40)
ROBUSTNESS_DELAYS = (0, 1, 3, 10)
ROBUSTNESS_REPEATS = 2


def _population(classes: list[dict], gains: list[dict]) -> dict:
    size = len(classes)
    detected = sum(row["detected"] for row in classes)
    return {
        "classes": size,
        "detected": detected,
        "detected_fraction": detected / size if size else None,
        "mean_delay": fmean(row["delay"] for row in classes) if size else None,
        "mean_gain": fmean(row["gain"] for row in gains) if size else None,
    }


def _cell(
    dataset: WCEPDataset, order: list[int], immediate: dict, current: dict, injected: frozenset[str],
) -> tuple[dict, dict[str, int]]:
    result = current["result"]
    classes = result["classes"]
    gains = _class_gains(immediate, current)
    early = summarize_h1(dataset.labels, order, immediate["result"]["transfers"], gains)
    early_gains = {row["class_id"]: row["gain"] for row in early.pop("class_gains")}
    cell = {
        "B": current["B"],
        "m": current["m"],
        "quality": result["quality"],
        "budget_use": current["budget_use"],
        "transfer_precision": summarize_transfer_precision(result["transfers"]),
        "all_classes": _population(classes, gains),
        "early_error": early,
    }
    if injected:
        cell["injected_classes"] = _population(
            [row for row in classes if row["class_id"] in injected],
            [row for row in gains if row["class_id"] in injected],
        )
    return cell, early_gains


def _common_comparisons(cells: dict, early_gains: dict) -> None:
    for (budget, delay), cell in cells.items():
        if budget is None or (None, delay) not in cells:
            continue
        limited, unlimited = early_gains[budget, delay], early_gains[None, delay]
        common = limited.keys() & unlimited.keys()
        cell["common_early_error_vs_unlimited"] = {
            "classes": len(common),
            "mean_gain_difference": fmean(limited[key] - unlimited[key] for key in common) if common else None,
        }


def _order_mean(values: Iterable[float | None]) -> dict:
    defined = [value for value in values if value is not None]
    return {"mean": fmean(defined) if defined else None, "defined_orders": len(defined)}


def _summarize(cells: list[dict]) -> dict:
    result = {
        "B": cells[0]["B"],
        "m": cells[0]["m"],
        "orders": len(cells),
        "bcubed_f1": _order_mean(cell["quality"]["bcubed_f1"] for cell in cells),
        "transfer_precision": _order_mean(cell["transfer_precision"]["precision"] for cell in cells),
        "early_error_mean_gain": _order_mean(cell["early_error"]["mean_gain"] for cell in cells),
    }
    for group in ("all_classes", "injected_classes"):
        if group in cells[0]:
            result[group] = {
                key: _order_mean(cell[group][key] for cell in cells)
                for key in ("detected_fraction", "mean_delay", "mean_gain")
            }
    if "common_early_error_vs_unlimited" in cells[0]:
        result["common_early_error_mean_gain_difference"] = _order_mean(
            cell["common_early_error_vs_unlimited"]["mean_gain_difference"] for cell in cells
        )
    return result


def run_robustness(
    dataset: WCEPDataset,
    *,
    budgets: Iterable[int | None] = ROBUSTNESS_BUDGETS,
    delays: Iterable[int] = ROBUSTNESS_DELAYS,
    repeats: int = ROBUSTNESS_REPEATS,
    injected_classes: Iterable[str] = (),
    config: EngineConfig = WCEP_CONFIG,
) -> dict:
    """Compare delays with m=0 on the same input, budget and within-day order."""
    budgets, delays = tuple(budgets), tuple(delays)
    if not budgets or any(b is not None and (type(b) is not int or b < 1) for b in budgets):
        raise ValueError("budgets must be positive integers or unlimited")
    if not delays or any(type(m) is not int or m < 0 for m in delays):
        raise ValueError("delays must be nonnegative integers")
    if len(set(budgets)) != len(budgets) or len(set(delays)) != len(delays):
        raise ValueError("budgets and delays must be unique")
    if type(repeats) is not int or repeats < 0:
        raise ValueError("repeats must be a nonnegative integer")
    if not dataset.order:
        raise ValueError("stream is empty")
    if 0 not in delays:
        delays = (0, *delays)
    injected = frozenset(injected_classes)
    if injected - set(dataset.labels.values()):
        raise ValueError("injected class labels are absent from the stream")
    fixed_rows = frozenset(row for row, label in dataset.labels.items() if label in injected)

    embeddings = NormalizedEmbeddings(dataset.embeddings)
    orders = []
    for seed in chain((None,), range(repeats)):
        order = order_rows(dataset, seed, fixed_rows=fixed_rows)
        cells, early_gains = {}, {}
        for budget in budgets:
            immediate = _run_wcep(
                dataset, order, embeddings=embeddings, budget=budget, delay=0, config=config, seed=seed,
            )
            for delay in delays:
                current = immediate if delay == 0 else _run_wcep(
                    dataset, order, embeddings=embeddings, budget=budget, delay=delay, config=config, seed=seed,
                )
                cells[budget, delay], early_gains[budget, delay] = _cell(
                    dataset, order, immediate, current, injected,
                )
                del current
            del immediate
        _common_comparisons(cells, early_gains)
        orders.append({
            "order": "original" if seed is None else f"seed{seed}",
            "seed": seed,
            "cells": list(cells.values()),
        })

    return {
        "data_sha256": dataset.data_sha256,
        "embeddings_sha256": dataset.embeddings_sha256,
        "encoder": dataset.encoder,
        "config": asdict(config),
        "budgets": list(budgets),
        "delays": list(delays),
        "injected_class_ids": sorted(injected),
        "orders": orders,
        "summary": [_summarize(list(cells)) for cells in zip(*(order["cells"] for order in orders))],
    }
