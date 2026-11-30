from dataclasses import asdict

from ...core.engine import StreamEngine
from ...core.vectors import NormalizedEmbeddings
from ...datasets.data import WCEPDataset, _WCEP_DATASET_FILES, order_rows
from ..experiment import WCEP_CONFIG, _run_wcep
from .statistics import compare_runs, select_low_budget, summarize_run


_ORDER_SEEDS = (None, 0, 1)
_DELAYS = (0, 1, 3, 10)


def _calibrate_budget(dataset: WCEPDataset, embeddings: NormalizedEmbeddings) -> dict:
    engine = StreamEngine(embeddings, config=WCEP_CONFIG, budget=None, delay=0)
    for row_id in dataset.order:
        engine.arrive(row_id, dataset.articles[row_id].day)
    engine.finish()

    request_times = [request["t"] for request in engine.request_log]
    return {
        "order": "original",
        "B": None,
        "m": 0,
        "request_times": request_times,
        "choice": select_low_budget(
            request_times, window=WCEP_CONFIG.budget_window, end_time=engine.t,
        ),
        "outcomes_computed": False,
    }


def run_pilot(dataset: WCEPDataset) -> dict:
    """Run the WCEP18 pilot with the fixed grid and frozen input pair."""
    files = _WCEP_DATASET_FILES["WCEP18"]
    if (dataset.data_sha256, dataset.embeddings_sha256) != (files.data_sha256, files.embeddings_sha256):
        raise ValueError("the pilot requires the pinned WCEP18 data and embeddings")

    embeddings = NormalizedEmbeddings(dataset.embeddings)
    calibration = _calibrate_budget(dataset, embeddings)
    budgets = {"high": None, "low": calibration["choice"]["budget"]}
    runs = {}
    comparisons = {}
    for seed in _ORDER_SEEDS:
        order = order_rows(dataset, seed)
        name = "original" if seed is None else f"seed{seed}"
        baselines = {}
        for arm, budget in budgets.items():
            for delay in _DELAYS:
                report = _run_wcep(
                    dataset, order, embeddings=embeddings, budget=budget, delay=delay, config=WCEP_CONFIG, seed=seed,
                )
                summary = summarize_run(report["result"])
                report["summary"] = summary
                runs[f"{name}_{arm}_m{delay}"] = report
                if delay == 0:
                    baselines[arm] = report
                else:
                    immediate = baselines[arm]["summary"]
                    baseline_intensity = immediate["lambda"]["estimate"]
                    delayed_intensity = summary["lambda"]["estimate"]
                    report["against_immediate"] = {
                        "delay_gain": immediate["mean_delay"] - summary["mean_delay"],
                        "cancellation_intensity_delayed_minus_immediate": (
                            delayed_intensity - baseline_intensity
                            if delayed_intensity is not None and baseline_intensity is not None else None
                        ),
                    }

        high, low = baselines["high"], baselines["low"]
        comparison = compare_runs(high["result"], low["result"])
        comparison["low_budget_binding"] = low["budget_use"]["binding"]
        if not comparison["low_budget_binding"]:
            comparison["usable_decision"] = "budget_not_binding"
        elif comparison["block_sensitive"]:
            comparison["usable_decision"] = "block_length_sensitive"
        else:
            comparison["usable_decision"] = comparison["decision"]["combined"]
        comparisons[name] = comparison

    decisions = {name: comparison["usable_decision"] for name, comparison in comparisons.items()}
    return {
        "dataset": "WCEP18",
        "data_sha256": dataset.data_sha256,
        "embeddings_sha256": dataset.embeddings_sha256,
        "config": asdict(WCEP_CONFIG),
        "budgets": budgets,
        "delays": list(_DELAYS),
        "calibration": calibration,
        "completed_runs": len(runs),
        "runs": runs,
        "comparisons": comparisons,
        "decisions_by_order": decisions,
        "order_sensitive": len(set(decisions.values())) > 1,
    }
