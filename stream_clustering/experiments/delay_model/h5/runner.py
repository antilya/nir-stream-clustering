from collections.abc import Iterable
from dataclasses import asdict, replace
from fractions import Fraction
from math import isfinite

from ....core.engine import EngineConfig, StreamEngine
from ....core.evaluation import Evaluator
from ....core.vectors import NormalizedEmbeddings
from ....datasets.data import WCEPDataset
from ...experiment import WCEP_CONFIG, WCEP_LOW_BUDGET, _finish_stream, _wcep_report
from ..paired import PAIRED_DELAYS
from .analysis import forecast_h5, pair_h5, summarize_h5
from .controls import ConfidenceQuotaEngine, admission_fraction, quota_accounting


_REVIEW_THRESHOLDS = (75, 85, 95)
_BUDGETS = {"high": None, "low": WCEP_LOW_BUDGET}
_INPUTS = ("data_sha256", "embeddings_sha256")


def _calibration(reports: Iterable[dict], dataset: WCEPDataset) -> tuple[dict, dict]:
    source, coefficients = {}, {}
    config = asdict(WCEP_CONFIG)
    try:
        for report in reports:
            budget = report["B"]
            if budget not in _BUDGETS.values() or budget in coefficients:
                raise ValueError("H5 requires one calibration for each budget")
            if (
                report["complete"] is not True
                or report["order"] != "original"
                or report["config"] != config
            ):
                raise ValueError("H5 requires complete WCEP18 calibration in the original condition")
            identity = {key: report[key] for key in _INPUTS}
            if not all(identity.values()) or identity["data_sha256"] == dataset.data_sha256:
                raise ValueError("H5 calibration must use a different input stream")
            if source and source != identity:
                raise ValueError("H5 calibrations must use the same input stream")
            source = identity

            values = {}
            for m in PAIRED_DELAYS:
                pair = report["coefficients"][str(m)]
                for field in ("c", "b"):
                    coefficient = pair[field]
                    if coefficient is not None and not isfinite(coefficient):
                        raise ValueError("H5 calibration coefficients must be finite")
                values[m] = pair
            coefficients[budget] = values
    except (KeyError, TypeError) as error:
        raise ValueError("invalid H5 calibration report") from error

    if coefficients.keys() != set(_BUDGETS.values()):
        raise ValueError("H5 requires one calibration for each budget")
    return source, coefficients


def _rollout(
    dataset: WCEPDataset, embeddings: NormalizedEmbeddings, config: EngineConfig, budget_name: str, *,
    policy: str, delay: int | None, fraction: Fraction | None = None,
) -> dict:
    budget = _BUDGETS[budget_name]
    evaluator = Evaluator(dataset, virtual_delays=PAIRED_DELAYS)
    if policy == "confidence":
        engine = ConfidenceQuotaEngine(
            embeddings, config=config, budget=budget, observer=evaluator, fraction=fraction,
        )
    else:
        hold = len(dataset.articles) + 1 if delay is None else delay
        engine = StreamEngine(embeddings, config, budget, hold, evaluator)
    result = _finish_stream(engine, evaluator, dataset.articles, dataset.order)
    report = _wcep_report(dataset, engine, result)
    usage = report["budget_use"]
    usage["blocked_fraction"] = usage["blocked"] / usage["requests"] if usage["requests"] else None
    report["condition"] = _condition(config, budget_name, policy, delay)
    if isinstance(engine, ConfidenceQuotaEngine):
        report["quota_rounds"] = engine.round_diagnostics
        report["quota_summary"] = engine.quota_summary()
    return report


def _condition(config: EngineConfig, budget_name: str, policy: str, delay: int | None) -> dict:
    return {
        "review_threshold": config.review_threshold,
        "budget_name": budget_name,
        "B": _BUDGETS[budget_name],
        "policy": policy,
        "m": delay,
        "order": "original",
    }


def _confidence_case(
    dataset: WCEPDataset, embeddings: NormalizedEmbeddings,
    config: EngineConfig, budget_name: str, group: str, delay: int,
    cases: dict, ratio: list[int] | None,
) -> dict:
    if ratio is None:
        return {
            "condition": _condition(config, budget_name, "confidence", delay),
            "available": False,
            "unavailable_reason": "undefined target admission fraction",
        }
    fraction = Fraction(*ratio)
    if 0 < fraction < 1:
        return _rollout(
            dataset, embeddings, config, budget_name, policy="confidence", delay=delay, fraction=fraction,
        )

    alias = f"{group}_{'m0' if fraction else 'never'}"
    endpoint = cases[alias]
    return {
        **endpoint,
        "condition": _condition(config, budget_name, "confidence", delay),
        "exact_endpoint_alias": alias,
        "quota_summary": quota_accounting(endpoint["result"], fraction, memory_days=config.memory_days),
    }


def _control_comparisons(pairs: dict, predictions: dict) -> dict:
    pairs_of_policies = {"confidence": [], "never": []}
    for name in predictions:
        if pairs[name]["G"] is None:
            continue
        group = name.rsplit("_", 1)[0]
        finite = pairs[name]["total_gain"]
        pairs_of_policies["never"].append(finite - pairs[f"{group}_never"]["total_gain"])
        confidence = pairs.get(f"{name}_vs_confidence")
        if confidence is not None:
            pairs_of_policies["confidence"].append(confidence["total_gain"])
    return {
        policy: {
            "better": sum(gain > 0 for gain in gains),
            "equal": sum(gain == 0 for gain in gains),
            "worse": sum(gain < 0 for gain in gains),
        }
        for policy, gains in pairs_of_policies.items()
    }


def run_h5(dataset: WCEPDataset, *, calibration_reports: Iterable[dict]) -> dict:
    source, coefficients = _calibration(calibration_reports, dataset)
    if not dataset.order:
        raise ValueError("stream is empty")
    embeddings = NormalizedEmbeddings(dataset.embeddings)
    start_day = dataset.articles[dataset.order[0]].day.isoformat()
    end_day = dataset.articles[dataset.order[-1]].day.isoformat()
    configs = {threshold: replace(WCEP_CONFIG, review_threshold=threshold / 100) for threshold in _REVIEW_THRESHOLDS}
    groups = {
        f"r{threshold:03d}_{budget}": (config, budget)
        for threshold, config in configs.items() for budget in _BUDGETS
    }
    cases = {
        f"{group}_m0": _rollout(dataset, embeddings, config, budget, policy="finite", delay=0)
        for group, (config, budget) in groups.items()
    }
    predictions = {
        f"{group}_m{delay}": forecast_h5(
            cases[f"{group}_m0"]["result"], coefficients[_BUDGETS[budget]][delay], delay=delay,
        )
        for group, (_, budget) in groups.items() for delay in PAIRED_DELAYS
    }
    for group, (config, budget) in groups.items():
        for delay in PAIRED_DELAYS:
            cases[f"{group}_m{delay}"] = _rollout(dataset, embeddings, config, budget, policy="finite", delay=delay)
        cases[f"{group}_never"] = _rollout(dataset, embeddings, config, budget, policy="never", delay=None)

    fractions = {}
    for group, (config, budget) in groups.items():
        for delay in PAIRED_DELAYS:
            case_id, finite = f"{group}_conf{delay}", f"{group}_m{delay}"
            accounting = admission_fraction(cases[finite]["result"], memory_days=config.memory_days)
            fractions[case_id] = {"source_case_id": finite, "accounting": accounting}
            cases[case_id] = _confidence_case(
                dataset, embeddings, config, budget, group, delay, cases, accounting["fraction"],
            )

    def compare(before: str, after: str) -> dict:
        return pair_h5(
            cases[before]["result"]["classes"], cases[after]["result"]["classes"],
            start_day=start_day, end_day=end_day,
        )

    pairs = {
        case_id: compare(f"{case_id.rsplit('_', 1)[0]}_m0", case_id)
        for case_id, case in cases.items()
        if not case_id.endswith("_m0") and case.get("available") is not False
    }
    for control, target in fractions.items():
        if cases[control].get("available") is not False:
            finite = target["source_case_id"]
            pairs[f"{finite}_vs_confidence"] = compare(control, finite)

    return {
        "source": source,
        "target": {key: getattr(dataset, key) for key in _INPUTS},
        "start_day": start_day,
        "end_day": end_day,
        "cases": cases,
        "predictions": predictions,
        "fractions": fractions,
        "pairs": pairs,
        "control_comparisons": _control_comparisons(pairs, predictions),
        **summarize_h5(pairs, predictions, start_day=start_day, end_day=end_day),
    }
