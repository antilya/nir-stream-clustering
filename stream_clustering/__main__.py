import json
from argparse import ArgumentParser, ArgumentTypeError
from collections import defaultdict
from fractions import Fraction
from pathlib import Path
from tempfile import NamedTemporaryFile

from .data import WCEP_DATASETS, load_local_wcep, load_wcep
from .demo import main as demo
from .diagnostic_effects import summarize_single_effects
from .diagnostic_windows import compare_exposure_runs
from .experiment import (
    H2_REPEATS,
    PRECISION_POINTS,
    WCEP_CONFIG,
    run_controlled_precision,
    run_h2,
    run_natural_precision,
    run_wcep,
    run_wcep_pair,
)
from .exposure import summarize_exposure_series
from .h5 import run_h5
from .joint import run_joint_effects
from .paired import PAIRED_DELAYS, run_paired_effects
from .pilot import run_pilot
from .threshold import compare_wcep_thresholds
from .threshold_inference import H4_BLOCK_DAYS, H4_REPLICATES, H4_SEED


def _budget(value: str) -> int | None:
    if value == "unlimited":
        return None
    try:
        budget = int(value)
        if budget > 0:
            return budget
    except ValueError:
        pass
    raise ArgumentTypeError("B must be a positive integer or unlimited")


def _quota(value: str) -> Fraction:
    try:
        return Fraction(value)
    except (ValueError, ZeroDivisionError) as error:
        raise ArgumentTypeError("invalid precision") from error


def _save(output: Path, result: dict) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    stream = NamedTemporaryFile("w", encoding="utf-8", dir=output.parent, delete=False)
    temporary = Path(stream.name)
    try:
        with stream:
            json.dump(result, stream, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
            stream.write("\n")
        output.hardlink_to(temporary)
    finally:
        temporary.unlink()


def _read_report(path: Path) -> dict:
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def _saved_exposure(path: Path) -> dict:
    baseline = _read_report(path)
    try:
        result = baseline["result"]
        delays = result["virtual_delays"]
        if baseline["m"] != 0 or not delays:
            raise ValueError("baseline must be an m=0 run with virtual delays")
        classes = {row["class_id"] for row in result["classes"]}
        return {
            **{key: baseline[key] for key in ("order", "B", "config", "data_sha256", "embeddings_sha256")},
            "classes": len(classes),
            "end_time": result["end_time"],
            **summarize_exposure_series(result, classes=classes),
        }
    except (KeyError, TypeError) as error:
        raise ValueError("invalid baseline report") from error


def _saved_model_diagnostics(args) -> dict:
    windows = []
    try:
        if args.pilot:
            groups = defaultdict(list)
            for run in _read_report(args.pilot)["runs"].values():
                groups[run["order"], run["B"]].append(run)
            if not groups:
                raise ValueError("pilot contains no runs")
            for runs in groups.values():
                baselines = [run for run in runs if run["m"] == 0]
                if len(baselines) != 1:
                    raise ValueError("each pilot order and budget requires exactly one m=0 run")
                windows.append(compare_exposure_runs(baselines[0], (run for run in runs if run["m"] != 0)))
        elif args.baseline:
            windows.append(compare_exposure_runs(
                _read_report(args.baseline), (_read_report(path) for path in args.delayed),
            ))
    except (AttributeError, KeyError, TypeError) as error:
        raise ValueError("invalid WCEP run or pilot report") from error
    return {
        "exposure": windows,
        "single_effects": [summarize_single_effects(_read_report(path)) for path in args.single_effects],
    }


def main() -> None:
    parser = ArgumentParser()
    commands = parser.add_subparsers(dest="command")
    load = commands.add_parser("load", help="Load WCEP data")
    run = commands.add_parser("run", help="Run a WCEP experiment")
    pilot = commands.add_parser("pilot", help="Run the full WCEP18 pilot")
    pair = commands.add_parser("pair", help="Compare m=0 and m=1 on WCEP")
    h2 = commands.add_parser("h2", help="Measure natural delay gains and transfer precision (H1–H3)")
    precision = commands.add_parser("precision", help="Measure natural transfer precision")
    controlled = commands.add_parser("controlled-precision", help="Run controlled precision series")
    paired = commands.add_parser("paired-effects", help="Delay one transfer per replay")
    exposure = commands.add_parser("exposure", help="Measure S and W from an m=0 report")
    diagnostics = commands.add_parser("model-diagnostics", help="Compare S and W and diagnose singleton effects")
    joint = commands.add_parser("joint-effects", help="Compare joint delays with the sum of singleton effects")
    threshold = commands.add_parser("threshold", help="Compare the forecast and measured thresholds with a block bootstrap (H4)")
    h5 = commands.add_parser("h5", help="Run the HRSTORY review series and memory controls")
    for command in (load, run, pilot, pair, h2, precision, controlled, paired, joint, h5):
        source = command.add_mutually_exclusive_group(required=True)
        datasets = ("WCEP18",) if command is pilot else WCEP_DATASETS
        source.add_argument("--dataset", type=str.upper, choices=datasets, help="Use the local dataset")
        source.add_argument("--data", type=Path, help="WCEP JSON (requires --embeddings)")
        command.add_argument("--embeddings", type=Path, help="Embeddings NPY for --data")
        command.add_argument("--metadata", type=Path, help="Optional JSON with checksums for --data")
    for command in (run, pair, controlled, paired):
        command.add_argument("--budget", type=_budget, required=True, metavar="B", help="Budget or unlimited")
    for command in (run, pilot, pair, h2, precision, controlled, paired, exposure, diagnostics, joint, threshold, h5):
        command.add_argument("--output", type=Path, required=True, help="New result JSON")
    run.add_argument("--delay", type=int, required=True, metavar="m", help="Memory admission delay")
    paired.add_argument("--delay", type=int, action="append", metavar="m", help="Delay to test (default: 1, 3, 10)")
    paired.add_argument("--move-index", type=int, action="append", help="Replay only this accepted move (repeatable)")
    exposure.add_argument("--baseline", type=Path, required=True, help="Saved m=0 run JSON")
    window_source = diagnostics.add_mutually_exclusive_group()
    window_source.add_argument("--pilot", type=Path, help="Saved WCEP18 pilot JSON")
    window_source.add_argument("--baseline", type=Path, help="Saved m=0 run JSON (requires --delayed)")
    diagnostics.add_argument("--delayed", type=Path, action="append", help="Matching delayed run JSON (repeatable)")
    diagnostics.add_argument("--single-effects", type=Path, action="append", default=[], help="Saved paired-effects JSON")
    joint.add_argument("--single-effects", type=Path, required=True, help="Saved paired-effects JSON for this budget")
    joint.add_argument("--pair", type=int, nargs=2, action="append", required=True, metavar=("A", "B"),
                       help="Two baseline move indices from paired-effects (repeatable)")
    joint.add_argument("--delay", type=int, default=1, metavar="m", help="Delay for both transfers (default: 1)")
    controlled.add_argument(
        "--precision", type=_quota, choices=PRECISION_POINTS, action="append", metavar="p",
        help="Nominal quota (repeatable, default: 0, 1/2, 1)",
    )
    threshold.add_argument("--calibration", type=Path, required=True, help="WCEP18 paired-effects JSON")
    threshold.add_argument("--exposure", type=Path, required=True, help="WCEP19 exposure JSON")
    threshold.add_argument("--source", type=Path, action="append", required=True, help="WCEP18 controlled-precision JSON")
    threshold.add_argument("--target", type=Path, action="append", required=True, help="WCEP19 controlled-precision JSON")
    threshold.add_argument("--block-days", type=int, default=H4_BLOCK_DAYS,
                           help="Calendar days per bootstrap block (default: %(default)s)")
    threshold.add_argument("--replicates", type=int, default=H4_REPLICATES,
                           help="Bootstrap repetitions (default: %(default)s)")
    threshold.add_argument("--seed", type=int, default=H4_SEED, help="Bootstrap seed (default: %(default)s)")
    h5.add_argument(
        "--calibration", type=Path, action="append", required=True,
        help="WCEP18 paired-effects JSON (one per budget)",
    )
    for command, repeats in ((h2, H2_REPEATS), (precision, 0)):
        command.add_argument("--repeats", type=int, default=repeats, help="Within-day shuffles (default: %(default)s)")
    args = parser.parse_args()

    if args.command is None:
        demo()
        return

    if args.command == "run" and args.delay < 0:
        run.error("m must be nonnegative")
    if args.command in ("h2", "precision") and args.repeats < 0:
        commands.choices[args.command].error("repeats must be a nonnegative integer")
    if args.command == "paired-effects":
        if args.delay and any(delay < 1 for delay in args.delay):
            paired.error("m must be positive")
        if args.move_index and any(index < 0 for index in args.move_index):
            paired.error("move index must be nonnegative")
    if args.command == "model-diagnostics":
        if bool(args.baseline) != bool(args.delayed):
            diagnostics.error("--baseline and --delayed must be provided together")
        if not (args.pilot or args.baseline or args.single_effects):
            diagnostics.error("provide --pilot, --baseline with --delayed, or --single-effects")
    if args.command == "joint-effects" and args.delay < 1:
        joint.error("m must be positive")
    if args.command != "load" and (args.output.exists() or args.output.is_symlink()):
        commands.choices[args.command].error(f"output already exists: {args.output}")

    try:
        if args.command == "exposure":
            result = _saved_exposure(args.baseline)
        elif args.command == "model-diagnostics":
            result = _saved_model_diagnostics(args)
        elif args.command == "threshold":
            result = compare_wcep_thresholds(
                _read_report(args.calibration), _read_report(args.exposure),
                source_reports=[_read_report(path) for path in args.source],
                target_reports=[_read_report(path) for path in args.target],
                block_days=args.block_days, replicates=args.replicates, seed=args.seed,
            )
        else:
            if args.dataset is None:
                if args.embeddings is None:
                    commands.choices[args.command].error("--data requires --embeddings")
                dataset = load_wcep(args.data, args.embeddings, metadata_path=args.metadata)
            else:
                if args.embeddings is not None or args.metadata is not None:
                    commands.choices[args.command].error("--dataset cannot be used with --embeddings or --metadata")
                dataset = load_local_wcep(args.dataset)
            if args.command == "load":
                rows, dimension = dataset.embeddings.shape
                classes = len(set(dataset.labels.values()))
                print(f"Articles: {rows}, classes: {classes}, dimensions: {dimension}")
                return
            if args.command == "run":
                result = run_wcep(dataset, budget=args.budget, delay=args.delay)
            elif args.command == "pilot":
                result = run_pilot(dataset)
            elif args.command == "pair":
                result = run_wcep_pair(dataset, budget=args.budget)
            elif args.command == "h2":
                result = run_h2(dataset, repeats=args.repeats)
            elif args.command == "precision":
                result = run_natural_precision(dataset, repeats=args.repeats)
            elif args.command == "controlled-precision":
                result = run_controlled_precision(
                    dataset, budget=args.budget, precisions=args.precision or PRECISION_POINTS[::2],
                )
            elif args.command == "joint-effects":
                result = run_joint_effects(
                    dataset, single_effects=_read_report(args.single_effects), pairs=args.pair, delay=args.delay,
                )
            elif args.command == "h5":
                result = run_h5(dataset, calibration_reports=(_read_report(path) for path in args.calibration))
            else:
                result = run_paired_effects(
                    dataset, budget=args.budget, config=WCEP_CONFIG,
                    delays=args.delay or PAIRED_DELAYS, move_indices=args.move_index,
                )
        _save(args.output, result)
        print(f"Saved {args.output}")
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
