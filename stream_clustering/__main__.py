import json
from argparse import ArgumentParser, ArgumentTypeError
from collections import defaultdict
from fractions import Fraction
from pathlib import Path
from tempfile import NamedTemporaryFile

from .datasets.data import (
    WCEP_DATA_DIR,
    WCEP_DATASETS,
    WCEP_PRIMARY_ENCODER,
    load_local_wcep,
    load_wcep,
    local_wcep_paths,
)
from .datasets.embeddings import WCEP_ENCODERS, encode_wcep
from .datasets.prepare_data import prepare_datasets
from .experiments.delay_model.exposure import summarize_exposure_series
from .experiments.delay_model.h5 import run_h5
from .experiments.delay_model.paired import PAIRED_DELAYS, run_paired_effects
from .experiments.delay_model.threshold import compare_wcep_thresholds
from .experiments.delay_model.threshold_inference import H4_BLOCK_DAYS, H4_REPLICATES, H4_SEED
from .experiments.diagnostics.effects import summarize_single_effects
from .experiments.diagnostics.joint import run_joint_effects
from .experiments.diagnostics.windows import compare_exposure_runs
from .experiments.experiment import (
    H1_H3_REPEATS,
    PRECISION_POINTS,
    WCEP_CONFIG,
    run_controlled_precision,
    run_h1_h3,
    run_wcep,
    run_wcep_pair,
)
from .experiments.pilot.runner import run_pilot
from .experiments.robustness.injection import (
    INJECTION_ARTICLES,
    INJECTION_CLASSES,
    INJECTION_SCHEDULES,
    INJECTION_SEED,
    prepare_injected_wcep,
)
from .experiments.robustness.runner import (
    ROBUSTNESS_BUDGETS,
    ROBUSTNESS_DELAYS,
    ROBUSTNESS_REPEATS,
    run_robustness,
)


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


def _saved_injection(path: Path, data_hash: str) -> tuple[dict | None, tuple[str, ...]]:
    sidecar = path.with_suffix(".scenario.json")
    if not sidecar.is_file():
        return None, ()
    scenario = _read_report(sidecar)
    try:
        labels = tuple(row["class_id"] for row in scenario["classes"])
        if (
            not labels or any(not isinstance(label, str) for label in labels)
            or len(set(labels)) != len(labels) or scenario["data_sha256"] != data_hash
        ):
            raise ValueError("scenario does not match the WCEP stream")
    except (KeyError, TypeError) as error:
        raise ValueError("invalid WCEP injection scenario") from error
    return scenario, labels


def _encode(args, command) -> Path:
    output = args.output
    if args.dataset is None:
        data_path = args.data
        if output is None:
            command.error("--data requires --output")
    else:
        data_path, standard_output = local_wcep_paths(args.dataset, encoder=args.encoder)
        if output is None and args.encoder == WCEP_PRIMARY_ENCODER:
            command.error("provide a new --output path to regenerate the pinned encoder's embeddings")
        output = output or standard_output
    encode_wcep(data_path, output, encoder=args.encoder, device=args.device, cache_dir=args.cache_dir)
    return output


def _inject(args, command) -> Path | None:
    output_embeddings = args.output_embeddings
    local_datasets = None
    if args.dataset is None:
        if args.donor_data is None:
            command.error("--data requires --donor-data")
        if args.encoder is not None:
            command.error("--encoder requires --dataset")
        background_path, donor_path = args.data, args.donor_data
        background_embeddings, donor_embeddings = args.embeddings, args.donor_embeddings
        if bool(background_embeddings) != bool(donor_embeddings) or (output_embeddings and not background_embeddings):
            command.error("provide both --embeddings and --donor-embeddings to copy vectors")
    else:
        if args.donor_data or args.embeddings or args.donor_embeddings:
            command.error("--dataset uses the other local WCEP corpus as donor")
        donor = next(name for name in WCEP_DATASETS if name != args.dataset)
        local_datasets = (args.dataset, donor)
        background_path, background_embeddings = local_wcep_paths(args.dataset, encoder=args.encoder)
        donor_path, donor_embeddings = local_wcep_paths(donor, encoder=args.encoder)
    if background_embeddings is not None and output_embeddings is None:
        output_embeddings = args.output.with_suffix(".embeddings.npy")
    prepare_injected_wcep(
        background_path, donor_path, schedule=args.schedule, output=args.output,
        seed=args.seed, class_count=args.classes, articles_per_class=args.articles_per_class,
        background_embeddings=background_embeddings, donor_embeddings=donor_embeddings,
        output_embeddings=output_embeddings, local_datasets=local_datasets, encoder=args.encoder,
    )
    return output_embeddings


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
    commands.add_parser("prepare-data", help="Prepare both WCEP datasets from the release archive")
    load = commands.add_parser("load", help="Load WCEP data")
    run = commands.add_parser("run", help="Run a WCEP experiment")
    pilot = commands.add_parser("pilot", help="Run the full WCEP18 pilot")
    robustness = commands.add_parser("robustness", help="Run the WCEP budget and delay grid")
    encode = commands.add_parser("encode", help="Prepare WCEP embeddings with a selected encoder")
    inject = commands.add_parser("inject-wcep", help="Prepare a WCEP stream with rescheduled donor classes")
    pair = commands.add_parser("pair", help="Compare m=0 and m=1 on WCEP at one budget")
    h1_h3 = commands.add_parser("h1-h3", help="Measure natural delay gains and transfer precision (H1–H3)")
    controlled = commands.add_parser("controlled-precision", help="Run controlled precision series")
    paired = commands.add_parser("paired-effects", help="Replay WCEP with one delayed transfer at a time")
    exposure = commands.add_parser("exposure", help="Measure S and W from an m=0 report")
    diagnostics = commands.add_parser("model-diagnostics", help="Compare S and W and diagnose singleton effects")
    joint = commands.add_parser("joint-effects", help="Compare joint delays with the sum of singleton effects")
    threshold = commands.add_parser("threshold", help="Compare the forecast and measured thresholds with a block bootstrap (H4)")
    h5 = commands.add_parser("h5", help="Run the HRSTORY review series and memory controls")
    for command in (load, run, pilot, robustness, pair, h1_h3, controlled, paired, joint, h5):
        source = command.add_mutually_exclusive_group(required=True)
        datasets = ("WCEP18",) if command is pilot else WCEP_DATASETS
        source.add_argument("--dataset", type=str.upper, choices=datasets, help="Use the local dataset")
        source.add_argument("--data", type=Path, help="WCEP JSON (requires --embeddings)")
        command.add_argument("--embeddings", type=Path, help="Embeddings NPY for --data")
        command.add_argument("--metadata", type=Path, help="Optional JSON with checksums for --data")
        if command is not pilot:
            command.add_argument("--encoder", choices=WCEP_ENCODERS,
                                 help="Select a local encoder or verify the encoder for --data")
    for command in (encode, inject):
        source = command.add_mutually_exclusive_group(required=True)
        source.add_argument("--dataset", type=str.upper, choices=WCEP_DATASETS, help="Use the local dataset")
        source.add_argument("--data", type=Path, help="WCEP JSON")
    encode.add_argument("--encoder", choices=WCEP_ENCODERS, required=True)
    encode.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    encode.add_argument("--cache-dir", type=Path, help="Model cache directory")
    encode.add_argument("--output", type=Path, help="New embeddings NPY")
    inject.add_argument("--schedule", choices=INJECTION_SCHEDULES, required=True)
    inject.add_argument("--donor-data", type=Path, help="Donor JSON for --data")
    inject.add_argument("--encoder", choices=WCEP_ENCODERS, help="Encoder for local embeddings")
    inject.add_argument("--embeddings", type=Path, help="Background embeddings NPY for --data")
    inject.add_argument("--donor-embeddings", type=Path, help="Donor embeddings NPY for --data")
    inject.add_argument("--output-embeddings", type=Path, help="New embeddings NPY")
    inject.add_argument("--seed", type=int, default=INJECTION_SEED)
    inject.add_argument("--classes", type=int, default=INJECTION_CLASSES, help="Number of donor classes")
    inject.add_argument("--articles-per-class", type=int, default=INJECTION_ARTICLES)
    for command in (run, pair, controlled, paired):
        command.add_argument("--budget", type=_budget, required=True, metavar="B", help="Budget or unlimited")
    for command in (run, pilot, robustness, inject, pair, h1_h3, controlled, paired,
                    exposure, diagnostics, joint, threshold, h5):
        command.add_argument("--output", type=Path, required=True, help="New result JSON")
    default_budgets = ", ".join("unlimited" if budget is None else str(budget) for budget in ROBUSTNESS_BUDGETS)
    robustness.add_argument("--budget", type=_budget, action="append", metavar="B",
                            help=f"Budget (repeatable, default: {default_budgets})")
    robustness.add_argument("--delay", type=int, action="append", metavar="m",
                            help="Memory admission delay (repeatable, default: 0, 1, 3, 10)")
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
    for command, repeats in ((h1_h3, H1_H3_REPEATS), (robustness, ROBUSTNESS_REPEATS)):
        command.add_argument("--repeats", type=int, default=repeats, help="Within-day shuffles (default: %(default)s)")
    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        return

    if args.command == "run" and args.delay < 0:
        run.error("m must be nonnegative")
    if args.command in ("h1-h3", "robustness") and args.repeats < 0:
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
    output = getattr(args, "output", None)
    if output is not None and (output.exists() or output.is_symlink()):
        commands.choices[args.command].error(f"output already exists: {args.output}")

    try:
        if args.command == "prepare-data":
            print(f"Preparing WCEP inputs in {WCEP_DATA_DIR}", flush=True)
            for name, path in prepare_datasets(WCEP_DATA_DIR).items():
                print(f"{name}: {path}")
            return
        if args.command == "encode":
            print(f"Saved {_encode(args, encode)}")
            return
        if args.command == "inject-wcep":
            embeddings = _inject(args, inject)
            print(f"Saved {args.output}" + (f" and {embeddings}" if embeddings is not None else ""))
            return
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
            encoder = getattr(args, "encoder", None)
            if args.dataset is None:
                if args.embeddings is None:
                    commands.choices[args.command].error("--data requires --embeddings")
                dataset = load_wcep(args.data, args.embeddings, metadata_path=args.metadata, encoder=encoder)
            else:
                if args.embeddings is not None or args.metadata is not None:
                    commands.choices[args.command].error("--dataset cannot be used with --embeddings or --metadata")
                dataset = load_local_wcep(args.dataset, encoder=encoder)
            if args.command == "load":
                rows, dimension = dataset.embeddings.shape
                classes = len(set(dataset.labels.values()))
                print(f"Articles: {rows}, classes: {classes}, dimensions: {dimension}")
                return
            if args.command == "run":
                result = run_wcep(dataset, budget=args.budget, delay=args.delay)
            elif args.command == "pilot":
                result = run_pilot(dataset)
            elif args.command == "robustness":
                data_path = args.data if args.dataset is None else local_wcep_paths(args.dataset)[0]
                scenario, injected = _saved_injection(data_path, dataset.data_sha256)
                result = run_robustness(
                    dataset, budgets=args.budget or ROBUSTNESS_BUDGETS,
                    delays=args.delay or ROBUSTNESS_DELAYS, repeats=args.repeats, injected_classes=injected,
                )
                if scenario is not None:
                    result["scenario"] = scenario
            elif args.command == "pair":
                result = run_wcep_pair(dataset, budget=args.budget)
            elif args.command == "h1-h3":
                result = run_h1_h3(dataset, repeats=args.repeats)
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
