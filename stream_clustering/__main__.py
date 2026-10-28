import json
from argparse import ArgumentParser, ArgumentTypeError
from pathlib import Path
from tempfile import NamedTemporaryFile

from .data import load_wcep
from .demo import main as demo
from .experiment import run_wcep, run_wcep_pair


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


def main() -> None:
    parser = ArgumentParser()
    commands = parser.add_subparsers(dest="command")
    load = commands.add_parser("load", help="Load WCEP data")
    run = commands.add_parser("run", help="Run a WCEP experiment")
    pair = commands.add_parser("pair", help="Compare m=0 and m=1 on WCEP")
    for command in (load, run, pair):
        command.add_argument("--data", type=Path, required=True, help="WCEP JSON")
        command.add_argument("--embeddings", type=Path, required=True, help="Embeddings NPY")
        command.add_argument("--metadata", type=Path, help="JSON with data_sha256 and sha256")
    for command in (run, pair):
        command.add_argument("--budget", type=_budget, required=True, metavar="B", help="Budget or unlimited")
        command.add_argument("--output", type=Path, required=True, help="New result JSON")
    run.add_argument("--delay", type=int, required=True, metavar="m", help="Memory admission delay")
    args = parser.parse_args()

    if args.command is None:
        demo()
        return

    if args.command == "run" and args.delay < 0:
        run.error("m must be nonnegative")
    if args.command != "load" and (args.output.exists() or args.output.is_symlink()):
        commands.choices[args.command].error(f"output already exists: {args.output}")

    try:
        dataset = load_wcep(args.data, args.embeddings, metadata_path=args.metadata)
        if args.command != "load":
            if args.command == "run":
                result = run_wcep(dataset, budget=args.budget, delay=args.delay)
            else:
                result = run_wcep_pair(dataset, budget=args.budget)
            _save(args.output, result)
            print(f"Saved {args.output}")
            return
    except (OSError, ValueError) as error:
        parser.error(str(error))
    rows, dimension = dataset.embeddings.shape
    classes = len(set(dataset.labels.values()))
    print(f"Articles: {rows}, classes: {classes}, dimensions: {dimension}")


if __name__ == "__main__":
    main()
