from argparse import ArgumentParser
from pathlib import Path

from .data import load_wcep
from .demo import main as demo


def main() -> None:
    parser = ArgumentParser()
    commands = parser.add_subparsers(dest="command")
    load = commands.add_parser("load", help="Load WCEP data")
    load.add_argument("--data", type=Path, required=True, help="WCEP JSON")
    load.add_argument("--embeddings", type=Path, required=True, help="Embeddings NPY")
    load.add_argument("--metadata", type=Path, help="JSON with data_sha256 and sha256")
    args = parser.parse_args()

    if args.command is None:
        demo()
        return

    try:
        dataset = load_wcep(args.data, args.embeddings, metadata_path=args.metadata)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    rows, dimension = dataset.embeddings.shape
    classes = len(set(dataset.labels.values()))
    print(f"Articles: {rows}, classes: {classes}, dimensions: {dimension}")


if __name__ == "__main__":
    main()
