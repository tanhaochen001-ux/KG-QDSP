from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
DATA_ROOT = ROOT / "data"


def resolve_data_path(data: str) -> Path:
    path = Path(data)
    if path.is_absolute():
        return path
    if str(data).replace("\\", "/").startswith("data/"):
        return ROOT / path
    return DATA_ROOT / data


def infer_mode(data_name: str) -> str:
    name = data_name.lower()
    if "wn18rr" in name:
        return "sample"
    return "not_sample"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Unified inductive runner. WN18RR uses sample branch; FB237/NELL use not_sample branch by default."
    )
    parser.add_argument(
        "--mode",
        choices=["auto", "sample", "not_sample"],
        default="auto",
        help="auto: WN18RR -> sample, FB237/NELL -> not_sample.",
    )
    parser.add_argument(
        "--data",
        "--data-path",
        dest="data",
        required=True,
        help="Dataset name such as WN18RR_v1/fb237_v1/nell_v1, or a path.",
    )
    parser.add_argument("--output", default=None, help="Only used by not_sample branch.")
    parser.add_argument("--seed", default="1234")

    # Arguments used by not_sample branch. The sample branch keeps its
    # dataset-specific tuned settings inside train_sample.py.
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--layers", type=int, default=3)
    parser.add_argument("--fanout", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--negatives", type=int, default=32)
    parser.add_argument("--patience", type=int, default=40)
    parser.add_argument("--eval-every", type=int, default=5)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    data_path = resolve_data_path(args.data)
    mode = infer_mode(str(data_path)) if args.mode == "auto" else args.mode

    if not data_path.exists():
        raise FileNotFoundError(f"Dataset directory not found: {data_path}")

    print(f"dataset: {data_path}")
    print(f"selected branch: {mode}")

    if mode == "sample":
        cmd = [
            sys.executable,
            "train_sample.py",
            "--data_path",
            str(data_path),
            "--seed",
            str(args.seed),
        ]
        subprocess.run(cmd, cwd=ROOT, check=True)
        return

    output = args.output
    if output is None:
        output = str(ROOT / "outputs" / data_path.name)

    cmd = [
        sys.executable,
        "train_not_sample.py",
        "--data",
        str(data_path),
        "--output",
        output,
        "--epochs",
        str(args.epochs),
        "--batch-size",
        str(args.batch_size),
        "--hidden-dim",
        str(args.hidden_dim),
        "--layers",
        str(args.layers),
        "--fanout",
        str(args.fanout),
        "--dropout",
        str(args.dropout),
        "--lr",
        str(args.lr),
        "--negatives",
        str(args.negatives),
        "--patience",
        str(args.patience),
        "--eval-every",
        str(args.eval_every),
        "--seed",
        str(args.seed),
    ]
    if args.device is not None:
        cmd += ["--device", args.device]
    subprocess.run(cmd, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
