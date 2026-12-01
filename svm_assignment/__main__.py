"""Command line. Examples::

    uv run python -m svm_assignment prepare-pokemon
    uv run python -m svm_assignment run kernels --dataset cifar10 --fraction 0.1
    uv run python -m svm_assignment run subsets --dataset pokemon --fractions 0.01 0.1 1
    uv run python -m svm_assignment run all --dataset cifar10 --fraction 0.01
    uv run python -m svm_assignment run final --dataset cifar10 --fraction 1 --device gpu
    .venv-gpu/bin/python -m svm_assignment run kernels --dataset cifar10 --fraction 1 --device gpu
"""

from __future__ import annotations

import argparse
from pathlib import Path

from svm_assignment import plots
from svm_assignment.data import POKEMON_FILE, POKEMON_RAW_DIR, load_dataset, prepare_pokemon
from svm_assignment.experiments import EXPERIMENTS, Context

RESULTS_DIR = Path("results")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m svm_assignment")
    sub = parser.add_subparsers(dest="command", required=True)

    prep = sub.add_parser("prepare-pokemon", help="Resize the Pokemon images, keep the top classes")
    prep.add_argument("--raw-dir", type=Path, default=POKEMON_RAW_DIR)
    prep.add_argument("--out", type=Path, default=POKEMON_FILE)
    prep.add_argument("--classes", type=int, default=50, help="keep the N largest classes")
    prep.add_argument("--size", type=int, default=64, help="images are resized to size x size")

    run = sub.add_parser("run", help="Run an experiment")
    run.add_argument("experiment", choices=[*EXPERIMENTS, "all"])
    run.add_argument("--dataset", choices=["cifar10", "pokemon"], default="cifar10")
    run.add_argument("--fraction", type=float, default=0.1,
                     help="fraction of the training set to use (test set is always full)")
    run.add_argument("--fractions", type=float, nargs="+", default=[0.01, 0.1],
                     help="training fractions for the 'subsets' experiment")
    run.add_argument("--epochs", type=int, default=30, help="epochs of the from-scratch SVMs")
    run.add_argument("--pair", type=int, nargs=2, default=[0, 5],
                     help="two class indices for the binary from-scratch SVMs "
                          "(CIFAR-10: 0 = airplane, 5 = dog)")
    run.add_argument("--select-fraction", type=float, default=0.1,
                     help="'final': fraction of the training set used to choose the model "
                          "with cross-validation")
    run.add_argument("--device", choices=["cpu", "gpu"], default="cpu",
                     help="'kernels', 'hyperparams', 'final': train the SVMs with scikit-learn "
                          "(cpu) or cuML (gpu); the baselines always run on the CPU")
    run.add_argument("--n-jobs", type=int, default=1, help="CPU cores (-1 = all)")
    run.add_argument("--seed", type=int, default=42)
    return parser


def run_experiment(name: str, args) -> None:
    if name == "subsets":
        ds = load_dataset(args.dataset, 1.0, args.seed)
        out = RESULTS_DIR / args.dataset / "subsets"
        ctx = Context(ds, out, args.seed, args.n_jobs, args.epochs, args.device)
        EXPERIMENTS[name](ctx, args.fractions)
        return
    ds = load_dataset(args.dataset, args.fraction, args.seed)
    # GPU runs of kernels / hyperparams get their own folder (e.g. kernels_gpu), next to the
    # CPU results. `final` records the device in its tables.
    folder = f"{name}_gpu" if args.device == "gpu" and name in ("kernels", "hyperparams") else name
    out = RESULTS_DIR / args.dataset / f"frac_{args.fraction:g}" / folder
    ctx = Context(ds, out, args.seed, args.n_jobs, args.epochs, args.device)
    if name == "scratch":
        EXPERIMENTS[name](ctx, tuple(args.pair))
    elif name == "final":
        EXPERIMENTS[name](ctx, args.select_fraction, args.device)
    else:
        EXPERIMENTS[name](ctx)
    print(f"Results saved in {out}")


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "prepare-pokemon":
        counts = prepare_pokemon(args.raw_dir, args.out, args.classes, args.size)
        plots.class_counts(counts, RESULTS_DIR / "pokemon" / "class_counts.png",
                           title=f"Images per class (the {len(counts)} kept Pokemon classes)")
        return 0
    # `all` = the seven experiments of the assignment; `final` is run on its own.
    names = ([n for n in EXPERIMENTS if n != "final"] if args.experiment == "all"
             else [args.experiment])
    for name in names:
        try:
            run_experiment(name, args)
        except ValueError as exc:  # e.g. too few images per class for cross-validation
            if len(names) == 1:
                raise
            print(f"Skipped '{name}': {exc}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
