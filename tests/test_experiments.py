"""Every experiment runs end-to-end on a tiny synthetic image dataset (no real data)."""

import numpy as np
import pytest

from svm_assignment.data import Dataset
from svm_assignment.experiments import EXPERIMENTS, Context


def tiny_dataset(n_train=120, n_test=60, n_classes=4, seed=0) -> Dataset:
    rng = np.random.default_rng(seed)

    def images(n):
        y = np.arange(n) % n_classes
        base = rng.integers(0, 60, size=(n, 8, 8, 3))
        base[:, :, :, 0] += (y * 50)[:, None, None]  # class-dependent red channel
        return base.astype(np.uint8), y

    im_tr, y_tr = images(n_train)
    im_te, y_te = images(n_test)
    return Dataset("tiny", im_tr, y_tr, im_te, y_te, [f"class{i}" for i in range(n_classes)])


@pytest.mark.parametrize("name", list(EXPERIMENTS))
def test_experiment_runs(name, tmp_path):
    ctx = Context(tiny_dataset(), tmp_path / name, epochs=3)
    if name == "scratch":
        df = EXPERIMENTS[name](ctx, (0, 1))
    elif name == "subsets":
        df = EXPERIMENTS[name](ctx, (0.25, 1.0))
    elif name == "final":
        df = EXPERIMENTS[name](ctx, 0.5)
    else:
        df = EXPERIMENTS[name](ctx)
    assert len(df) > 0
    assert (ctx.out / "results.md").is_file()
    assert list(ctx.out.glob("*.png"))
    assert not (ctx.out / "cache").exists()
