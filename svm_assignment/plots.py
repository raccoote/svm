"""All plots of the project. Every function saves a PNG file."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no window needed

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


def _save(fig, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def bars(df: pd.DataFrame, label: str, values: list[str], path: Path, title: str = "",
         xlabel: str = "accuracy", log: bool = False) -> None:
    """Horizontal grouped bars, e.g. train vs test accuracy per model."""
    fig, ax = plt.subplots(figsize=(8, 0.45 * len(df) * len(values) + 1.5))
    pos = np.arange(len(df))
    height = 0.8 / len(values)
    for i, col in enumerate(values):
        ax.barh(pos + i * height, df[col], height, label=col)
    ax.set_yticks(pos + height * (len(values) - 1) / 2)
    ax.set_yticklabels(df[label], fontsize=8)
    ax.invert_yaxis()
    if log:
        ax.set_xscale("log")
    ax.set_xlabel(xlabel)
    ax.set_title(title)
    ax.legend(fontsize=8)
    ax.grid(axis="x", alpha=0.3)
    _save(fig, path)


def lines(df: pd.DataFrame, x: str, ys: list[str], group: str | None, path: Path,
          title: str = "", ylabel: str = "accuracy", logx: bool = False,
          logy: bool = False) -> None:
    """One line per (group, y column). Columns named ``train_*`` are dashed."""
    fig, ax = plt.subplots(figsize=(7, 4.5))
    groups = df.groupby(group, sort=False) if group else [("", df)]
    for name, g in groups:
        g = g.sort_values(x)
        color = None
        for y in ys:
            label = f"{name} {y}".strip()
            style = "--" if y.startswith("train") else "-"
            (line,) = ax.plot(g[x], g[y], style, marker="o", color=color, label=label)
            color = line.get_color()  # same colour for train and test of the same model
    if logx:
        ax.set_xscale("log")
    if logy:
        ax.set_yscale("log")
    ax.set_xlabel(x)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
    _save(fig, path)


def errorbars(df: pd.DataFrame, x: str, y: str, yerr: str, path: Path, title: str = "",
              ref: float | None = None, ref_label: str = "") -> None:
    """Mean +- std (e.g. k-fold CV accuracy) with an optional horizontal reference line."""
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.errorbar(df[x].astype(str), df[y], yerr=df[yerr], fmt="o-", capsize=5, label=y)
    if ref is not None:
        ax.axhline(ref, color="red", linestyle="--", label=ref_label)
    ax.set_xlabel(x)
    ax.set_ylabel("accuracy")
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    _save(fig, path)


def heatmap(matrix: np.ndarray, rows: list, cols: list, path: Path, title: str = "",
            xlabel: str = "", ylabel: str = "") -> None:
    fig, ax = plt.subplots(figsize=(1.1 * len(cols) + 2.5, 0.8 * len(rows) + 1.8))
    im = ax.imshow(matrix, cmap="viridis")
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels([f"{c:g}" for c in cols])
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([f"{r:g}" for r in rows])
    for i in range(len(rows)):
        for j in range(len(cols)):
            ax.text(j, i, f"{matrix[i, j]:.3f}", ha="center", va="center", fontsize=8,
                    color="white" if matrix[i, j] < np.nanmean(matrix) else "black")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    fig.colorbar(im, ax=ax, label="mean CV accuracy")
    _save(fig, path)


def confusion(cm: np.ndarray, class_names: list[str], path: Path, title: str = "") -> None:
    """Row-normalised confusion matrix (rows = true class)."""
    n = len(class_names)
    cm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    size = min(14, 0.3 * n + 4)
    fig, ax = plt.subplots(figsize=(size, size * 0.85))
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    fontsize = 8 if n <= 10 else 5
    ax.set_xticklabels(class_names, rotation=90, fontsize=fontsize)
    ax.set_yticklabels(class_names, fontsize=fontsize)
    if n <= 10:
        for i in range(n):
            for j in range(n):
                ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center", fontsize=7,
                        color="white" if cm[i, j] > 0.5 else "black")
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(title)
    fig.colorbar(im, ax=ax)
    _save(fig, path)


def examples(images: np.ndarray, y_true, y_pred, class_names: list[str], path: Path,
             title: str = "", n_cols: int = 8) -> None:
    """Image grid titled true / predicted (green = correct, red = wrong)."""
    n_rows = max(1, int(np.ceil(len(images) / n_cols)))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(1.6 * n_cols, 1.9 * n_rows), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, image, t, p in zip(axes.ravel(), images, y_true, y_pred, strict=False):
        ax.imshow(image)
        ax.set_title(f"T: {class_names[t][:12]}\nP: {class_names[p][:12]}", fontsize=7,
                     color="green" if t == p else "red")
    fig.suptitle(title)
    _save(fig, path)


def pca_variance(explained_ratio: np.ndarray, path: Path, threshold: float = 0.9,
                 title: str = "") -> None:
    """Cumulative explained variance; marks how many components keep ``threshold``."""
    cumulative = np.cumsum(explained_ratio)
    n = int(np.searchsorted(cumulative, threshold)) + 1
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(np.arange(1, len(cumulative) + 1), cumulative, color="black")
    ax.axhline(threshold, linestyle=":", color="gray")
    ax.axvline(n, linestyle="--", color="tab:red")
    ax.annotate(f"{threshold:.0%} -> {n} components", (n, threshold), xytext=(8, -15),
                textcoords="offset points")
    ax.set_xscale("log")
    ax.set_xlabel("number of components (log)")
    ax.set_ylabel("cumulative explained variance")
    ax.set_title(title)
    ax.grid(alpha=0.3)
    _save(fig, path)


def class_counts(counts: dict[str, int], path: Path, title: str = "") -> None:
    items = sorted(counts.items(), key=lambda kv: -kv[1])
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.bar(range(len(items)), [v for _, v in items], color="steelblue")
    ax.set_xticks(range(len(items)))
    ax.set_xticklabels([k for k, _ in items], rotation=90, fontsize=7)
    ax.set_ylabel("images")
    ax.set_title(title)
    _save(fig, path)


def training_curves(histories: dict[str, dict[str, list[float]]], path: Path,
                    title: str = "") -> None:
    """Hinge loss and accuracy per epoch for the from-scratch SVMs."""
    fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(12, 4.5))
    for name, h in histories.items():
        epochs = np.arange(1, len(h["hinge"]) + 1)
        ax_loss.plot(epochs, h["hinge"], label=name)
        (line,) = ax_acc.plot(epochs, h["train_acc"], "--", label=f"{name} train")
        if h.get("val_acc"):
            ax_acc.plot(epochs, h["val_acc"], "-", color=line.get_color(), label=f"{name} test")
    ax_loss.set_xlabel("epoch")
    ax_loss.set_ylabel("mean hinge loss (training set)")
    ax_acc.set_xlabel("epoch")
    ax_acc.set_ylabel("accuracy (dashed = train, solid = test)")
    for ax in (ax_loss, ax_acc):
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    fig.suptitle(title)
    _save(fig, path)


def objective_curves(histories: dict[str, dict[str, list[float]]], path: Path,
                     title: str = "") -> None:
    """The objective each solver optimises (primal: minimise, dual: maximise)."""
    fig, axes = plt.subplots(1, len(histories), figsize=(4.2 * len(histories), 3.8),
                             squeeze=False)
    for ax, (name, h) in zip(axes[0], histories.items(), strict=True):
        ax.plot(np.arange(1, len(h["objective"]) + 1), h["objective"], color="tab:purple")
        ax.set_title(name, fontsize=9)
        ax.set_xlabel("epoch")
        ax.grid(alpha=0.3)
    axes[0][0].set_ylabel("objective")
    fig.suptitle(title)
    _save(fig, path)
