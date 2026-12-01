"""Datasets (CIFAR-10 and Pokemon), stratified subsampling and the scaler + PCA features.

Nothing is downloaded automatically. Expected layout::

    data/cifar-10-batches-py/data_batch_1 ... test_batch, batches.meta
    data/PokemonData/<ClassName>/*.jpg|png|...
    data/pokemon_top50.npz          (created by `python -m svm_assignment prepare-pokemon`)
"""

from __future__ import annotations

import pickle
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, Normalizer, StandardScaler

DATA_DIR = Path("data")
CIFAR_DIR = DATA_DIR / "cifar-10-batches-py"
POKEMON_RAW_DIR = DATA_DIR / "PokemonData"
POKEMON_FILE = DATA_DIR / "pokemon_top50.npz"

PCA_VARIANCE = 0.90  # the assignment asks for PCA keeping more than 90% of the information
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".webp"}


@dataclass
class Dataset:
    """Images are kept as uint8 (N, H, W, 3) so that examples can be plotted later."""

    name: str
    images_train: np.ndarray
    y_train: np.ndarray
    images_test: np.ndarray
    y_test: np.ndarray
    class_names: list[str]

    @property
    def X_train(self) -> np.ndarray:
        return to_features(self.images_train)

    @property
    def X_test(self) -> np.ndarray:
        return to_features(self.images_test)

    @property
    def n_classes(self) -> int:
        return len(self.class_names)


def to_features(images: np.ndarray) -> np.ndarray:
    """Raw pixels flattened and scaled to [0, 1]."""
    return images.reshape(len(images), -1).astype(np.float32) / 255.0


# --------------------------------------------------------------------------------------
# CIFAR-10
# --------------------------------------------------------------------------------------
def _load_cifar_batch(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with path.open("rb") as f:
        batch = pickle.load(f, encoding="latin1")
    # Each row holds the R, G and B planes one after the other (3 x 32 x 32).
    images = np.asarray(batch["data"], dtype=np.uint8).reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
    return np.ascontiguousarray(images), np.asarray(batch["labels"], dtype=np.int64)


def load_cifar10(root: Path = CIFAR_DIR) -> Dataset:
    """Official split: 50,000 training and 10,000 test images, 10 classes."""
    root = Path(root)
    if not (root / "data_batch_1").is_file():
        raise FileNotFoundError(
            f"CIFAR-10 not found in '{root}'. Download the 'CIFAR-10 python version' from "
            "https://www.cs.toronto.edu/~kriz/cifar.html and extract it into data/."
        )
    parts = [_load_cifar_batch(root / f"data_batch_{i}") for i in range(1, 6)]
    images_test, y_test = _load_cifar_batch(root / "test_batch")
    with (root / "batches.meta").open("rb") as f:
        class_names = list(pickle.load(f, encoding="latin1")["label_names"])
    return Dataset(
        "cifar10",
        np.concatenate([p[0] for p in parts]),
        np.concatenate([p[1] for p in parts]),
        images_test,
        y_test,
        class_names,
    )


# --------------------------------------------------------------------------------------
# Pokemon (Kaggle "7,000 Labeled Pokemon")
# --------------------------------------------------------------------------------------
def _read_image(path: Path, size: int) -> np.ndarray:
    with Image.open(path) as image:
        image.load()
        if image.mode in ("RGBA", "LA", "P") or "transparency" in image.info:
            # Many Pokemon PNGs have a transparent background: put them on white.
            rgba = image.convert("RGBA")
            background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
            image = Image.alpha_composite(background, rgba)
        image = image.convert("RGB").resize((size, size), Image.Resampling.BICUBIC)
    return np.asarray(image, dtype=np.uint8)


def prepare_pokemon(
    raw_dir: Path = POKEMON_RAW_DIR, out_file: Path = POKEMON_FILE, n_classes: int = 50,
    size: int = 64,
) -> dict[str, int]:
    """Read the class folders, keep the ``n_classes`` classes with the most images, save .npz.

    Unreadable or non-image files are skipped. Returns the image count of every kept class.
    """
    raw_dir = Path(raw_dir)
    if not raw_dir.is_dir():
        raise FileNotFoundError(
            f"Pokemon images not found in '{raw_dir}'. Download the Kaggle dataset "
            "'lantian773030/pokemonclassification' and extract it so that "
            f"'{raw_dir}/Pikachu/' exists."
        )
    subdirs = [d for d in raw_dir.iterdir() if d.is_dir()]
    if len(subdirs) == 1 and subdirs[0].name.lower() == "pokemondata":  # extra nesting level
        raw_dir = subdirs[0]

    images, labels, skipped = [], [], 0
    for class_dir in sorted(d for d in raw_dir.iterdir() if d.is_dir()):
        for path in sorted(class_dir.iterdir()):
            if path.suffix.lower() not in IMAGE_EXTENSIONS:
                skipped += 1
                continue
            try:
                images.append(_read_image(path, size))
            except (OSError, ValueError):
                skipped += 1
                continue
            labels.append(class_dir.name)

    counts = Counter(labels)
    # Classes with the most images first; ties broken alphabetically so the choice is stable.
    kept = sorted(sorted(counts, key=lambda c: (-counts[c], c))[:n_classes])
    index = {name: i for i, name in enumerate(kept)}
    keep = [i for i, name in enumerate(labels) if name in index]

    out_file = Path(out_file)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_file,
        images=np.stack([images[i] for i in keep]),
        labels=np.array([index[labels[i]] for i in keep], dtype=np.int64),
        class_names=np.array(kept),
    )
    print(f"Read {len(labels)} images from {len(counts)} classes ({skipped} files skipped).")
    print(f"Kept {len(kept)} classes / {len(keep)} images -> {out_file}")
    return {name: counts[name] for name in kept}


def load_pokemon(path: Path = POKEMON_FILE, test_size: float = 0.3, seed: int = 42) -> Dataset:
    """There is no official test set, so we use a stratified 70/30 split with a fixed seed."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"'{path}' not found. Run `uv run python -m svm_assignment prepare-pokemon` first."
        )
    with np.load(path) as data:
        images, labels = data["images"], data["labels"]
        class_names = [str(c) for c in data["class_names"]]
    im_tr, im_te, y_tr, y_te = train_test_split(
        images, labels, test_size=test_size, stratify=labels, random_state=seed
    )
    return Dataset("pokemon", im_tr, y_tr, im_te, y_te, class_names)


def load_dataset(name: str, fraction: float = 1.0, seed: int = 42) -> Dataset:
    """Load a dataset and keep ``fraction`` of the *training* set (the test set stays full)."""
    if name == "cifar10":
        ds = load_cifar10()
    elif name == "pokemon":
        ds = load_pokemon(seed=seed)
    else:
        raise ValueError(f"Unknown dataset '{name}'")
    if fraction < 1.0:
        idx = stratified_subsample(ds.y_train, fraction, seed)
        ds.images_train, ds.y_train = ds.images_train[idx], ds.y_train[idx]
    return ds


def stratified_subsample(y: np.ndarray, fraction: float, seed: int = 42) -> np.ndarray:
    """Indices of ``fraction`` of the samples of every class (at least one per class)."""
    rng = np.random.default_rng(seed)
    picked = []
    for label in np.unique(y):
        members = np.flatnonzero(y == label)
        n = max(1, round(fraction * len(members)))
        picked.append(rng.choice(members, size=n, replace=False))
    return np.sort(np.concatenate(picked))


# --------------------------------------------------------------------------------------
# Preprocessing: scaler + PCA (fitted on the training set only)
# --------------------------------------------------------------------------------------
SCALERS = ("none", "minmax", "standard", "l2")


def make_scaler(name: str):
    """``None`` means no scaling (PCA still centres the data)."""
    return {
        "none": None,
        "minmax": MinMaxScaler(),
        "standard": StandardScaler(),
        "l2": Normalizer(norm="l2"),  # every image vector gets unit length
    }[name]


def pca_features(
    X_train: np.ndarray, X_test: np.ndarray, scaler: str = "standard",
    variance: float | None = PCA_VARIANCE, seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, PCA | None]:
    """Scale, then reduce with PCA keeping ``variance`` of the variance (None = no PCA)."""
    s = make_scaler(scaler)
    if s is not None:
        X_train, X_test = s.fit_transform(X_train), s.transform(X_test)
    if variance is None:
        return X_train, X_test, None
    pca = PCA(n_components=variance, svd_solver="full", random_state=seed)
    return pca.fit_transform(X_train), pca.transform(X_test), pca
