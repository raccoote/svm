import pickle

import numpy as np
from PIL import Image

from svm_assignment.data import (
    load_cifar10,
    load_pokemon,
    pca_features,
    prepare_pokemon,
    stratified_subsample,
)


def test_stratified_subsample_keeps_every_class():
    y = np.array([0] * 100 + [1] * 50 + [2] * 3)
    idx = stratified_subsample(y, 0.1)
    counts = np.bincount(y[idx])
    assert counts.tolist() == [10, 5, 1]  # at least one sample per class


def test_load_cifar10_reshapes_rgb_planes(tmp_path):
    def batch(n, red):
        data = np.zeros((n, 3072), dtype=np.uint8)
        data[:, :1024] = red  # first plane = red channel
        return {"data": data, "labels": list(range(n))}

    for i in range(1, 6):
        (tmp_path / f"data_batch_{i}").write_bytes(pickle.dumps(batch(4, 200)))
    (tmp_path / "test_batch").write_bytes(pickle.dumps(batch(2, 100)))
    (tmp_path / "batches.meta").write_bytes(pickle.dumps({"label_names": list("abcd")}))
    ds = load_cifar10(tmp_path)
    assert ds.images_train.shape == (20, 32, 32, 3)
    assert (ds.images_train[..., 0] == 200).all() and (ds.images_train[..., 1] == 0).all()
    assert ds.images_test.shape == (2, 32, 32, 3)


def test_prepare_pokemon_keeps_largest_classes(tmp_path):
    raw = tmp_path / "PokemonData"
    for name, count in [("Pikachu", 6), ("Bulbasaur", 5), ("Mew", 2)]:
        (raw / name).mkdir(parents=True)
        for i in range(count):
            Image.new("RGBA", (20, 30), (255, 0, 0, 0)).save(raw / name / f"{i}.png")
    (raw / "Pikachu" / "notes.txt").write_text("not an image")
    (raw / "Pikachu" / "broken.jpg").write_bytes(b"not a jpeg")

    out = tmp_path / "pokemon.npz"
    counts = prepare_pokemon(raw, out, n_classes=2, size=16)
    assert counts == {"Bulbasaur": 5, "Pikachu": 6}  # "Mew" (fewest images) is dropped
    ds = load_pokemon(out, test_size=0.3)
    assert ds.class_names == ["Bulbasaur", "Pikachu"]
    assert ds.images_train.shape[1:] == (16, 16, 3)
    assert len(ds.y_train) + len(ds.y_test) == 11
    assert (ds.images_train == 255).all()  # transparent background -> white


def test_pca_keeps_90_percent_and_is_fitted_on_train_only():
    rng = np.random.default_rng(0)
    X_train = rng.normal(size=(200, 30)) * np.linspace(5, 0.1, 30)
    X_test = rng.normal(size=(50, 30)) + 1000  # very different: must not change the fit
    Z_train, Z_test, pca = pca_features(X_train, X_test, "none")
    assert pca.explained_variance_ratio_.sum() >= 0.9
    assert Z_train.shape[1] == Z_test.shape[1] == pca.n_components_ < 30
    np.testing.assert_allclose(pca.mean_, X_train.mean(axis=0))
