"""The experiments of the assignment. Each one writes ``results.csv``, ``results.md`` and plots.

=============  ===========================================================================
experiment     what it does
=============  ===========================================================================
kernels        linear / polynomial / RBF / sigmoid SVM vs 1-NN, 3-NN and nearest centroid
hyperparams    effect of C, gamma and the polynomial degree (train vs test accuracy)
cv             grid search of C x gamma with stratified k-fold CV, and k = 3 / 5 / 10
normalization  none / min-max / standard / L2 scaling before PCA
subsets        training with 1/100, 1/10 (and optionally all) of the training set
multiclass     one-vs-one vs one-vs-rest
scratch        our own SVMs (primal, dual, kernel primal) vs scikit-learn
final          best RBF SVM chosen with CV on a subset, trained once on the whole training
               set (optionally on the GPU with cuML); not part of ``all``
=============  ===========================================================================

Unless stated otherwise every model sees the same features: raw pixels -> StandardScaler ->
PCA keeping 90 % of the variance, fitted on the training set only. Every result row has a
``device`` column: ``kernels``, ``hyperparams`` and ``final`` can train their SVMs on an NVIDIA
GPU with cuML (``--device gpu``); everything else always runs on the CPU.
"""

from __future__ import annotations

import shutil
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate
from sklearn.multiclass import OneVsOneClassifier, OneVsRestClassifier
from sklearn.neighbors import KNeighborsClassifier, NearestCentroid
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from svm_assignment import plots
from svm_assignment.data import (
    PCA_VARIANCE,
    SCALERS,
    Dataset,
    pca_features,
    stratified_subsample,
    to_features,
)
from svm_assignment.scratch_svm import (
    KernelDualSVM,
    KernelPrimalSVM,
    LinearPrimalSVM,
    OneVsRest,
)

# Kernel matrices need n^2 * 8 bytes (10000 samples -> 800 MB), so the from-scratch kernel
# SVMs use at most this many training samples (on full CIFAR-10: the whole airplane / dog
# pair, and 1/5 of the training set for the 10-class problem).
MAX_SCRATCH_SAMPLES = 10000


@dataclass
class Context:
    ds: Dataset
    out: Path  # output folder of this experiment
    seed: int = 42
    n_jobs: int = 1
    epochs: int = 30  # only for the from-scratch SVMs
    device: str = "cpu"  # "gpu": the SVMs of kernels / hyperparams / final run on cuML


# --------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------
def svc(kernel: str, C: float = 1.0, device: str = "cpu", **kwargs):
    """scikit-learn's SVC (libsvm) on the CPU, or cuML's SVC (the same SMO-type solver) on an
    NVIDIA GPU. Both use gamma='scale' by default and train one-vs-one for many classes."""
    if device == "gpu":
        try:
            from cuml.svm import SVC as GpuSVC
            from cuml.svm import LinearSVC as GpuLinearSVC
        except ImportError as exc:
            raise RuntimeError("--device gpu needs RAPIDS cuML, e.g. `pip install cuml-cu13` "
                               "(Linux or WSL2 with an NVIDIA GPU).") from exc
        if kernel == "linear":
            # The dual (SMO) solver needs hours for a linear kernel on overlapping data, also on
            # the GPU. LinearSVC solves the same problem (hinge loss, ||w||^2, bias not
            # penalised) in the primal; one-vs-one like SVC. It stores no support vectors.
            return OneVsOneClassifier(GpuLinearSVC(C=C, loss="hinge", max_iter=10000,
                                                   tol=1e-5))
        kwargs.setdefault("decision_function_shape", "ovo")
        return GpuSVC(kernel=kernel, C=C, cache_size=4096, **kwargs)
    return SVC(kernel=kernel, C=C, cache_size=1000, **kwargs)


def scale_gamma(X: np.ndarray) -> float:
    """The value of gamma="scale", computed once on the whole training set, as libsvm does.
    Passing it explicitly keeps cuML equal to libsvm: cuML's one-vs-one would compute "scale"
    again from the images of every pair of classes."""
    return 1.0 / (X.shape[1] * X.var())


def on_gpu(model) -> bool:
    return type(getattr(model, "estimator", model)).__module__.startswith("cuml")


def baselines(n_jobs: int = 1) -> dict:
    return {
        "1-NN": KNeighborsClassifier(n_neighbors=1, n_jobs=n_jobs),
        "3-NN": KNeighborsClassifier(n_neighbors=3, n_jobs=n_jobs),
        "NCC": NearestCentroid(),
    }


def n_support_vectors(model) -> int | None:
    if isinstance(model, SVC):
        return int(model.n_support_.sum())
    if isinstance(model, OneVsOneClassifier | OneVsRestClassifier):
        if not all(hasattr(e, "n_support_") for e in model.estimators_):
            return None  # primal linear SVM (GPU)
        return int(sum(e.n_support_.sum() for e in model.estimators_))
    if on_gpu(model):  # cuML lists the support vectors of every binary SVM
        sv = model.support_
        sv = sv.get() if hasattr(sv, "get") else np.asarray(sv)
        # one-vs-one: each training image counted once, like libsvm;
        # one-vs-rest: summed over the binary SVMs, like OneVsRestClassifier
        return int(len(np.unique(sv)) if model.decision_function_shape == "ovo" else len(sv))
    return getattr(model, "n_support_", None)


def evaluate(name: str, model, X_train, y_train, X_test, y_test, val=None, **extra):
    """Fit, time and score one model. Returns (result row, test predictions).

    ``val=(X, y)`` is passed to ``fit`` of the from-scratch SVMs to record per-epoch curves.
    """
    start = time.perf_counter()
    model.fit(X_train, y_train, *val) if val else model.fit(X_train, y_train)
    fit_time = time.perf_counter() - start
    start = time.perf_counter()
    y_pred = model.predict(X_test)
    predict_time = time.perf_counter() - start
    row = {
        "model": name,
        "device": "gpu" if on_gpu(model) else "cpu",
        **extra,
        "train_acc": float(np.mean(model.predict(X_train) == y_train)),
        "test_acc": float(np.mean(y_pred == y_test)),
        "fit_time_s": fit_time,
        "predict_time_s": predict_time,
        "n_support_vectors": n_support_vectors(model),
    }
    print(f"  {name:<32} train={row['train_acc']:.4f}  test={row['test_acc']:.4f}  "
          f"fit={fit_time:.2f}s")
    return row, y_pred


def to_markdown(df: pd.DataFrame) -> str:
    def fmt(v):
        if v is None or (isinstance(v, float) and np.isnan(v)):
            return "-"
        return f"{v:.4f}" if isinstance(v, float) else str(v)

    header = "| " + " | ".join(df.columns) + " |\n|" + "---|" * len(df.columns) + "\n"
    return header + "\n".join("| " + " | ".join(fmt(v) for v in row) + " |"
                              for row in df.itertuples(index=False))


def save(ctx: Context, df: pd.DataFrame, title: str, info: str = "",
         name: str = "results") -> pd.DataFrame:
    ctx.out.mkdir(parents=True, exist_ok=True)
    df.to_csv(ctx.out / f"{name}.csv", index=False)
    text = f"## {title}\n\n{info}\n\n{to_markdown(df)}\n"
    with (ctx.out / "results.md").open("a", encoding="utf-8") as f:
        f.write(text + "\n")
    print(f"\n{text}")
    return df


def start(ctx: Context, name: str, features: bool = True):
    """Fresh output folder + (optionally) the default features: standard scaling, PCA 90 %."""
    if ctx.out.exists():
        shutil.rmtree(ctx.out)
    ctx.out.mkdir(parents=True)
    ds = ctx.ds
    info = (f"Dataset `{ds.name}`: {len(ds.y_train)} training / {len(ds.y_test)} test images, "
            f"{ds.n_classes} classes, {ds.X_train.shape[1]} pixels")
    X_train = X_test = None
    if features:
        X_train, X_test, pca = pca_features(ds.X_train, ds.X_test, "standard", seed=ctx.seed)
        info += f" -> {pca.n_components_} PCA components ({PCA_VARIANCE:.0%} of the variance)"
    print(f"\n=== {name} ===\n{info}.")
    return X_train, X_test, info + "."


def plot_examples(ctx: Context, y_pred: np.ndarray, model_name: str, n: int = 16) -> None:
    """8 correctly and 8 wrongly classified test images."""
    ds = ctx.ds
    rng = np.random.default_rng(ctx.seed)
    right = np.flatnonzero(y_pred == ds.y_test)
    wrong = np.flatnonzero(y_pred != ds.y_test)
    idx = np.concatenate([rng.choice(right, min(n // 2, len(right)), replace=False),
                          rng.choice(wrong, min(n // 2, len(wrong)), replace=False)])
    plots.examples(ds.images_test[idx], ds.y_test[idx], y_pred[idx], ds.class_names,
                   ctx.out / "examples.png",
                   title=f"{model_name}: first row correct, second row wrong")


# --------------------------------------------------------------------------------------
# kernels
# --------------------------------------------------------------------------------------
def run_kernels(ctx: Context) -> pd.DataFrame:
    X_train, X_test, info = start(ctx, "kernels")
    ds = ctx.ds

    # Full PCA spectrum (on at most 5000 images, it is only for the plot).
    sample = stratified_subsample(ds.y_train, min(1.0, 5000 / len(ds.y_train)), ctx.seed)
    scaled = StandardScaler().fit_transform(ds.X_train[sample])
    plots.pca_variance(PCA(svd_solver="full").fit(scaled).explained_variance_ratio_,
                       ctx.out / "pca_variance.png", PCA_VARIANCE,
                       title=f"PCA on standardised pixels ({ds.name})")

    dev = ctx.device
    g = scale_gamma(X_train)
    models = {
        "SVM linear": svc("linear", device=dev),
        "SVM poly (degree 2)": svc("poly", device=dev, gamma=g, degree=2, coef0=1),
        "SVM poly (degree 3)": svc("poly", device=dev, gamma=g, degree=3, coef0=1),
        "SVM rbf": svc("rbf", device=dev, gamma=g),
        "SVM sigmoid": svc("sigmoid", device=dev, gamma=g),
        **baselines(ctx.n_jobs),
    }
    rows, preds = [], {}
    for name, model in models.items():
        row, preds[name] = evaluate(name, model, X_train, ds.y_train, X_test, ds.y_test)
        rows.append(row)
    df = save(ctx, pd.DataFrame(rows), "Kernels vs nearest neighbour / nearest centroid", info)

    best = df[df["model"].str.startswith("SVM")].sort_values("test_acc").iloc[-1]["model"]
    plots.confusion(confusion_matrix(ds.y_test, preds[best]), ds.class_names,
                    ctx.out / "confusion_best_svm.png", title=f"{best} (test set)")
    plot_examples(ctx, preds[best], best)
    plots.bars(df, "model", ["train_acc", "test_acc"], ctx.out / "accuracy.png",
               title=f"Train / test accuracy ({ds.name})")
    plots.bars(df, "model", ["fit_time_s", "predict_time_s"], ctx.out / "time.png",
               title=f"Training and prediction time ({ds.name})", xlabel="seconds", log=True)
    return df


# --------------------------------------------------------------------------------------
# hyperparams
# --------------------------------------------------------------------------------------
def run_hyperparams(ctx: Context) -> pd.DataFrame:
    X_train, X_test, info = start(ctx, "hyperparams")
    y_train, y_test = ctx.ds.y_train, ctx.ds.y_test
    gamma_scale = scale_gamma(X_train)

    dev = ctx.device
    rows = []
    for C in [0.001, 0.01, 0.1, 1, 10]:
        rows.append(evaluate(f"linear C={C:g}", svc("linear", C, dev), X_train, y_train, X_test,
                             y_test, kernel="linear", param="C", value=C)[0])
    for C in [0.01, 0.1, 1, 10, 100]:
        rows.append(evaluate(f"rbf C={C:g}", svc("rbf", C, dev, gamma=gamma_scale), X_train,
                             y_train, X_test, y_test, kernel="rbf", param="C", value=C)[0])
    for factor in [0.01, 0.1, 1, 10, 100]:
        gamma = factor * gamma_scale
        rows.append(evaluate(f"rbf gamma={gamma:.2g}", svc("rbf", 10, dev, gamma=gamma),
                             X_train, y_train, X_test, y_test, kernel="rbf", param="gamma",
                             value=gamma)[0])
    for degree in [1, 2, 3, 4, 5]:
        rows.append(evaluate(f"poly degree={degree}", svc("poly", 1.0, dev, gamma=gamma_scale,
                                                          degree=degree, coef0=1),
                             X_train, y_train, X_test, y_test, kernel="poly", param="degree",
                             value=degree)[0])
    df = save(ctx, pd.DataFrame(rows), "Hyper-parameters",
              f"{info} gamma='scale' = {gamma_scale:.3g}; the gamma sweep uses C = 10.")

    by_C = df[df["param"] == "C"].rename(columns={"value": "C"})
    acc = ["train_acc", "test_acc"]
    plots.lines(by_C, "C", acc, "kernel", ctx.out / "accuracy_vs_C.png", logx=True,
                title="Accuracy vs C (dashed = train, solid = test)")
    plots.lines(by_C, "C", ["n_support_vectors"], "kernel", ctx.out / "support_vectors_vs_C.png",
                ylabel="number of support vectors", logx=True, title="Support vectors vs C")
    plots.lines(by_C, "C", ["fit_time_s"], "kernel", ctx.out / "fit_time_vs_C.png",
                ylabel="training time [s]", logx=True, title="Training time vs C")
    plots.lines(df[df["param"] == "gamma"].rename(columns={"value": "gamma"}), "gamma", acc,
                None, ctx.out / "accuracy_vs_gamma.png", logx=True,
                title="RBF: accuracy vs gamma (C = 10)")
    plots.lines(df[df["param"] == "degree"].rename(columns={"value": "degree"}), "degree", acc,
                None, ctx.out / "accuracy_vs_degree.png",
                title="Polynomial kernel: accuracy vs degree")
    return df


# --------------------------------------------------------------------------------------
# cv: grid search with k-fold cross-validation
# --------------------------------------------------------------------------------------
def safe_n_splits(y: np.ndarray, k: int) -> int:
    """Stratified k-fold needs at least k samples in every class."""
    return min(k, int(np.bincount(y).min()))


def run_cv(ctx: Context) -> pd.DataFrame:
    _, _, info = start(ctx, "cv", features=False)
    ds = ctx.ds
    # Scaling and PCA are inside the pipeline, so in every fold they are fitted on the
    # training folds only. `memory` caches the PCA so it is not recomputed for every C/gamma.
    pipe = Pipeline([("scaler", StandardScaler()),
                     ("pca", PCA(PCA_VARIANCE, svd_solver="full", random_state=ctx.seed)),
                     ("svm", svc("rbf"))], memory=str(ctx.out / "cache"))
    C_values = [0.1, 1, 10, 100]
    gamma_values = [1e-5, 1e-4, 1e-3, 1e-2]
    k = safe_n_splits(ds.y_train, 5)
    if k < 2:
        raise ValueError("Every class needs at least 2 training images for cross-validation; "
                         "use a larger --fraction.")

    print(f"Grid search: {len(C_values) * len(gamma_values)} candidates x {k} folds")
    search = GridSearchCV(pipe, {"svm__C": C_values, "svm__gamma": gamma_values},
                          cv=StratifiedKFold(k, shuffle=True, random_state=ctx.seed),
                          n_jobs=ctx.n_jobs, return_train_score=True)
    start_time = time.perf_counter()
    search.fit(ds.X_train, ds.y_train)
    search_time = time.perf_counter() - start_time
    test_acc = float(search.score(ds.X_test, ds.y_test))

    res = pd.DataFrame(search.cv_results_)
    grid = pd.DataFrame({
        "C": res["param_svm__C"].astype(float), "gamma": res["param_svm__gamma"].astype(float),
        "mean_train_acc": res["mean_train_score"], "mean_cv_acc": res["mean_test_score"],
        "std_cv_acc": res["std_test_score"], "mean_fit_time_s": res["mean_fit_time"],
    })
    best = search.best_params_
    save(ctx, grid, f"Grid search, RBF SVM, {k}-fold CV", f"{info}\n\nBest: C={best['svm__C']}, "
         f"gamma={best['svm__gamma']}, CV accuracy={search.best_score_:.4f}, test accuracy of "
         f"the refitted model={test_acc:.4f}, total search time={search_time:.1f}s.",
         name="grid_search")
    for col, label in [("mean_cv_acc", "cv"), ("mean_train_acc", "train")]:
        matrix = grid.pivot(index="C", columns="gamma", values=col)
        plots.heatmap(matrix.to_numpy(), list(matrix.index), list(matrix.columns),
                      ctx.out / f"heatmap_{label}.png", xlabel="gamma", ylabel="C",
                      title=f"RBF SVM: mean {label} accuracy ({k}-fold CV)")

    # Same best model, different number of folds.
    model = search.best_estimator_.set_params(memory=None)
    rows = []
    for folds in [3, 5, 10]:
        folds = safe_n_splits(ds.y_train, folds)
        if folds < 2 or any(r["k"] == folds for r in rows):
            continue
        cv = cross_validate(model, ds.X_train, ds.y_train, n_jobs=ctx.n_jobs,
                            cv=StratifiedKFold(folds, shuffle=True, random_state=ctx.seed))
        rows.append({"k": folds, "mean_cv_acc": cv["test_score"].mean(),
                     "std_cv_acc": cv["test_score"].std(),
                     "total_fit_time_s": cv["fit_time"].sum(), "test_acc": test_acc})
    kfold = save(ctx, pd.DataFrame(rows), "k-fold cross-validation of the best model",
                 name="kfold")
    plots.errorbars(kfold, "k", "mean_cv_acc", "std_cv_acc", ctx.out / "kfold.png",
                    title="CV accuracy (mean +- std) for different k", ref=test_acc,
                    ref_label="test accuracy")
    shutil.rmtree(ctx.out / "cache", ignore_errors=True)
    return grid


# --------------------------------------------------------------------------------------
# normalization
# --------------------------------------------------------------------------------------
def run_normalization(ctx: Context) -> pd.DataFrame:
    _, _, info = start(ctx, "normalization", features=False)
    ds = ctx.ds
    rows = []
    for scaler in SCALERS:
        X_train, X_test, pca = pca_features(ds.X_train, ds.X_test, scaler, seed=ctx.seed)
        print(f"scaler={scaler}: {pca.n_components_} PCA components")
        models = {"SVM linear": svc("linear"), "SVM rbf": svc("rbf"),
                  "1-NN": KNeighborsClassifier(1, n_jobs=ctx.n_jobs), "NCC": NearestCentroid()}
        for name, model in models.items():
            rows.append(evaluate(f"{name} | {scaler}", model, X_train, ds.y_train, X_test,
                                 ds.y_test, scaler=scaler, classifier=name,
                                 pca_components=pca.n_components_)[0])
    df = save(ctx, pd.DataFrame(rows), "Normalisation before PCA", info)
    pivot = df.pivot(index="scaler", columns="classifier", values="test_acc")
    pivot = pivot.reindex(SCALERS).reset_index()
    plots.bars(pivot, "scaler", [c for c in pivot.columns if c != "scaler"],
               ctx.out / "accuracy_per_scaler.png", title="Test accuracy per normalisation")
    return df


# --------------------------------------------------------------------------------------
# subsets: 1/100, 1/10, ... of the training set
# --------------------------------------------------------------------------------------
def run_subsets(ctx: Context, fractions=(0.01, 0.1)) -> pd.DataFrame:
    if ctx.out.exists():
        shutil.rmtree(ctx.out)
    ds = ctx.ds
    rows = []
    for fraction in sorted(fractions):
        idx = stratified_subsample(ds.y_train, fraction, ctx.seed)
        X_train, X_test, pca = pca_features(ds.X_train[idx], ds.X_test, "standard",
                                            seed=ctx.seed)
        y_train = ds.y_train[idx]
        print(f"\n--- fraction {fraction:g}: {len(idx)} training images, "
              f"{pca.n_components_} PCA components")
        models = {"SVM linear": svc("linear"), "SVM rbf": svc("rbf"),
                  "1-NN": KNeighborsClassifier(1, n_jobs=ctx.n_jobs), "NCC": NearestCentroid()}
        for name, model in models.items():
            rows.append(evaluate(f"{name} @ {fraction:g}", model, X_train, y_train, X_test,
                                 ds.y_test, classifier=name, fraction=fraction,
                                 n_train=len(idx), pca_components=pca.n_components_)[0])
    df = save(ctx, pd.DataFrame(rows), "Training-set size",
              f"Dataset `{ds.name}`, test set: {len(ds.y_test)} images (always the full one).")
    plots.lines(df, "n_train", ["train_acc", "test_acc"], "classifier",
                ctx.out / "accuracy_vs_size.png", logx=True,
                title="Accuracy vs number of training images (dashed = train)")
    plots.lines(df, "n_train", ["fit_time_s"], "classifier", ctx.out / "time_vs_size.png",
                ylabel="training time [s]", logx=True, logy=True,
                title="Training time vs number of training images")
    return df


# --------------------------------------------------------------------------------------
# multiclass: one-vs-one vs one-vs-rest
# --------------------------------------------------------------------------------------
def run_multiclass(ctx: Context) -> pd.DataFrame:
    X_train, X_test, info = start(ctx, "multiclass")
    ds = ctx.ds
    rows = []
    for kernel in ["linear", "rbf"]:
        models = {
            "SVC (built-in, one-vs-one)": svc(kernel),
            "OneVsOneClassifier": OneVsOneClassifier(svc(kernel), n_jobs=ctx.n_jobs),
            "OneVsRestClassifier": OneVsRestClassifier(svc(kernel), n_jobs=ctx.n_jobs),
        }
        for name, model in models.items():
            row, _ = evaluate(f"{name} {kernel}", model, X_train, ds.y_train, X_test, ds.y_test,
                              kernel=kernel, strategy=name)
            k = ds.n_classes
            n_ovo = k * (k - 1) // 2
            row["n_binary_svms"] = k if name == "OneVsRestClassifier" else n_ovo
            rows.append(row)
    note = ("Note: sklearn's `SVC` always trains one-vs-one internally, so it should match "
            "`OneVsOneClassifier`. For the wrappers the support vectors are summed over all "
            "binary SVMs (a sample can be counted more than once).")
    df = save(ctx, pd.DataFrame(rows), "One-vs-one vs one-vs-rest", f"{info}\n\n{note}")
    plots.bars(df, "model", ["train_acc", "test_acc"], ctx.out / "accuracy.png",
               title="One-vs-one vs one-vs-rest: accuracy")
    plots.bars(df, "model", ["fit_time_s", "predict_time_s"], ctx.out / "time.png",
               title="One-vs-one vs one-vs-rest: time", xlabel="seconds", log=True)
    return df


# --------------------------------------------------------------------------------------
# scratch: our own SVMs
# --------------------------------------------------------------------------------------
def run_scratch(ctx: Context, pair: tuple[int, int] = (0, 5)) -> pd.DataFrame:
    """Part 1: two classes (CIFAR-10: airplane vs dog), with loss / accuracy per epoch.
    Part 2: all classes with one-vs-rest.
    """
    if ctx.out.exists():
        shutil.rmtree(ctx.out)
    ds, epochs = ctx.ds, ctx.epochs
    pos, neg = pair
    names = f"{ds.class_names[pos]} (+1) vs {ds.class_names[neg]} (-1)"

    # ---- binary problem
    train = np.flatnonzero(np.isin(ds.y_train, pair))
    if len(train) > MAX_SCRATCH_SAMPLES:
        train = train[stratified_subsample(ds.y_train[train],
                                           MAX_SCRATCH_SAMPLES / len(train), ctx.seed)]
    test = np.flatnonzero(np.isin(ds.y_test, pair))
    X_train, X_test, pca = pca_features(ds.X_train[train], ds.X_test[test], seed=ctx.seed)
    y_train = np.where(ds.y_train[train] == pos, 1, -1)
    y_test = np.where(ds.y_test[test] == pos, 1, -1)
    info = (f"Binary problem {names}: {len(train)} training / {len(test)} test images, "
            f"{pca.n_components_} PCA components, {epochs} epochs.")
    print(f"\n=== scratch ===\n{info}")

    ours = {
        "linear primal (SGD)": LinearPrimalSVM(epochs=epochs, seed=ctx.seed),
        "kernel dual (rbf)": KernelDualSVM(kernel="rbf", C=1.0, epochs=epochs, seed=ctx.seed),
        "kernel primal (rbf)": KernelPrimalSVM(kernel="rbf", epochs=epochs, seed=ctx.seed),
    }
    rows, histories = [], {}
    for name, model in ours.items():
        # The test set is only used to draw the accuracy-per-epoch curves, not for training.
        rows.append(evaluate(name, model, X_train, y_train, X_test, y_test,
                             val=(X_test, y_test), implementation="scratch")[0])
        histories[name] = model.history
    for kernel in ["linear", "rbf"]:
        rows.append(evaluate(f"sklearn SVC {kernel}", svc(kernel), X_train, y_train, X_test,
                             y_test, implementation="sklearn")[0])
    df = save(ctx, pd.DataFrame(rows), "From-scratch SVMs, binary problem", info,
              name="binary")
    plots.training_curves(histories, ctx.out / "binary_training_curves.png",
                          title=f"From-scratch SVMs, {names}")
    plots.objective_curves(histories, ctx.out / "binary_objective.png",
                           title="Objective per epoch (primal: minimised, dual: maximised)")
    plots.bars(df, "model", ["train_acc", "test_acc"], ctx.out / "binary_accuracy.png",
               title=f"From scratch vs sklearn, {names}")

    # ---- the dual SVM with every kernel, next to sklearn with the same kernel
    rows = []
    for kernel in ["linear", "poly", "rbf", "sigmoid"]:
        params = {"degree": 3, "coef0": 1.0}
        ours_k = KernelDualSVM(kernel=kernel, C=1.0, epochs=epochs, seed=ctx.seed, **params)
        rows.append(evaluate(f"scratch dual {kernel}", ours_k, X_train, y_train, X_test, y_test,
                             kernel=kernel, implementation="scratch")[0])
        rows.append(evaluate(f"sklearn SVC {kernel}", svc(kernel, **params), X_train, y_train,
                             X_test, y_test, kernel=kernel, implementation="sklearn")[0])
    df_k = save(ctx, pd.DataFrame(rows), "From-scratch dual SVM, all kernels", info,
                name="binary_kernels")
    plots.bars(df_k, "model", ["train_acc", "test_acc"], ctx.out / "binary_kernels.png",
               title=f"Dual SVM per kernel: ours vs sklearn ({names})")

    # ---- all classes, one-vs-rest
    idx = np.arange(len(ds.y_train))
    if len(idx) > MAX_SCRATCH_SAMPLES:
        idx = stratified_subsample(ds.y_train, MAX_SCRATCH_SAMPLES / len(idx), ctx.seed)
    X_train, X_test, pca = pca_features(ds.X_train[idx], ds.X_test, seed=ctx.seed)
    y_train = ds.y_train[idx]
    info = (f"All {ds.n_classes} classes, one-vs-rest: {len(idx)} training / "
            f"{len(ds.y_test)} test images, {pca.n_components_} PCA components.")
    print(f"\n{info}")
    models = {
        "linear primal (SGD), OvR": OneVsRest(lambda: LinearPrimalSVM(epochs=epochs,
                                                                      seed=ctx.seed)),
        "kernel dual (rbf), OvR": OneVsRest(lambda: KernelDualSVM(kernel="rbf", epochs=epochs,
                                                                  seed=ctx.seed)),
        "kernel primal (rbf), OvR": OneVsRest(lambda: KernelPrimalSVM(kernel="rbf",
                                                                      epochs=epochs,
                                                                      seed=ctx.seed)),
        "sklearn SVC rbf (OvO)": svc("rbf"),
        "sklearn OneVsRest(SVC rbf)": OneVsRestClassifier(svc("rbf"), n_jobs=ctx.n_jobs),
    }
    rows, preds = [], {}
    for name, model in models.items():
        row, preds[name] = evaluate(name, model, X_train, y_train, X_test, ds.y_test)
        rows.append(row)
    df_m = save(ctx, pd.DataFrame(rows), "From-scratch SVMs, all classes", info,
                name="multiclass")
    plots.bars(df_m, "model", ["train_acc", "test_acc"], ctx.out / "multiclass_accuracy.png",
               title=f"From scratch vs sklearn, {ds.n_classes} classes")
    mean_histories = {name: {"hinge": m.mean_history("hinge"),
                             "train_acc": m.mean_history("train_acc")}
                      for name, m in models.items() if isinstance(m, OneVsRest)}
    plots.training_curves(mean_histories, ctx.out / "multiclass_training_curves.png",
                          title="One-vs-rest: hinge loss / binary train accuracy "
                                "(mean over the binary SVMs)")
    best = "kernel dual (rbf), OvR"
    plots.confusion(confusion_matrix(ds.y_test, preds[best]), ds.class_names,
                    ctx.out / "multiclass_confusion.png", title=f"{best} (test set)")
    return df_m


# --------------------------------------------------------------------------------------
# final: the best configuration, chosen with CV, trained once on the whole training set
# --------------------------------------------------------------------------------------
# The earlier experiments fix the kernel (RBF), the scaler (standard, all scalers were within
# 0.1 % for the RBF SVM) and gamma ("scale" lies inside the best band of the grid search).
# What is still open is the multi-class strategy and C, so only these are compared here.
FINAL_CANDIDATES = [("ovo", 1.0), ("ovo", 10.0), ("ovr", 1.0), ("ovr", 10.0)]


def final_name(strategy: str, C: float) -> str:
    return f"SVM rbf C={C:g}, {'one-vs-one' if strategy == 'ovo' else 'one-vs-rest'}"


def cpu_rbf_svm(strategy: str, C: float, n_jobs: int = 1):
    """scikit-learn / libsvm. ``SVC`` itself is one-vs-one."""
    model = svc("rbf", C)
    return model if strategy == "ovo" else OneVsRestClassifier(model, n_jobs=n_jobs)


def gpu_rbf_svm(strategy: str, C: float, gamma: float):
    """The same SVM with RAPIDS cuML on an NVIDIA GPU (optional dependency)."""
    return svc("rbf", C, "gpu", gamma=gamma, decision_function_shape=strategy)


def run_final(ctx: Context, select_fraction: float = 0.1, device: str = "cpu") -> pd.DataFrame:
    """1. Choose strategy and C with stratified 5-fold CV on ``select_fraction`` of the
    training set (CPU, the same folds as the ``cv`` experiment).
    2. With ``device="gpu"``: fit the chosen model on that subset with libsvm and with cuML,
    to check that the GPU gives the same model.
    3. Fit the chosen model once on the whole training set, next to 1-NN, 3-NN and NCC.
    """
    if ctx.out.exists():
        shutil.rmtree(ctx.out)
    ctx.out.mkdir(parents=True)
    ds = ctx.ds

    # ---- 1. model selection with cross-validation (the test set is not used)
    sel = (np.arange(len(ds.y_train)) if select_fraction >= 1
           else stratified_subsample(ds.y_train, select_fraction, ctx.seed))
    X_sel, y_sel = to_features(ds.images_train[sel]), ds.y_train[sel]
    k = safe_n_splits(y_sel, 5)
    if k < 2:
        raise ValueError("Every class needs at least 2 images for cross-validation; "
                         "use a larger --select-fraction.")
    folds = StratifiedKFold(k, shuffle=True, random_state=ctx.seed)
    print(f"\n=== final ===\nModel selection: {len(FINAL_CANDIDATES)} candidates x {k} folds "
          f"on {len(sel)} training images")
    rows = []
    for strategy, C in FINAL_CANDIDATES:
        pipe = Pipeline([("scaler", StandardScaler()),
                         ("pca", PCA(PCA_VARIANCE, svd_solver="full", random_state=ctx.seed)),
                         ("svm", cpu_rbf_svm(strategy, C))], memory=str(ctx.out / "cache"))
        cv = cross_validate(pipe, X_sel, y_sel, cv=folds, n_jobs=ctx.n_jobs,
                            return_train_score=True)
        rows.append({"model": final_name(strategy, C), "strategy": strategy, "C": C,
                     "mean_train_acc": cv["train_score"].mean(),
                     "mean_cv_acc": cv["test_score"].mean(),
                     "std_cv_acc": cv["test_score"].std(),
                     "mean_fit_time_s": cv["fit_time"].mean()})
        print(f"  {rows[-1]['model']:<32} cv={rows[-1]['mean_cv_acc']:.4f} "
              f"+- {rows[-1]['std_cv_acc']:.4f}")
    shutil.rmtree(ctx.out / "cache", ignore_errors=True)
    selection = pd.DataFrame(rows)
    best = selection.loc[selection["mean_cv_acc"].idxmax()]
    strategy, C = str(best["strategy"]), float(best["C"])
    chosen = final_name(strategy, C)
    save(ctx, selection, f"Model selection: RBF SVM, {k}-fold CV on {len(sel)} training images",
         f"Dataset `{ds.name}`. gamma = 'scale', standard scaling + PCA "
         f"({PCA_VARIANCE:.0%}) inside the pipeline. Chosen: **{chosen}** "
         f"(CV accuracy {best['mean_cv_acc']:.4f}).", name="selection")

    # ---- 2. GPU check: the chosen model on the selection subset, libsvm vs cuML
    if device == "gpu" and len(sel) < len(ds.y_train):
        X_tr, X_te, _ = pca_features(X_sel, ds.X_test, seed=ctx.seed)
        gamma = scale_gamma(X_tr)
        check = [evaluate(f"{chosen} (CPU, libsvm)", cpu_rbf_svm(strategy, C, ctx.n_jobs),
                          X_tr, y_sel, X_te, ds.y_test, device="cpu")[0],
                 evaluate(f"{chosen} (GPU, cuML)", gpu_rbf_svm(strategy, C, gamma),
                          X_tr, y_sel, X_te, ds.y_test, device="gpu")[0]]
        save(ctx, pd.DataFrame(check), "CPU vs GPU on the same training images",
             f"The chosen model trained on the {len(sel)} selection images, tested on the "
             f"full test set.", name="gpu_check")

    # ---- 3. the chosen model on the whole training set
    X_train, X_test, pca = pca_features(ds.X_train, ds.X_test, seed=ctx.seed)
    gamma = scale_gamma(X_train)
    svm_name = f"{chosen} ({device.upper()})"
    models = {svm_name: (gpu_rbf_svm(strategy, C, gamma) if device == "gpu"
                         else cpu_rbf_svm(strategy, C, ctx.n_jobs)),
              **baselines(ctx.n_jobs)}
    rows, preds = [], {}
    for name, model in models.items():
        row, preds[name] = evaluate(name, model, X_train, ds.y_train, X_test, ds.y_test,
                                    device=device if name == svm_name else "cpu")
        rows.append(row)
    info = (f"Dataset `{ds.name}`: {len(ds.y_train)} training / {len(ds.y_test)} test images, "
            f"{ds.n_classes} classes, {X_sel.shape[1]} pixels -> {pca.n_components_} PCA "
            f"components ({PCA_VARIANCE:.0%} of the variance); gamma='scale' = {gamma:.3g}. "
            f"For one-vs-rest the support vectors are summed over the binary SVMs.")
    df = save(ctx, pd.DataFrame(rows), "Final model on the whole training set", info)
    plots.confusion(confusion_matrix(ds.y_test, preds[svm_name]), ds.class_names,
                    ctx.out / "confusion_best_svm.png", title=f"{svm_name} (test set)")
    plot_examples(ctx, preds[svm_name], svm_name)
    plots.bars(df, "model", ["train_acc", "test_acc"], ctx.out / "accuracy.png",
               title=f"Whole training set: train / test accuracy ({ds.name})")
    return df


EXPERIMENTS = {
    "kernels": run_kernels,
    "hyperparams": run_hyperparams,
    "cv": run_cv,
    "normalization": run_normalization,
    "multiclass": run_multiclass,
    "scratch": run_scratch,
    "subsets": run_subsets,
    "final": run_final,
}
