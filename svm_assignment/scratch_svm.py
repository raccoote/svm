"""SVMs written from scratch with numpy, plus a one-vs-rest wrapper for many classes.

The binary models use labels -1 / +1. Three versions:

* ``LinearPrimalSVM``  linear SVM, primal problem, stochastic (sub)gradient descent:
  ``min_{w,b}  lambda * ||w||^2 + mean_i max(0, 1 - y_i (w.x_i - b))``
* ``KernelDualSVM``    kernel SVM, dual problem, coordinate ascent on the multipliers:
  ``max_a  sum_i a_i - 1/2 sum_ij a_i a_j y_i y_j K_ij``  with  ``0 <= a_i <= C``
* ``KernelPrimalSVM``  kernel SVM, primal problem on the "empirical kernel map":
  ``f(x) = sum_j beta_j K(x_j, x) - b``, i.e. a linear SVM whose features are the kernel values
  to every training sample, trained with the same SGD as the linear primal SVM.

Every ``fit`` stores a per-epoch ``history`` (objective, hinge loss, train/val accuracy).
"""

from __future__ import annotations

import numpy as np

KERNELS = ("linear", "poly", "rbf", "sigmoid")


def kernel_matrix(A: np.ndarray, B: np.ndarray, kernel: str = "rbf", gamma: float = 1.0,
                  degree: int = 3, coef0: float = 1.0) -> np.ndarray:
    """K[i, j] = k(A[i], B[j]) for all pairs at once (vectorised)."""
    dot = A @ B.T
    if kernel == "linear":
        return dot
    if kernel == "poly":  # coef0 = 0: homogeneous, coef0 > 0: inhomogeneous
        return (gamma * dot + coef0) ** degree
    if kernel == "rbf":
        sq_dist = (A * A).sum(1)[:, None] + (B * B).sum(1)[None, :] - 2 * dot
        return np.exp(-gamma * np.maximum(sq_dist, 0))
    if kernel == "sigmoid":
        return np.tanh(gamma * dot + coef0)
    raise ValueError(f"Unknown kernel '{kernel}'")


def hinge_loss(y: np.ndarray, scores: np.ndarray) -> float:
    return float(np.maximum(0, 1 - y * scores).mean())


class _BinarySVM:
    """Shared prediction and per-epoch logging."""

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.where(self.decision_function(X) >= 0, 1, -1)

    def accuracy(self, X: np.ndarray, y: np.ndarray) -> float:
        return float(np.mean(self.predict(X) == y))

    def _start_history(self) -> None:
        self.history = {"objective": [], "hinge": [], "train_acc": [], "val_acc": []}

    def _log_epoch(self, objective, y, scores, y_val=None, scores_val=None) -> None:
        self.history["objective"].append(float(objective))
        self.history["hinge"].append(hinge_loss(y, scores))
        self.history["train_acc"].append(float(np.mean(np.where(scores >= 0, 1, -1) == y)))
        if y_val is not None:
            acc = np.mean(np.where(scores_val >= 0, 1, -1) == y_val)
            self.history["val_acc"].append(float(acc))


# --------------------------------------------------------------------------------------
# 1. Linear SVM, primal, SGD
# --------------------------------------------------------------------------------------
class LinearPrimalSVM(_BinarySVM):
    def __init__(self, learning_rate: float | None = None, lambda_param: float = 0.01,
                 epochs: int = 30, seed: int = 42):
        # None -> 0.1 / mean ||x||^2. A fixed rate (e.g. 0.001) diverges when the feature
        # vectors are long, e.g. ~2700 for PCA features of standardised CIFAR-10 pixels.
        self.learning_rate = learning_rate
        self.lambda_param = lambda_param
        self.epochs = epochs
        self.seed = seed

    def fit(self, X, y, X_val=None, y_val=None):
        X = np.asarray(X, dtype=np.float64)
        n, d = X.shape
        rng = np.random.default_rng(self.seed)
        self.w, self.b = np.zeros(d), 0.0
        lr = self.learning_rate or 0.1 / np.mean(np.sum(X * X, axis=1))
        lam = self.lambda_param
        self._start_history()
        for _ in range(self.epochs):
            for i in rng.permutation(n):  # shuffle every epoch
                if y[i] * (X[i] @ self.w - self.b) >= 1:  # correct side, outside the margin
                    self.w -= lr * 2 * lam * self.w
                else:  # inside the margin or misclassified: hinge loss is active
                    self.w -= lr * (2 * lam * self.w - y[i] * X[i])
                    self.b -= lr * y[i]
            scores = X @ self.w - self.b
            objective = lam * self.w @ self.w + hinge_loss(y, scores)
            val = None if X_val is None else self.decision_function(X_val)
            self._log_epoch(objective, y, scores, y_val, val)
        return self

    def decision_function(self, X):
        return np.asarray(X, dtype=np.float64) @ self.w - self.b


# --------------------------------------------------------------------------------------
# Kernel models: f(x) = sum_j coef_j K(x_j, x) + intercept
# --------------------------------------------------------------------------------------
class _KernelSVM(_BinarySVM):
    def __init__(self, kernel: str = "rbf", gamma: float | None = None, degree: int = 3,
                 coef0: float = 1.0, epochs: int = 30, seed: int = 42):
        self.kernel = kernel
        self.gamma = gamma  # None -> 1 / (n_features * X.var()), like sklearn's gamma="scale"
        self.degree = degree
        self.coef0 = coef0
        self.epochs = epochs
        self.seed = seed

    def _setup(self, X):
        X = np.asarray(X, dtype=np.float64)
        self.gamma_ = self.gamma if self.gamma is not None else 1.0 / (X.shape[1] * X.var())
        return X

    def _kernel(self, A, B):
        return kernel_matrix(A, B, self.kernel, self.gamma_, self.degree, self.coef0)

    def decision_function(self, X, batch_size: int = 2000):
        X = np.asarray(X, dtype=np.float64)
        out = [self._kernel(X[s:s + batch_size], self.X_sv_) @ self.coef_
               for s in range(0, len(X), batch_size)]  # batches keep the kernel block small
        return np.concatenate(out) + self.intercept_


class KernelDualSVM(_KernelSVM):
    """Dual soft-margin SVM solved by coordinate ascent (one multiplier at a time).

    Trick for the bias: we use the kernel ``K + 1`` (an extra constant feature). Then the
    bias is ``b = sum_i a_i y_i`` and the equality constraint ``sum_i a_i y_i = 0`` disappears,
    so every multiplier can be updated on its own with the exact step ``g_i / K_ii``.
    """

    def __init__(self, C: float = 1.0, **kwargs):
        super().__init__(**kwargs)
        self.C = C

    def fit(self, X, y, X_val=None, y_val=None):
        X = self._setup(X)
        n = len(X)
        rng = np.random.default_rng(self.seed)
        K = self._kernel(X, X) + 1.0
        K_val = None if X_val is None else self._kernel(np.asarray(X_val, np.float64), X) + 1.0
        alpha = np.zeros(n)
        f = np.zeros(n)  # f_i = sum_j alpha_j y_j K_ij  (decision value of sample i)
        self._start_history()
        for _ in range(self.epochs):
            for i in rng.permutation(n):
                gradient = 1 - y[i] * f[i]  # d(dual objective) / d(alpha_i)
                new_alpha = min(max(alpha[i] + gradient / K[i, i], 0.0), self.C)
                delta = new_alpha - alpha[i]
                if delta != 0:
                    alpha[i] = new_alpha
                    f += delta * y[i] * K[i]  # K is symmetric, so row i == column i
            v = alpha * y
            objective = alpha.sum() - 0.5 * v @ f  # dual objective (should increase)
            self._log_epoch(objective, y, f, y_val, None if K_val is None else K_val @ v)

        support = alpha > 1e-8
        self.alpha = alpha
        self.n_support_ = int(support.sum())
        self.X_sv_ = X[support]  # only the support vectors are needed for prediction
        self.coef_ = v[support]
        self.intercept_ = float(v.sum())  # the "+1" part of the kernel = the bias
        return self


class KernelPrimalSVM(_KernelSVM):
    """Primal kernel SVM: linear SGD on the features ``[K(x, x_1), ..., K(x, x_n)]``.

    Note: the regulariser is ``lambda * ||beta||^2`` (on the coefficients). The "textbook"
    RKHS regulariser ``beta^T K beta`` would cost O(n^2) per step instead of O(n).
    """

    def __init__(self, learning_rate: float = 0.01, lambda_param: float = 0.001, **kwargs):
        super().__init__(**kwargs)
        self.learning_rate = learning_rate
        self.lambda_param = lambda_param

    def fit(self, X, y, X_val=None, y_val=None):
        X = self._setup(X)
        n = len(X)
        rng = np.random.default_rng(self.seed)
        K = self._kernel(X, X)  # computed once (the original code recomputed it every step)
        K_val = None if X_val is None else self._kernel(np.asarray(X_val, np.float64), X)
        beta, b = np.zeros(n), 0.0
        lr, lam = self.learning_rate, self.lambda_param
        self._start_history()
        for _ in range(self.epochs):
            for i in rng.permutation(n):
                if y[i] * (K[i] @ beta - b) >= 1:
                    beta *= 1 - lr * 2 * lam
                else:
                    beta -= lr * (2 * lam * beta - y[i] * K[i])
                    b -= lr * y[i]
            scores = K @ beta - b
            objective = lam * beta @ beta + hinge_loss(y, scores)
            self._log_epoch(objective, y, scores, y_val,
                            None if K_val is None else K_val @ beta - b)

        self.X_sv_, self.coef_, self.intercept_ = X, beta, -b
        return self


# --------------------------------------------------------------------------------------
# Many classes
# --------------------------------------------------------------------------------------
class OneVsRest:
    """Train one binary SVM per class (class k = +1, all others = -1); predict the largest score.

    ``make_model`` is a function that returns a new, unfitted binary SVM.
    """

    def __init__(self, make_model):
        self.make_model = make_model

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        self.models_ = [self.make_model().fit(X, np.where(y == c, 1, -1)) for c in self.classes_]
        return self

    def decision_function(self, X):
        return np.column_stack([m.decision_function(X) for m in self.models_])

    def predict(self, X):
        return self.classes_[np.argmax(self.decision_function(X), axis=1)]

    def mean_history(self, key: str) -> list[float]:
        """Per-epoch value averaged over the binary classifiers (for the loss plots)."""
        return np.mean([m.history[key] for m in self.models_], axis=0).tolist()
