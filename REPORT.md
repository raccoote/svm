# Support Vector Machines for image classification

*Computational Intelligence – Statistical Learning, assignment report*

> **How to fill in this report.** The code writes every table to a `results.md` file and every
> figure to a `.png` file under `results/` (see the [README](README.md) for the exact commands).
> The cells marked **…** and the lines starting with **→ Our result** are filled in from those
> files. All figure links below already point to the files that the code creates.

## Contents

1. [Introduction](#1-introduction)
2. [Datasets](#2-datasets)
3. [Feature extraction with PCA](#3-feature-extraction-with-pca)
4. [The algorithms](#4-the-algorithms)
5. [Our SVM written from scratch](#5-our-svm-written-from-scratch)
6. [Experimental setup](#6-experimental-setup)
7. [Results](#7-results)
8. [SVM vs Nearest Neighbour vs Nearest Class Centroid](#8-svm-vs-nearest-neighbour-vs-nearest-class-centroid)
9. [Comments on the code](#9-comments-on-the-code)
10. [Conclusions](#10-conclusions)

---

## 1. Introduction

The goal of this assignment is to write a program that uses a **Support Vector Machine (SVM)**
to classify images into many classes, and to compare it with two simple classifiers:
**Nearest Neighbour** (k-NN) and **Nearest Class Centroid** (NCC).

We use two datasets: CIFAR-10 and a Pokemon image dataset. For both we:

* reduce the dimension of the images with **PCA**, keeping 90 % of the variance;
* train SVMs with a **linear** kernel and with the **non-linear** polynomial, RBF and sigmoid
  kernels;
* try **different values of the training parameters** (`C`, `gamma`, polynomial degree) and
  choose them with **k-fold cross-validation**;
* compare **normalisation** methods, **training set sizes** (1/100 and 1/10 of the data) and the
  **one-vs-one / one-vs-rest** strategies;
* report the **training and test accuracy**, the **training time**, and examples of correct and
  wrong classifications.

We also wrote **our own SVMs from scratch** in numpy (a primal linear SVM, a dual kernel SVM and a
primal kernel SVM). We compare them with scikit-learn and show how their loss changes per epoch.

## 2. Datasets

### 2.1 CIFAR-10

60,000 colour images of 32×32 pixels in 10 classes (airplane, automobile, bird, cat, deer, dog,
frog, horse, ship, truck). We use the official split: 50,000 training and 10,000 test images.
The classes are perfectly balanced. Each image is a vector of 32·32·3 = **3,072** pixel values.

### 2.2 Pokemon (50 classes)

The Kaggle dataset *7,000 Labeled Pokemon* has about 7,000 images in about 150 classes (one
per Pokemon), so only ~45 images per class on average, and some classes have far fewer. The
images come in different sizes and formats, and many PNG files have a transparent background.

* To keep the problem manageable, we keep only the **50 classes with the most images**. A
  class with very few images is described very poorly (after the 70/30 split only a handful
  of them are left for training), so these classes mostly add noise to the comparison.
* Every image is converted to RGB (transparent parts become **white**) and resized to
  **64×64**, so each image has 64·64·3 = **12,288** values. Unreadable files are skipped.
* There is no official test set, so we use a **stratified 70/30 split** with a fixed seed
  (every class has the same proportion in the training and the test set).

| | CIFAR-10 | Pokemon (top 50) |
|---|---|---|
| classes | 10 | 50 |
| image size | 32×32×3 = 3,072 | 64×64×3 = 12,288 |
| training images | 50,000 | … |
| test images | 10,000 | … |

![Images per class of the 50 kept Pokemon classes](results/pokemon/class_counts.png)

## 3. Feature extraction with PCA

The raw pixels are scaled to [0, 1] and then **standardised** (every pixel gets mean 0 and
variance 1). After that, **Principal Component Analysis (PCA)** projects every image onto the
directions with the largest variance. We keep as many components as needed for **90 % of the
total variance**, as the assignment asks.

PCA helps because:

* neighbouring pixels are strongly correlated, so most of the 3,072 or 12,288 numbers are
  redundant;
* fewer dimensions make the SVM and the k-NN **much faster**;
* the discarded components are mostly noise.

The scaler and the PCA are always **fitted on the training set only** and then applied to the
test set, so no information from the test set is used during training.

| | CIFAR-10 | Pokemon |
|---|---|---|
| original dimension | 3,072 | 12,288 |
| PCA components for 90 % variance | … | … |

![PCA cumulative explained variance, CIFAR-10](results/cifar10/frac_0.1/kernels/pca_variance.png)

**→ Our result:** a very small fraction of the original dimensions (… of 3,072 for CIFAR-10)
keeps 90 % of the information.

## 4. The algorithms

### 4.1 Support Vector Machine

For two classes with labels *y* ∈ {−1, +1}, a linear SVM looks for a hyperplane
*w·x + b = 0* that separates the classes with the **largest margin**. The margin is the distance
between the hyperplane and the closest training points, and it equals 2/‖w‖.

In practice the classes overlap, so we use the **soft margin** SVM. It allows some points to be
on the wrong side, but it pays for them with the **hinge loss**:

$$\min_{w,b}\ \frac{1}{2}\lVert w\rVert^2 + C\sum_{i=1}^{n}\max\bigl(0,\ 1 - y_i(w\cdot x_i + b)\bigr)$$

* A **small C** gives a wide margin and allows many errors (simpler model, may underfit).
* A **large C** punishes every error (fits the training set closely, may overfit).

This is the **primal** problem. The equivalent **dual** problem uses one Lagrange multiplier
*αᵢ* per training sample:

$$\max_{\alpha}\ \sum_i \alpha_i - \frac{1}{2}\sum_{i,j}\alpha_i\alpha_j y_i y_j K(x_i,x_j)
\quad\text{s.t.}\quad 0\le\alpha_i\le C,\ \ \sum_i\alpha_i y_i = 0$$

and the classifier is

$$f(x) = \operatorname{sign}\Bigl(\sum_i \alpha_i y_i K(x_i, x) + b\Bigr).$$

Only the samples with *αᵢ > 0* matter. They are the **support vectors**: the points on or inside
the margin.

The data only appears through inner products *K(xᵢ, xⱼ)*. If we replace the inner product with a
**kernel function**, the SVM becomes a linear classifier in a high-dimensional feature space,
which means a non-linear classifier in the original space. This is the **kernel trick**. We use:

| kernel | K(x, z) | parameters |
|---|---|---|
| linear | x·z | C |
| polynomial | (γ x·z + c₀)^d | C, γ, degree d, c₀ = 1 |
| RBF (Gaussian) | exp(−γ ‖x − z‖²) | C, γ |
| sigmoid | tanh(γ x·z + c₀) | C, γ, c₀ |

By default γ = 1 / (number of features × variance of the data), which is scikit-learn's
`gamma="scale"`.

**Many classes.** An SVM separates only two classes. For K classes there are two common
strategies:

* **one-vs-one (OvO)**: one SVM for every pair of classes, so K(K−1)/2 SVMs (45 for CIFAR-10,
  1,225 for Pokemon). The class with the most votes wins. Each SVM is trained only on the
  images of its two classes, so each one is small.
* **one-vs-rest (OvR)**: one SVM per class (class k against all the others), so K SVMs. The
  class with the largest decision value wins. Each SVM is trained on *all* the images.

scikit-learn's `SVC` (libsvm) always uses one-vs-one internally.

### 4.2 Nearest Neighbour (k-NN)

There is no training. A test image gets the majority class of its **k closest training images**
(Euclidean distance in the PCA space). We use k = 1 and k = 3. 1-NN always has 100 % training
accuracy, because every training image is its own nearest neighbour.

### 4.3 Nearest Class Centroid (NCC)

Training computes the **mean (centroid) of every class**. A test image gets the class of the
nearest centroid. It is extremely fast but assumes that each class is one compact "cloud" around
its mean, which is rarely true for images.

## 5. Our SVM written from scratch

Besides scikit-learn, we wrote three SVMs in numpy (`svm_assignment/scratch_svm.py`). They are
binary (labels −1/+1). For many classes we wrap them in our own **one-vs-rest** class.

### 5.1 Linear SVM, primal problem, SGD (`LinearPrimalSVM`)

It minimises *λ‖w‖² + mean hinge loss* with **stochastic gradient descent**, one sample at a
time:

```python
if y[i] * (X[i] @ w - b) >= 1:          # correct and outside the margin
    w -= lr * 2 * lam * w               # only the regulariser
else:                                   # inside the margin or wrong
    w -= lr * (2 * lam * w - y[i] * X[i])
    b -= lr * y[i]
```

### 5.2 Kernel SVM, dual problem (`KernelDualSVM`)

It solves the dual problem by **coordinate ascent**: it goes through the samples one by one and
moves each αᵢ to the best value, cut to the range [0, C]:

```python
gradient = 1 - y[i] * f[i]                    # derivative of the dual objective
new_alpha = clip(alpha[i] + gradient / K[i, i], 0, C)
f += (new_alpha - alpha[i]) * y[i] * K[i]     # update all decision values
```

To handle the bias *b* we use the kernel *K + 1* (an extra constant feature). The bias becomes
*b = Σ αᵢ yᵢ* and the constraint *Σ αᵢ yᵢ = 0* is no longer needed. Prediction uses only the
support vectors.

### 5.3 Kernel SVM, primal problem (`KernelPrimalSVM`)

It writes the classifier as *f(x) = Σⱼ βⱼ K(xⱼ, x) − b*, a linear SVM whose features are the
kernel values to every training image (the "empirical kernel map"). It is trained with the same
SGD as 5.1.

### 5.4 What we fixed in the original code

Our first version had some mistakes. We fixed them as follows:

| problem in the first version | fix |
|---|---|
| Dual SVM: the update of α used a whole kernel column with the wrong sign and no limit 0 ≤ α ≤ C | proper coordinate ascent with clipping to [0, C] |
| Dual SVM: prediction used `w = Σ αᵢ yᵢ xᵢ`, so **the kernel was ignored** at test time (only correct for the linear kernel) | prediction with Σ αᵢ yᵢ K(xᵢ, x) + b |
| Kernel matrix built with a double Python loop; the kernel primal SVM recomputed a kernel row in every step (O(n²·d) per epoch) | vectorised kernel matrix, computed once |
| `hinge_loss` of the kernel primal SVM multiplied X by β (wrong shapes) | loss computed from the kernel values |
| Fixed `gamma = 0.5` on raw 0–255 pixels: the RBF/sigmoid kernels saturate (all values ≈ 0 or ±1) | standardised PCA features and γ = "scale" |
| Fixed learning rate 0.001: SGD diverges when the feature vectors are long (‖x‖² ≈ 2,700 here) | default rate 0.1 / mean ‖x‖² |
| No shuffling between epochs, unused `C` parameter, `print` inside `fit` | shuffle every epoch, cleaned up, loss and accuracy stored per epoch |
| Only airplane vs dog (2 classes) | one-vs-rest wrapper → all 10 CIFAR-10 classes |

As a check, on a small synthetic dataset our dual RBF SVM gives **the same test accuracy as
scikit-learn's `SVC`**. This is also an automatic test (`tests/test_scratch_svm.py`).

## 6. Experimental setup

* Features: raw pixels → StandardScaler → PCA (90 %). Section 7.4 changes the scaler.
* SVM implementation: scikit-learn `SVC` (libsvm). Defaults: C = 1, γ = "scale", polynomial
  c₀ = 1.
* CIFAR-10 main experiments: **1/10 of the training set** (5,000 images, stratified, so 500 per
  class) and the **full test set** (10,000 images). Kernel SVMs on all 50,000 images take hours.
  Section 7.5 shows the effect of the training set size.
* Pokemon: the whole training set (… images), full test set (… images).
* Training time = wall-clock time of `fit` (in seconds) on: *CPU …, RAM …*.
* Random seed 42 everywhere (subsampling, splits, cross-validation, SGD).

---

## 7. Results

### 7.1 Kernels, and comparison with k-NN and NCC (`kernels`)

**CIFAR-10** (5,000 training / 10,000 test images)

| model | train acc | test acc | training time (s) | support vectors |
|---|---|---|---|---|
| SVM linear | … | … | … | … |
| SVM poly (degree 2) | … | … | … | … |
| SVM poly (degree 3) | … | … | … | … |
| SVM rbf | … | … | … | … |
| SVM sigmoid | … | … | … | … |
| 1-NN | 1.000 | … | … | – |
| 3-NN | … | … | … | – |
| NCC | … | … | … | – |

![Train / test accuracy, CIFAR-10](results/cifar10/frac_0.1/kernels/accuracy.png)
![Training and prediction time, CIFAR-10](results/cifar10/frac_0.1/kernels/time.png)

**Pokemon** (50 classes)

| model | train acc | test acc | training time (s) | support vectors |
|---|---|---|---|---|
| SVM linear | … | … | … | … |
| SVM poly (degree 2) | … | … | … | … |
| SVM poly (degree 3) | … | … | … | … |
| SVM rbf | … | … | … | … |
| SVM sigmoid | … | … | … | … |
| 1-NN | 1.000 | … | … | – |
| 3-NN | … | … | … | – |
| NCC | … | … | … | – |

![Train / test accuracy, Pokemon](results/pokemon/frac_1/kernels/accuracy.png)

**Discussion.**

* The **linear** kernel can only draw straight boundaries in the PCA space. Raw pixels of cats,
  dogs and deer are not linearly separable, so it usually stays behind the non-linear kernels.
* The **RBF** kernel compares images by their distance, like a "smooth" nearest neighbour. It
  can fit complicated boundaries and is normally the best kernel for this kind of data.
* The **polynomial** kernel is in between. A higher degree can fit more but also overfits more.
* The **sigmoid** kernel is not a valid (positive semi-definite) kernel for all parameters and
  usually performs worst.
* The difference between train and test accuracy shows **overfitting**. It is usually largest
  for the RBF / polynomial kernels and for Pokemon, where there are few images per class.
* The **number of support vectors** is usually a large part of the training set. This means
  the classes overlap a lot in pixel space, and it also explains why SVM prediction is slow.

**→ Our result:** the best kernel was … with … % test accuracy on CIFAR-10 and … % on Pokemon.

#### Examples of correct and wrong classification

The first row shows correctly classified test images (green) and the second row wrong ones (red).
T = true class, P = predicted class.

![Examples, CIFAR-10](results/cifar10/frac_0.1/kernels/examples.png)
![Examples, Pokemon](results/pokemon/frac_1/kernels/examples.png)

![Confusion matrix of the best SVM, CIFAR-10](results/cifar10/frac_0.1/kernels/confusion_best_svm.png)

**→ Our result:** the most common confusions are … (e.g. cat ↔ dog, automobile ↔ truck, deer ↔
horse). These classes have similar colours and shapes, and raw pixels do not capture the details
that separate them. Many mistakes depend on the background colour (e.g. blue sky / sea for
airplane and ship). For Pokemon, images with a similar dominant colour are often confused.

### 7.2 Training parameters (`hyperparams`)

We change one parameter at a time and keep the others at their defaults.

![Accuracy vs C](results/cifar10/frac_0.1/hyperparams/accuracy_vs_C.png)
![Support vectors vs C](results/cifar10/frac_0.1/hyperparams/support_vectors_vs_C.png)

* **C**: with a small C the margin is wide and many points are allowed inside it. Train and test
  accuracy are both low (underfitting) and almost every point is a support vector. As C grows,
  the training accuracy goes up (for RBF it reaches ~100 %). The test accuracy first rises and
  then stays flat or drops (overfitting). The number of support vectors falls as C grows.

![Accuracy vs gamma (RBF)](results/cifar10/frac_0.1/hyperparams/accuracy_vs_gamma.png)

* **γ (RBF)**: γ controls how far the influence of one training image reaches. A very small γ
  makes the RBF kernel almost linear. A very large γ makes every image "see" only itself, so
  the training accuracy is 100 % but the test accuracy collapses: the model memorises the
  training set.

![Accuracy vs polynomial degree](results/cifar10/frac_0.1/hyperparams/accuracy_vs_degree.png)

* **degree (polynomial)**: degree 1 is the linear kernel. Higher degrees fit the training set
  better, but after degree … the test accuracy stops improving.

| parameter | best value | test acc |
|---|---|---|
| C (linear) | … | … |
| C (RBF) | … | … |
| γ (RBF, C = 10) | … | … |
| degree (poly) | … | … |

The training time also depends on C: with a large C the solver needs more iterations
(`fit_time_vs_C.png`).

### 7.3 Cross-validation and grid search (`cv`)

We should not choose parameters by looking at the test set, because then the test accuracy is
no longer an honest estimate. Instead we use **stratified k-fold cross-validation on the training
set**. The training set is split into k parts, the model is trained on k−1 of them and evaluated
on the remaining one, k times. The average accuracy over the k folds is used to choose the
parameters. Scaling and PCA are inside the pipeline, so they are fitted again in every fold.

We search C ∈ {0.1, 1, 10, 100} × γ ∈ {10⁻⁵, 10⁻⁴, 10⁻³, 10⁻²} for the RBF SVM with 5-fold CV
(16 × 5 = 80 trainings).

![Grid search: mean 5-fold CV accuracy](results/cifar10/frac_0.1/cv/heatmap_cv.png)
![Grid search: mean training accuracy](results/cifar10/frac_0.1/cv/heatmap_train.png)

The two heat maps together show the bias–variance trade-off. At the top-left (small C, small γ)
both accuracies are low (underfitting). At the bottom-right (large C, large γ) the training
accuracy is ~1.0 but the CV accuracy drops (overfitting). The best area is a diagonal band in
between: a larger C can be balanced by a smaller γ.

| dataset | best C | best γ | CV accuracy | test accuracy | search time (s) |
|---|---|---|---|---|---|
| CIFAR-10 | … | … | … | … | … |
| Pokemon | … | … | … | … | … |

**Different k.** With the best parameters we repeat the cross-validation with k = 3, 5 and 10:

![k-fold CV accuracy](results/cifar10/frac_0.1/cv/kfold.png)

| k | mean CV acc | std | total time (s) |
|---|---|---|---|
| 3 | … | … | … |
| 5 | … | … | … |
| 10 | … | … | … |

A larger k trains each model on more data (k−1 of k parts), so the estimate is slightly higher
and closer to the real test accuracy. It is also k times more expensive. The standard deviation
shows how much the result depends on the split. k = 5 is a good compromise.

**→ Our result:** the CV accuracy (…) is close to the test accuracy (…), so cross-validation is
a reliable way to choose the parameters without touching the test set.

### 7.4 Normalisation (`normalization`)

Before PCA we try four options: no scaling, min-max to [0, 1] per pixel, standardisation
(mean 0, variance 1 per pixel), and L2 normalisation (every image vector gets length 1).

![Test accuracy per normalisation](results/cifar10/frac_0.1/normalization/accuracy_per_scaler.png)

| scaler | PCA components | SVM linear | SVM rbf | 1-NN | NCC |
|---|---|---|---|---|---|
| none | … | … | … | … | … |
| minmax | … | … | … | … | … |
| standard | … | … | … | … | … |
| l2 | … | … | … | … | … |

* All pixels are already in [0, 1], so `none` and `minmax` should give almost the same result.
* `standard` gives every pixel the same importance. PCA then needs more components to reach
  90 %, because the variance is spread more evenly.
* `l2` removes the overall **brightness** of the image: a dark and a bright photo of the same
  object become similar. This often helps distance-based methods (k-NN, NCC, RBF).

**→ Our result:** the best normalisation was … for the SVM and … for k-NN.

### 7.5 Training set size: 1/100 and 1/10 of the data (`subsets`)

| training images | SVM linear | SVM rbf | 1-NN | NCC |
|---|---|---|---|---|
| CIFAR-10, 1/100 (500) | … | … | … | … |
| CIFAR-10, 1/10 (5,000) | … | … | … | … |
| Pokemon, 1/100 (50, one per class) | … | … | … | … |
| Pokemon, 1/10 (…) | … | … | … | … |
| Pokemon, all (…) | … | … | … | … |

(test accuracy, always on the full test set)

![Accuracy vs training set size, CIFAR-10](results/cifar10/subsets/accuracy_vs_size.png)
![Training time vs training set size, CIFAR-10](results/cifar10/subsets/time_vs_size.png)

* More data always helps the test accuracy, and the gap between train and test becomes smaller.
* With very little data (1/100, or 1 image per class for Pokemon) the simple methods (NCC, 1-NN)
  are as good as the SVM, because there is not enough data to learn a complex boundary.
* The **training time** of a kernel SVM grows roughly between quadratically and cubically with
  the number of samples, while NCC stays almost free. This is why we ran the main CIFAR-10
  experiments on 1/10 of the data.

**→ Our result:** going from 1/100 to 1/10 of CIFAR-10 raised the RBF SVM accuracy from … to …,
while the training time grew from … s to … s.

### 7.6 One-vs-one vs one-vs-rest (`multiclass`)

| strategy | kernel | binary SVMs | train acc | test acc | training time (s) | prediction time (s) |
|---|---|---|---|---|---|---|
| SVC (built-in OvO) | linear | 45 | … | … | … | … |
| OneVsOneClassifier | linear | 45 | … | … | … | … |
| OneVsRestClassifier | linear | 10 | … | … | … | … |
| SVC (built-in OvO) | rbf | 45 | … | … | … | … |
| OneVsOneClassifier | rbf | 45 | … | … | … | … |
| OneVsRestClassifier | rbf | 10 | … | … | … | … |

(numbers of binary SVMs for CIFAR-10; for Pokemon they are 1,225 and 50)

![OvO vs OvR time](results/cifar10/frac_0.1/multiclass/time.png)

* OvO trains **more** SVMs, but each one sees only two classes (1/5 of the data for CIFAR-10).
  Since the SVM cost grows faster than linearly with n, OvO is usually **faster to train**.
* OvR trains only K SVMs, but each one uses all the data and is **unbalanced** (1 class against
  K−1). Its decision values come from different SVMs and are not perfectly comparable.
* The built-in `SVC` and `OneVsOneClassifier` should give almost the same accuracy, because
  `SVC` already uses one-vs-one internally.

**→ Our result:** …

### 7.7 Our SVM from scratch (`scratch`)

**Binary problem: airplane vs dog** (CIFAR-10, … training / 2,000 test images, 30 epochs)

| model | train acc | test acc | training time (s) |
|---|---|---|---|
| ours: linear primal (SGD) | … | … | … |
| ours: kernel dual (rbf) | … | … | … |
| ours: kernel primal (rbf) | … | … | … |
| sklearn SVC linear | … | … | … |
| sklearn SVC rbf | … | … | … |

![Hinge loss and accuracy per epoch](results/cifar10/frac_0.1/scratch/binary_training_curves.png)

* The **hinge loss** falls quickly in the first epochs and then flattens. The accuracy curves
  show when more epochs stop helping.
* The **dual** SVM converges in a few epochs, because every step moves one αᵢ to its exact best
  value. It solves the same problem as scikit-learn's RBF `SVC`, so its accuracy should end up
  very close (on a synthetic test dataset the two give exactly the same test accuracy).
* The **SGD** versions move in small noisy steps, so their curves are less smooth and depend on
  the learning rate.

![Objective per epoch](results/cifar10/frac_0.1/scratch/binary_objective.png)

The primal objective (λ‖w‖² + hinge) is **minimised** and goes down. The dual objective is
**maximised** and goes up until it reaches a plateau, which is the optimum.

**The dual SVM with every kernel, next to scikit-learn:**

![Dual SVM per kernel, ours vs sklearn](results/cifar10/frac_0.1/scratch/binary_kernels.png)

| kernel | ours: train / test | sklearn: train / test |
|---|---|---|
| linear | … / … | … / … |
| poly (d = 3) | … / … | … / … |
| rbf | … / … | … / … |
| sigmoid | … / … | … / … |

The linear kernel converges slowest in the dual (its kernel values are large and the problem is
badly conditioned), so after 30 epochs it can be slightly behind scikit-learn.

**All 10 classes (one-vs-rest)** (… training / 10,000 test images)

| model | train acc | test acc | training time (s) |
|---|---|---|---|
| ours: linear primal (SGD), OvR | … | … | … |
| ours: kernel dual (rbf), OvR | … | … | … |
| ours: kernel primal (rbf), OvR | … | … | … |
| sklearn SVC rbf (OvO) | … | … | … |
| sklearn OneVsRest(SVC rbf) | … | … | … |

![From scratch vs sklearn, 10 classes](results/cifar10/frac_0.1/scratch/multiclass_accuracy.png)

**→ Our result:** our dual kernel SVM reaches … % on the 10 classes, compared with … % for
scikit-learn's OvR SVM with the same kernel. It is slower (pure Python loop over the samples)
but gives a similar result, which shows that the implementation is correct.

---

## 8. SVM vs Nearest Neighbour vs Nearest Class Centroid

| | NCC | 1-NN / 3-NN | linear SVM | RBF SVM |
|---|---|---|---|---|
| training | mean per class (instant) | none (stores the data) | slow | slowest |
| prediction | K distances (instant) | distance to **all** training images (slow) | one dot product per class pair | kernel with every support vector |
| boundary | linear (Voronoi of the centroids) | very flexible, noisy | linear | flexible, smooth |
| CIFAR-10 test acc | … | … / … | … | … |
| Pokemon test acc | … | … / … | … | … |

* **NCC** is the weakest because one mean cannot describe a class of very different images
  (e.g. dogs of different colours, in different poses and backgrounds).
* **k-NN** uses all training images, so it can follow complex shapes. But in pixel space the
  Euclidean distance mostly measures colour and background, not the object. It also has to keep
  and search the whole training set at test time.
* The **SVM** learns which directions of the PCA space matter (large margin) and only keeps the
  support vectors. With the RBF kernel it is usually the most accurate of the three, and the
  price is a longer training time.

**→ Our result:** ranking on CIFAR-10: … ; on Pokemon: …

## 9. Comments on the code

* **Structure.** `data.py` loads and prepares the data, `scratch_svm.py` has our SVMs,
  `experiments.py` has one function per experiment, `plots.py` draws everything and
  `__main__.py` is the command line. Every experiment writes its tables (`results.md`, `.csv`)
  and plots into its own folder, so every number and figure in this report can be reproduced
  with one command.
* **No information leaks from the test set.** The scaler and the PCA are fitted on the training
  data only. In cross-validation they are part of a scikit-learn `Pipeline`, so they are fitted
  again inside every fold. The parameters are chosen with CV, not with the test set.
* **Fair comparison.** All classifiers of an experiment use exactly the same features, the same
  training subset and the same test set.
* **Subsampling is stratified**, so 1/100 of the data still has every class in the right
  proportion (at least one image per class).
* **Reproducibility.** A fixed seed (42) is used for every random step.
* **Tests.** `uv run pytest` checks the from-scratch SVMs against scikit-learn, checks the data
  loaders on fake data, and runs every experiment end-to-end on a tiny synthetic dataset.
* **Limitations.** We use raw pixels. Better hand-made features (e.g. HOG) or CNN features would
  give much higher accuracy, but the goal here was to study the classifiers. The from-scratch
  kernel SVMs keep the full n × n kernel matrix in memory, so they are limited to about 5,000
  training images, and their Python loop is slower than libsvm's C++ code.

## 10. Conclusions

*(Check each point against your numbers and adjust it if a result came out differently.)*

* PCA reduces the dimension a lot (CIFAR-10: 3,072 → …) while keeping 90 % of the variance, and
  makes all classifiers much faster.
* Non-linear kernels (especially RBF) are expected to beat the linear SVM, because image
  classes are not linearly separable in pixel space. → In our runs: …
* C and γ control the balance between underfitting and overfitting. They should be chosen with
  cross-validation, and the CV accuracy (…) was compared with the test accuracy (…).
* Accuracy ranking: … > … > … . NCC and k-NN need almost no training time, and with very
  little data (1/100) the gap between them and the SVM becomes smaller.
* One-vs-one is a good default for kernel SVMs with many classes: many small problems are
  usually faster to train than a few large ones. → In our runs: …
* Our from-scratch dual SVM reached … % against … % for scikit-learn, and the loss per epoch
  shows how the training converges.
