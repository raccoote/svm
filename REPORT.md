# Support Vector Machines for image classification

*Computational Intelligence – Statistical Learning, assignment report*

Every number in this report comes from a `results.md` / `.csv` file under `results/`, and every
figure is a `.png` file created by the code (see the [README](README.md) for the commands).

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
  wrong classifications;
* finally, choose the best configuration with cross-validation and train it **once on the whole
  training set** of each dataset (for the 50,000 CIFAR-10 images on the **GPU**);
* repeat the kernel and parameter experiments (on the GPU) and our from-scratch SVMs (on the
  CPU) on the **whole CIFAR-10 training set**, to see which conclusions change with 10 × more
  data. Results computed on the GPU are marked **[GPU]**. Everything else ran on the CPU
  (Section 6).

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
| training images | 50,000 | 1,826 |
| test images | 10,000 | 783 |
| training images per class | 5,000 | 34 – 46 (mean 36.5) |

The Kaggle folders contain 6,820 readable images in 150 classes (17 files could not be read).
The 50 largest classes keep **2,609 images** (48 to 66 per class), which the 70/30 split turns
into 1,826 training and 783 test images. So a Pokemon class has about **140 times fewer**
training images than a CIFAR-10 class.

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
| PCA components for 90 % variance | 100 (5,000 images); 73 (500); 103 (all 50,000) | 241 (all 1,826 images) |

![PCA cumulative explained variance, CIFAR-10](results/cifar10/frac_0.1/kernels/pca_variance.png)

**→ Our result:** a very small fraction of the original dimensions keeps 90 % of the
information: 100 of 3,072 for CIFAR-10 (3.3 %) and 241 of 12,288 for Pokemon (2.0 %). The number
hardly changes from 5,000 to 50,000 CIFAR-10 images (100 → 103), so 5,000 images are already
enough to estimate the main directions. With 500 images only 73 components are found.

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
* SVM implementation: scikit-learn `SVC` (libsvm) on the CPU. Defaults: C = 1, γ = "scale",
  polynomial c₀ = 1. For some runs on the whole CIFAR-10 training set we used **RAPIDS cuML**
  on an NVIDIA GPU (`--device gpu`). Its `SVC` uses the same kind of SMO solver as libsvm, with
  the same defaults, and trains one-vs-one. The linear SVM on the GPU uses cuML's `LinearSVC`
  (see † in 7.1).
* CIFAR-10 main experiments: **1/10 of the training set** (5,000 images, stratified, so 500 per
  class) and the **full test set** (10,000 images). Running every experiment on all 50,000
  images on the CPU would take very long (the linear SVM alone needed 450 s for 5,000 images,
  and its time grows much faster than linearly). Section 7.5 shows the effect of the training
  set size. The most informative experiments were repeated on **all 50,000 images**: kernels
  (7.1) and training parameters (7.2) on the GPU, our from-scratch SVMs (7.7) on the CPU, and
  the final model (7.8).
* Pokemon: the whole training set (1,826 images), full test set (783 images). Every Pokemon
  experiment already uses its whole training set, so nothing had to be repeated for Pokemon.
* Final models (Section 7.8): the configuration is chosen with 5-fold CV and trained **once on
  the whole training set** (CIFAR-10: all 50,000 images).
* **CPU or GPU.** **All results of the original runs were computed on the CPU only.** This
  covers every 1/100 and 1/10 CIFAR-10 result and every Pokemon result in Sections 7.1 – 7.7.
  The runs added later are marked **[GPU]** or **[CPU]** in the tables. Their `results.csv`
  files also have a `device` column for every row, and the folders of the GPU runs end in
  `_gpu`:

  | folder | section | device |
  |---|---|---|
  | `results/cifar10/frac_1/kernels_gpu/` | 7.1, all 50,000 images | SVMs: GPU; 1-NN, 3-NN, NCC: CPU |
  | `results/cifar10/frac_0.1/kernels_gpu/` | 7.1, GPU check on the same 5,000 images | SVMs: GPU; 1-NN, 3-NN, NCC: CPU |
  | `results/cifar10/frac_1/hyperparams_gpu/` | 7.2, all 50,000 images | GPU |
  | `results/cifar10/frac_1/scratch/` | 7.7, all 10,000 airplane / dog images; 10,000 images for 10 classes | CPU |
  | `results/cifar10/frac_1/final/` | 7.8 | CV selection: CPU; final SVM: GPU; 1-NN, 3-NN, NCC: CPU |
  | `results/pokemon/frac_1/final/` | 7.8 | CPU |
  | all other folders | original runs | CPU |

* Training time = wall-clock time of `fit` (in seconds). Original runs: *CPU …, RAM …* (the
  machine that produced `results/`). Runs added later: AMD Ryzen 7 7700 (8 cores / 16
  threads), 32 GB RAM, NVIDIA GeForce RTX 5060 Ti (16 GB). Times from the two machines should
  not be compared directly.
* Software: Python 3.12, scikit-learn 1.9 (libsvm), RAPIDS cuML 26.10 for the GPU runs.
* Random seed 42 everywhere (subsampling, splits, cross-validation, SGD).

---

## 7. Results

### 7.1 Kernels, and comparison with k-NN and NCC (`kernels`)

All SVMs use the defaults (C = 1, γ = "scale"). **CIFAR-10** (5,000 training / 10,000 test
images, 100 PCA components)

| model | train acc | test acc | training time (s) | prediction time (s) | support vectors |
|---|---|---|---|---|---|
| SVM linear | 0.475 | 0.356 | 450.3 | 1.76 | 4,532 |
| SVM poly (degree 2) | 0.668 | 0.434 | 1.27 | 1.88 | 4,600 |
| SVM poly (degree 3) | 0.885 | 0.435 | 1.47 | 1.95 | 4,636 |
| SVM rbf | 0.678 | **0.442** | 1.50 | 3.31 | 4,806 |
| SVM sigmoid | 0.268 | 0.252 | 1.44 | 2.96 | 4,634 |
| 1-NN | 1.000 | 0.293 | 0.0015 | 0.106 | – |
| 3-NN | 0.534 | 0.286 | 0.0014 | 0.070 | – |
| NCC | 0.273 | 0.280 | 0.0065 | 0.0034 | – |

![Train / test accuracy, CIFAR-10](results/cifar10/frac_0.1/kernels/accuracy.png)
![Training and prediction time, CIFAR-10](results/cifar10/frac_0.1/kernels/time.png)

**CIFAR-10, whole training set [GPU]** (50,000 training / 10,000 test images, 103 PCA
components). The SVMs were trained with cuML on the GPU, and 1-NN, 3-NN and NCC on the CPU
(`results/cifar10/frac_1/kernels_gpu/`).

| model | device | train acc | test acc | training time (s) | prediction time (s) | support vectors |
|---|---|---|---|---|---|---|
| SVM linear † | GPU | 0.420 | 0.408 | 2.51 | 0.062 | – |
| SVM poly (degree 2) | GPU | 0.607 | 0.526 | 4.44 | 2.10 | 41,975 |
| SVM poly (degree 3) | GPU | 0.783 | **0.553** | 8.77 | 2.01 | 41,457 |
| SVM rbf | GPU | 0.660 | 0.541 | 2.21 | 0.72 | 43,738 |
| SVM sigmoid | GPU | 0.233 | 0.237 | 1.23 | 0.30 | 45,274 |
| 1-NN | CPU | 1.000 | 0.386 | 0.007 | 0.33 | – |
| 3-NN | CPU | 0.621 | 0.366 | 0.006 | 0.29 | – |
| NCC | CPU | 0.271 | 0.281 | 0.044 | 0.002 | – |

† cuML's `SVC` with a linear kernel ran for more than 9 minutes on the 50,000 images without
finishing (we tried twice). This is the same slow dual convergence that libsvm shows (450 s for
5,000 images). On the GPU the linear SVM is therefore solved in the primal with cuML's
`LinearSVC`. It minimises the same function (hinge loss + ‖w‖², bias not penalised) and is
trained one-vs-one like `SVC`. It does not store support vectors.

![Train / test accuracy, CIFAR-10, whole training set (GPU)](results/cifar10/frac_1/kernels_gpu/accuracy.png)

**GPU check on the same 5,000 images.** To make sure that the GPU numbers can be compared with
the CPU numbers, we also ran the experiment on the 1/10 subset on the GPU
(`results/cifar10/frac_0.1/kernels_gpu/`):

| kernel (5,000 images) | test acc, CPU (libsvm) | test acc, GPU (cuML) | support vectors, CPU | support vectors, GPU |
|---|---|---|---|---|
| linear | 0.356 | 0.359 † | 4,532 | – |
| poly (degree 2) | 0.434 | 0.436 | 4,600 | 4,600 |
| poly (degree 3) | 0.435 | 0.435 | 4,636 | 4,638 |
| rbf | 0.442 | 0.442 | 4,806 | 4,806 |
| sigmoid | 0.252 | 0.256 | 4,634 | 4,735 |

The GPU reproduces the CPU results within 0.25 points for the linear, polynomial and RBF
kernels. The RBF and degree-2 SVMs have exactly the same number of support vectors. The sigmoid
kernel differs most (0.4 points, and 100 more support vectors). Its dual problem is not convex
(see 7.7), so two solvers can stop at different solutions. 1-NN, 3-NN and NCC run on the CPU in
both cases and give identical numbers.

One detail mattered here. cuML's one-vs-one computes γ = "scale" again for every pair of
classes, from the images of that pair only. This is the same thing that scikit-learn's
`OneVsOneClassifier` does (Section 7.6). libsvm computes γ once from the whole training set.
In a first GPU run this made small differences, e.g. 56.7 % instead of 56.4 % for the RBF SVM
with C = 10 on the whole set. All GPU runs reported here therefore pass the value of "scale"
computed on the whole training set, as libsvm does.

**Pokemon** (50 classes, 1,826 training / 783 test images, 241 PCA components)

| model | train acc | test acc | training time (s) | prediction time (s) | support vectors |
|---|---|---|---|---|---|
| SVM linear | 1.000 | 0.526 | 0.32 | 0.13 | 1,763 |
| SVM poly (degree 2) | 0.949 | **0.539** | 0.33 | 0.15 | 1,784 |
| SVM poly (degree 3) | 0.998 | **0.539** | 0.36 | 0.14 | 1,778 |
| SVM rbf | 0.870 | 0.462 | 0.42 | 0.29 | 1,815 |
| SVM sigmoid | 0.450 | 0.349 | 0.37 | 0.19 | 1,815 |
| 1-NN | 1.000 | 0.361 | 0.0012 | 0.031 | – |
| 3-NN | 0.614 | 0.296 | 0.0013 | 0.011 | – |
| NCC | 0.273 | 0.221 | 0.0051 | 0.0014 | – |

![Train / test accuracy, Pokemon](results/pokemon/frac_1/kernels/accuracy.png)

**Discussion.**

* The **linear** kernel can only draw straight boundaries in the PCA space. Raw pixels of cats,
  dogs and deer are not linearly separable, so on CIFAR-10 it is far behind the non-linear
  kernels (35.6 % against 44.2 %, with only 47.5 % training accuracy). On Pokemon the picture
  is different: 1,826 images in 241 dimensions with 50 classes are already **linearly
  separable** (training accuracy 100 %), so the linear SVM is strong there (52.6 %).
* The linear SVM was also by far the **slowest** to train on CIFAR-10 (450 s against 1.5 s for
  RBF). libsvm's solver converges very slowly with a linear kernel when the classes overlap
  heavily. A dedicated linear solver (`LinearSVC`, liblinear) would be much faster.
* The **RBF** kernel compares images by their distance, like a "smooth" nearest neighbour. It is
  the best kernel on CIFAR-10. On Pokemon it is only fourth with the default C = 1. Each of the
  1,225 one-vs-one problems has only ~73 images, so C = 1 is too much regularisation (training
  accuracy only 87 %). With C = 10 the RBF SVM becomes the best model on Pokemon too (55.0 %,
  Sections 7.2 and 7.8).
* The **polynomial** kernel is in between. Degree 2 and 3 give the same test accuracy, but
  degree 3 fits the training set much more (88.5 % against 66.8 % on CIFAR-10), which is
  overfitting.
* The **sigmoid** kernel is not a valid (positive semi-definite) kernel for all parameters, and
  it is the worst model on CIFAR-10, even below NCC (25.2 %).
* The difference between train and test accuracy shows **overfitting**. It is largest on
  Pokemon, where almost every SVM reaches ~100 % training accuracy with ~37 images per class.
* The **number of support vectors** is 91 – 99 % of the training set for every kernel. The
  classes overlap a lot in pixel space. This also explains why SVM prediction is slower than
  NCC: every test image has to be compared with almost every training image.
* **With all 50,000 CIFAR-10 images [GPU]** every SVM except the sigmoid one gains 5 – 12
  points over the 1/10 run (linear +5.2, polynomial degree 2 +9.2, degree 3 +11.8, RBF +9.9).
  The **ranking changes**: the degree-3 polynomial is now the best kernel (55.3 %), ahead of RBF
  (54.1 %) and degree 2 (52.6 %). With 5,000 images degree 3 overfitted (88.5 % training
  accuracy) and was no better than degree 2. With 50,000 images its training accuracy falls to
  78.3 %, and its extra flexibility pays off. The same happened on the binary airplane / dog
  problem with all 10,000 images (7.7). A choice made on a small subset does not always carry
  over to the whole dataset.
* The **linear** SVM profits least (+5.2 points). With 50,000 images its training and test
  accuracy are almost equal (42.0 % / 40.8 %): it no longer overfits, and the straight boundary
  itself is now the limit. The gap to the best kernel grows from 8.5 to 14.5 points. The
  **sigmoid** SVM gets even worse (23.7 %) and stays below NCC.
* With 50,000 images 83 – 91 % of the training images are support vectors (91 – 96 % with
  5,000): more data lets the SVM leave more images outside the margin, but the classes still
  overlap heavily. On the GPU each non-linear SVM trained in 1.2 – 8.8 s.

**→ Our result:** with the default parameters the best kernel was **RBF** with **44.2 %** test
accuracy on CIFAR-10 (polynomial: 43.5 %), and the **polynomial** kernel (degree 2 or 3) with
**53.9 %** on Pokemon. After tuning C, RBF is the best kernel on both datasets (Sections 7.2
and 7.8). On the **whole CIFAR-10 training set (GPU)** the degree-3 polynomial with default
parameters was the best kernel (**55.3 %**), ahead of RBF (54.1 %), the linear SVM (40.8 %)
and 1-NN (38.6 %). With C = 10, RBF is again the best (56.4 %, Section 7.2).

#### Examples of correct and wrong classification

The first row shows correctly classified test images (green) and the second row wrong ones (red).
T = true class, P = predicted class.

![Examples, CIFAR-10](results/cifar10/frac_0.1/kernels/examples.png)
![Examples, Pokemon](results/pokemon/frac_1/kernels/examples.png)

![Confusion matrix of the best SVM, CIFAR-10](results/cifar10/frac_0.1/kernels/confusion_best_svm.png)

**→ Our result:** the most common confusions of the RBF SVM (row = true class) are **cat ↔ dog**
(18 % of the cats are called dog, 19 % of the dogs cat), **automobile ↔ truck** (18 % / 17 %),
**airplane → ship** (18 %) and **bird ↔ deer** (17 % / 16 %). Deer are also often called frog
(15 %). These classes have similar colours and shapes, and raw pixels do not capture the details
that separate them. Many mistakes depend on the background colour: blue sky or sea for airplane
and ship, green or brown nature for bird, deer and frog. The animal classes (bird, cat, deer,
dog) are the hardest (28 – 36 % correct). Ship (64 %), frog (55 %) and the vehicles (51 – 53 %)
are the easiest. In the CIFAR-10 example figure, a bird against a blue sky is called airplane.
For Pokemon, images with a similar dominant colour are often confused. In the example figure,
the two orange Pokemon Charmander and Vulpix are mistaken for each other in both directions.

### 7.2 Training parameters (`hyperparams`)

We change one parameter at a time and keep the others at their defaults.

![Accuracy vs C](results/cifar10/frac_0.1/hyperparams/accuracy_vs_C.png)
![Support vectors vs C](results/cifar10/frac_0.1/hyperparams/support_vectors_vs_C.png)

* **C**: with a small C the margin is wide and many points are allowed inside it. Train and test
  accuracy are both low (underfitting) and almost every point is a support vector. For the RBF
  SVM on CIFAR-10, C = 0.01 gives 32.8 % / 31.9 % with all 5,000 images as support vectors. As C
  grows, the training accuracy goes up (RBF: 39.7 → 67.8 → 97.8 → 100 %). The test accuracy
  first rises, peaks at C = 1 (44.2 %) and then drops slowly (43.8 % at C = 10, 42.7 % at
  C = 100): overfitting. The number of support vectors falls only a little (5,000 → ~4,810).
  Even a model with 100 % training accuracy keeps almost every image as a support vector,
  because the classes overlap so much.
* For the **linear** kernel the test accuracy is best with the *strongest* regularisation
  (C = 0.001: 37.4 %). For C ≥ 0.01 it stays at 35.6 – 36.0 %, so a wider margin generalises
  slightly better here. On Pokemon too, C = 0.001 is the best linear model (54.2 % against
  52.6 %).

![Accuracy vs gamma (RBF)](results/cifar10/frac_0.1/hyperparams/accuracy_vs_gamma.png)

* **γ (RBF)**: γ controls how far the influence of one training image reaches. A very small γ
  makes the RBF kernel almost linear (γ = 3.6·10⁻⁶: 40.0 % train / 36.8 % test, close to the
  linear SVM). A very large γ makes every image "see" only itself. At γ = 0.036 the training
  accuracy is 100 % but the test accuracy collapses to **10.9 %**, which is chance level for 10
  classes: the model memorises the training set. The best value is the default γ = "scale"
  = 3.6·10⁻⁴ (43.8 % with C = 10). On Pokemon the pattern is the same: 55.0 % at
  γ = "scale" = 9·10⁻⁵ and 3.5 % (chance level is 2 %) at 100 × "scale".

![Accuracy vs polynomial degree](results/cifar10/frac_0.1/hyperparams/accuracy_vs_degree.png)

* **degree (polynomial)**: degree 1 is the linear kernel. Higher degrees fit the training set
  better (CIFAR-10 training accuracy 42.9 → 66.8 → 88.5 → 96.3 → 98.8 % for degree 1 to 5). After
  degree 3 the test accuracy stops improving and drops (43.4, 43.5, 42.6, 41.9 % for degree 2
  to 5). On Pokemon degree 2 and 3 are best (53.9 %).

| parameter | CIFAR-10 1/10: best value | test acc | CIFAR-10 all 50,000 [GPU]: best value | test acc | Pokemon best value | test acc |
|---|---|---|---|---|---|---|
| C (linear) | 0.001 | 0.374 | any (0.001 – 10) | 0.407 – 0.408 | 0.001 | 0.542 |
| C (RBF) | 1 | 0.442 | 10 | 0.564 | 10 (and 100) | 0.550 |
| γ (RBF, C = 10) | 3.6·10⁻⁴ (= "scale") | 0.438 | 3.6·10⁻⁴ (= "scale") | 0.564 | 9·10⁻⁵ (= "scale") | 0.550 |
| degree (poly) | 3 (2: 0.434) | 0.435 | 4 (3: 0.553) | 0.555 | 2 and 3 | 0.539 |

The full-CIFAR-10 column is discussed at the end of this section.

These "best values" are read from the test set and only describe the trends. Section 7.3
chooses the parameters properly, with cross-validation.

![Training time vs C](results/cifar10/frac_0.1/hyperparams/fit_time_vs_C.png)

The training time also depends on C, because with a large C the solver needs more iterations.
The effect is dramatic for the **linear** kernel on CIFAR-10: 1.1 s at C = 0.001, 41 s at
C = 0.1, 449 s at C = 1 and **4,093 s** (68 minutes) at C = 10, for the same accuracy. The RBF
SVM needs 1.3 – 2.0 s for every C. On Pokemon, where the data are separable, all models train
in under 0.5 s.

#### The same sweeps on the whole CIFAR-10 training set [GPU]

`results/cifar10/frac_1/hyperparams_gpu/`: 50,000 training images, 103 PCA components,
γ = "scale" = 3.6·10⁻⁴. All SVMs were trained with cuML on the GPU. The 5,000-image columns are
the original CPU results from above. Each cell is the **test accuracy (training accuracy)**.

| C | linear, 5,000 | linear, 50,000 [GPU] | RBF, 5,000 | RBF, 50,000 [GPU] |
|---|---|---|---|---|
| 0.001 | **0.374** (0.448) | 0.407 (0.419) | – | – |
| 0.01 | 0.359 (0.470) | 0.408 (0.420) | 0.319 (0.328) | 0.366 (0.361) |
| 0.1 | 0.358 (0.473) | 0.407 (0.419) | 0.362 (0.397) | 0.463 (0.479) |
| 1 | 0.356 (0.475) | 0.408 (0.420) | **0.442** (0.678) | 0.541 (0.660) |
| 10 | 0.356 (0.476) | 0.408 (0.420) | 0.438 (0.978) | **0.564** (0.929) |
| 100 | – | – | 0.427 (1.000) | 0.547 (0.998) |

| γ (RBF, C = 10) | 5,000 | 50,000 [GPU] |
|---|---|---|
| 0.01 × "scale" | 0.368 (0.400) | 0.423 (0.425) |
| 0.1 × "scale" | 0.420 (0.528) | 0.498 (0.535) |
| "scale" | **0.438** (0.978) | **0.564** (0.929) |
| 10 × "scale" | 0.304 (1.000) | 0.406 (1.000) |
| 100 × "scale" | 0.109 (1.000) | 0.125 (1.000) |

| degree (poly, C = 1) | 5,000 | 50,000 [GPU] |
|---|---|---|
| 1 | 0.376 (0.429) | 0.410 (0.418) |
| 2 | 0.434 (0.668) | 0.526 (0.606) |
| 3 | **0.435** (0.885) | 0.553 (0.783) |
| 4 | 0.426 (0.963) | **0.555** (0.911) |
| 5 | 0.419 (0.988) | 0.538 (0.964) |

![Accuracy vs C, whole training set (GPU)](results/cifar10/frac_1/hyperparams_gpu/accuracy_vs_C.png)
![Accuracy vs polynomial degree, whole training set (GPU)](results/cifar10/frac_1/hyperparams_gpu/accuracy_vs_degree.png)

* **The best C grows with the training set.** For RBF the optimum moves from C = 1 (5,000
  images) to **C = 10** (50,000 images), which gives **56.4 %**, the best test accuracy in this
  report. With C = 10 the training accuracy is 92.9 % instead of 97.8 %. With 10 × more images
  the same C overfits less, so a weaker regularisation pays off. C = 100 is too weak again
  (54.7 %).
* **The linear SVM no longer depends on C** (40.7 – 40.8 % for every C from 0.001 to 10). Each
  one-vs-one problem now has 10,000 images in 103 dimensions, so the data term dominates. The
  strong regularisation that helped with 5,000 images (C = 0.001) is not needed any more. With
  cuML's primal solver every C trained in about 2 s. libsvm's dual solver needed 1 s to 4,093 s
  for 10 × fewer images.
* **γ**: the default "scale" is still the best value, and the curve has the same shape. Too
  large a γ still memorises the training set (100 × "scale": 100 % train, 12.5 % test).
* **degree**: the best degree moves from 3 to **4** (55.5 %), and even degree 5 (53.8 %) now
  beats degree 2 (52.6 %). Like a larger C, a more complex model pays off when there is more
  data.
* GPU training times: RBF 1.8 – 11 s (longer for larger C, as on the CPU), polynomial
  3.8 – 11.8 s (longer for higher degrees).

**→ Our result:** on the whole CIFAR-10 training set the best values were **C = 10** (RBF),
γ = **"scale"** and **degree 4**, larger than on 1/10 of the data (C = 1, degree 3). Parameters
tuned on a small subset were too cautious for the whole set (see 7.8). The best single model
was the RBF SVM with C = 10, one-vs-one: **56.4 %**. This value was read from the test set, so
it describes the trend and is not a properly selected result.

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
between: a larger C can be balanced by a smaller γ. On CIFAR-10, γ = 10⁻² is useless for every
C: the training accuracy is 100 % and the CV accuracy is 11 – 17 %, close to chance. On Pokemon
the same happens already at γ = 10⁻³. There, C = 0.1 underfits completely (CV accuracy 3 – 4 %,
chance is 2 %), because the 1,225 one-vs-one problems have only ~58 images each in a CV fold.

![Grid search, Pokemon](results/pokemon/frac_1/cv/heatmap_cv.png)

| dataset | best C | best γ | CV accuracy | test accuracy | search time (s) |
|---|---|---|---|---|---|
| CIFAR-10 (5,000 images) | 10 | 10⁻³ | 0.421 | 0.436 | 108 |
| Pokemon (1,826 images) | 10 | 10⁻⁴ | 0.503 | 0.548 | 47 |

The CIFAR-10 optimum is very flat. C = 1 and C = 100 with γ = 10⁻³ reach 0.4206 and 0.4200,
against 0.4208 for the winner. This is far less than the fold-to-fold standard deviation
(≈ 0.02), so these three settings are equally good. Their test accuracy (0.436) is also within
noise of the default model (C = 1, γ = "scale": 0.442). With 10,000 test images, the standard
error of a test accuracy is about 0.5 %.

**Different k.** With the best parameters we repeat the cross-validation with k = 3, 5 and 10:

![k-fold CV accuracy](results/cifar10/frac_0.1/cv/kfold.png)

| dataset | k | mean CV acc | std | sum of fit times (s) | test acc |
|---|---|---|---|---|---|
| CIFAR-10 | 3 | 0.415 | 0.006 | 43 | 0.436 |
| CIFAR-10 | 5 | 0.421 | 0.019 | 108 | 0.436 |
| CIFAR-10 | 10 | 0.429 | 0.023 | 260 | 0.436 |
| Pokemon | 3 | 0.474 | 0.012 | 12 | 0.548 |
| Pokemon | 5 | 0.503 | 0.014 | 32 | 0.548 |
| Pokemon | 10 | 0.521 | 0.034 | 84 | 0.548 |

A larger k trains each model on more data (k−1 of k parts), so the estimate is slightly higher
and closer to the real test accuracy. It is also k times more expensive. The standard deviation
shows how much the result depends on the split. k = 5 is a good compromise. Our numbers follow
this exactly: the CV accuracy rises with k on both datasets, and so do the cost and the spread
between folds (each fold is smaller).

**→ Our result:** the CV accuracy is a little *below* the test accuracy (CIFAR-10: 0.421 against
0.436; Pokemon: 0.503 against 0.548). This is expected, because every CV model sees only 4/5 of
the training images. The gap is larger for Pokemon, where losing one fifth of ~37 images per
class hurts more, and it shrinks as k grows. Cross-validation ranks the parameter settings
correctly and is a reliable way to choose them without touching the test set. As an absolute
number it is slightly pessimistic.

### 7.4 Normalisation (`normalization`)

Before PCA we try four options: no scaling, min-max to [0, 1] per pixel, standardisation
(mean 0, variance 1 per pixel), and L2 normalisation (every image vector gets length 1).

![Test accuracy per normalisation](results/cifar10/frac_0.1/normalization/accuracy_per_scaler.png)

Test accuracy, **CIFAR-10** (5,000 training images):

| scaler | PCA components | SVM linear | SVM rbf | 1-NN | NCC |
|---|---|---|---|---|---|
| none | 97 | 0.357 | 0.442 | 0.289 | 0.277 |
| minmax | 97 | 0.357 | 0.442 | 0.289 | 0.277 |
| standard | 100 | 0.356 | 0.442 | 0.293 | 0.280 |
| l2 | 143 | **0.362** | 0.442 | **0.305** | **0.304** |

Test accuracy, **Pokemon**:

| scaler | PCA components | SVM linear | SVM rbf | 1-NN | NCC |
|---|---|---|---|---|---|
| none | 216 | 0.503 | 0.422 | 0.333 | 0.179 |
| minmax | 216 | 0.503 | 0.422 | 0.333 | 0.179 |
| standard | 241 | **0.526** | **0.462** | **0.361** | 0.221 |
| l2 | 310 | 0.180 | 0.397 | 0.355 | **0.245** |

* All pixels are already in [0, 1], so `none` and `minmax` should give almost the same result.
  They give **exactly** the same result: in practically every pixel position some image is 0
  and some is 255, so min-max scaling changes nothing.
* `standard` gives every pixel the same importance. PCA then needs more components to reach
  90 %, because the variance is spread more evenly (100 instead of 97 for CIFAR-10, 241
  instead of 216 for Pokemon).
* `l2` removes the overall **brightness** of the image: a dark and a bright photo of the same
  object become similar. This helps the simple distance-based methods on CIFAR-10 (NCC +2.5
  points, 1-NN +1.2) and NCC on Pokemon (+2.4). It needs many more PCA components (143 / 310).
* `l2` **breaks the linear SVM on Pokemon** (18.0 %, training accuracy only 25.6 %). After L2
  normalisation every image vector has length 1, so the features become very small, and with
  C = 1 a linear SVM cannot make ‖w‖ large enough: it underfits. The RBF kernel is protected
  by γ = "scale", which adapts to the variance of the data. This shows that **C depends on the
  scale of the features** and has to be re-tuned when the scaling changes.

**→ Our result:** for the RBF SVM on CIFAR-10 the normalisation does not matter (all four give
44.2 %). On Pokemon, **standardisation** is clearly best for both SVMs and for 1-NN. **L2
normalisation** is best for NCC on both datasets and for 1-NN on CIFAR-10. We keep
standardisation as the default everywhere.

### 7.5 Training set size: 1/100, 1/10 and all of the data (`subsets`)

| training images | SVM linear | SVM rbf | 1-NN | NCC |
|---|---|---|---|---|
| CIFAR-10, 1/100 (500) | 0.276 | 0.340 | 0.233 | 0.268 |
| CIFAR-10, 1/10 (5,000) | 0.356 | 0.442 | 0.293 | 0.280 |
| CIFAR-10, all (50,000) **[GPU]** | 0.408 † | 0.541 ‡ | 0.386 | 0.281 |
| Pokemon, 1/100 (50, one per class) | 0.082 | 0.082 | 0.082 | 0.082 |
| Pokemon, 1/10 (189) | 0.213 | 0.141 | 0.161 | 0.147 |
| Pokemon, all (1,826) | 0.526 | 0.462 | 0.361 | 0.221 |

(test accuracy, always on the full test set; default parameters C = 1, γ = "scale")

The full-CIFAR-10 row comes from the GPU run of Section 7.1 (`results/cifar10/frac_1/kernels_gpu/`):
the SVMs were trained on the GPU, and 1-NN and NCC on the CPU. All other rows are original CPU
runs.

† cuML `LinearSVC` (primal solver, same problem, one-vs-one; see 7.1). libsvm's dual solver
would need hours: it already needed 450 s for 5,000 images, and its time grew × 4,200 from 500
to 5,000 images.

‡ The same model as in the other rows (RBF, C = 1, one-vs-one), trained with cuML. The tuned
one-vs-rest model of Section 7.8 reaches 0.549.

![Accuracy vs training set size, CIFAR-10](results/cifar10/subsets/accuracy_vs_size.png)
![Training time vs training set size, CIFAR-10](results/cifar10/subsets/time_vs_size.png)

* More data always helps the test accuracy, and the gap between train and test becomes smaller.
  For the CIFAR-10 RBF SVM, the training accuracy *falls* from 78.4 % (500 images) to 67.8 %
  (5,000) while the test accuracy rises from 34.0 % to 44.2 %. The gap shrinks from 44 to 24
  points. The linear SVM goes from 100 % / 27.6 % (it memorises 500 images in 73 dimensions) to
  47.5 % / 35.6 %. With **all 50,000 images [GPU]** the trend continues. RBF reaches 66.0 % /
  54.1 % (gap 12 points), and the linear SVM 42.0 % / 40.8 % (gap 1.2 points, against 11.9 with
  5,000 images).
* For the RBF SVM, **every 10 × more data added about 10 points**: 34.0 % → 44.2 % → 54.1 %.
  The linear SVM gains less and less (27.6 % → 35.6 % → 40.8 %), because the limit of a linear
  boundary is close. 1-NN keeps improving (23.3 % → 29.3 % → 38.6 %), while NCC is flat after
  1/100 (26.8 % → 28.0 % → 28.1 %).
* With very little data the simple methods catch up with the SVM, because there is not enough
  data to learn a complex boundary. On CIFAR-10 1/100, NCC (26.8 %) is as good as the linear SVM
  (27.6 %), although the RBF SVM is still clearly better (34.0 %).
* With **one image per class** (Pokemon 1/100) all four methods give exactly the same result
  (8.2 %), and this is not a coincidence. With one point per class, NCC and 1-NN are the same
  rule. Each one-vs-one SVM then has two points, and its maximum-margin boundary is the
  perpendicular bisector between them, i.e. "nearer to which image". This holds for the RBF
  kernel too, since it decreases with distance. So both SVMs also become nearest-centroid
  classifiers.
* With 3 – 5 images per class (Pokemon 1/10) the RBF SVM with C = 1 is the *worst* model
  (14.1 %). Each one-vs-one problem has only ~8 images, and C = 1 regularises far too much. The
  linear SVM is the best (21.3 %).
* The **training time** of a kernel SVM grows roughly between quadratically and cubically with
  the number of samples, while NCC stays almost free. The RBF SVM went from 0.020 s to 1.36 s
  for 10 × more data (× 70, about n^1.8). The linear SVM went from 0.10 s to 428 s (× 4,200),
  because its solver converges so slowly on overlapping data. NCC went from 0.001 s to 0.006 s.
  This is why we ran the main CIFAR-10 experiments on 1/10 of the data, and why the whole
  training set was trained on the GPU (Sections 7.1, 7.2, 7.8). The GPU times of the full row
  cannot be compared with these CPU times.

**→ Our result:** going from 1/100 to 1/10 of CIFAR-10 raised the RBF SVM accuracy from 34.0 %
to 44.2 %, while the training time grew from 0.02 s to 1.36 s (CPU). With the whole training set
the same default RBF SVM reaches **54.1 %** (GPU, 2.2 s), and the tuned RBF SVM of Section 7.8
reaches **54.9 %** (45.3 % for the same model on 1/10). 1-NN reaches 38.6 % (29.3 %), and NCC
stays at 28.1 % (28.0 %).

### 7.6 One-vs-one vs one-vs-rest (`multiclass`)

**CIFAR-10** (5,000 training images, C = 1, γ = "scale"):

| strategy | kernel | binary SVMs | train acc | test acc | training time (s) | prediction time (s) |
|---|---|---|---|---|---|---|
| SVC (built-in OvO) | linear | 45 | 0.475 | 0.356 | 428.8 | 1.57 |
| OneVsOneClassifier | linear | 45 | 0.470 | 0.358 | 120.7 * | 12.0 |
| OneVsRestClassifier | linear | 10 | 0.397 | 0.338 | 4,726.7 * | 3.67 |
| SVC (built-in OvO) | rbf | 45 | 0.678 | 0.442 | 1.55 | 3.13 |
| OneVsOneClassifier | rbf | 45 | 0.679 | 0.441 | 1.05 * | 32.6 |
| OneVsRestClassifier | rbf | 10 | 0.889 | **0.453** | 2.54 * | 10.1 |

**Pokemon** (1,826 training images):

| strategy | kernel | binary SVMs | train acc | test acc | training time (s) | prediction time (s) |
|---|---|---|---|---|---|---|
| SVC (built-in OvO) | linear | 1,225 | 1.000 | **0.526** | 0.37 | 0.13 |
| OneVsOneClassifier | linear | 1,225 | 1.000 | 0.517 | 0.74 * | 4.16 |
| OneVsRestClassifier | linear | 50 | 1.000 | 0.317 | 1.18 * | 0.53 |
| SVC (built-in OvO) | rbf | 1,225 | 0.870 | 0.462 | 0.42 | 0.28 |
| OneVsOneClassifier | rbf | 1,225 | 0.877 | 0.456 | 0.84 * | 17.3 |
| OneVsRestClassifier | rbf | 50 | 0.992 | **0.533** | 1.53 * | 1.83 |

\* The wrappers ran with `--n-jobs 4`, so 4 binary SVMs were trained in parallel. The built-in
`SVC` uses one core. Their wall-clock times are therefore not directly comparable: the wrappers
used up to 4 × more CPU time than shown.

**CIFAR-10, whole training set [GPU]** (50,000 images, RBF, γ = "scale"). We did not repeat
the whole `multiclass` experiment. The one-vs-one rows come from the GPU runs of 7.1 / 7.2, and
the one-vs-rest row is the final model of 7.8. All three were trained with cuML on the same
features.

| strategy (cuML `SVC`) | C | binary SVMs | train acc | test acc | training time (s) | prediction time (s) | support vectors |
|---|---|---|---|---|---|---|---|
| one-vs-one (7.1) | 1 | 45 | 0.660 | 0.541 | 2.21 | 0.72 | 43,738 (distinct) |
| one-vs-rest (7.8) | 1 | 10 | 0.773 | 0.549 | 3.86 | 0.21 | 127,295 (summed) |
| one-vs-one (7.2) | 10 | 45 | 0.929 | **0.564** | 6.55 | 0.65 | 43,691 (distinct) |

* With C = 1, one-vs-rest is still better than one-vs-one with all 50,000 images, but the
  difference shrinks from 1.1 to 0.8 points (54.9 % against 54.1 %). The "weaker
  regularisation" effect of OvR matters less when every OvO problem already has 10,000 images.
* Once C is raised to 10, one-vs-one is clearly the best (56.4 %). We did not train OvR with
  C = 10 on all images, so this compares a tuned OvO with the OvR model that CV chose on 1/10.
* On the GPU, one-vs-one is still faster to train (2.2 s against 3.9 s for C = 1). It is
  slower to predict (0.72 s against 0.21 s), unlike libsvm on the CPU. cuML runs its 45
  pairwise SVMs separately and does not share the kernel values between them the way libsvm's
  `SVC` does.

![OvO vs OvR time](results/cifar10/frac_0.1/multiclass/time.png)

* OvO trains **more** SVMs, but each one sees only two classes (1/5 of the data for CIFAR-10).
  Since the SVM cost grows faster than linearly with n, OvO is usually **faster to train**.
* OvR trains only K SVMs, but each one uses all the data and is **unbalanced** (1 class against
  K−1). Its decision values come from different SVMs and are not perfectly comparable.
* The built-in `SVC` and `OneVsOneClassifier` should give almost the same accuracy, because
  `SVC` already uses one-vs-one internally.

**→ Our result:**

* `SVC` and `OneVsOneClassifier` agree within 0.1 – 0.9 points. The small differences come from
  how ties in the voting are broken (the wrapper uses the decision values) and, for RBF, from
  γ = "scale" being computed from the images of each pair inside the wrapper. `SVC` is much
  faster at **prediction** (3.1 s against 32.6 s for RBF on CIFAR-10). It computes the kernel between a test image and each of its
  4,806 distinct support vectors once and shares it between all 45 pairs. The wrapper's 45
  separate SVMs store 28,014 support vectors in total and compute everything again.
* OvO is clearly **faster to train**. For RBF on CIFAR-10, OvR needed 2.5 s on 4 cores against
  1.5 s on one core for `SVC`, several times more CPU time. For the linear kernel OvR is a
  disaster: 4,727 s on 4 cores (up to ≈ 5 hours of CPU time), because each of its 10 problems
  has all 5,000 overlapping images and libsvm converges very slowly with a linear kernel.
* With the **RBF** kernel, OvR gave the **best test accuracy** on both datasets with C = 1
  (CIFAR-10 45.3 % against 44.2 %; Pokemon 53.3 % against 46.2 %), and a much higher training
  accuracy. Each OvR problem uses *all* training images, so the penalty C·Σξᵢ sums over 5 × more
  samples than in an OvO problem (CIFAR-10) and 25 × more (Pokemon). This acts like a weaker
  regularisation, which helps exactly where C = 1 underfits. Section 7.8 checks with
  cross-validation whether OvR is still better once C is tuned. On the CIFAR-10 subset it is:
  OvR with C = 1 beats every OvO setting. On Pokemon it is not: OvO with C = 10 is better. On
  the whole CIFAR-10 training set OvO with C = 10 is also better (see the GPU table above).
* With the **linear** kernel OvR is worse (CIFAR-10 33.8 %, Pokemon only 31.7 %). Each "one
  class against 49 others" problem is extremely unbalanced (~37 against ~1,790 images), and the
  decision values of the 50 separate SVMs are not comparable.

### 7.7 Our SVM from scratch (`scratch`)

Everything in this section ran on the **CPU** (numpy and scikit-learn). Each table has two
blocks: the original run on 1/10 of CIFAR-10, and a run with `--fraction 1` (all 50,000 images
available). The second run was added later, on another machine (AMD Ryzen 7 7700), so **training
times should only be compared inside a block**. With `--fraction 1` the binary problem uses
**all 10,000** airplane and dog training images. The 10-class problem uses 10,000 images (1/5
of the training set), because our kernel SVMs store the n × n kernel matrix: 800 MB for 10,000
images, but 20 GB for 50,000.

**Binary problem: airplane vs dog** (CIFAR-10, 2,000 test images, 30 epochs; 73 PCA components
for 1,000 training images, 82 for 10,000)

| model | 1,000 images: train / test | time (s) | all 10,000 images [CPU]: train / test | time (s) |
|---|---|---|---|---|
| ours: linear primal (SGD) | 0.857 / 0.826 | 0.17 | 0.841 / 0.838 | 1.00 |
| ours: kernel dual (rbf) | 0.925 / **0.862** | 0.32 | 0.936 / **0.902** | 5.65 |
| ours: kernel primal (rbf) | 0.845 / 0.842 | 0.36 | 0.853 / 0.856 | 8.65 |
| sklearn SVC linear | 0.856 / 0.825 | 6.49 | 0.847 / 0.844 | 84.3 |
| sklearn SVC rbf | 0.925 / **0.862** | 0.025 | 0.936 / **0.903** | 0.91 |

Our linear SGD SVM matches sklearn's linear SVC (82.6 % against 82.5 %) and trains 38 × faster,
because SGD does not have libsvm's slow convergence with a linear kernel. Our dual RBF SVM ends
at the same accuracy as sklearn (86.15 % against 86.20 %), with 518 support vectors against 517:
it finds practically the same solution. **With all 10,000 images the agreement still holds**:
90.25 % against 90.30 %, with 3,570 support vectors against 3,532. Ten times more data raised
the test accuracy of every model. The kernel SVMs gained most (RBF +4.1 points), the linear ones
least (+1.2 for our SGD, +1.9 for sklearn), because a straight boundary cannot use the extra
data as well. The train–test gap of the RBF SVM shrank from 6.3 to 3.4 points.

![Hinge loss and accuracy per epoch, 1,000 images](results/cifar10/frac_0.1/scratch/binary_training_curves.png)
![Hinge loss and accuracy per epoch, all 10,000 images](results/cifar10/frac_1/scratch/binary_training_curves.png)

* The **hinge loss** falls quickly in the first epochs and then flattens. The accuracy curves
  show when more epochs stop helping.
* The **dual** SVM converges in a few epochs (3 – 5 with 10,000 images), because every step
  moves one αᵢ to its exact best value. It solves the same problem as scikit-learn's RBF `SVC`,
  so its accuracy should end up very close (on a synthetic test dataset the two give exactly the
  same test accuracy).
* The **SGD** versions move in small noisy steps, so their curves are less smooth and depend on
  the learning rate. With 10,000 images the linear SGD is already at its final level after the
  first epoch (10,000 updates). The kernel primal SGD becomes **much noisier**: its hinge loss
  jumps up to 2.2 (at most 0.63 with 1,000 images), and its accuracy drops to 62 % at epoch 5.
  Its fixed learning rate (0.01) was set for small runs. Each step now adds a kernel row with
  10,000 entries, so the steps are too large.

![Objective per epoch](results/cifar10/frac_0.1/scratch/binary_objective.png)

The primal objective (λ‖w‖² + hinge) is **minimised** and goes down. The dual objective is
**maximised** and goes up until it reaches a plateau, which is the optimum.

**The dual SVM with every kernel, next to scikit-learn:**

![Dual SVM per kernel, ours vs sklearn](results/cifar10/frac_0.1/scratch/binary_kernels.png)

| kernel | 1,000 images: ours (train / test) | 1,000: sklearn | all 10,000 [CPU]: ours | 10,000: sklearn |
|---|---|---|---|---|
| linear | 0.773 / 0.754 | 0.856 / 0.825 | 0.762 / 0.763 | 0.847 / 0.844 |
| poly (d = 3) | 0.981 / 0.867 | 0.979 / 0.868 | 0.963 / **0.914** | 0.964 / 0.912 |
| rbf | 0.925 / 0.862 | 0.925 / 0.862 | 0.936 / 0.902 | 0.936 / 0.903 |
| sigmoid | 0.697 / 0.701 | 0.610 / 0.598 | 0.594 / 0.574 | 0.594 / 0.574 |

The linear kernel converges slowest in the dual (its kernel values are large and the problem is
badly conditioned), so after 30 epochs it is clearly behind scikit-learn (75.4 % against
82.5 %). With the polynomial and RBF kernels ours and sklearn agree to within 0.1 point. With
the **sigmoid** kernel ours is even better (70.1 % against 59.8 %). The sigmoid "kernel" is not
positive semi-definite, so the dual problem is not convex and different solvers can end in
different solutions. Our version also uses K + 1 instead of a separate bias.

With **all 10,000 images**:

* The **sigmoid gap disappears**. Ours and sklearn give exactly the same test accuracy
  (57.35 %) and almost the same number of support vectors (4,083 against 4,090). So the
  10-point difference at 1,000 images came from that small non-convex problem, not from a
  systematic difference between the solvers.
* The **polynomial** kernel is now the best (ours 91.4 %, sklearn 91.2 %), above RBF (90.3 %).
  The same happens on the 10-class problem with the whole training set (Section 7.1).
* The **linear** dual is still far behind after 30 epochs (76.3 % against 84.4 %), with 8,429
  support vectors against sklearn's 4,003, so it has not converged. This is the same slow
  convergence of the linear kernel in the dual that makes libsvm need 84 s here, against
  under 1 s for its RBF and polynomial SVMs.

**All 10 classes (one-vs-rest)** (10,000 test images; 100 PCA components in both runs)

| model | 5,000 images: train / test | time (s) | 10,000 images [CPU]: train / test | time (s) |
|---|---|---|---|---|
| ours: linear primal (SGD), OvR | 0.303 / 0.254 | 10.5 | 0.325 / 0.304 | 10.1 |
| ours: kernel dual (rbf), OvR | 0.887 / **0.452** | 14.7 | 0.845 / **0.481** | 48.1 |
| ours: kernel primal (rbf), OvR | 0.337 / 0.302 | 28.2 | 0.291 / 0.276 | 73.4 |
| sklearn SVC rbf (OvO) | 0.678 / 0.442 | 1.30 | 0.666 / 0.469 | 3.03 |
| sklearn OneVsRest(SVC rbf) | 0.889 / **0.453** | 2.58 | 0.846 / 0.480 | 4.36 |

![From scratch vs sklearn, 10 classes](results/cifar10/frac_0.1/scratch/multiclass_accuracy.png)

**→ Our result:** our dual kernel SVM reaches **45.2 %** on the 10 classes, compared with
**45.3 %** for scikit-learn's OvR SVM with the same kernel (and 44.2 % for sklearn's default
one-vs-one `SVC`). It is slower (14.7 s against 2.6 s, a Python loop over the samples) but gives
practically the same result, which shows that the implementation is correct. The same holds on
Pokemon: 53.26 % for both ours and sklearn's OvR RBF SVM (`results/pokemon/frac_1/scratch/`).
With **10,000 training images** (CPU) ours reaches **48.1 %** against 48.0 % for sklearn's OvR
SVM and 46.9 % for its one-vs-one `SVC`. It took 48 s against 4.4 s.

The two **SGD** versions do much worse in the 10-class setting (25.4 % and 30.2 %, with only
30 – 34 % *training* accuracy), although they were fine on the binary problem. They underfit:
the fixed λ = 0.01 corresponds to C = 1/(2λn) = 0.01 for 5,000 images, a strong
regularisation. Every one-vs-rest problem is also unbalanced 1 : 9, which pushes a strongly
regularised model towards always answering "rest". With 500 images (1/100) the same models
reach 56 % / 51 % training and 31 % / 29 % test accuracy. λ would have to be tuned for each
training-set size. With 10,000 images the linear SGD improves a little (30.4 %), but the kernel
primal SGD gets **worse** (27.6 %, with 29.1 % training accuracy). For a fixed λ, C = 1/(2λn)
halves again. Also, as on the binary problem, the fixed learning rate is too large for kernel
rows with 10,000 entries. The dual solver has neither problem: it needs no learning rate, and C
does not depend on n.

### 7.8 Final models on the whole training set (`final`)

The previous experiments already fix most choices:

* the **RBF** kernel: best on the CIFAR-10 subset, and best on Pokemon once C is tuned (7.1, 7.2);
* **standardisation** before PCA (7.4);
* γ = **"scale"**, which lies inside the best band of the grid search (7.2, 7.3).

Two questions were still open: **one-vs-one or one-vs-rest** (7.6, where OvR was better with
C = 1), and **C = 1 or C = 10**. We compared the four combinations with stratified 5-fold CV.
For CIFAR-10 we used the same 5,000 images (1/10) and the same folds as the grid search of
7.3. For Pokemon we used its whole training set. The winner was then trained **once** on the
whole training set, and the test set was used only for this one final evaluation. CIFAR-10 was
trained on the GPU with RAPIDS cuML. Pokemon needs less than a second on the CPU.

**Model selection** (mean ± std of the 5-fold CV accuracy; computed on the **CPU**)

| candidate (RBF, γ = "scale") | CIFAR-10 (5,000 images) | Pokemon (1,826 images) |
|---|---|---|
| one-vs-one, C = 1 | 0.422 ± 0.012 | 0.417 ± 0.032 |
| one-vs-one, C = 10 | 0.428 ± 0.011 | **0.507 ± 0.014** |
| one-vs-rest, C = 1 | **0.433 ± 0.017** | 0.496 ± 0.021 |
| one-vs-rest, C = 10 | 0.424 ± 0.014 | 0.501 ± 0.028 |

* On CIFAR-10 all four candidates beat the best point of the 7.3 grid (0.421), and on Pokemon
  the winner does too (0.507 against 0.503; the folds are the same). The reason is that
  γ = "scale" (3.6·10⁻⁴ and 9·10⁻⁵) lies between the grid values.
* The two datasets choose differently. **CIFAR-10 chooses one-vs-rest with C = 1**, in
  agreement with the test result of 7.6. **Pokemon chooses one-vs-one with C = 10**: its OvO
  problems have only ~58 images in a CV fold, so C = 1 underfits badly (0.417), while its OvR
  problems are 1 against 49 and very unbalanced.
* On CIFAR-10 the differences are smaller than one standard deviation, so the four settings
  are close. The choice is still made by CV alone, without looking at the test set.

**GPU check.** Before the big run, the chosen CIFAR-10 model was trained on the 5,000 selection
images with both implementations:

| implementation | train acc | test acc | training time (s) | prediction time (s) | support vectors |
|---|---|---|---|---|---|
| libsvm (scikit-learn, CPU, 8 cores) | 0.8886 | 0.4528 | 0.73 | 6.57 | 17,301 |
| cuML (GPU) | 0.8884 | 0.4527 | 0.72 | 0.043 | 17,306 |

The two agree to one test image in 10,000 and have practically the same support vectors, so
the GPU solves the same problem. The libsvm result also matches the 0.4530 of Section 7.6 to
within 2 test images (floating-point differences between machines). At 5,000 images the GPU is
not faster to train, because the problem is too small to keep it busy, but it predicts 150 ×
faster.

**Results on the whole training set.** **CIFAR-10**: 50,000 training / 10,000 test images,
103 PCA components, γ = "scale" = 3.6·10⁻⁴. The SVM was trained on the **GPU**, and 1-NN, 3-NN
and NCC on the CPU.

| model | train acc | test acc | training time (s) | prediction time (s) | support vectors |
|---|---|---|---|---|---|
| SVM rbf, C = 1, one-vs-rest **[GPU]** | 0.773 | **0.549** | 3.86 | 0.21 | 127,295 * |
| 1-NN [CPU] | 1.000 | 0.386 | 0.010 | 0.32 | – |
| 3-NN [CPU] | 0.621 | 0.366 | 0.007 | 0.30 | – |
| NCC [CPU] | 0.271 | 0.281 | 0.049 | 0.002 | – |

\* summed over the 10 binary SVMs, so on average 12,700 of the 50,000 images per binary SVM.

**Pokemon**: 1,826 training / 783 test images, 241 PCA components, γ = "scale" = 9.0·10⁻⁵.
Everything on the **CPU**.

| model | train acc | test acc | training time (s) | prediction time (s) | support vectors |
|---|---|---|---|---|---|
| SVM rbf, C = 10, one-vs-one [CPU] | 1.000 | **0.550** | 0.26 | 0.12 | 1,816 |
| 1-NN | 1.000 | 0.361 | 0.0009 | 0.027 | – |
| 3-NN | 0.614 | 0.296 | 0.0006 | 0.003 | – |
| NCC | 0.273 | 0.221 | 0.0033 | 0.0006 | – |

![Whole training set, CIFAR-10](results/cifar10/frac_1/final/accuracy.png)
![Confusion matrix, final CIFAR-10 model](results/cifar10/frac_1/final/confusion_best_svm.png)
![Examples, final CIFAR-10 model](results/cifar10/frac_1/final/examples.png)

**Discussion.**

* **Ten times more data is the biggest improvement in this report.** The same CIFAR-10 model
  (OvR, C = 1) goes from 45.3 % with 5,000 images to **54.9 %** with 50,000, i.e. **+9.6
  points**. On the 1/10 subset, all the good settings (RBF or polynomial kernel, any scaler,
  tuned C and γ, OvO or OvR) stayed between 43.4 % and 45.3 %. The training accuracy *falls* from 88.9 % to 77.3 %,
  so the train–test gap shrinks from 43.6 to 22.5 points: more data means less overfitting.
* **1-NN** also profits a lot (29.3 → 38.6 %), because it stores every training image and more
  images cover the space better. **NCC does not change** (28.0 → 28.1 %): a class mean is
  already well estimated from 500 images, and more images do not change it. The SVM stays about
  16 points ahead of 1-NN.
* **Per class** (compared with the matrix of 7.1, so the change mixes the effect of more data
  and of OvR): almost every class improves, most of all horse (41 → 68 %), automobile
  (51 → 72 %), frog (55 → 70 %) and dog (34 → 45 %). **Cat** does not improve (28 → 27 %) and is
  still the hardest class. The main confusions are still the same: cat → dog (19 %), truck →
  automobile (17 %), deer → frog (17 %), airplane → ship (16 %) and bird → frog (16 %). In the
  example figure, an airplane seen from the front against blue is again called ship.
* **GPU.** Training the 10 binary SVMs on 50,000 images took **3.9 s** on the RTX 5060 Ti, and
  predicting the 10,000 test images took 0.2 s. The complete run took 70 s: CV selection on the
  CPU, PCA of 50,000 images, GPU training and the baselines. We never trained the kernel SVMs
  on all 50,000 images on the CPU (it would take hours), so we give no training speed-up
  factor. The prediction speed-up was already 150 × at 1/10.
* **Looking back with the full-data runs (7.1, 7.2, 7.6, all [GPU]).** The selection on 1/10
  did not find the best model for the whole set. With all 50,000 images, the RBF SVM with
  **one-vs-one and C = 10** reaches **56.4 %**, 1.5 points more, and even the default degree-3
  polynomial reaches 55.3 %. In the CV on 5,000 images, OvO with C = 10 came second (0.428
  against 0.433, less than one standard deviation apart). The best C grows with the number of
  training images (7.2), so parameters chosen on a subset tend to regularise too much for the
  whole set. A better protocol would run the CV on the whole training set, which is affordable
  on the GPU (each fit takes a few seconds). We still report 54.9 % as the final result,
  because the 56.4 % was read from the test set.
* **Pokemon.** The whole training set was already used in 7.1 – 7.7, so the gain here comes from
  choosing C and the strategy: 55.0 % against 46.2 % for the default RBF SVM, 53.9 % for the
  polynomial and 52.6 % for the linear SVM. It is the same number as the "rbf C=10" row of 7.2,
  but now chosen properly by CV instead of read from the test set. The best classes are
  Wigglytuff (88 %), Oddish and Exeggutor (87 %), and the worst are Poliwag (20 %) and Weedle
  (27 %). Typical mistakes are Pikachu → Zapdos (4 of 19, both yellow), Mankey → Primeape
  (4 of 16; Primeape is the evolved Mankey and looks almost the same) and Nidorino → Gengar
  (both purple).
* The two final accuracies are almost equal (54.9 % and 55.0 %), but chance level is 10 % for
  CIFAR-10 and 2 % for Pokemon. Many Pokemon images are clean drawings on a white background
  with very distinctive colours, which raw pixels capture well. CIFAR-10 photos have cluttered
  backgrounds and varying poses.

**→ Our result:** trained once on all 50,000 images, the CV-chosen RBF SVM (one-vs-rest, C = 1,
γ = "scale") reaches **54.9 %** on the CIFAR-10 test set. That is 9.6 points above the same
model on 1/10 of the data, and it trained in under 4 s on the GPU. This is our best *properly
selected* CIFAR-10 result. The full-data sweeps show that one-vs-one with C = 10 would have been
better (56.4 %, read from the test set). On the whole Pokemon training set the CV-chosen model
(one-vs-one, C = 10, CPU) reaches **55.0 %**.

---

## 8. SVM vs Nearest Neighbour vs Nearest Class Centroid

| | NCC | 1-NN / 3-NN | linear SVM | RBF SVM |
|---|---|---|---|---|
| training | mean per class (instant) | none (stores the data) | slow | slowest |
| prediction | K distances (instant) | distance to **all** training images (slow) | one dot product per class pair | kernel with every support vector |
| boundary | linear (Voronoi of the centroids) | very flexible, noisy | linear | flexible, smooth |
| CIFAR-10 test acc (5,000 training images) | 0.280 | 0.293 / 0.286 | 0.356 | 0.442 |
| CIFAR-10 test acc (all 50,000; SVMs on the GPU) | 0.281 | 0.386 / 0.366 | 0.408 | 0.541 (C = 1, OvO) / 0.549 (CV-chosen, 7.8) / 0.564 (C = 10, OvO) |
| Pokemon test acc | 0.221 | 0.361 / 0.296 | 0.526 | 0.462 (C = 1) / 0.550 (C = 10) |
| training time, CIFAR-10 5,000 (s) | 0.007 | 0.001 | 450 | 1.5 |
| prediction time, 10,000 test images (s) | 0.003 | 0.07 – 0.11 | 1.8 | 3.3 |

* **NCC** is the weakest because one mean cannot describe a class of very different images
  (e.g. dogs of different colours, in different poses and backgrounds).
* **k-NN** uses all training images, so it can follow complex shapes. But in pixel space the
  Euclidean distance mostly measures colour and background, not the object. It also has to keep
  and search the whole training set at test time.
* The **SVM** learns which directions of the PCA space matter (large margin) and only keeps the
  support vectors. With the RBF kernel it is usually the most accurate of the three, and the
  price is a longer training time.

* **3-NN is worse than 1-NN** on both datasets (CIFAR-10 28.6 % against 29.3 %; Pokemon 29.6 %
  against 36.1 %). We checked why. Very often the three neighbours belong to **three different
  classes**: for 40 % of the CIFAR-10 and 64 % of the Pokemon test images. In such a tie,
  scikit-learn returns the class with the *smallest index*, not the nearest neighbour's class,
  so the vote throws away the best information. On these images 1-NN is right 20.6 % / 24.6 %
  of the time and 3-NN only 16.0 % / 14.5 %. On the other images 3-NN is as good as 1-NN
  (Pokemon) or better (CIFAR-10: 37.0 % against 35.1 %). Distance-weighted voting or an odd k
  larger than the number of competing classes would avoid this.

**→ Our result:** ranking on CIFAR-10 (5,000 training images): RBF SVM (44.2 %) > polynomial
SVM (43.5 %) > linear SVM (35.6 %) > 1-NN (29.3 %) > 3-NN (28.6 %) > NCC (28.0 %) > sigmoid SVM
(25.2 %). With all 50,000 images (SVMs on the GPU): RBF SVM with C = 10 (56.4 %) > polynomial
SVM, degree 3 (55.3 %) > CV-chosen RBF SVM (54.9 %) > default RBF SVM (54.1 %) > linear SVM
(40.8 %) > 1-NN (38.6 %) > 3-NN (36.6 %) > NCC (28.1 %) > sigmoid SVM (23.7 %). The SVMs gain
most from more data, 1-NN gains less, and NCC does not gain at all. On Pokemon: RBF SVM with C = 10 (55.0 %) > polynomial SVM (53.9 %) > linear SVM
(52.6 %) > RBF SVM with C = 1 (46.2 %) > 1-NN (36.1 %) > sigmoid SVM (34.9 %) > 3-NN (29.6 %)
> NCC (22.1 %).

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
* **GPU.** `kernels`, `hyperparams` and `final` can train their SVMs with RAPIDS cuML
  (`--device gpu`). This is an optional dependency, imported only when it is asked for. Every
  result row records its device (`device` column), and GPU runs of `kernels` / `hyperparams` go
  to their own `_gpu` folders, so they never overwrite the CPU results. Two details keep the GPU
  equal to libsvm. First, cuML's one-vs-one computes γ = "scale" again from the images of
  every pair of classes (like `OneVsOneClassifier`, Section 7.6). We therefore pass the value
  computed once on the whole training set, as libsvm does. Second, the linear SVM uses the
  primal `LinearSVC`, because the dual solver does not finish on 50,000 images. The GPU was
  checked against the CPU on the same 1/10 subset (7.1, 7.8).
* **Limitations.** We use raw pixels. Better hand-made features (e.g. HOG) or CNN features would
  give much higher accuracy, but the goal here was to study the classifiers. The from-scratch
  kernel SVMs keep the full n × n kernel matrix in memory, so they are limited to 10,000
  training images (800 MB; all 50,000 would need 20 GB), and their Python loop is slower than
  libsvm's C++ code.

## 10. Conclusions

* PCA reduces the dimension a lot (CIFAR-10: 3,072 → 100, or 103 with all images; Pokemon:
  12,288 → 241) while keeping 90 % of the variance, and makes all classifiers much faster.
* Non-linear kernels (especially RBF) are expected to beat the linear SVM, because image
  classes are not linearly separable in pixel space. → In our runs: on CIFAR-10, RBF reached
  44.2 % against 35.6 % for the linear SVM. On Pokemon the linear SVM is strong (52.6 %),
  because 1,826 images in 241 dimensions are linearly separable, but the tuned RBF SVM is still
  the best (55.0 %). The sigmoid kernel was the worst SVM on both datasets. With all 50,000
  CIFAR-10 images [GPU] the gap grew: 55.3 % for the degree-3 polynomial and 54.1 % for RBF,
  against 40.8 % for the linear SVM.
* C and γ control the balance between underfitting and overfitting. They should be chosen with
  cross-validation, and the CV accuracy (CIFAR-10 0.421, Pokemon 0.503) was compared with the
  test accuracy (0.436, 0.548). CV is slightly pessimistic, because each fold trains on fewer
  images, but it ranks the settings correctly. Too large a γ makes the SVM memorise the
  training set (100 % train, chance-level test accuracy).
* **The best parameters depend on the amount of data.** On the whole CIFAR-10 training set
  [GPU] the best RBF C moved from 1 to 10 (56.4 %), and the best polynomial degree from 3 to 4.
  The linear SVM became insensitive to C. Parameters chosen by CV on 1/10 of the data were
  therefore slightly too cautious for the whole set (54.9 % for the CV-chosen model).
* Accuracy ranking: RBF SVM > polynomial SVM > linear SVM > 1-NN > 3-NN > NCC, on both
  datasets (on Pokemon with C tuned). NCC and k-NN need almost no training time, and with very
  little data (1/100) the gap between them and the SVM becomes smaller. With one image per
  class (Pokemon 1/100) the SVMs, 1-NN and NCC become exactly the same classifier. With all
  50,000 CIFAR-10 images the polynomial kernel overtakes RBF at the default C = 1, and RBF is
  again first with C = 10.
* One-vs-one is a good default for kernel SVMs with many classes: many small problems are
  usually faster to train than a few large ones. → In our runs: OvO was always faster to
  train, and the built-in `SVC` was by far the fastest to predict. With C = 1, however,
  one-vs-rest was more accurate with the RBF kernel (CIFAR-10 45.3 % against 44.2 %).
  Cross-validation chose OvR with C = 1 for CIFAR-10 and OvO with C = 10 for Pokemon, so the
  best strategy depends on C and on how many images each binary problem gets. On the whole
  CIFAR-10 training set the OvR advantage at C = 1 shrank to 0.8 points, and OvO with C = 10
  was the best (56.4 %).
* Our from-scratch dual SVM reached 45.2 % against 45.3 % for scikit-learn (CIFAR-10, 10
  classes, one-vs-rest) and exactly the same 53.3 % on Pokemon. The loss per epoch shows how
  the training converges. It also scales up correctly [CPU]. On all 10,000 airplane / dog
  images it reached 90.25 % against 90.30 % for scikit-learn, and on the 10 classes with 10,000
  images 48.1 % against 48.0 %. Our SGD versions need their learning rate and λ tuned for each
  training-set size.
* **More data helped more than any parameter.** Trained once on all 50,000 CIFAR-10 images, the
  CV-chosen RBF SVM (one-vs-rest, C = 1) reached **54.9 %**, 9.6 points more than on 1/10 of the
  data, while NCC did not improve at all. Every 10 × more data added about 10 points to the
  default RBF SVM (34.0 → 44.2 → 54.1 %). On the GPU (cuML) the SVMs trained in 1 – 12 s on
  50,000 images and gave the same models as libsvm (checked on the 1/10 subset), so the whole
  dataset is no longer out of reach. The best Pokemon model (one-vs-one, C = 10, CPU) reached
  **55.0 %**.
