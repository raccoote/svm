# SVM classification on CIFAR-10 and Pokemon

University assignment for *Computational Intelligence – Statistical Learning*: multi-class
classification with Support Vector Machines, compared with the Nearest Neighbour (1-NN, 3-NN)
and Nearest Class Centroid (NCC) classifiers.

* Two datasets: **CIFAR-10** (10 classes) and the Kaggle **Pokemon** dataset (the 50 classes
  with the most images).
* Features: raw pixels → scaling → **PCA keeping 90 % of the variance**.
* scikit-learn SVMs (linear, polynomial, RBF and sigmoid kernels), plus **our own SVMs written
  from scratch** in numpy (linear primal, kernel dual and kernel primal).
* The report is in [REPORT.md](REPORT.md).

## 0. Quick start: every command, one by one (Windows PowerShell)

Run these in order. They download and prepare the data, run **every experiment** and put all
results in `results\`.

**Step 1. Go to the project and install the dependencies**

```powershell
cd C:\Users\US795UQ\Downloads\ergasia\pms-assignment
uv sync
```

**Step 2. Download CIFAR-10 (~170 MB)**

```powershell
New-Item -ItemType Directory -Force data
curl.exe -L -o data\cifar-10-python.tar.gz https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz
tar -xzf data\cifar-10-python.tar.gz -C data
Remove-Item data\cifar-10-python.tar.gz
```

Check: `Test-Path data\cifar-10-batches-py\data_batch_1` should print `True`.

**Step 3. Download Pokemon (Kaggle)**

Option A, in the browser (simplest): open
<https://www.kaggle.com/datasets/lantian773030/pokemonclassification>, click **Download**,
save the zip as `data\pokemon.zip`, then:

```powershell
Expand-Archive data\pokemon.zip -DestinationPath data
Remove-Item data\pokemon.zip
```

Option B, Kaggle command line: put your API token `kaggle.json` (Kaggle → Settings → API →
Create New Token) in `C:\Users\<you>\.kaggle\`, then:

```powershell
uvx kaggle datasets download -d lantian773030/pokemonclassification -p data --unzip
```

Check: `Test-Path data\PokemonData\Pikachu` should print `True` (an extra
`data\PokemonData\PokemonData\Pikachu` level also works).

**Step 4. Preprocess Pokemon (keeps the 50 largest classes, resizes to 64×64)**

```powershell
uv run python -m svm_assignment prepare-pokemon
```

**Step 5. Quick test run (optional, about a minute)**

```powershell
uv run python -m svm_assignment run kernels --dataset cifar10 --fraction 0.01
```

**Step 6. Run all the experiments**

```powershell
# CIFAR-10, 1/10 of the training set: all 7 experiments (slowest step, from minutes up to ~1 hour)
uv run python -m svm_assignment run all --dataset cifar10 --fraction 0.1 --n-jobs 4

# CIFAR-10, 1/100 of the training set (fast)
uv run python -m svm_assignment run kernels --dataset cifar10 --fraction 0.01
uv run python -m svm_assignment run scratch --dataset cifar10 --fraction 0.01

# Pokemon, whole training set: all 7 experiments (subsets uses 1/100, 1/10 and all)
uv run python -m svm_assignment run all --dataset pokemon --fraction 1 --fractions 0.01 0.1 1 --n-jobs 4
```

`--n-jobs 4` uses 4 CPU cores (`-1` = all cores).

**Step 7. Collect all result tables in one file**

```powershell
Get-ChildItem results -Recurse -Filter results.md | ForEach-Object { "# $($_.DirectoryName)`n"; Get-Content $_.FullName -Raw } | Set-Content results\ALL_RESULTS.md
```

The results are in:

```
results\
  cifar10\frac_0.1\   kernels\ hyperparams\ cv\ normalization\ multiclass\ scratch\ kernels_gpu\
  cifar10\frac_0.01\  kernels\ scratch\
  cifar10\frac_1\     kernels_gpu\ hyperparams_gpu\ scratch\ final\
  cifar10\subsets\
  pokemon\frac_1\     kernels\ hyperparams\ cv\ normalization\ multiclass\ scratch\ final\
  pokemon\subsets\
  pokemon\class_counts.png
  ALL_RESULTS.md
```

Each folder has `results.md` (tables), `.csv` files and `.png` plots. The plots already appear
in [REPORT.md](REPORT.md). Copy the numbers from `ALL_RESULTS.md` into the `…` places of the
report. Running a command again overwrites that experiment's folder.

The sections below explain the same steps in more detail.

## 1. Setup

You need [uv](https://docs.astral.sh/uv/). Python 3.12 is pinned in `.python-version`.

```bash
uv sync
```

## 2. Data (download manually, nothing is downloaded by the code)

Put the data in a `data/` folder in the project root:

```
data/
  cifar-10-batches-py/     data_batch_1 ... data_batch_5, test_batch, batches.meta
  PokemonData/             Abra/, Aerodactyl/, ..., Zubat/   (one folder per Pokemon)
```

* **CIFAR-10**: download the *CIFAR-10 python version* from
  <https://www.cs.toronto.edu/~kriz/cifar.html> and extract `cifar-10-python.tar.gz` into
  `data/`.
* **Pokemon**: download the Kaggle dataset *7,000 Labeled Pokemon*
  (`lantian773030/pokemonclassification`) and extract it so that `data/PokemonData/Pikachu/`
  exists (an extra `PokemonData/PokemonData/` level also works).

Then prepare the Pokemon images once (64×64 RGB, transparent backgrounds become white, broken
files are skipped, only the 50 classes with the most images are kept):

```bash
uv run python -m svm_assignment prepare-pokemon
# options: --classes 50  --size 64  --raw-dir data/PokemonData  --out data/pokemon_top50.npz
```

This writes `data/pokemon_top50.npz` and the plot `results/pokemon/class_counts.png`.
The 70/30 train/test split is made with a fixed seed every time the data is loaded.

## 3. Running the experiments

Every experiment is run with:

```bash
uv run python -m svm_assignment run <experiment> --dataset <cifar10|pokemon> --fraction <f>
```

| experiment      | what it does |
|-----------------|--------------|
| `kernels`       | linear, polynomial (degree 2, 3), RBF and sigmoid SVM vs 1-NN, 3-NN and NCC. Train/test accuracy, training and prediction time, confusion matrix, correct/wrong examples, PCA variance plot |
| `hyperparams`   | effect of `C` (linear, RBF), `gamma` (RBF) and `degree` (polynomial) on train/test accuracy, number of support vectors and training time |
| `cv`            | grid search over `C` × `gamma` (RBF) with stratified 5-fold cross-validation (heat maps), then k-fold CV with k = 3, 5, 10 |
| `normalization` | no scaling / min-max / standardisation / L2 normalisation before PCA |
| `multiclass`    | one-vs-one vs one-vs-rest (linear and RBF) |
| `scratch`       | our from-scratch SVMs: airplane vs dog with loss/accuracy per epoch, the dual SVM with every kernel, then all classes with one-vs-rest. Each is compared with sklearn |
| `subsets`       | the same models trained on 1/100 and 1/10 of the training set (`--fractions`) |
| `all`           | all of the above |
| `final`         | the best RBF SVM: one-vs-one / one-vs-rest × C = 1 / 10 compared with 5-fold CV on `--select-fraction` of the training set, then the winner trained **once on the whole training set** (with `--fraction 1`), next to 1-NN, 3-NN and NCC. `--device gpu` trains it with RAPIDS cuML on an NVIDIA GPU (see 3.1). Not part of `all` |

Every row of every `results.csv` has a `device` column (`cpu` or `gpu`).

Options:

* `--fraction F`: use this fraction of the **training** set (stratified). The test set is always
  complete. Default `0.1`.
* `--fractions F1 F2 ...`: only for `subsets`. Default `0.01 0.1`. Add `1` for the full set.
* `--epochs N`: epochs of the from-scratch SVMs (default 30).
* `--pair A B`: the two classes of the binary from-scratch experiment (default `0 5` =
  airplane vs dog in CIFAR-10).
* `--select-fraction F`: only for `final`. Fraction of the training set used to choose the model
  with cross-validation (default `0.1`, the same 5,000 CIFAR-10 images as the other runs).
* `--device cpu|gpu`: only for `kernels`, `hyperparams` and `final`. Train the SVMs with
  scikit-learn (default) or with cuML on the GPU (3.1). 1-NN, 3-NN and NCC always run on the CPU.
  GPU runs of `kernels` / `hyperparams` are saved in their own folder (`kernels_gpu`,
  `hyperparams_gpu`), so they never overwrite CPU results.
* `--n-jobs N`: CPU cores for k-NN, cross-validation and the OvO/OvR wrappers (`-1` = all).
* `--seed S`: random seed (default 42).

Results go to `results/<dataset>/frac_<f>/<experiment>/` (`subsets` goes to
`results/<dataset>/subsets/`). Each folder has `results.md` (Markdown tables, ready to paste
into the report), one or more `.csv` files and `.png` plots. Running an experiment again
overwrites its folder.

### Exact commands used for the report

```bash
# CIFAR-10: 1/10 of the training set (5,000 images), full test set (10,000)
uv run python -m svm_assignment run all --dataset cifar10 --fraction 0.1 --n-jobs 4

# CIFAR-10: 1/100 of the training set (500 images)
uv run python -m svm_assignment run kernels --dataset cifar10 --fraction 0.01
uv run python -m svm_assignment run scratch --dataset cifar10 --fraction 0.01

# Pokemon (top 50 classes): the whole training set is small (~70 % of the images)
uv run python -m svm_assignment prepare-pokemon
uv run python -m svm_assignment run all --dataset pokemon --fraction 1 --fractions 0.01 0.1 1 --n-jobs 4
```

`all` also runs `subsets` (CIFAR-10: 1/100 and 1/10, Pokemon: 1/100, 1/10 and all).

The final models on the whole training sets (Section 7.8 of the report):

```bash
# CIFAR-10: choose with CV on the 1/10 subset, train once on all 50,000 images on the GPU (3.1)
.venv-gpu/bin/python -m svm_assignment run final --dataset cifar10 --fraction 1 --select-fraction 0.1 --device gpu --n-jobs 8

# Pokemon: choose with CV on the whole training set, train on the CPU (about 15 s in total)
uv run python -m svm_assignment run final --dataset pokemon --fraction 1 --select-fraction 1 --n-jobs 8
```

The other runs on the whole CIFAR-10 training set (Sections 7.1, 7.2 and 7.7 of the report).
Pokemon needs no extra runs: all its experiments already use its whole training set.

```bash
# kernels and training parameters, SVMs on the GPU (about 1 minute for kernels)
.venv-gpu/bin/python -m svm_assignment run kernels --dataset cifar10 --fraction 1 --device gpu --n-jobs 8
.venv-gpu/bin/python -m svm_assignment run hyperparams --dataset cifar10 --fraction 1 --device gpu --n-jobs 8
# GPU check: the same kernels experiment on the 1/10 subset, to compare with the CPU run
.venv-gpu/bin/python -m svm_assignment run kernels --dataset cifar10 --fraction 0.1 --device gpu --n-jobs 8
# from-scratch SVMs on the CPU: all 10,000 airplane / dog images (about 7 minutes)
uv run python -m svm_assignment run scratch --dataset cifar10 --fraction 1 --n-jobs 8
```

### 3.1 GPU (optional: `kernels`, `hyperparams`, `final`)

Kernel SVMs on all 50,000 CIFAR-10 images take a long time on the CPU, so `--device gpu`
trains the SVMs with [RAPIDS cuML](https://docs.rapids.ai/api/cuml/stable/) (the same
SMO-type solver as libsvm, on the GPU, one-vs-one like `SVC`). The linear SVM is the exception:
the dual solver needs hours for it, also on the GPU, so on the GPU it is cuML's `LinearSVC` (the
same problem, solved in the primal) inside a one-vs-one wrapper. cuML needs Linux or WSL2, an NVIDIA GPU and Python
3.10 – 3.13. It is kept in its own virtual environment:

```bash
uv venv --python 3.12 .venv-gpu
VIRTUAL_ENV=.venv-gpu uv pip install -e . cuml-cu13      # cuml-cu12 for CUDA 12 drivers
.venv-gpu/bin/python -c "import cuml; print(cuml.__version__)"
```

Model selection (cross-validation) always runs on the CPU with scikit-learn. With `--device gpu`
the chosen model is also trained on the selection subset with both libsvm and cuML
(`gpu_check.csv`), to show that the GPU finds the same model.

Notes on running time:

* With `--fraction 0.01` everything finishes in about a minute.
* With `--fraction 0.1` on CIFAR-10, `cv` (16 candidates × 5 folds, then 3/5/10 folds) and
  `hyperparams` are the slowest. Expect from several minutes up to about an hour, depending
  on the CPU. `--n-jobs 4` helps a lot.
* `--fraction 1` on CIFAR-10 (50,000 images) is **very** slow for kernel SVMs on the CPU
  (hours). Use `--device gpu` for `kernels`, `hyperparams` and `final` (about a minute for
  `kernels` on an RTX 5060 Ti). `scratch` runs on the CPU and needs about 7 minutes.
* The from-scratch kernel SVMs store an n × n kernel matrix, so they use at most 10,000
  training images (≈ 800 MB).

## 4. Project layout

```
svm_assignment/
  data.py          load CIFAR-10 / Pokemon, prepare-pokemon, stratified subsampling, scaling + PCA
  scratch_svm.py   our SVMs: LinearPrimalSVM, KernelDualSVM, KernelPrimalSVM, OneVsRest
  experiments.py   the experiments listed above
  plots.py         all plots
  __main__.py      command line
tests/             unit tests on tiny synthetic data (no real data needed)
REPORT.md          the report
```

## 5. Tests and lint

```bash
uv run pytest       # ~15 s, checks the scratch SVMs against sklearn and runs every experiment
uv run ruff check .
```
