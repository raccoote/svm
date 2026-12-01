## Model selection: RBF SVM, 5-fold CV on 5000 training images

Dataset `cifar10`. gamma = 'scale', standard scaling + PCA (90%) inside the pipeline. Chosen: **SVM rbf C=1, one-vs-rest** (CV accuracy 0.4330).

| model | strategy | C | mean_train_acc | mean_cv_acc | std_cv_acc | mean_fit_time_s |
|---|---|---|---|---|---|---|
| SVM rbf C=1, one-vs-one | ovo | 1.0000 | 0.6843 | 0.4220 | 0.0119 | 13.1229 |
| SVM rbf C=10, one-vs-one | ovo | 10.0000 | 0.9812 | 0.4280 | 0.0112 | 0.9157 |
| SVM rbf C=1, one-vs-rest | ovr | 1.0000 | 0.9000 | 0.4330 | 0.0168 | 1.8104 |
| SVM rbf C=10, one-vs-rest | ovr | 10.0000 | 0.9863 | 0.4240 | 0.0136 | 2.3377 |

## CPU vs GPU on the same training images

The chosen model trained on the 5000 selection images, tested on the full test set.

| model | device | train_acc | test_acc | fit_time_s | predict_time_s | n_support_vectors |
|---|---|---|---|---|---|---|
| SVM rbf C=1, one-vs-rest (CPU, libsvm) | cpu | 0.8886 | 0.4528 | 0.7269 | 6.5690 | 17301 |
| SVM rbf C=1, one-vs-rest (GPU, cuML) | gpu | 0.8884 | 0.4527 | 0.7245 | 0.0431 | 17306 |

## Final model on the whole training set

Dataset `cifar10`: 50000 training / 10000 test images, 10 classes, 3072 pixels -> 103 PCA components (90% of the variance); gamma='scale' = 0.000361. For one-vs-rest the support vectors are summed over the binary SVMs.

| model | device | train_acc | test_acc | fit_time_s | predict_time_s | n_support_vectors |
|---|---|---|---|---|---|---|
| SVM rbf C=1, one-vs-rest (GPU) | gpu | 0.7733 | 0.5487 | 3.8599 | 0.2068 | 127295.0000 |
| 1-NN | cpu | 1.0000 | 0.3861 | 0.0098 | 0.3238 | - |
| 3-NN | cpu | 0.6209 | 0.3663 | 0.0072 | 0.3036 | - |
| NCC | cpu | 0.2712 | 0.2807 | 0.0491 | 0.0019 | - |

