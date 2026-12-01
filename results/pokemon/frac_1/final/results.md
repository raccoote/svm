## Model selection: RBF SVM, 5-fold CV on 1826 training images

Dataset `pokemon`. gamma = 'scale', standard scaling + PCA (90%) inside the pipeline. Chosen: **SVM rbf C=10, one-vs-one** (CV accuracy 0.5066).

| model | strategy | C | mean_train_acc | mean_cv_acc | std_cv_acc | mean_fit_time_s |
|---|---|---|---|---|---|---|
| SVM rbf C=1, one-vs-one | ovo | 1.0000 | 0.8627 | 0.4173 | 0.0317 | 3.0988 |
| SVM rbf C=10, one-vs-one | ovo | 10.0000 | 1.0000 | 0.5066 | 0.0137 | 0.3380 |
| SVM rbf C=1, one-vs-rest | ovr | 1.0000 | 0.9962 | 0.4962 | 0.0214 | 0.8755 |
| SVM rbf C=10, one-vs-rest | ovr | 10.0000 | 1.0000 | 0.5005 | 0.0279 | 0.8888 |

## Final model on the whole training set

Dataset `pokemon`: 1826 training / 783 test images, 50 classes, 12288 pixels -> 241 PCA components (90% of the variance); gamma='scale' = 9.04e-05. For one-vs-rest the support vectors are summed over the binary SVMs.

| model | device | train_acc | test_acc | fit_time_s | predict_time_s | n_support_vectors |
|---|---|---|---|---|---|---|
| SVM rbf C=10, one-vs-one (CPU) | cpu | 1.0000 | 0.5504 | 0.2602 | 0.1233 | 1816.0000 |
| 1-NN | cpu | 1.0000 | 0.3614 | 0.0009 | 0.0265 | - |
| 3-NN | cpu | 0.6139 | 0.2963 | 0.0006 | 0.0028 | - |
| NCC | cpu | 0.2727 | 0.2209 | 0.0033 | 0.0006 | - |

