## Kernels vs nearest neighbour / nearest centroid

Dataset `cifar10`: 5000 training / 10000 test images, 10 classes, 3072 pixels -> 100 PCA components (90% of the variance).

| model | device | train_acc | test_acc | fit_time_s | predict_time_s | n_support_vectors |
|---|---|---|---|---|---|---|
| SVM linear | gpu | 0.4708 | 0.3585 | 7.0800 | 0.0666 | - |
| SVM poly (degree 2) | gpu | 0.6622 | 0.4357 | 1.1579 | 0.3703 | 4600.0000 |
| SVM poly (degree 3) | gpu | 0.8840 | 0.4353 | 1.2336 | 0.3665 | 4638.0000 |
| SVM rbf | gpu | 0.6782 | 0.4422 | 0.8923 | 0.1871 | 4806.0000 |
| SVM sigmoid | gpu | 0.2620 | 0.2555 | 0.7974 | 0.1229 | 4735.0000 |
| 1-NN | cpu | 1.0000 | 0.2926 | 0.0009 | 0.0654 | - |
| 3-NN | cpu | 0.5338 | 0.2855 | 0.0009 | 0.0300 | - |
| NCC | cpu | 0.2730 | 0.2795 | 0.0037 | 0.0011 | - |

