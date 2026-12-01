## Kernels vs nearest neighbour / nearest centroid

Dataset `cifar10`: 5000 training / 10000 test images, 10 classes, 3072 pixels -> 100 PCA components (90% of the variance).

| model | train_acc | test_acc | fit_time_s | predict_time_s | n_support_vectors |
|---|---|---|---|---|---|
| SVM linear | 0.4748 | 0.3562 | 450.3283 | 1.7591 | 4532.0000 |
| SVM poly (degree 2) | 0.6678 | 0.4340 | 1.2713 | 1.8794 | 4600.0000 |
| SVM poly (degree 3) | 0.8846 | 0.4347 | 1.4669 | 1.9459 | 4636.0000 |
| SVM rbf | 0.6784 | 0.4416 | 1.4956 | 3.3116 | 4806.0000 |
| SVM sigmoid | 0.2680 | 0.2518 | 1.4387 | 2.9604 | 4634.0000 |
| 1-NN | 1.0000 | 0.2926 | 0.0015 | 0.1057 | - |
| 3-NN | 0.5338 | 0.2855 | 0.0014 | 0.0695 | - |
| NCC | 0.2730 | 0.2795 | 0.0065 | 0.0034 | - |

