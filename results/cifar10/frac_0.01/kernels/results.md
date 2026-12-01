## Kernels vs nearest neighbour / nearest centroid

Dataset `cifar10`: 500 training / 10000 test images, 10 classes, 3072 pixels -> 73 PCA components (90% of the variance).

| model | train_acc | test_acc | fit_time_s | predict_time_s | n_support_vectors |
|---|---|---|---|---|---|
| SVM linear | 1.0000 | 0.2756 | 0.0599 | 0.1740 | 475.0000 |
| SVM poly (degree 2) | 0.8220 | 0.3245 | 0.0189 | 0.1976 | 491.0000 |
| SVM poly (degree 3) | 0.9720 | 0.3154 | 0.0221 | 0.2112 | 491.0000 |
| SVM rbf | 0.7840 | 0.3399 | 0.0206 | 0.3259 | 497.0000 |
| SVM sigmoid | 0.3900 | 0.2937 | 0.0221 | 0.2987 | 494.0000 |
| 1-NN | 1.0000 | 0.2328 | 0.0007 | 0.0203 | - |
| 3-NN | 0.4980 | 0.2313 | 0.0008 | 0.0121 | - |
| NCC | 0.3540 | 0.2681 | 0.0014 | 0.0029 | - |

