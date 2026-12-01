## Kernels vs nearest neighbour / nearest centroid

Dataset `cifar10`: 50000 training / 10000 test images, 10 classes, 3072 pixels -> 103 PCA components (90% of the variance).

| model | device | train_acc | test_acc | fit_time_s | predict_time_s | n_support_vectors |
|---|---|---|---|---|---|---|
| SVM linear | gpu | 0.4196 | 0.4078 | 2.5106 | 0.0618 | - |
| SVM poly (degree 2) | gpu | 0.6065 | 0.5261 | 4.4437 | 2.1041 | 41975.0000 |
| SVM poly (degree 3) | gpu | 0.7832 | 0.5528 | 8.7736 | 2.0050 | 41457.0000 |
| SVM rbf | gpu | 0.6604 | 0.5407 | 2.2097 | 0.7210 | 43738.0000 |
| SVM sigmoid | gpu | 0.2326 | 0.2368 | 1.2262 | 0.3015 | 45274.0000 |
| 1-NN | cpu | 1.0000 | 0.3861 | 0.0066 | 0.3254 | - |
| 3-NN | cpu | 0.6209 | 0.3663 | 0.0058 | 0.2906 | - |
| NCC | cpu | 0.2712 | 0.2807 | 0.0439 | 0.0018 | - |

