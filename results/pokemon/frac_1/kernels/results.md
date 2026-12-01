## Kernels vs nearest neighbour / nearest centroid

Dataset `pokemon`: 1826 training / 783 test images, 50 classes, 12288 pixels -> 241 PCA components (90% of the variance).

| model | train_acc | test_acc | fit_time_s | predict_time_s | n_support_vectors |
|---|---|---|---|---|---|
| SVM linear | 1.0000 | 0.5262 | 0.3225 | 0.1347 | 1763.0000 |
| SVM poly (degree 2) | 0.9491 | 0.5390 | 0.3314 | 0.1462 | 1784.0000 |
| SVM poly (degree 3) | 0.9978 | 0.5390 | 0.3641 | 0.1427 | 1778.0000 |
| SVM rbf | 0.8702 | 0.4623 | 0.4219 | 0.2871 | 1815.0000 |
| SVM sigmoid | 0.4502 | 0.3487 | 0.3740 | 0.1875 | 1815.0000 |
| 1-NN | 1.0000 | 0.3614 | 0.0012 | 0.0313 | - |
| 3-NN | 0.6139 | 0.2963 | 0.0013 | 0.0114 | - |
| NCC | 0.2727 | 0.2209 | 0.0051 | 0.0014 | - |

