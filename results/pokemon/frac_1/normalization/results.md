## Normalisation before PCA

Dataset `pokemon`: 1826 training / 783 test images, 50 classes, 12288 pixels.

| model | scaler | classifier | pca_components | train_acc | test_acc | fit_time_s | predict_time_s | n_support_vectors |
|---|---|---|---|---|---|---|---|---|
| SVM linear | none | none | SVM linear | 216 | 1.0000 | 0.5032 | 0.3688 | 0.1327 | 1769.0000 |
| SVM rbf | none | none | SVM rbf | 216 | 0.8352 | 0.4215 | 0.4191 | 0.2454 | 1818.0000 |
| 1-NN | none | none | 1-NN | 216 | 1.0000 | 0.3333 | 0.0012 | 0.0217 | - |
| NCC | none | none | NCC | 216 | 0.2377 | 0.1788 | 0.0106 | 0.0020 | - |
| SVM linear | minmax | minmax | SVM linear | 216 | 1.0000 | 0.5032 | 0.3900 | 0.1360 | 1769.0000 |
| SVM rbf | minmax | minmax | SVM rbf | 216 | 0.8352 | 0.4215 | 0.4492 | 0.2838 | 1818.0000 |
| 1-NN | minmax | minmax | 1-NN | 216 | 1.0000 | 0.3333 | 0.0012 | 0.0102 | - |
| NCC | minmax | minmax | NCC | 216 | 0.2377 | 0.1788 | 0.0051 | 0.0016 | - |
| SVM linear | standard | standard | SVM linear | 241 | 1.0000 | 0.5262 | 0.3628 | 0.1556 | 1763.0000 |
| SVM rbf | standard | standard | SVM rbf | 241 | 0.8702 | 0.4623 | 0.4243 | 0.3069 | 1815.0000 |
| 1-NN | standard | standard | 1-NN | 241 | 1.0000 | 0.3614 | 0.0012 | 0.0113 | - |
| NCC | standard | standard | NCC | 241 | 0.2727 | 0.2209 | 0.0052 | 0.0014 | - |
| SVM linear | l2 | l2 | SVM linear | 310 | 0.2563 | 0.1801 | 0.4283 | 0.1701 | 1825.0000 |
| SVM rbf | l2 | l2 | SVM rbf | 310 | 0.8554 | 0.3972 | 0.5050 | 0.3346 | 1815.0000 |
| 1-NN | l2 | l2 | 1-NN | 310 | 1.0000 | 0.3550 | 0.0013 | 0.0132 | - |
| NCC | l2 | l2 | NCC | 310 | 0.3423 | 0.2452 | 0.0065 | 0.0016 | - |

