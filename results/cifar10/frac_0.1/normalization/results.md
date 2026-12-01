## Normalisation before PCA

Dataset `cifar10`: 5000 training / 10000 test images, 10 classes, 3072 pixels.

| model | scaler | classifier | pca_components | train_acc | test_acc | fit_time_s | predict_time_s | n_support_vectors |
|---|---|---|---|---|---|---|---|---|
| SVM linear | none | none | SVM linear | 97 | 0.4696 | 0.3571 | 21.6279 | 1.5789 | 4528.0000 |
| SVM rbf | none | none | SVM rbf | 97 | 0.6698 | 0.4417 | 1.3565 | 3.3135 | 4804.0000 |
| 1-NN | none | none | 1-NN | 97 | 1.0000 | 0.2888 | 0.0014 | 0.0772 | - |
| NCC | none | none | NCC | 97 | 0.2714 | 0.2769 | 0.0057 | 0.0026 | - |
| SVM linear | minmax | minmax | SVM linear | 97 | 0.4696 | 0.3571 | 21.5693 | 1.4859 | 4528.0000 |
| SVM rbf | minmax | minmax | SVM rbf | 97 | 0.6698 | 0.4417 | 1.2716 | 3.1366 | 4804.0000 |
| 1-NN | minmax | minmax | 1-NN | 97 | 1.0000 | 0.2888 | 0.0015 | 0.0574 | - |
| NCC | minmax | minmax | NCC | 97 | 0.2714 | 0.2769 | 0.0060 | 0.0027 | - |
| SVM linear | standard | standard | SVM linear | 100 | 0.4748 | 0.3562 | 429.0029 | 1.5708 | 4532.0000 |
| SVM rbf | standard | standard | SVM rbf | 100 | 0.6784 | 0.4416 | 1.3625 | 3.0729 | 4806.0000 |
| 1-NN | standard | standard | 1-NN | 100 | 1.0000 | 0.2926 | 0.0014 | 0.0906 | - |
| NCC | standard | standard | NCC | 100 | 0.2730 | 0.2795 | 0.0061 | 0.0030 | - |
| SVM linear | l2 | l2 | SVM linear | 143 | 0.4014 | 0.3616 | 1.4857 | 2.5794 | 4874.0000 |
| SVM rbf | l2 | l2 | SVM rbf | 143 | 0.7304 | 0.4419 | 1.8309 | 5.8990 | 4797.0000 |
| 1-NN | l2 | l2 | 1-NN | 143 | 1.0000 | 0.3046 | 0.0016 | 0.0746 | - |
| NCC | l2 | l2 | NCC | 143 | 0.3220 | 0.3042 | 0.0067 | 0.0036 | - |

