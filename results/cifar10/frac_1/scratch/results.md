## From-scratch SVMs, binary problem

Binary problem airplane (+1) vs dog (-1): 10000 training / 2000 test images, 82 PCA components, 30 epochs.

| model | device | implementation | train_acc | test_acc | fit_time_s | predict_time_s | n_support_vectors |
|---|---|---|---|---|---|---|---|
| linear primal (SGD) | cpu | scratch | 0.8405 | 0.8375 | 0.9984 | 0.0001 | - |
| kernel dual (rbf) | cpu | scratch | 0.9362 | 0.9025 | 5.6488 | 0.0320 | 3570.0000 |
| kernel primal (rbf) | cpu | scratch | 0.8526 | 0.8560 | 8.6489 | 0.1096 | - |
| sklearn SVC linear | cpu | sklearn | 0.8470 | 0.8435 | 84.2859 | 0.1010 | 4003.0000 |
| sklearn SVC rbf | cpu | sklearn | 0.9364 | 0.9030 | 0.9087 | 0.2156 | 3532.0000 |

## From-scratch dual SVM, all kernels

Binary problem airplane (+1) vs dog (-1): 10000 training / 2000 test images, 82 PCA components, 30 epochs.

| model | device | kernel | implementation | train_acc | test_acc | fit_time_s | predict_time_s | n_support_vectors |
|---|---|---|---|---|---|---|---|---|
| scratch dual linear | cpu | linear | scratch | 0.7621 | 0.7625 | 1.5527 | 0.0219 | 8429 |
| sklearn SVC linear | cpu | linear | sklearn | 0.8470 | 0.8435 | 82.2328 | 0.1004 | 4003 |
| scratch dual poly | cpu | poly | scratch | 0.9632 | 0.9140 | 2.5837 | 0.0399 | 3016 |
| sklearn SVC poly | cpu | poly | sklearn | 0.9636 | 0.9120 | 0.8750 | 0.0841 | 2845 |
| scratch dual rbf | cpu | rbf | scratch | 0.9362 | 0.9025 | 4.9961 | 0.0366 | 3570 |
| sklearn SVC rbf | cpu | rbf | sklearn | 0.9364 | 0.9030 | 0.9305 | 0.2361 | 3532 |
| scratch dual sigmoid | cpu | sigmoid | scratch | 0.5943 | 0.5735 | 2.0631 | 0.0354 | 4083 |
| sklearn SVC sigmoid | cpu | sigmoid | sklearn | 0.5941 | 0.5735 | 1.5585 | 0.2460 | 4090 |

## From-scratch SVMs, all classes

All 10 classes, one-vs-rest: 10000 training / 10000 test images, 100 PCA components.

| model | device | train_acc | test_acc | fit_time_s | predict_time_s | n_support_vectors |
|---|---|---|---|---|---|---|
| linear primal (SGD), OvR | cpu | 0.3254 | 0.3043 | 10.1366 | 0.0363 | - |
| kernel dual (rbf), OvR | cpu | 0.8452 | 0.4810 | 48.0562 | 1.8567 | - |
| kernel primal (rbf), OvR | cpu | 0.2907 | 0.2758 | 73.4430 | 6.0587 | - |
| sklearn SVC rbf (OvO) | cpu | 0.6661 | 0.4685 | 3.0319 | 4.2693 | 9374.0000 |
| sklearn OneVsRest(SVC rbf) | cpu | 0.8455 | 0.4797 | 4.3605 | 11.7173 | 31129.0000 |

