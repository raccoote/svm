## From-scratch SVMs, binary problem

Binary problem Charmander (+1) vs Exeggutor (-1): 71 training / 30 test images, 34 PCA components, 30 epochs.

| model | implementation | train_acc | test_acc | fit_time_s | predict_time_s | n_support_vectors |
|---|---|---|---|---|---|---|
| linear primal (SGD) | scratch | 1.0000 | 0.9333 | 0.0364 | 0.0000 | - |
| kernel dual (rbf) | scratch | 0.9859 | 0.9000 | 0.0197 | 0.0001 | 49.0000 |
| kernel primal (rbf) | scratch | 0.9155 | 0.8333 | 0.0360 | 0.0001 | - |
| sklearn SVC linear | sklearn | 1.0000 | 0.9333 | 0.0011 | 0.0002 | 23.0000 |
| sklearn SVC rbf | sklearn | 0.9859 | 0.9000 | 0.0010 | 0.0003 | 49.0000 |

## From-scratch dual SVM, all kernels

Binary problem Charmander (+1) vs Exeggutor (-1): 71 training / 30 test images, 34 PCA components, 30 epochs.

| model | kernel | implementation | train_acc | test_acc | fit_time_s | predict_time_s | n_support_vectors |
|---|---|---|---|---|---|---|---|
| scratch dual linear | linear | scratch | 1.0000 | 0.9333 | 0.0048 | 0.0000 | 21 |
| sklearn SVC linear | linear | sklearn | 1.0000 | 0.9333 | 0.0010 | 0.0002 | 23 |
| scratch dual poly | poly | scratch | 1.0000 | 0.9333 | 0.0055 | 0.0001 | 35 |
| sklearn SVC poly | poly | sklearn | 1.0000 | 0.9333 | 0.0010 | 0.0002 | 35 |
| scratch dual rbf | rbf | scratch | 0.9859 | 0.9000 | 0.0054 | 0.0001 | 49 |
| sklearn SVC rbf | rbf | sklearn | 0.9859 | 0.9000 | 0.0011 | 0.0002 | 49 |
| scratch dual sigmoid | sigmoid | scratch | 0.9155 | 0.8667 | 0.0197 | 0.0001 | 45 |
| sklearn SVC sigmoid | sigmoid | sklearn | 0.7465 | 0.5667 | 0.0012 | 0.0002 | 29 |

## From-scratch SVMs, all classes

All 50 classes, one-vs-rest: 1826 training / 783 test images, 241 PCA components.

| model | train_acc | test_acc | fit_time_s | predict_time_s | n_support_vectors |
|---|---|---|---|---|---|
| linear primal (SGD), OvR | 0.7667 | 0.4151 | 17.1358 | 0.0046 | - |
| kernel dual (rbf), OvR | 0.9918 | 0.5326 | 8.8643 | 0.1930 | - |
| kernel primal (rbf), OvR | 0.3100 | 0.2222 | 20.9171 | 1.2715 | - |
| sklearn SVC rbf (OvO) | 0.8702 | 0.4623 | 0.4396 | 0.2615 | 1815.0000 |
| sklearn OneVsRest(SVC rbf) | 0.9918 | 0.5326 | 1.2539 | 1.6610 | 12541.0000 |

