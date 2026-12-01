## From-scratch SVMs, binary problem

Binary problem airplane (+1) vs dog (-1): 1000 training / 2000 test images, 73 PCA components, 30 epochs.

| model | implementation | train_acc | test_acc | fit_time_s | predict_time_s | n_support_vectors |
|---|---|---|---|---|---|---|
| linear primal (SGD) | scratch | 0.8570 | 0.8255 | 0.1681 | 0.0001 | - |
| kernel dual (rbf) | scratch | 0.9250 | 0.8615 | 0.3177 | 0.0159 | 518.0000 |
| kernel primal (rbf) | scratch | 0.8450 | 0.8415 | 0.3559 | 0.0308 | - |
| sklearn SVC linear | sklearn | 0.8560 | 0.8250 | 6.4891 | 0.0209 | 389.0000 |
| sklearn SVC rbf | sklearn | 0.9250 | 0.8620 | 0.0248 | 0.0615 | 517.0000 |

## From-scratch dual SVM, all kernels

Binary problem airplane (+1) vs dog (-1): 1000 training / 2000 test images, 73 PCA components, 30 epochs.

| model | kernel | implementation | train_acc | test_acc | fit_time_s | predict_time_s | n_support_vectors |
|---|---|---|---|---|---|---|---|
| scratch dual linear | linear | scratch | 0.7730 | 0.7540 | 0.1346 | 0.0024 | 784 |
| sklearn SVC linear | linear | sklearn | 0.8560 | 0.8250 | 6.4914 | 0.0208 | 389 |
| scratch dual poly | poly | scratch | 0.9810 | 0.8670 | 0.1183 | 0.0227 | 439 |
| sklearn SVC poly | poly | sklearn | 0.9790 | 0.8675 | 0.0352 | 0.0392 | 427 |
| scratch dual rbf | rbf | scratch | 0.9250 | 0.8615 | 0.1063 | 0.0196 | 518 |
| sklearn SVC rbf | rbf | sklearn | 0.9250 | 0.8620 | 0.0372 | 0.0769 | 517 |
| scratch dual sigmoid | sigmoid | scratch | 0.6970 | 0.7010 | 0.0869 | 0.0099 | 359 |
| sklearn SVC sigmoid | sigmoid | sklearn | 0.6100 | 0.5975 | 0.0368 | 0.0598 | 421 |

## From-scratch SVMs, all classes

All 10 classes, one-vs-rest: 5000 training / 10000 test images, 100 PCA components.

| model | train_acc | test_acc | fit_time_s | predict_time_s | n_support_vectors |
|---|---|---|---|---|---|
| linear primal (SGD), OvR | 0.3028 | 0.2543 | 10.4726 | 0.0068 | - |
| kernel dual (rbf), OvR | 0.8868 | 0.4517 | 14.7483 | 2.7814 | - |
| kernel primal (rbf), OvR | 0.3370 | 0.3024 | 28.1694 | 7.0166 | - |
| sklearn SVC rbf (OvO) | 0.6784 | 0.4416 | 1.3024 | 3.1014 | 4806.0000 |
| sklearn OneVsRest(SVC rbf) | 0.8886 | 0.4530 | 2.5843 | 10.2200 | 17304.0000 |

