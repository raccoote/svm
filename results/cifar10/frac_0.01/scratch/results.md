## From-scratch SVMs, binary problem

Binary problem airplane (+1) vs dog (-1): 100 training / 2000 test images, 32 PCA components, 30 epochs.

| model | implementation | train_acc | test_acc | fit_time_s | predict_time_s | n_support_vectors |
|---|---|---|---|---|---|---|
| linear primal (SGD) | scratch | 0.8300 | 0.7890 | 0.0575 | 0.0001 | - |
| kernel dual (rbf) | scratch | 0.9200 | 0.8080 | 0.0628 | 0.0024 | 86.0000 |
| kernel primal (rbf) | scratch | 0.8400 | 0.8000 | 0.0355 | 0.0037 | - |
| sklearn SVC linear | sklearn | 0.9100 | 0.7115 | 0.1143 | 0.0021 | 49.0000 |
| sklearn SVC rbf | sklearn | 0.9200 | 0.8085 | 0.0012 | 0.0071 | 86.0000 |

## From-scratch dual SVM, all kernels

Binary problem airplane (+1) vs dog (-1): 100 training / 2000 test images, 32 PCA components, 30 epochs.

| model | kernel | implementation | train_acc | test_acc | fit_time_s | predict_time_s | n_support_vectors |
|---|---|---|---|---|---|---|---|
| scratch dual linear | linear | scratch | 0.7800 | 0.7295 | 0.0080 | 0.0004 | 73 |
| sklearn SVC linear | linear | sklearn | 0.9100 | 0.7115 | 0.1157 | 0.0021 | 49 |
| scratch dual poly | poly | scratch | 0.9800 | 0.7800 | 0.0074 | 0.0083 | 65 |
| sklearn SVC poly | poly | sklearn | 0.9800 | 0.7795 | 0.0016 | 0.0045 | 65 |
| scratch dual rbf | rbf | scratch | 0.9200 | 0.8080 | 0.0120 | 0.0035 | 86 |
| sklearn SVC rbf | rbf | sklearn | 0.9200 | 0.8085 | 0.0016 | 0.0107 | 86 |
| scratch dual sigmoid | sigmoid | scratch | 0.6900 | 0.6790 | 0.0102 | 0.0021 | 69 |
| sklearn SVC sigmoid | sigmoid | sklearn | 0.7100 | 0.6780 | 0.0017 | 0.0084 | 67 |

## From-scratch SVMs, all classes

All 10 classes, one-vs-rest: 500 training / 10000 test images, 73 PCA components.

| model | train_acc | test_acc | fit_time_s | predict_time_s | n_support_vectors |
|---|---|---|---|---|---|
| linear primal (SGD), OvR | 0.5600 | 0.3098 | 0.8321 | 0.0332 | - |
| kernel dual (rbf), OvR | 0.9720 | 0.3484 | 0.6560 | 0.3915 | - |
| kernel primal (rbf), OvR | 0.5140 | 0.2927 | 0.9419 | 0.8270 | - |
| sklearn SVC rbf (OvO) | 0.7840 | 0.3399 | 0.0296 | 0.3528 | 497.0000 |
| sklearn OneVsRest(SVC rbf) | 0.9740 | 0.3474 | 0.1646 | 1.3471 | 2368.0000 |

