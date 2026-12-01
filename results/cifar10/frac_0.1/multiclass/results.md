## One-vs-one vs one-vs-rest

Dataset `cifar10`: 5000 training / 10000 test images, 10 classes, 3072 pixels -> 100 PCA components (90% of the variance).

Note: sklearn's `SVC` always trains one-vs-one internally, so it should match `OneVsOneClassifier`. For the wrappers the support vectors are summed over all binary SVMs (a sample can be counted more than once).

| model | kernel | strategy | train_acc | test_acc | fit_time_s | predict_time_s | n_support_vectors | n_binary_svms |
|---|---|---|---|---|---|---|---|---|
| SVC (built-in, one-vs-one) linear | linear | SVC (built-in, one-vs-one) | 0.4748 | 0.3562 | 428.8283 | 1.5710 | 4532 | 45 |
| OneVsOneClassifier linear | linear | OneVsOneClassifier | 0.4704 | 0.3577 | 120.7321 | 12.0236 | 20209 | 45 |
| OneVsRestClassifier linear | linear | OneVsRestClassifier | 0.3974 | 0.3382 | 4726.6652 | 3.6735 | 11514 | 10 |
| SVC (built-in, one-vs-one) rbf | rbf | SVC (built-in, one-vs-one) | 0.6784 | 0.4416 | 1.5462 | 3.1324 | 4806 | 45 |
| OneVsOneClassifier rbf | rbf | OneVsOneClassifier | 0.6794 | 0.4408 | 1.0516 | 32.5951 | 28014 | 45 |
| OneVsRestClassifier rbf | rbf | OneVsRestClassifier | 0.8886 | 0.4530 | 2.5429 | 10.1148 | 17304 | 10 |

