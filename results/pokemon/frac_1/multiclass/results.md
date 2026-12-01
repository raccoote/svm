## One-vs-one vs one-vs-rest

Dataset `pokemon`: 1826 training / 783 test images, 50 classes, 12288 pixels -> 241 PCA components (90% of the variance).

Note: sklearn's `SVC` always trains one-vs-one internally, so it should match `OneVsOneClassifier`. For the wrappers the support vectors are summed over all binary SVMs (a sample can be counted more than once).

| model | kernel | strategy | train_acc | test_acc | fit_time_s | predict_time_s | n_support_vectors | n_binary_svms |
|---|---|---|---|---|---|---|---|---|
| SVC (built-in, one-vs-one) linear | linear | SVC (built-in, one-vs-one) | 1.0000 | 0.5262 | 0.3668 | 0.1303 | 1763 | 1225 |
| OneVsOneClassifier linear | linear | OneVsOneClassifier | 1.0000 | 0.5172 | 0.7410 | 4.1610 | 42092 | 1225 |
| OneVsRestClassifier linear | linear | OneVsRestClassifier | 1.0000 | 0.3167 | 1.1796 | 0.5257 | 7310 | 50 |
| SVC (built-in, one-vs-one) rbf | rbf | SVC (built-in, one-vs-one) | 0.8702 | 0.4623 | 0.4162 | 0.2758 | 1815 | 1225 |
| OneVsOneClassifier rbf | rbf | OneVsOneClassifier | 0.8773 | 0.4559 | 0.8387 | 17.3189 | 73285 | 1225 |
| OneVsRestClassifier rbf | rbf | OneVsRestClassifier | 0.9918 | 0.5326 | 1.5279 | 1.8338 | 12541 | 50 |

