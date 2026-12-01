## Hyper-parameters

Dataset `pokemon`: 1826 training / 783 test images, 50 classes, 12288 pixels -> 241 PCA components (90% of the variance). gamma='scale' = 9.04e-05; the gamma sweep uses C = 10.

| model | kernel | param | value | train_acc | test_acc | fit_time_s | predict_time_s | n_support_vectors |
|---|---|---|---|---|---|---|---|---|
| linear C=0.001 | linear | C | 0.0010 | 0.9901 | 0.5415 | 0.3595 | 0.1345 | 1766 |
| linear C=0.01 | linear | C | 0.0100 | 1.0000 | 0.5262 | 0.3375 | 0.1345 | 1763 |
| linear C=0.1 | linear | C | 0.1000 | 1.0000 | 0.5262 | 0.3356 | 0.1340 | 1763 |
| linear C=1 | linear | C | 1.0000 | 1.0000 | 0.5262 | 0.3358 | 0.1374 | 1763 |
| linear C=10 | linear | C | 10.0000 | 1.0000 | 0.5262 | 0.3558 | 0.1339 | 1763 |
| rbf C=0.01 | rbf | C | 0.0100 | 0.0252 | 0.0255 | 0.4236 | 0.2751 | 1826 |
| rbf C=0.1 | rbf | C | 0.1000 | 0.0613 | 0.0587 | 0.4375 | 0.2890 | 1826 |
| rbf C=1 | rbf | C | 1.0000 | 0.8702 | 0.4623 | 0.4265 | 0.2682 | 1815 |
| rbf C=10 | rbf | C | 10.0000 | 1.0000 | 0.5504 | 0.4624 | 0.2706 | 1816 |
| rbf C=100 | rbf | C | 100.0000 | 1.0000 | 0.5504 | 0.4647 | 0.2657 | 1816 |
| rbf gamma=9e-07 | rbf | gamma | 0.0000 | 0.2963 | 0.2363 | 0.3839 | 0.2645 | 1825 |
| rbf gamma=9e-06 | rbf | gamma | 0.0000 | 0.8527 | 0.4968 | 0.3167 | 0.3006 | 1795 |
| rbf gamma=9e-05 | rbf | gamma | 0.0001 | 1.0000 | 0.5504 | 0.4614 | 0.2962 | 1816 |
| rbf gamma=0.0009 | rbf | gamma | 0.0009 | 1.0000 | 0.1494 | 0.4848 | 0.2963 | 1824 |
| rbf gamma=0.009 | rbf | gamma | 0.0090 | 1.0000 | 0.0345 | 0.5031 | 0.3109 | 1825 |
| poly degree=1 | poly | degree | 1.0000 | 0.7010 | 0.4534 | 0.2876 | 0.1403 | 1799 |
| poly degree=2 | poly | degree | 2.0000 | 0.9491 | 0.5390 | 0.3188 | 0.1393 | 1784 |
| poly degree=3 | poly | degree | 3.0000 | 0.9978 | 0.5390 | 0.3583 | 0.1391 | 1778 |
| poly degree=4 | poly | degree | 4.0000 | 0.9995 | 0.5147 | 0.3737 | 0.1399 | 1767 |
| poly degree=5 | poly | degree | 5.0000 | 1.0000 | 0.4943 | 0.3865 | 0.1468 | 1764 |

