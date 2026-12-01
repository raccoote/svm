## Hyper-parameters

Dataset `cifar10`: 50000 training / 10000 test images, 10 classes, 3072 pixels -> 103 PCA components (90% of the variance). gamma='scale' = 0.000361; the gamma sweep uses C = 10.

| model | device | kernel | param | value | train_acc | test_acc | fit_time_s | predict_time_s | n_support_vectors |
|---|---|---|---|---|---|---|---|---|---|
| linear C=0.001 | gpu | linear | C | 0.0010 | 0.4190 | 0.4068 | 2.3793 | 0.0618 | - |
| linear C=0.01 | gpu | linear | C | 0.0100 | 0.4195 | 0.4078 | 2.1127 | 0.0562 | - |
| linear C=0.1 | gpu | linear | C | 0.1000 | 0.4195 | 0.4074 | 2.1665 | 0.0563 | - |
| linear C=1 | gpu | linear | C | 1.0000 | 0.4198 | 0.4082 | 2.1690 | 0.0561 | - |
| linear C=10 | gpu | linear | C | 10.0000 | 0.4198 | 0.4079 | 2.1517 | 0.0563 | - |
| rbf C=0.01 | gpu | rbf | C | 0.0100 | 0.3612 | 0.3658 | 1.9850 | 1.2004 | 49344.0000 |
| rbf C=0.1 | gpu | rbf | C | 0.1000 | 0.4792 | 0.4626 | 1.7671 | 0.8769 | 46644.0000 |
| rbf C=1 | gpu | rbf | C | 1.0000 | 0.6604 | 0.5407 | 2.1456 | 0.6803 | 43738.0000 |
| rbf C=10 | gpu | rbf | C | 10.0000 | 0.9294 | 0.5640 | 6.5544 | 0.6540 | 43691.0000 |
| rbf C=100 | gpu | rbf | C | 100.0000 | 0.9976 | 0.5474 | 11.0231 | 0.6365 | 43645.0000 |
| rbf gamma=3.6e-06 | gpu | rbf | gamma | 0.0000 | 0.4252 | 0.4235 | 1.8349 | 0.8019 | 46751.0000 |
| rbf gamma=3.6e-05 | gpu | rbf | gamma | 0.0000 | 0.5346 | 0.4985 | 2.4385 | 0.6555 | 43486.0000 |
| rbf gamma=0.00036 | gpu | rbf | gamma | 0.0004 | 0.9294 | 0.5640 | 6.5683 | 0.6547 | 43691.0000 |
| rbf gamma=0.0036 | gpu | rbf | gamma | 0.0036 | 1.0000 | 0.4065 | 4.4322 | 1.3207 | 49680.0000 |
| rbf gamma=0.036 | gpu | rbf | gamma | 0.0361 | 1.0000 | 0.1246 | 2.4823 | 1.4038 | 50000.0000 |
| poly degree=1 | gpu | poly | degree | 1.0000 | 0.4179 | 0.4099 | 3.8195 | 2.5080 | 45976.0000 |
| poly degree=2 | gpu | poly | degree | 2.0000 | 0.6065 | 0.5261 | 4.3377 | 1.9794 | 41975.0000 |
| poly degree=3 | gpu | poly | degree | 3.0000 | 0.7832 | 0.5528 | 8.5795 | 1.8819 | 41457.0000 |
| poly degree=4 | gpu | poly | degree | 4.0000 | 0.9107 | 0.5551 | 10.9708 | 1.8773 | 41596.0000 |
| poly degree=5 | gpu | poly | degree | 5.0000 | 0.9640 | 0.5385 | 11.7550 | 1.8818 | 41678.0000 |

