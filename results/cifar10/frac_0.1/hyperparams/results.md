## Hyper-parameters

Dataset `cifar10`: 5000 training / 10000 test images, 10 classes, 3072 pixels -> 100 PCA components (90% of the variance). gamma='scale' = 0.000362; the gamma sweep uses C = 10.

| model | kernel | param | value | train_acc | test_acc | fit_time_s | predict_time_s | n_support_vectors |
|---|---|---|---|---|---|---|---|---|
| linear C=0.001 | linear | C | 0.0010 | 0.4480 | 0.3735 | 1.1139 | 1.7653 | 4655 |
| linear C=0.01 | linear | C | 0.0100 | 0.4700 | 0.3595 | 3.6980 | 1.9320 | 4568 |
| linear C=0.1 | linear | C | 0.1000 | 0.4730 | 0.3578 | 41.3797 | 1.6900 | 4534 |
| linear C=1 | linear | C | 1.0000 | 0.4748 | 0.3562 | 448.8515 | 1.6943 | 4532 |
| linear C=10 | linear | C | 10.0000 | 0.4758 | 0.3562 | 4092.6100 | 1.6027 | 4534 |
| rbf C=0.01 | rbf | C | 0.0100 | 0.3278 | 0.3189 | 1.8370 | 3.4766 | 5000 |
| rbf C=0.1 | rbf | C | 0.1000 | 0.3974 | 0.3617 | 1.5067 | 3.4387 | 4949 |
| rbf C=1 | rbf | C | 1.0000 | 0.6784 | 0.4416 | 1.2688 | 3.3315 | 4806 |
| rbf C=10 | rbf | C | 10.0000 | 0.9784 | 0.4381 | 1.8754 | 3.3320 | 4812 |
| rbf C=100 | rbf | C | 100.0000 | 1.0000 | 0.4271 | 2.0085 | 3.3585 | 4820 |
| rbf gamma=3.6e-06 | rbf | gamma | 0.0000 | 0.3996 | 0.3681 | 1.3143 | 3.3813 | 4874 |
| rbf gamma=3.6e-05 | rbf | gamma | 0.0000 | 0.5278 | 0.4199 | 1.1822 | 3.2307 | 4659 |
| rbf gamma=0.00036 | rbf | gamma | 0.0004 | 0.9784 | 0.4382 | 1.8824 | 3.3513 | 4812 |
| rbf gamma=0.0036 | rbf | gamma | 0.0036 | 1.0000 | 0.3040 | 2.1915 | 3.4688 | 4998 |
| rbf gamma=0.036 | rbf | gamma | 0.0362 | 1.0000 | 0.1094 | 1.8805 | 3.5310 | 5000 |
| poly degree=1 | poly | degree | 1.0000 | 0.4290 | 0.3762 | 1.0493 | 1.7925 | 4743 |
| poly degree=2 | poly | degree | 2.0000 | 0.6678 | 0.4340 | 1.0638 | 1.7693 | 4600 |
| poly degree=3 | poly | degree | 3.0000 | 0.8846 | 0.4347 | 1.2305 | 1.7101 | 4636 |
| poly degree=4 | poly | degree | 4.0000 | 0.9630 | 0.4256 | 1.4047 | 1.7962 | 4633 |
| poly degree=5 | poly | degree | 5.0000 | 0.9882 | 0.4191 | 1.4993 | 1.7921 | 4662 |

