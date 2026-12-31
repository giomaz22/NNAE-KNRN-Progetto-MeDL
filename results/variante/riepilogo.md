# Variante con vicini pesati dall'errore di ricostruzione

Struttura per seed = quella scelta da Z nella replica. ROC-AUC di NNAE+KNRN, media ± std sui seed.

## ROC-AUC

| nome                   | USPS          | cardio        | waveform_noise   |
|:-----------------------|:--------------|:--------------|:-----------------|
| originale              | 0.984 ± 0.007 | 0.963 ± 0.004 | 0.787 ± 0.163    |
| uniforme               | 0.987 ± 0.003 | 0.964 ± 0.006 | 0.936 ± 0.011    |
| permutati              | 0.983 ± 0.006 | 0.964 ± 0.006 | 0.931 ± 0.013    |
| errore τ×0.25          | 0.947 ± 0.005 | 0.905 ± 0.021 | 0.734 ± 0.131    |
| errore τ×0.5           | 0.976 ± 0.006 | 0.94 ± 0.009  | 0.947 ± 0.003    |
| errore τ×1             | 0.986 ± 0.006 | 0.955 ± 0.008 | 0.936 ± 0.008    |
| errore τ×2             | 0.988 ± 0.005 | 0.963 ± 0.005 | 0.912 ± 0.019    |
| errore τ×4             | 0.983 ± 0.01  | 0.965 ± 0.005 | 0.875 ± 0.053    |
| errore (τ scelto da Z) | 0.978 ± 0.004 | 0.946 ± 0.03  | 0.866 ± 0.043    |

## PR-AUC

| nome                   | USPS          | cardio        | waveform_noise   |
|:-----------------------|:--------------|:--------------|:-----------------|
| originale              | 0.876 ± 0.05  | 0.736 ± 0.027 | 0.546 ± 0.268    |
| uniforme               | 0.876 ± 0.039 | 0.728 ± 0.047 | 0.823 ± 0.042    |
| permutati              | 0.845 ± 0.069 | 0.73 ± 0.048  | 0.815 ± 0.047    |
| errore τ×0.25          | 0.643 ± 0.008 | 0.581 ± 0.041 | 0.416 ± 0.304    |
| errore τ×0.5           | 0.785 ± 0.045 | 0.647 ± 0.033 | 0.866 ± 0.009    |
| errore τ×1             | 0.875 ± 0.067 | 0.697 ± 0.047 | 0.826 ± 0.029    |
| errore τ×2             | 0.909 ± 0.03  | 0.742 ± 0.04  | 0.777 ± 0.053    |
| errore τ×4             | 0.887 ± 0.059 | 0.758 ± 0.037 | 0.705 ± 0.103    |
| errore (τ scelto da Z) | 0.825 ± 0.026 | 0.695 ± 0.089 | 0.69 ± 0.065     |

## Differenza rispetto all'originale (stesso seed), media e seed migliorati

| variante               |    USPS |   cardio |   waveform_noise |
|:-----------------------|--------:|---------:|-----------------:|
| uniforme               |  0.0023 |   0.0009 |           0.1483 |
| permutati              | -0.001  |   0.0013 |           0.1441 |
| errore τ×0.25          | -0.0374 |  -0.0576 |          -0.0527 |
| errore τ×0.5           | -0.0082 |  -0.0231 |           0.1598 |
| errore τ×1             |  0.0012 |  -0.0076 |           0.1492 |
| errore τ×2             |  0.0037 |   0.0004 |           0.1246 |
| errore τ×4             | -0.0015 |   0.002  |           0.0881 |
| errore (τ scelto da Z) | -0.006  |  -0.0163 |           0.079  |

| variante               | USPS   | cardio   | waveform_noise   |
|:-----------------------|:-------|:---------|:-----------------|
| uniforme               | 2/3    | 3/5      | 5/5              |
| permutati              | 1/3    | 3/5      | 5/5              |
| errore τ×0.25          | 0/3    | 0/5      | 2/5              |
| errore τ×0.5           | 0/3    | 0/5      | 5/5              |
| errore τ×1             | 1/3    | 1/5      | 5/5              |
| errore τ×2             | 3/3    | 3/5      | 4/5              |
| errore τ×4             | 2/3    | 4/5      | 4/5              |
| errore (τ scelto da Z) | 0/3    | 1/5      | 4/5              |

Wilcoxon errore τ×1 vs originale su 13 coppie (dataset, seed): p = 0.273.

Wilcoxon errore (τ scelto da Z) vs originale su 13 coppie (dataset, seed): p = 0.839.

Wilcoxon uniforme vs originale su 13 coppie (dataset, seed): p = 0.021.

## Diagnosi dei pesi (vicini anomali penalizzati?)

|                          |   peso_medio |   peso_vicini_normali |   peso_vicini_anomali |   auc_peso |   frac_vicini_anomali |
|:-------------------------|-------------:|----------------------:|----------------------:|-----------:|----------------------:|
| ('USPS', 0.25)           |        0.078 |                 0.083 |                 0.025 |      0.852 |                 0.084 |
| ('USPS', 0.5)            |        0.238 |                 0.253 |                 0.074 |      0.852 |                 0.084 |
| ('USPS', 1.0)            |        0.453 |                 0.479 |                 0.174 |      0.852 |                 0.084 |
| ('USPS', 2.0)            |        0.653 |                 0.681 |                 0.351 |      0.852 |                 0.084 |
| ('USPS', 4.0)            |        0.799 |                 0.821 |                 0.563 |      0.852 |                 0.084 |
| ('cardio', 0.25)         |        0.085 |                 0.092 |                 0.016 |      0.808 |                 0.085 |
| ('cardio', 0.5)          |        0.224 |                 0.239 |                 0.068 |      0.808 |                 0.085 |
| ('cardio', 1.0)          |        0.417 |                 0.438 |                 0.189 |      0.808 |                 0.085 |
| ('cardio', 2.0)          |        0.61  |                 0.632 |                 0.37  |      0.808 |                 0.085 |
| ('cardio', 4.0)          |        0.763 |                 0.781 |                 0.563 |      0.808 |                 0.085 |
| ('waveform_noise', 0.25) |        0.059 |                 0.06  |                 0.048 |      0.573 |                 0.078 |
| ('waveform_noise', 0.5)  |        0.229 |                 0.231 |                 0.208 |      0.573 |                 0.078 |
| ('waveform_noise', 1.0)  |        0.471 |                 0.473 |                 0.449 |      0.573 |                 0.078 |
| ('waveform_noise', 2.0)  |        0.683 |                 0.685 |                 0.667 |      0.573 |                 0.078 |
| ('waveform_noise', 4.0)  |        0.826 |                 0.827 |                 0.816 |      0.573 |                 0.078 |

τ scelto da Z (numero di seed per moltiplicatore):

| dataset        |   0.25 |   0.5 |   1.0 |   2.0 |   4.0 |
|:---------------|-------:|------:|------:|------:|------:|
| USPS           |      0 |     1 |     1 |     0 |     1 |
| cardio         |      1 |     1 |     2 |     0 |     1 |
| waveform_noise |      1 |     0 |     0 |     1 |     3 |
