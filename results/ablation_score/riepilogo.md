# Ablation dello score (struttura scelta da Z per seed, stessa rete per tutte le varianti)

## ROC-AUC

| metodo             | USPS          | cardio        | waveform_noise   |
|:-------------------|:--------------|:--------------|:-----------------|
| solo k-distance    | 0.969 ± 0.016 | 0.963 ± 0.005 | 0.757 ± 0.156    |
| solo errore        | 0.814 ± 0.014 | 0.684 ± 0.025 | 0.84 ± 0.033     |
| KNRN               | 0.984 ± 0.007 | 0.963 ± 0.004 | 0.787 ± 0.163    |
| somma normalizzata | 0.985 ± 0.002 | 0.96 ± 0.004  | 0.866 ± 0.031    |
| somma dei ranghi   | 0.927 ± 0.003 | 0.88 ± 0.013  | 0.864 ± 0.038    |

## PR-AUC

| metodo             | USPS          | cardio        | waveform_noise   |
|:-------------------|:--------------|:--------------|:-----------------|
| solo k-distance    | 0.862 ± 0.058 | 0.769 ± 0.034 | 0.526 ± 0.264    |
| solo errore        | 0.506 ± 0.042 | 0.219 ± 0.01  | 0.547 ± 0.032    |
| KNRN               | 0.876 ± 0.05  | 0.736 ± 0.027 | 0.546 ± 0.268    |
| somma normalizzata | 0.842 ± 0.019 | 0.7 ± 0.033   | 0.627 ± 0.07     |
| somma dei ranghi   | 0.731 ± 0.016 | 0.526 ± 0.019 | 0.612 ± 0.082    |

## Correlazione di Spearman tra KNRN e le sue parti

| dataset        |   rho_knrn_kd |   rho_knrn_re |   rho_kd_re |
|:---------------|--------------:|--------------:|------------:|
| USPS           |         0.969 |         0.575 |       0.396 |
| cardio         |         0.988 |         0.462 |       0.36  |
| waveform_noise |         0.929 |         0.527 |       0.269 |

## Sovrapposizione dei 10 vicini (spazio originale vs latente), AE classico e NNAE

| dataset        |   overlap_ae |   overlap_nnae |   overlap_ae_normali |   overlap_nnae_normali |   overlap_ae_anomali |   overlap_nnae_anomali | NNAE meglio (seed)   |
|:---------------|-------------:|---------------:|---------------------:|-----------------------:|---------------------:|-----------------------:|:---------------------|
| USPS           |        0.486 |          0.532 |                0.49  |                  0.535 |                0.45  |                  0.506 | 3/3                  |
| cardio         |        0.658 |          0.63  |                0.655 |                  0.622 |                0.689 |                  0.705 | 0/5                  |
| waveform_noise |        0.04  |          0.02  |                0.03  |                  0.016 |                0.128 |                  0.058 | 0/5                  |
