# Analisi dell'indicatore Z su tutti i dataset

AUC = ROC-AUC di NNAE+KNRN, media sui seed. "Migliore" usa le etichette (oracolo).

| Dataset | Seed | Scelta da Z | AUC scelta | Migliore | AUC migliore | Rimpianto | Rango /16 | Mediana | Peggiore | ρ(Z, AUC KNRN) | ρ(Z, AUC RE) | AUC AE-RE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cardio | 5 | L=3, θ=0.8 | 0.963 | L=9, θ=0.8 | 0.968 | 0.006 | 3 | 0.944 | 0.915 | -0.76 | 0.85 | 0.806 |
| waveform_noise | 5 | L=7, θ=0.2 | 0.886 | L=3, θ=0.4 | 0.939 | 0.053 | 12 | 0.903 | 0.822 | 0.82 | -0.91 | 0.537 |
| USPS | 3 | L=5, θ=0.4 | 0.981 | L=7, θ=0.6 | 0.991 | 0.010 | 10 | 0.982 | 0.813 | 0.00 | -0.44 | 0.828 |
| fashion_mnist | 3 | L=3, θ=0.4 | 0.940 | L=5, θ=0.4 | 0.941 | 0.001 | 2 | 0.930 | 0.905 | -0.71 | nan | 0.812 |
| STL10 | 3 | L=5, θ=0.2 | 0.731 | L=3, θ=0.8 | 0.893 | 0.163 | 10 | 0.736 | 0.531 | -0.01 | 0.30 | 0.520 |
| waveform_senza_rumore | 5 | L=9, θ=0.4 | 0.930 | L=7, θ=0.8 | 0.947 | 0.017 | 11 | 0.934 | 0.900 | 0.66 | -0.90 | 0.555 |

## Quanto Z riesce a distinguere le strutture

| Dataset | Z minimo | Ampiezza relativa di Z | Rumore di Z tra seed | Rumore / ampiezza | Scelta seed per seed (L/θ) |
| --- | --- | --- | --- | --- | --- |
| cardio | 0.080 | 0.71 | 0.0067 | 0.06 | 3/0.8, 3/0.8, 3/0.8, 3/0.8, 3/0.8 |
| waveform_noise | 0.429 | 0.18 | 0.0216 | 0.25 | 3/0.2, 9/0.4, 5/0.2, 7/0.2, 9/0.4 |
| USPS | 0.150 | 0.66 | 0.0092 | 0.07 | 5/0.4, 7/0.6, 5/0.4 |
| fashion_mnist | 0.129 | 0.47 | 0.0069 | 0.09 | 3/0.4, 3/0.4, 3/0.4 |
| STL10 | 0.291 | 0.43 | 0.0078 | 0.05 | 7/0.2, 5/0.2, 5/0.2 |
| waveform_senza_rumore | 0.352 | 0.13 | 0.0097 | 0.20 | 9/0.4, 5/0.6, 5/0.4, 5/0.4, 9/0.2 |

AUC AE-RE = quanto il solo errore di ricostruzione di un AE classico separa gli outlier (media sulla griglia; 0.5 = a caso). Z presuppone che sia alta.
