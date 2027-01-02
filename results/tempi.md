# Tempi di addestramento: NNAE contro AE classico

| dataset        |   configurazioni |   AE (s, mediana) |   NNAE (s, mediana) |   ricerca vicini (s, mediana) |   NNAE/AE (mediana) | NNAE/AE (25%-75%)   |
|:---------------|-----------------:|------------------:|--------------------:|------------------------------:|--------------------:|:--------------------|
| cardio         |               80 |             13.89 |               34    |                          0.07 |                2.53 | 2.3-2.9             |
| waveform_noise |               80 |             36.06 |               80.61 |                          0.22 |                2.16 | 2.0-2.4             |
| USPS           |               48 |             39.48 |              120.3  |                          0.62 |                3.27 | 2.9-3.9             |
| STL10          |               48 |            292.52 |             1142.1  |                         62.15 |                3.54 | 2.9-3.9             |
