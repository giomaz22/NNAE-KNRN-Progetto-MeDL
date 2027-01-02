# Test di Wilcoxon: NNAE+KNRN contro le baseline (ROC-AUC, coppie appaiate, due code, Holm)

| insieme                     | baseline         |   n coppie |   AUC KNRN |   AUC baseline |   differenza media | KNRN vince   |      p |   p (Holm) | esito                            |
|:----------------------------|:-----------------|-----------:|-----------:|---------------:|-------------------:|:-------------|-------:|-----------:|:---------------------------------|
| replica (4 dataset × seed)  | kNN              |         16 |     0.8986 |         0.8447 |             0.0539 | 16/16        | 0      |     0.0002 | KNRN meglio                      |
| replica (4 dataset × seed)  | Isolation Forest |         16 |     0.8986 |         0.835  |             0.0636 | 15/16        | 0.0001 |     0.0002 | KNRN meglio                      |
| replica (4 dataset × seed)  | AutoEncoder-RE   |         16 |     0.8986 |         0.6631 |             0.2355 | 16/16        | 0      |     0.0002 | KNRN meglio                      |
| replica (4 dataset × seed)  | AE+kNN           |         16 |     0.8986 |         0.8759 |             0.0227 | 10/16        | 0.5619 |     0.5619 | nessuna differenza significativa |
| replica (4 dataset × seed)  | NNAE+kNN         |         16 |     0.8986 |         0.8889 |             0.0096 | 11/16        | 0.0076 |     0.0153 | KNRN meglio                      |
| HAR, tutti i 108 scenari    | kNN              |        108 |     0.5889 |         0.6149 |            -0.026  | 52/108       | 0.5419 |     1      | nessuna differenza significativa |
| HAR, tutti i 108 scenari    | Isolation Forest |        108 |     0.5889 |         0.5893 |            -0.0003 | 51/108       | 0.883  |     1      | nessuna differenza significativa |
| HAR, tutti i 108 scenari    | AutoEncoder-RE   |        108 |     0.5889 |         0.5645 |             0.0244 | 58/108       | 0.1659 |     0.6637 | nessuna differenza significativa |
| HAR, tutti i 108 scenari    | AE+kNN           |        108 |     0.5889 |         0.5869 |             0.002  | 64/108       | 0.1194 |     0.5972 | nessuna differenza significativa |
| HAR, tutti i 108 scenari    | NNAE+kNN         |        108 |     0.5889 |         0.5884 |             0.0006 | 56/108       | 0.9073 |     1      | nessuna differenza significativa |
| HAR, anomalie dinamiche     | kNN              |         54 |     0.6458 |         0.7685 |            -0.1227 | 7/54         | 0      |     0      | KNRN peggio                      |
| HAR, anomalie dinamiche     | Isolation Forest |         54 |     0.6458 |         0.8184 |            -0.1726 | 2/54         | 0      |     0      | KNRN peggio                      |
| HAR, anomalie dinamiche     | AutoEncoder-RE   |         54 |     0.6458 |         0.7603 |            -0.1145 | 12/54        | 0      |     0      | KNRN peggio                      |
| HAR, anomalie dinamiche     | AE+kNN           |         54 |     0.6458 |         0.6166 |             0.0292 | 28/54        | 0.7533 |     0.7533 | nessuna differenza significativa |
| HAR, anomalie dinamiche     | NNAE+kNN         |         54 |     0.6458 |         0.6183 |             0.0275 | 50/54        | 0      |     0      | KNRN meglio                      |
| HAR, anomalie statiche      | kNN              |         54 |     0.5321 |         0.4613 |             0.0708 | 45/54        | 0      |     0.0001 | KNRN meglio                      |
| HAR, anomalie statiche      | Isolation Forest |         54 |     0.5321 |         0.3601 |             0.172  | 49/54        | 0      |     0      | KNRN meglio                      |
| HAR, anomalie statiche      | AutoEncoder-RE   |         54 |     0.5321 |         0.3687 |             0.1634 | 46/54        | 0      |     0      | KNRN meglio                      |
| HAR, anomalie statiche      | AE+kNN           |         54 |     0.5321 |         0.5573 |            -0.0252 | 36/54        | 0.1122 |     0.1122 | nessuna differenza significativa |
| HAR, anomalie statiche      | NNAE+kNN         |         54 |     0.5321 |         0.5584 |            -0.0263 | 6/54         | 0      |     0      | KNRN peggio                      |
| contaminazione, USPS        | kNN              |         30 |     0.9738 |         0.9559 |             0.0178 | 27/30        | 0      |     0      | KNRN meglio                      |
| contaminazione, USPS        | Isolation Forest |         30 |     0.9738 |         0.9345 |             0.0393 | 27/30        | 0      |     0      | KNRN meglio                      |
| contaminazione, USPS        | AutoEncoder-RE   |         30 |     0.9738 |         0.8944 |             0.0793 | 23/30        | 0      |     0      | KNRN meglio                      |
| contaminazione, USPS        | AE+kNN           |         30 |     0.9738 |         0.9024 |             0.0713 | 30/30        | 0      |     0      | KNRN meglio                      |
| contaminazione, USPS        | NNAE+kNN         |         30 |     0.9738 |         0.9139 |             0.0598 | 30/30        | 0      |     0      | KNRN meglio                      |
| contaminazione ≥10%, USPS   | kNN              |         10 |     0.9741 |         0.9451 |             0.029  | 10/10        | 0.002  |     0.0098 | KNRN meglio                      |
| contaminazione ≥10%, USPS   | Isolation Forest |         10 |     0.9741 |         0.8789 |             0.0952 | 10/10        | 0.002  |     0.0098 | KNRN meglio                      |
| contaminazione ≥10%, USPS   | AutoEncoder-RE   |         10 |     0.9741 |         0.8113 |             0.1628 | 10/10        | 0.002  |     0.0098 | KNRN meglio                      |
| contaminazione ≥10%, USPS   | AE+kNN           |         10 |     0.9741 |         0.8969 |             0.0772 | 10/10        | 0.002  |     0.0098 | KNRN meglio                      |
| contaminazione ≥10%, USPS   | NNAE+kNN         |         10 |     0.9741 |         0.9415 |             0.0326 | 10/10        | 0.002  |     0.0098 | KNRN meglio                      |
| contaminazione, cardio      | kNN              |         30 |     0.9575 |         0.9635 |            -0.0061 | 8/30         | 0.0028 |     0.0028 | KNRN peggio                      |
| contaminazione, cardio      | Isolation Forest |         30 |     0.9575 |         0.9366 |             0.0208 | 25/30        | 0.0002 |     0.0006 | KNRN meglio                      |
| contaminazione, cardio      | AutoEncoder-RE   |         30 |     0.9575 |         0.8309 |             0.1265 | 28/30        | 0      |     0      | KNRN meglio                      |
| contaminazione, cardio      | AE+kNN           |         30 |     0.9575 |         0.9409 |             0.0165 | 21/30        | 0.0003 |     0.0006 | KNRN meglio                      |
| contaminazione, cardio      | NNAE+kNN         |         30 |     0.9575 |         0.933  |             0.0245 | 24/30        | 0      |     0      | KNRN meglio                      |
| contaminazione ≥10%, cardio | kNN              |         10 |     0.9539 |         0.958  |            -0.004  | 4/10         | 0.4199 |     0.8398 | nessuna differenza significativa |
| contaminazione ≥10%, cardio | Isolation Forest |         10 |     0.9539 |         0.909  |             0.0449 | 9/10         | 0.0039 |     0.0156 | KNRN meglio                      |
| contaminazione ≥10%, cardio | AutoEncoder-RE   |         10 |     0.9539 |         0.7204 |             0.2335 | 10/10        | 0.002  |     0.0098 | KNRN meglio                      |
| contaminazione ≥10%, cardio | AE+kNN           |         10 |     0.9539 |         0.9545 |            -0.0005 | 4/10         | 0.8457 |     0.8457 | nessuna differenza significativa |
| contaminazione ≥10%, cardio | NNAE+kNN         |         10 |     0.9539 |         0.9445 |             0.0094 | 6/10         | 0.1055 |     0.3164 | nessuna differenza significativa |
