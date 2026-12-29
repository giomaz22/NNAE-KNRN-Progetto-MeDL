"""Prova della baseline RAE su Cardio (struttura 3/0.8, seed 0) per tre valori di lambda.

lambda = c * sqrt(d): la norma di una riga del residuo cresce circa con la radice del numero di
feature, quindi esprimiamo lambda in questa scala per confrontarlo tra dataset diversi.
Valori attesi (nostra replica, seed 0): c=0.05 AUC 0.688 con il 56% delle righe di S non nulle;
c=0.1 AUC 0.671 con il 4%; c=0.15 AUC 0.685 con lo 0.3%. Paper: 0.838 (lambda non dichiarato).
Dura meno di un minuto su CPU.
Uso: python -I scripts/prova_rae.py
"""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from nnae_knrn.dati import load_dataset  # noqa: E402
from nnae_knrn.model import layer_sizes  # noqa: E402
from nnae_knrn.rae import train_rae  # noqa: E402
from nnae_knrn.scores import auc  # noqa: E402

X, y = load_dataset("cardio")
dims = layer_sizes(3, 0.8, X.shape[1])
for c in [0.05, 0.1, 0.15]:
    lam = c * np.sqrt(X.shape[1])
    score, frac = train_rae(X, dims, lam, seed=0, device=torch.device("cpu"))
    print(f"c={c:<5} lambda={lam:.3f}  AUC {auc(y, score):.3f}  righe di S non nulle {frac:.1%}")
