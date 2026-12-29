"""Controllo rapido dei dataset: dimensioni, quota di outlier e scala.

Serve a verificare di avere gli stessi dati del paper prima di qualsiasi esperimento
(il paper riporta circa il 10% di outlier su tutti i dataset, dati scalati in [0, 1]).
Uso: python -I scripts/controlla_dati.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from nnae_knrn.dati import DATASETS, load_dataset  # noqa: E402

print(f"{'dataset':24s} {'n':>6s} {'d':>6s} {'outlier':>8s} {'quota':>7s} {'min':>5s} {'max':>5s}")
for nome in DATASETS:
    try:
        X, y = load_dataset(nome)
    except FileNotFoundError:
        print(f"{nome:24s} mancante")
        continue
    print(f"{nome:24s} {X.shape[0]:6d} {X.shape[1]:6d} {y.sum():8d} {y.mean():7.1%} {X.min():5.2f} {X.max():5.2f}")
