"""Prova completa del metodo su Cardio con una sola struttura e un seed.

Struttura L=3, theta=0.8 (quella che Z sceglie su Cardio), K=100, m=4, seed 0.
Valori attesi (gli stessi della nostra replica): KNRN AUC 0.9611, Z 0.0798; kNN 0.949 come nel paper.
Dura circa 20 secondi su CPU.
Uso: python -I scripts/prova_cardio.py
"""
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from nnae_knrn.dati import load_dataset  # noqa: E402
from nnae_knrn.model import TrainConfig, layer_sizes, train_ae, train_nnae  # noqa: E402
from nnae_knrn.neighbors import build_neighbor_tensor  # noqa: E402
from nnae_knrn.scores import ap, auc, knn_score, knrn_score, z_indicator  # noqa: E402

K, M, SEED = 100, 4, 0
X, y = load_dataset("cardio")
dims = layer_sizes(3, 0.8, X.shape[1])
print("struttura:", dims)

t0 = time.time()
data_nn, _ = build_neighbor_tensor(X, M, K)                      # vicini nello spazio originale, una volta sola
z, re = train_nnae(data_nn, dims, M, TrainConfig(), SEED, device=torch.device("cpu"))
print(f"NNAE addestrato in {time.time() - t0:.0f} s, latente {z.shape}")

s = knrn_score(z, re, K)
print(f"NNAE+KNRN  AUC {auc(y, s):.4f}  AP {ap(y, s):.3f}   (atteso 0.9611)")
print(f"Z          {z_indicator(re):.4f}                (atteso 0.0798)")
print(f"kNN        AUC {auc(y, knn_score(X, K)):.3f}            (paper 0.949)")

z_ae, re_ae = train_ae(X, dims, TrainConfig(), SEED, device=torch.device("cpu"))
print(f"AE-RE      AUC {auc(y, re_ae):.3f}")
print(f"AE+kNN     AUC {auc(y, knn_score(z_ae, K)):.3f}")
