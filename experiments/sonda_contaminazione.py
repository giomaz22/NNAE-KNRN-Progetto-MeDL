"""Perché AE+kNN e NNAE+kNN migliorano quando il training contiene anomalie?

La nostra ipotesi: un autoencoder addestrato solo su normali impara solo le direzioni dei normali.
Un'anomalia mai vista viene "proiettata" sulla varietà dei normali e nel latente finisce
vicino a loro. Con qualche anomalia nel training l'encoder deve rappresentare anche le loro
direzioni, e le anomalie di test restano lontane. Con troppe anomalie (oltre K) i vicini
di un'anomalia di test diventano anomalie di training (masking).

Misuriamo, per una struttura fissa e un seed, la k-distance mediana nel latente di normali e
anomalie di test, l'AUC della k-distance nel latente e nello spazio originale e la frazione
di anomalie tra i K vicini delle anomalie di test.
Uso: python -I experiments/sonda_contaminazione.py results/contaminazione
"""
import os
import sys

import numpy as np
import torch
from sklearn.neighbors import NearestNeighbors

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "experiments"))
from contaminazione import carica, split  # noqa: E402
from nnae_knrn.model import TrainConfig, encode_and_error, layer_sizes, train_ae  # noqa: E402
from nnae_knrn.scores import auc  # noqa: E402

K = 100
CASI = [("cardio", 3, 0.8), ("USPS", 5, 0.4)]  # strutture scelte più spesso da Z


def main(out):
    torch.set_num_threads(4)
    righe = ["| dataset | anomalie train | AUC k-dist latente | AUC k-dist originale | k-dist normali | "
             "k-dist anomalie | anomalie tra i vicini |", "|---|---:|---:|---:|---:|---:|---:|"]
    for ds, L, th in CASI:
        X, y = carica(ds)
        for c in [0.0, 0.05, 0.2]:
            tr, _, te = split(y, 0, c)
            dims = layer_sizes(L, th, X.shape[1])
            lat, _, m = train_ae(X[tr], dims, TrainConfig(), 0, device=torch.device("cpu"), return_model=True)
            lt, _ = encode_and_error(m, X[te])
            yte = y[te]
            d, idx = NearestNeighbors(n_neighbors=K).fit(lat).kneighbors(lt)
            d0 = NearestNeighbors(n_neighbors=K).fit(X[tr]).kneighbors(X[te])[0][:, -1]
            kd = d[:, -1]
            righe.append(f"| {ds} | {100 * c:.0f}% | {auc(yte, kd):.3f} | {auc(yte, d0):.3f} | "
                         f"{np.median(kd[yte == 0]):.3f} | {np.median(kd[yte == 1]):.3f} | "
                         f"{y[tr][idx[yte == 1]].mean():.2f} |")
            print(righe[-1], flush=True)
    txt = ("# Sonda: l'encoder e le anomalie mai viste (AE classico, seed 0, K=100)\n\n" + "\n".join(righe) + "\n")
    open(os.path.join(out, "sonda.md"), "w", encoding="utf-8").write(txt)


if __name__ == "__main__":
    main(sys.argv[1])
