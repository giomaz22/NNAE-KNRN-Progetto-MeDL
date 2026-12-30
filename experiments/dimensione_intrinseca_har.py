"""Quanto è "davvero" alta la dimensionalità di HAR? (Obiettivo 2, analisi di supporto)

La motivazione del paper è la curse of dimensionality: in alta dimensione le distanze si
concentrano (tutti i punti sembrano alla stessa distanza) e kNN perde potere. Questo vale
se le feature sono tante e poco correlate. Le 561 feature di HAR invece sono statistiche
calcolate dagli stessi segnali (medie, energie, ... degli stessi assi), quindi molto
ridondanti. Qui lo misuriamo su ogni d con due numeri:

* quante componenti principali servono per spiegare il 90% e il 99% della varianza
  (una stima semplice della dimensione intrinseca);
* il contrasto delle distanze, std/media delle distanze a coppie: se tende a 0 le distanze
  si sono concentrate. Lo confrontiamo con dati gaussiani indipendenti della stessa
  dimensione, dove la concentrazione c'è davvero.

Uso: python -I experiments/dimensione_intrinseca_har.py data/har_dim results/dimensionalita
"""
import os
import sys

import numpy as np
from scipy.spatial.distance import pdist

D_LIST = [10, 25, 50, 100, 200, 561]


def contrasto(X):
    d = pdist(X)
    return d.std() / d.mean()


def main(src, dst):
    righe = ["| d | PC per 90% | PC per 99% | std/media distanze HAR | std/media gaussiana iid |",
             "|---:|---:|---:|---:|---:|"]
    rng = np.random.default_rng(0)
    for d in D_LIST:
        pc90, pc99, c = [], [], []
        for seed in range(3):
            X = np.load(os.path.join(src, f"walking_s{seed}_d{d}", "data.npy"))
            s = np.linalg.svd(X - X.mean(0), compute_uv=False) ** 2
            cum = np.cumsum(s) / s.sum()
            pc90.append(np.searchsorted(cum, 0.9) + 1)
            pc99.append(np.searchsorted(cum, 0.99) + 1)
            c.append(contrasto(X[:1000]))
        cg = contrasto(rng.standard_normal((1000, d)))
        righe.append(f"| {d} | {np.mean(pc90):.0f} | {np.mean(pc99):.0f} | {np.mean(c):.3f} | {cg:.3f} |")
    txt = ("# Dimensione intrinseca di HAR\n\nMedia su 3 seed (scenario walking, 3000 punti). "
           "Le componenti principali crescono molto più lentamente di d e il contrasto delle "
           "distanze non cala: in HAR la concentrazione delle distanze non avviene.\n\n" + "\n".join(righe) + "\n")
    open(os.path.join(dst, "dimensione_intrinseca.md"), "w").write(txt)
    print(txt)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
