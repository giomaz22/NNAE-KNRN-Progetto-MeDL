"""Baseline RAE (Robust AutoEncoder) sulla struttura scelta da Z per ogni dataset.

Il paper di Liu et al. non riporta il lambda usato per RAE: proviamo una griglia
e la riportiamo per intero, senza scegliere lambda guardando le etichette.

Uso: python -I experiments/rae.py --data data/cardio --out results/cardio
"""
import argparse
import itertools
import json
import os
import sys
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from replica import make_pool, worker_device  # stessa gestione di processi e GPU della replica
# lambda = c * sqrt(d): la norma delle righe del residuo cresce con la radice della dimensione
C_GRID = [0.05, 0.1, 0.15, 0.2, 0.3]


def run(task):
    import torch
    torch.set_num_threads(1)
    from nnae_knrn.model import layer_sizes
    from nnae_knrn.rae import train_rae
    from nnae_knrn.scores import ap, auc
    data_dir, seed, c, L, theta = task
    X = np.load(os.path.join(data_dir, "data.npy")).astype(np.float32)
    lam = c * float(np.sqrt(X.shape[1]))
    y = np.load(os.path.join(data_dir, "gt.npy")).astype(int)
    dims = layer_sizes(L, theta, X.shape[1])
    score, frac = train_rae(X, dims, lam, seed, device=worker_device())
    return {"seed": seed, "c": c, "lambda": lam, "L": L, "theta": theta, "auc": auc(y, score), "ap": ap(y, score),
            "frac_S_nonzero": frac}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--L", type=int, default=None, help="struttura da usare; default = quella scelta da Z")
    p.add_argument("--theta", type=float, default=None)
    a = p.parse_args()
    g = pd.DataFrame([json.loads(l) for l in open(os.path.join(a.out, "griglia.jsonl"))])
    L, theta = g.groupby(["L", "theta"]).z.mean().idxmin()
    if a.L is not None:
        L, theta = a.L, a.theta
    tasks = [(a.data, s, lam, int(L), float(theta)) for s, lam in itertools.product(a.seeds, C_GRID)]
    with make_pool(a.workers) as ex, open(os.path.join(a.out, "rae.jsonl"), "w") as f:
        for r in ex.map(run, tasks):
            f.write(json.dumps(r) + "\n")
            f.flush()
            print(r, flush=True)


if __name__ == "__main__":
    main()
