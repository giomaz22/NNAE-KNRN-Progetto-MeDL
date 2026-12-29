"""Sensibilità a k e m (Fig. 4 e 5 del paper), sulla struttura scelta da Z.

- k: come nel codice originale, lo stesso k definisce il vicinato di NNAE (K, da cui
  si prendono i vicini respinti) e lo score (k-distance). Si riaddestra NNAE per ogni k, con m fisso.
- m: numero di vicini attratti e respinti nella loss, con K = k fisso.
AE classico e kNN non dipendono da m; per k si ricalcola solo lo score.

Uso: python -I experiments/sensibilita.py --data data/cardio --out results/cardio --seeds 0 1 2
"""
import argparse
import json
import multiprocessing as mp
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
K_GRID = [25, 50, 100, 150, 200]
M_GRID = [1, 2, 3, 4, 5]


def run(task):
    import torch
    torch.set_num_threads(1)
    from nnae_knrn.model import TrainConfig, layer_sizes, train_nnae
    from nnae_knrn.neighbors import build_neighbor_tensor
    from nnae_knrn.scores import ap, auc, knn_score, knrn_score
    data_dir, seed, L, theta, K, m, param = task
    X = np.load(os.path.join(data_dir, "data.npy")).astype(np.float32)
    y = np.load(os.path.join(data_dir, "gt.npy")).astype(int)
    dims = layer_sizes(L, theta, X.shape[1])
    data_nn, _ = build_neighbor_tensor(X, m, K)
    z, re = train_nnae(data_nn, dims, m, TrainConfig(), seed, device=torch.device("cpu"))
    s1, s2 = knn_score(z, K), knrn_score(z, re, K)
    return {"param": param, "value": K if param == "k" else m, "seed": seed, "K": K, "m": m,
            "auc_nnae_knn": auc(y, s1), "auc_nnae_knrn": auc(y, s2),
            "ap_nnae_knn": ap(y, s1), "ap_nnae_knrn": ap(y, s2)}


def ae_rows(data_dir, seeds, L, theta):
    """kNN originale e AE+kNN: l'AE si addestra una volta per seed, poi si cambia solo k."""
    import torch
    from nnae_knrn.model import TrainConfig, layer_sizes, train_ae
    from nnae_knrn.scores import ap, auc, knn_score
    X = np.load(os.path.join(data_dir, "data.npy")).astype(np.float32)
    y = np.load(os.path.join(data_dir, "gt.npy")).astype(int)
    rows = []
    for k in K_GRID:
        s = knn_score(X, k)
        rows.append({"param": "k", "value": k, "seed": -1, "auc_knn": auc(y, s), "ap_knn": ap(y, s)})
    for seed in seeds:
        z, _ = train_ae(X, layer_sizes(L, theta, X.shape[1]), TrainConfig(), seed, device=torch.device("cpu"))
        for k in K_GRID:
            s = knn_score(z, k)
            rows.append({"param": "k", "value": k, "seed": seed, "auc_ae_knn": auc(y, s), "ap_ae_knn": ap(y, s)})
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--k_fixed", type=int, default=100)
    p.add_argument("--m_fixed", type=int, default=4)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    g = pd.DataFrame([json.loads(l) for l in open(os.path.join(a.out, "griglia.jsonl"))])
    L, theta = g.groupby(["L", "theta"]).z.mean().idxmin()
    L, theta = int(L), float(theta)
    tasks = [(a.data, s, L, theta, k, a.m_fixed, "k") for s in a.seeds for k in K_GRID]
    tasks += [(a.data, s, L, theta, a.k_fixed, m, "m") for s in a.seeds for m in M_GRID]
    path = os.path.join(a.out, "sensibilita.jsonl")
    with open(path, "w") as f:
        for r in ae_rows(a.data, a.seeds, L, theta):
            f.write(json.dumps(r) + "\n")
        with ProcessPoolExecutor(a.workers, mp_context=mp.get_context("spawn")) as ex:
            for r in ex.map(run, tasks):
                f.write(json.dumps(r) + "\n")
                f.flush()
                print(f"{r['param']}={r['value']} seed {r['seed']}: KNRN {r['auc_nnae_knrn']:.3f} "
                      f"NNAE+kNN {r['auc_nnae_knn']:.3f}", flush=True)
    summary(path, L, theta)


def summary(path, L, theta):
    df = pd.DataFrame([json.loads(l) for l in open(path)])
    out = [f"# Sensibilità (struttura scelta da Z: L={L}, theta={theta})\n"]
    for param in ["k", "m"]:
        d = df[df.param == param]
        cols = [c for c in ["auc_knn", "auc_ae_knn", "auc_nnae_knn", "auc_nnae_knrn"] if c in d and d[c].notna().any()]
        t = d.groupby("value")[cols].mean().round(3)
        out.append(f"## Variazione di {param}\n")
        out.append(t.to_markdown())
        out.append("")
    txt = "\n".join(out)
    open(os.path.join(os.path.dirname(path), "sensibilita.md"), "w").write(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()
