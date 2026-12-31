"""Verifica nata dalla variante pesata: la forza dell'attrazione spiega la mancata replica su Waveform?

Nell'ablation della variante pesata, su Waveform pesi uniformi pari a circa metà
dell'attrazione originale portavano NNAE+KNRN da 0.79 a 0.94, su tutte le strutture.
Qui lo verifichiamo direttamente cambiando il coefficiente di attrazione β (regu1, fisso a
200 nel codice originale; il paper non dice come è stato scelto) e rifacendo l'intero
protocollo della replica: griglia 4×4, 5 seed, struttura scelta da Z.
β = 200 è già nei risultati della replica (results/<dataset>/griglia.jsonl).
Cardio serve da controllo: se β più basso aiuta Waveform ma rovina Cardio non è una correzione,
è solo un'altra scelta di iperparametro.

Uso: python -I experiments/attrazione.py --datasets waveform_noise cardio --beta 50 100 --workers 4
"""
import argparse
import itertools
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "experiments"))
from replica import GRID_L, GRID_THETA, make_pool, worker_device  # noqa: E402

K, M = 100, 4


def run_one(task):
    import torch
    torch.set_num_threads(1)
    from nnae_knrn.model import TrainConfig, layer_sizes, train_nnae
    from nnae_knrn.neighbors import build_neighbor_tensor
    from nnae_knrn.scores import ap, auc, knrn_score, z_indicator

    dataset, seed, L, theta, beta = task
    d = os.path.join(ROOT, "data", dataset)
    X = np.load(os.path.join(d, "data.npy")).astype(np.float32)
    y = np.load(os.path.join(d, "gt.npy")).astype(int)
    dims = layer_sizes(L, theta, X.shape[1])
    t0 = time.time()
    data_nn, _ = build_neighbor_tensor(X, M, K)
    z, re = train_nnae(data_nn, dims, M, TrainConfig(regu1=beta), seed, device=worker_device())
    s = knrn_score(z, re, K)
    return {"dataset": dataset, "seed": seed, "L": L, "theta": theta, "beta": beta,
            "auc_nnae_knrn": auc(y, s), "ap_nnae_knrn": ap(y, s), "auc_nnae_re": auc(y, re),
            "z": z_indicator(re), "tempo": time.time() - t0}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--datasets", nargs="+", default=["waveform_noise", "cardio"])
    p.add_argument("--beta", type=float, nargs="+", default=[50.0, 100.0])
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--out", default=os.path.join(ROOT, "results", "attrazione"))
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, "griglia.jsonl")
    fatti = set()
    if os.path.exists(path):
        fatti = {(r["dataset"], r["seed"], r["L"], r["theta"], r["beta"]) for r in map(json.loads, open(path))}
    tasks = [t for t in itertools.product(a.datasets, a.seeds, GRID_L, GRID_THETA, a.beta) if t not in fatti]
    print(f"{len(tasks)} addestramenti da eseguire", flush=True)
    from concurrent.futures import as_completed
    ex = make_pool(a.workers)
    futures = [ex.submit(run_one, t) for t in tasks]
    with open(path, "a", encoding="utf-8") as f:
        for fut in as_completed(futures):
            r = fut.result()
            f.write(json.dumps(r) + "\n")
            f.flush()
            print(f"{r['dataset']} s{r['seed']} L={r['L']} θ={r['theta']} β={r['beta']:g}: "
                  f"KNRN {r['auc_nnae_knrn']:.3f} Z {r['z']:.3f} ({r['tempo']:.0f}s)", flush=True)
    ex.shutdown()


if __name__ == "__main__":
    main()
