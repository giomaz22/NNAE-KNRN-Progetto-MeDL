"""Ablation dello score KNRN e sovrapposizione dei vicini.

Ablation dello score. KNRN = k-distance latente × exp(errore normalizzato). Ma quale delle due
parti fa il lavoro, e il prodotto con l'esponenziale è davvero la combinazione giusta? A parità
di rete (struttura scelta da Z, stesso seed della replica) confrontiamo:
* solo k-distance nel latente di NNAE;
* solo errore di ricostruzione di NNAE;
* KNRN (il paper);
* somma normalizzata: minmax(k-distance) + minmax(errore);
* somma dei ranghi: rango(k-distance) + rango(errore), insensibile alle scale.
Più la correlazione di Spearman tra KNRN e ciascuna delle due parti.

Sovrapposizione dei vicini. Il paper mostra solo qualitativamente (Fig. 1) che NNAE conserva i
vicinati meglio di un AE classico. Qui lo misuriamo: per ogni punto, la frazione dei suoi 10
vicini nello spazio originale che restano tra i 10 vicini nel latente (scores.neighbor_overlap),
per AE classico e NNAE con la stessa struttura e lo stesso seed.

Uso: python -I experiments/ablation_score.py --datasets cardio USPS waveform_noise --workers 4
"""
import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "experiments"))
from replica import make_pool, worker_device  # noqa: E402
from variante import strutture_z  # noqa: E402

K, M = 100, 4


def minmax(v):
    # struttura degenere (latente costante): tutte le distanze uguali, la parte non dà informazione
    r = v.max() - v.min()
    return (v - v.min()) / r if r > 0 else np.zeros_like(v)


def run_one(task):
    import torch
    torch.set_num_threads(1)
    from scipy.stats import rankdata, spearmanr
    from sklearn.neighbors import NearestNeighbors
    from nnae_knrn.model import TrainConfig, layer_sizes, train_ae, train_nnae
    from nnae_knrn.neighbors import build_neighbor_tensor
    from nnae_knrn.scores import ap, auc, knrn_score, neighbor_overlap

    dataset, seed, L, theta = task
    d = os.path.join(ROOT, "data", dataset)
    X = np.load(os.path.join(d, "data.npy")).astype(np.float32)
    y = np.load(os.path.join(d, "gt.npy")).astype(int)
    dims = layer_sizes(L, theta, X.shape[1])
    dev = worker_device()
    data_nn, _ = build_neighbor_tensor(X, M, K)
    z, re = train_nnae(data_nn, dims, M, TrainConfig(), seed, device=dev)
    kd = NearestNeighbors(n_neighbors=K).fit(z).kneighbors(z)[0][:, -1]  # come in knrn_score
    knrn = knrn_score(z, re, K)
    score = {"solo k-distance": kd, "solo errore": re, "KNRN": knrn,
             "somma normalizzata": minmax(kd) + minmax(re),
             "somma dei ranghi": rankdata(kd) + rankdata(re)}
    row = {"dataset": dataset, "seed": seed, "L": L, "theta": theta,
           "auc": {k: auc(y, v) for k, v in score.items()},
           "ap": {k: ap(y, v) for k, v in score.items()},
           "rho_knrn_kd": float(spearmanr(knrn, kd)[0]), "rho_knrn_re": float(spearmanr(knrn, re)[0]),
           "rho_kd_re": float(spearmanr(kd, re)[0])}
    z_ae, _ = train_ae(X, dims, TrainConfig(), seed, device=dev)
    ov_nn, ov_ae = neighbor_overlap(X, z), neighbor_overlap(X, z_ae)
    row.update(overlap_nnae=float(ov_nn.mean()), overlap_ae=float(ov_ae.mean()),
               overlap_nnae_anomali=float(ov_nn[y == 1].mean()), overlap_ae_anomali=float(ov_ae[y == 1].mean()),
               overlap_nnae_normali=float(ov_nn[y == 0].mean()), overlap_ae_normali=float(ov_ae[y == 0].mean()))
    return row


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--datasets", nargs="+", default=["cardio", "USPS", "waveform_noise"])
    p.add_argument("--out", default=os.path.join(ROOT, "results", "ablation_score"))
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, "risultati_grezzi.jsonl")
    fatti = set()
    if os.path.exists(path):
        fatti = {(r["dataset"], r["seed"]) for r in map(json.loads, open(path))}
    tasks = [(ds, s, L, th) for ds in a.datasets for s, (L, th, _) in sorted(strutture_z(ds).items())
             if (ds, s) not in fatti]
    print(f"{len(tasks)} esecuzioni", flush=True)
    from concurrent.futures import as_completed
    ex = make_pool(a.workers)
    futures = [ex.submit(run_one, t) for t in tasks]
    with open(path, "a", encoding="utf-8") as f:
        for fut in as_completed(futures):
            r = fut.result()
            f.write(json.dumps(r) + "\n")
            f.flush()
            print(r["dataset"], r["seed"], {k: round(v, 3) for k, v in r["auc"].items()},
                  "overlap NNAE/AE", round(r["overlap_nnae"], 3), round(r["overlap_ae"], 3), flush=True)
    ex.shutdown()


if __name__ == "__main__":
    main()
