"""Diagnosi dell'indicatore Z: perché su alcuni dataset sceglie una struttura sbagliata.

Z guarda solo l'errore di ricostruzione (RE): è basso quando i punti peggio
ricostruiti (5% più alto) hanno un RE molto più grande della metà ben ricostruita.
L'idea degli autori è che allora gli outlier si staccano bene dai normali.

Per capire quando questa idea vale, su alcune strutture (quella scelta da Z e la
migliore della griglia) riaddestriamo NNAE e misuriamo punto per punto:

* auc_re: quanto il solo RE di NNAE separa gli outlier (è ciò che Z "vede");
* prec_top5: quota di outlier veri tra il 5% dei punti con RE più alto
  (è proprio il gruppo che Z usa al denominatore; a caso sarebbe ~10%);
* overlap10: quota dei 10 vicini originali che restano vicini nello spazio latente
  (è ciò che serve al kNN, e che Z non vede);
* auc_kd e auc_knrn: AUC della sola k-distance latente e dello score KNRN;
* rho_kd, rho_re: correlazione di Spearman dello score KNRN con la sola
  k-distance e con il solo RE (quale delle due parti comanda lo score).

Uso: python -I experiments/diagnosi_z.py --data data/waveform_noise --out results/waveform_noise \
        --strutture 7:0.2 3:0.4 --seeds 0 1 2
"""
import argparse
import json
import multiprocessing as mp
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def run(task):
    import torch
    torch.set_num_threads(1)
    from scipy.stats import spearmanr
    from sklearn.neighbors import NearestNeighbors
    from nnae_knrn.model import TrainConfig, layer_sizes, train_nnae
    from nnae_knrn.neighbors import build_neighbor_tensor
    from nnae_knrn.scores import auc, knrn_score, neighbor_overlap, z_indicator

    data_dir, seed, L, theta, K, m = task
    X = np.load(os.path.join(data_dir, "data.npy")).astype(np.float32)
    y = np.load(os.path.join(data_dir, "gt.npy")).astype(int)
    dims = layer_sizes(L, theta, X.shape[1])
    data_nn, _ = build_neighbor_tensor(X, m, K)
    z, re = train_nnae(data_nn, dims, m, TrainConfig(), seed, device=torch.device("cpu"))

    # k-distance nello spazio latente, la stessa usata dentro KNRN
    kd = NearestNeighbors(n_neighbors=K).fit(z).kneighbors(z)[0][:, -1]
    s = knrn_score(z, re, K)
    top5 = np.argsort(re)[-int(0.05 * len(re)):]   # il 5% con RE più alto, come in Z
    return {"seed": seed, "L": L, "theta": theta, "dims": dims, "z": z_indicator(re),
            "auc_re": auc(y, re), "prec_top5": float(y[top5].mean()),
            "overlap10": float(neighbor_overlap(X, z, 10).mean()),
            "auc_kd": auc(y, kd), "auc_knrn": auc(y, s),
            "rho_kd": float(spearmanr(s, kd)[0]), "rho_re": float(spearmanr(s, re)[0]),
            "re_rapporto_out_norm": float(re[y == 1].mean() / re[y == 0].mean())}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--strutture", nargs="+", required=True, help="coppie L:theta, es. 7:0.2 3:0.4")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--K", type=int, default=100)
    p.add_argument("--m", type=int, default=4)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    strutture = [(int(s.split(":")[0]), float(s.split(":")[1])) for s in a.strutture]
    tasks = [(a.data, s, L, t, a.K, a.m) for (L, t) in strutture for s in a.seeds]
    os.makedirs(a.out, exist_ok=True)
    with ProcessPoolExecutor(a.workers, mp_context=mp.get_context("spawn")) as ex, \
            open(os.path.join(a.out, "diagnosi_z.jsonl"), "w") as f:
        for r in ex.map(run, tasks):
            f.write(json.dumps(r) + "\n")
            f.flush()
            print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)


if __name__ == "__main__":
    main()
