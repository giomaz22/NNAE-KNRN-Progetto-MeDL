"""La nostra variante di NNAE: vicini pesati dall'errore di ricostruzione.

Idea. Nel termine di attrazione di NNAE ogni punto viene avvicinato ai suoi m vicini più
vicini, tutti con lo stesso peso. Se uno di quei vicini è un'anomalia, la rete "trascina"
il punto verso un'anomalia, e viceversa un'anomalia viene trascinata dentro il gruppo dei
normali. La variante pesa ogni vicino j con

    w_j = exp(-e_j / tau)

dove e_j è l'errore di ricostruzione di j dato da un autoencoder classico con la stessa
struttura, addestrato prima (nessuna etichetta). Un vicino ricostruito male, quindi
probabilmente anomalo, attira meno.

Ablation per capire DA DOVE viene un eventuale effetto:
* originale        : pesi tutti 1 (NNAE del paper);
* uniforme         : pesi tutti uguali alla MEDIA dei pesi da errore. Controlla l'effetto banale
                     "attrazione più debole": stessa forza totale, nessuna informazione;
* errore (tau)     : w_j = exp(-e_j/tau), tau = moltiplicatore × mediana degli errori;
* permutati        : gli stessi pesi da errore mescolati a caso tra i punti. Stessa distribuzione
                     dei pesi, ma scollegata da chi è il vicino: se funziona come "errore", l'errore
                     non c'entra.

tau senza etichette: la scala naturale è la mediana degli errori (un vicino con errore mediano
pesa exp(-1) ≈ 0.37); come criterio di scelta usiamo Z, come per la struttura.

Struttura: per ogni seed quella scelta da Z nella replica (results/<dataset>/griglia.jsonl),
così la variante "originale" deve ridare esattamente i numeri della replica (controllo).

Uso: python -I experiments/variante.py --datasets cardio USPS waveform_noise --workers 4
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
from replica import make_pool, worker_device  # noqa: E402

MOLTIPLICATORI_TAU = [0.25, 0.5, 1.0, 2.0, 4.0]
K, M = 100, 4


def strutture_z(dataset):
    """Per ogni seed della replica, la struttura con Z minimo e l'AUC KNRN ottenuta allora."""
    righe = [json.loads(l) for l in open(os.path.join(ROOT, "results", dataset, "griglia.jsonl"))]
    out = {}
    for r in righe:
        if r["seed"] not in out or r["z"] < out[r["seed"]]["z"]:
            out[r["seed"]] = r
    return {s: (r["L"], r["theta"], r["auc_nnae_knrn"]) for s, r in out.items()}


def run_one(task):
    import torch
    torch.set_num_threads(1)
    from nnae_knrn.model import TrainConfig, layer_sizes, train_ae, train_nnae
    from nnae_knrn.neighbors import build_neighbor_tensor
    from nnae_knrn.scores import ap, auc, knrn_score, z_indicator

    dataset, seed, L, theta, variante, mult = task
    d = os.path.join(ROOT, "data", dataset)
    X = np.load(os.path.join(d, "data.npy")).astype(np.float32)
    y = np.load(os.path.join(d, "gt.npy")).astype(int)
    dims = layer_sizes(L, theta, X.shape[1])
    cfg = TrainConfig()
    dev = worker_device()
    data_nn, order = build_neighbor_tensor(X, M, K)
    vicini = order[:, 1:M + 1]  # indici degli m vicini usati nell'attrazione
    row = {"dataset": dataset, "seed": seed, "L": L, "theta": theta, "variante": variante, "mult_tau": mult}

    w = None
    t0 = time.time()
    if variante != "originale":
        # errore di ricostruzione di un AE classico con la stessa struttura e lo stesso seed
        _, e = train_ae(X, dims, cfg, seed, device=dev)
        tau = mult * float(np.median(e))
        w = np.exp(-e[vicini] / tau)                      # (n, m): peso di ogni vicino
        an = y[vicini] == 1
        # diagnosi: i vicini anomali ricevono davvero un peso più basso?
        row.update(tau=tau, peso_medio=float(w.mean()),
                   peso_vicini_anomali=float(w[an].mean()) if an.any() else None,
                   peso_vicini_normali=float(w[~an].mean()),
                   auc_peso=auc(an.ravel().astype(int), -w.ravel()) if an.any() else None)
        if variante == "uniforme":
            w = np.full_like(w, w.mean())
        elif variante == "permutati":
            w = np.random.default_rng(seed).permutation(w.ravel()).reshape(w.shape)
    row["frac_vicini_anomali"] = float((y[vicini] == 1).mean())
    z, re = train_nnae(data_nn, dims, M, cfg, seed, neighbor_weights=w, device=dev)
    s = knrn_score(z, re, K)
    row.update(auc_nnae_knrn=auc(y, s), ap_nnae_knrn=ap(y, s), auc_nnae_re=auc(y, re), z=z_indicator(re),
               tempo=time.time() - t0)
    return row


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--datasets", nargs="+", default=["cardio", "USPS", "waveform_noise"])
    p.add_argument("--out", default=os.path.join(ROOT, "results", "variante"))
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, "griglia.jsonl")
    fatti = set()
    if os.path.exists(path):
        fatti = {(r["dataset"], r["seed"], r["variante"], r["mult_tau"]) for r in map(json.loads, open(path))}
    varianti = [("originale", None), ("uniforme", 1.0), ("permutati", 1.0)] + \
               [("errore", m) for m in MOLTIPLICATORI_TAU]
    tasks = []
    for ds in a.datasets:
        for seed, (L, th, _) in sorted(strutture_z(ds).items()):
            for v, mlt in varianti:
                if (ds, seed, v, mlt) not in fatti:
                    tasks.append((ds, seed, L, th, v, mlt))
    print(f"{len(tasks)} addestramenti da eseguire", flush=True)
    from concurrent.futures import as_completed
    ex = make_pool(a.workers)
    futures = [ex.submit(run_one, t) for t in tasks]
    with open(path, "a", encoding="utf-8") as f:
        for fut in as_completed(futures):
            r = fut.result()
            f.write(json.dumps(r) + "\n")
            f.flush()
            print(f"{r['dataset']} s{r['seed']} {r['variante']} τ×{r['mult_tau']}: KNRN {r['auc_nnae_knrn']:.3f} "
                  f"Z {r['z']:.3f} ({r['tempo']:.0f}s)", flush=True)
    ex.shutdown()


if __name__ == "__main__":
    main()
