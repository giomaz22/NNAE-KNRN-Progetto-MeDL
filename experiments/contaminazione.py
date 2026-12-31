"""Contaminazione del training set (protocollo induttivo).

Il paper lavora in modo trasduttivo: addestra e valuta sugli stessi dati. Qui invece
separiamo i dati in tre parti, come si farebbe in un'applicazione reale:

* test (fisso per seed): 370 normali + 30 anomalie, mai visto in addestramento;
* training: 600 punti, di cui una quota c di anomalie, c in {0, 1, 2, 5, 10, 20}%;
* validation: 100 punti con la stessa quota c, SENZA etichette. Serve solo a calcolare Z
  su dati che la rete non ha visto, da confrontare con Z calcolato sul training (come nel paper).

Gli insiemi sono annidati: per uno stesso seed le anomalie del training al 5% sono contenute
in quelle al 10%, e il test non cambia mai. Così la differenza tra due livelli di c è solo
l'aggiunta di anomalie.

Le domande:
1. quanto peggiora ogni metodo quando il training è contaminato?
2. Z (sul training o sulla validation) sceglie ancora una buona struttura?

Per valutare punti nuovi abbiamo dovuto adattare lo score (non è nel paper): il punto di test viene
codificato dalla rete addestrata e la k-distance è calcolata rispetto ai punti di training
nel latente; l'errore di ricostruzione è normalizzato con min e max del training
(scores.knrn_score_induttivo).

Uso:
  python -I experiments/contaminazione.py --datasets cardio USPS --out results/contaminazione --workers 4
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

CONTAMINAZIONI = [0.0, 0.01, 0.02, 0.05, 0.10, 0.20]
N_TRAIN, N_VAL = 600, 100
TEST_NORMALI, TEST_ANOMALI = 370, 30


def split(y, seed, c):
    """Indici di training, validation e test per un dato seed e contaminazione c.

    Il generatore dipende solo dal seed: permutazioni fisse, poi si prendono prefissi.
    Le anomalie vengono usate in quest'ordine: prima il test (30), poi la validation
    (fino a 20 al 20%), poi il training (fino a 120 al 20%).
    """
    rng = np.random.default_rng(seed)
    norm = rng.permutation(np.flatnonzero(y == 0))
    anom = rng.permutation(np.flatnonzero(y == 1))
    max_val_a = int(round(N_VAL * max(CONTAMINAZIONI)))
    test = np.concatenate([norm[:TEST_NORMALI], anom[:TEST_ANOMALI]])
    a_val_pool = anom[TEST_ANOMALI:TEST_ANOMALI + max_val_a]
    a_tr_pool = anom[TEST_ANOMALI + max_val_a:]
    n_val_pool = norm[TEST_NORMALI:TEST_NORMALI + N_VAL]
    n_tr_pool = norm[TEST_NORMALI + N_VAL:]
    na_tr, na_val = int(round(N_TRAIN * c)), int(round(N_VAL * c))
    assert na_tr <= len(a_tr_pool), "anomalie insufficienti per questa contaminazione"
    # i normali tolti per far posto alle anomalie sono gli ultimi del prefisso: annidamento
    train = np.concatenate([n_tr_pool[:N_TRAIN - na_tr], a_tr_pool[:na_tr]])
    val = np.concatenate([n_val_pool[:N_VAL - na_val], a_val_pool[:na_val]])
    return rng.permutation(train), rng.permutation(val), test


def carica(dataset):
    d = os.path.join(ROOT, "data", dataset)
    return np.load(os.path.join(d, "data.npy")).astype(np.float32), np.load(os.path.join(d, "gt.npy")).astype(int)


def run_one(task):
    import torch
    torch.set_num_threads(1)
    from nnae_knrn.model import TrainConfig, encode_and_error, layer_sizes, train_ae, train_nnae
    from nnae_knrn.neighbors import build_neighbor_tensor
    from nnae_knrn.scores import ap, auc, knn_score_induttivo, knrn_score, knrn_score_induttivo, z_indicator

    dataset, seed, c, L, theta, K, m = task
    X, y = carica(dataset)
    tr, va, te = split(y, seed, c)
    Xtr, Xva, Xte, yte = X[tr], X[va], X[te], y[te]
    dims = layer_sizes(L, theta, X.shape[1])
    cfg = TrainConfig()
    dev = worker_device()
    row = {"dataset": dataset, "seed": seed, "contaminazione": c, "L": L, "theta": theta, "dims": dims,
           "K": K, "m": m, "n_train": len(tr), "anomali_train": int(y[tr].sum())}

    t0 = time.time()
    lat_tr, re_tr, ae = train_ae(Xtr, dims, cfg, seed, device=dev, return_model=True)
    lat_te, re_te = encode_and_error(ae, Xte)
    s = knn_score_induttivo(lat_tr, lat_te, K)
    row.update(auc_ae_re=auc(yte, re_te), ap_ae_re=ap(yte, re_te), auc_ae_knn=auc(yte, s), ap_ae_knn=ap(yte, s))
    row["t_ae"] = time.time() - t0

    t0 = time.time()
    data_nn, _ = build_neighbor_tensor(Xtr, m, K)
    lat_tr, re_tr, nn = train_nnae(data_nn, dims, m, cfg, seed, device=dev, return_model=True)
    lat_te, re_te = encode_and_error(nn, Xte)
    _, re_va = encode_and_error(nn, Xva)
    s_knn = knn_score_induttivo(lat_tr, lat_te, K)
    s_knrn = knrn_score_induttivo(lat_tr, re_tr, lat_te, re_te, K)
    row.update(auc_nnae_knn=auc(yte, s_knn), ap_nnae_knn=ap(yte, s_knn),
               auc_nnae_knrn=auc(yte, s_knrn), ap_nnae_knrn=ap(yte, s_knrn),
               auc_nnae_re=auc(yte, re_te),
               z_train=z_indicator(re_tr), z_val=z_indicator(re_va))
    # con c > 0 si può anche misurare quanto bene il metodo trova le anomalie DEL training
    # (lo scenario trasduttivo del paper, ma su un training contaminato)
    if c > 0:
        s_tr = knrn_score(lat_tr, re_tr, K)
        row.update(auc_train_knrn=auc(y[tr], s_tr), ap_train_knrn=ap(y[tr], s_tr))
    row["t_nnae"] = time.time() - t0
    return row


def baselines(dataset, seed, c, K):
    from sklearn.ensemble import IsolationForest
    from nnae_knrn.scores import ap, auc, knn_score_induttivo
    X, y = carica(dataset)
    tr, _, te = split(y, seed, c)
    s_knn = knn_score_induttivo(X[tr], X[te], K)
    s_if = -IsolationForest(random_state=seed).fit(X[tr]).score_samples(X[te])
    return {"dataset": dataset, "seed": seed, "contaminazione": c,
            "auc_knn": auc(y[te], s_knn), "ap_knn": ap(y[te], s_knn),
            "auc_iforest": auc(y[te], s_if), "ap_iforest": ap(y[te], s_if)}


def leggi(path, chiave):
    if not os.path.exists(path):
        return set()
    return {tuple(json.loads(l)[k] for k in chiave) for l in open(path)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--datasets", nargs="+", default=["cardio", "USPS"])
    p.add_argument("--out", default=os.path.join(ROOT, "results", "contaminazione"))
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--contaminazioni", type=float, nargs="+", default=CONTAMINAZIONI)
    p.add_argument("--L", type=int, nargs="+", default=GRID_L)
    p.add_argument("--theta", type=float, nargs="+", default=GRID_THETA)
    p.add_argument("--K", type=int, default=100)
    p.add_argument("--m", type=int, default=4)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)

    pb = os.path.join(a.out, "baselines.jsonl")
    fatti = leggi(pb, ["dataset", "seed", "contaminazione"])
    with open(pb, "a", encoding="utf-8") as f:
        for ds, s, c in itertools.product(a.datasets, a.seeds, a.contaminazioni):
            if (ds, s, c) not in fatti:
                f.write(json.dumps(baselines(ds, s, c, a.K)) + "\n")

    pg = os.path.join(a.out, "griglia.jsonl")
    fatti = leggi(pg, ["dataset", "seed", "contaminazione", "L", "theta"])
    tasks = [(ds, s, c, L, t, a.K, a.m) for ds, s, c, L, t in
             itertools.product(a.datasets, a.seeds, a.contaminazioni, a.L, a.theta)
             if (ds, s, c, L, t) not in fatti]
    print(f"{len(tasks)} configurazioni da eseguire", flush=True)
    ex = make_pool(a.workers)
    from concurrent.futures import as_completed
    futures = [ex.submit(run_one, t) for t in tasks]
    with open(pg, "a", encoding="utf-8") as f:
        for fut in as_completed(futures):
            r = fut.result()
            f.write(json.dumps(r) + "\n")
            f.flush()
            print(f"{r['dataset']} s{r['seed']} c={r['contaminazione']:.2f} L={r['L']} θ={r['theta']}: "
                  f"KNRN {r['auc_nnae_knrn']:.3f}  Z_tr {r['z_train']:.3f}  Z_val {r['z_val']:.3f}  "
                  f"({r['t_ae'] + r['t_nnae']:.0f}s)", flush=True)
    ex.shutdown()


if __name__ == "__main__":
    main()
