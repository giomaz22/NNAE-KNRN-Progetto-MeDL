"""Replica del protocollo originale (ExperimentsFrame.py) in PyTorch.

Per ogni seed e per ogni struttura (L, theta) della griglia 4x4 addestra
AE classico e NNAE sull'intera matrice dei dati (setting trasduttivo) e salva:
AUC e AP di AE-RE, AE+kNN, NNAE+kNN, NNAE+KNRN, l'indicatore Z e i tempi.
Calcola anche le baseline kNN e Isolation Forest.

Uso:
  python -I experiments/replica.py --data data/cardio --out results/cardio \
      --seeds 0 1 2 3 4 --K 100 --m 4 --workers 4
"""
import argparse
import itertools
import json
import os
import sys
import time
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, TimeoutError, as_completed

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

GRID_L = [3, 5, 7, 9]
GRID_THETA = [0.2, 0.4, 0.6, 0.8]


def init_worker(gpu_queue):
    """Assegna a ogni processo una GPU diversa (Kaggle ne ha 2): senza questo
    tutti i processi userebbero cuda:0 e la seconda GPU resterebbe ferma."""
    if gpu_queue is not None:
        os.environ["NNAE_GPU"] = str(gpu_queue.get())


def worker_device():
    import torch
    name = os.environ.get("NNAE_DEVICE", "cpu")
    if name == "cuda" and "NNAE_GPU" in os.environ:
        name = f"cuda:{os.environ['NNAE_GPU']}"
    return torch.device(name)


def make_pool(workers):
    """Pool di processi con spawn (con fork PyTorch può bloccarsi) e GPU distribuite a turno."""
    ctx = mp.get_context("spawn")
    queue = None
    if os.environ.get("NNAE_DEVICE") == "cuda":
        import torch
        n_gpu = torch.cuda.device_count()
        if n_gpu > 1:
            queue = ctx.Queue()
            for i in range(workers):
                queue.put(i % n_gpu)
    return ProcessPoolExecutor(workers, mp_context=ctx, initializer=init_worker, initargs=(queue,))


def run_one(task):
    """Una configurazione (seed, L, theta): addestra AE classico e NNAE e calcola tutti gli score.

    Gira in un processo separato; torch.set_num_threads(1) evita che 4 processi si contendano i core.
    """
    import torch
    torch.set_num_threads(1)
    from nnae_knrn.model import TrainConfig, layer_sizes, train_ae, train_nnae
    from nnae_knrn.neighbors import build_neighbor_tensor
    from nnae_knrn.scores import ap, auc, knn_score, knrn_score, z_indicator

    data_dir, seed, L, theta, K, m, epochs = task
    X = np.load(os.path.join(data_dir, "data.npy")).astype(np.float32)
    y = np.load(os.path.join(data_dir, "gt.npy")).astype(int)
    dims = layer_sizes(L, theta, X.shape[1])
    cfg = TrainConfig(epochs=epochs)
    row = {"seed": seed, "L": L, "theta": theta, "dims": dims, "K": K, "m": m}

    t0 = time.time()
    dev = worker_device()
    z_ae, re_ae = train_ae(X, dims, cfg, seed, device=dev)
    s_aeknn = knn_score(z_ae, K)
    row["t_ae"] = time.time() - t0
    row.update(auc_ae_re=auc(y, re_ae), ap_ae_re=ap(y, re_ae),
               auc_ae_knn=auc(y, s_aeknn), ap_ae_knn=ap(y, s_aeknn))

    t0 = time.time()
    data_nn, _ = build_neighbor_tensor(X, m, K)
    row["t_neighbors"] = time.time() - t0
    t0 = time.time()
    z, re = train_nnae(data_nn, dims, m, cfg, seed, device=dev)
    row["t_nnae"] = time.time() - t0
    s_nnknn = knn_score(z, K)
    s_knrn = knrn_score(z, re, K)
    row.update(auc_nnae_knn=auc(y, s_nnknn), ap_nnae_knn=ap(y, s_nnknn),
               auc_nnae_knrn=auc(y, s_knrn), ap_nnae_knrn=ap(y, s_knrn),
               auc_nnae_re=auc(y, re), z=z_indicator(re))
    return row


def baselines(data_dir, seeds, K):
    """Baseline che non dipendono dalla struttura: kNN (deterministico) e Isolation Forest (un valore per seed)."""
    from sklearn.ensemble import IsolationForest
    from nnae_knrn.scores import ap, auc, knn_score
    X = np.load(os.path.join(data_dir, "data.npy"))
    y = np.load(os.path.join(data_dir, "gt.npy")).astype(int)
    s = knn_score(X, K)
    out = {"knn": {"auc": auc(y, s), "ap": ap(y, s)}, "iforest": []}
    for seed in seeds:
        s = -IsolationForest(random_state=seed).fit(X).score_samples(X)
        out["iforest"].append({"seed": seed, "auc": auc(y, s), "ap": ap(y, s)})
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--K", type=int, default=100)
    p.add_argument("--m", type=int, default=4)
    p.add_argument("--L", type=int, nargs="+", default=GRID_L)
    p.add_argument("--theta", type=float, nargs="+", default=GRID_THETA)
    p.add_argument("--epochs", type=int, default=None, help="None = regola originale (300 se n<3000)")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--max-ore", type=float, default=None,
                   help="tempo massimo: poi si ferma salvando quanto già finito (Kaggle chiude a 12 ore)")
    a = p.parse_args()
    t_start = time.time()
    os.makedirs(a.out, exist_ok=True)

    with open(os.path.join(a.out, "baselines.json"), "w") as f:
        json.dump(baselines(a.data, a.seeds, a.K), f, indent=1)

    tasks = [(a.data, s, L, t, a.K, a.m, a.epochs)
             for s, L, t in itertools.product(a.seeds, a.L, a.theta)]
    path = os.path.join(a.out, "griglia.jsonl")
    done = set()
    if os.path.exists(path):
        for line in open(path):
            r = json.loads(line)
            done.add((r["seed"], r["L"], r["theta"]))
    # ripresa: le configurazioni gia' presenti nel file vengono saltate (utile dopo un'interruzione)
    tasks = [t for t in tasks if (t[1], t[2], t[3]) not in done]
    print(f"{len(tasks)} configurazioni da eseguire", flush=True)
    # as_completed e non map: ogni configurazione viene scritta appena finisce, così se la
    # sessione viene chiusa non si perdono risultati già pronti ma in attesa del proprio turno.
    ex = make_pool(a.workers)
    futures = [ex.submit(run_one, t) for t in tasks]
    with open(path, "a") as f:
        try:
            for fut in as_completed(futures, timeout=None if a.max_ore is None
                                    else max(1.0, a.max_ore * 3600 - (time.time() - t_start))):
                row = fut.result()
                f.write(json.dumps(row) + "\n")
                f.flush()
                print(f"seed {row['seed']} L={row['L']} theta={row['theta']}: "
                      f"KNRN {row['auc_nnae_knrn']:.3f}  NNAE+kNN {row['auc_nnae_knn']:.3f}  "
                      f"AE+kNN {row['auc_ae_knn']:.3f}  Z {row['z']:.4f}  ({row['t_nnae']:.0f}s)", flush=True)
        except TimeoutError:
            print(f"Tempo massimo ({a.max_ore} ore) raggiunto: mi fermo, le configurazioni finite sono salvate.",
                  flush=True)
            for proc in list(getattr(ex, "_processes", {}).values()):
                proc.terminate()
            ex.shutdown(wait=False, cancel_futures=True)
            sys.exit(3)
    ex.shutdown()

if __name__ == "__main__":
    main()
