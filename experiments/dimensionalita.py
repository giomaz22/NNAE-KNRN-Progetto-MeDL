"""Obiettivo 2: effetto della dimensionalità su UCI HAR (scenari di data/har/prepara_har.py).

Per ogni scenario (attività anomala, seed, numero di feature d) si esegue lo stesso
protocollo della replica: si addestrano AE e NNAE su una griglia di strutture, si
calcolano le baseline e poi si sceglie la struttura con Z (analizza_dimensionalita.py).

Griglia ridotta rispetto alla replica: L in {3, 5} e theta in {0.2, 0.4, 0.6, 0.8}.
Con 561 feature una rete con L = 9 richiede quasi mezz'ora per configurazione e gli
scenari sono 108: la griglia completa costerebbe giorni di calcolo. Nella replica la
struttura migliore aveva L <= 5 su 4 dataset su 5.

Le configurazioni vengono eseguite in quest'ordine: seed, poi d crescente, poi attività.
Se il tempo finisce, si ha comunque un seed completo su tutte le dimensioni.

Uso: python -I experiments/dimensionalita.py --scenari data/har_dim --out results/dimensionalita --workers 4
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import TimeoutError, as_completed

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from replica import baselines, make_pool, run_one  # stesso codice della replica

GRID_L = [3, 5]
GRID_THETA = [0.2, 0.4, 0.6, 0.8]
# Sotto questa soglia di feature la rete è così piccola che la GPU è più lenta della CPU
# (misurato su Kaggle: con 10 feature 100-200 s su GPU contro 20 s su CPU, perché il tempo va
# nel trasferire 24 batch per epoca e non nei calcoli). Sopra la soglia si usa la GPU, se c'è.
GPU_MIN_FEATURE = 200


def task_scenario(task):
    """Una struttura su uno scenario: riusa run_one della replica e aggiunge i dati dello scenario."""
    meta, data_dir, L, theta, K, m = task
    richiesto = os.environ.setdefault("NNAE_DEVICE_RICHIESTO", os.environ.get("NNAE_DEVICE", "cpu"))
    os.environ["NNAE_DEVICE"] = richiesto if meta["n_feature"] >= GPU_MIN_FEATURE else "cpu"
    row = run_one((data_dir, meta["seed_scenario"], L, theta, K, m, None))
    row.update(meta)
    row["dispositivo"] = os.environ["NNAE_DEVICE"]
    return row


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--scenari", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--K", type=int, default=100)
    p.add_argument("--m", type=int, default=4)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--max-ore", type=float, default=None)
    a = p.parse_args()
    t_start = time.time()
    os.makedirs(a.out, exist_ok=True)
    scenari = json.load(open(os.path.join(a.scenari, "scenari.json")))
    scenari.sort(key=lambda s: (s["seed_scenario"], s["n_feature"], s["attivita"]))

    # baseline (kNN nello spazio originale e Isolation Forest): veloci, si calcolano subito
    path_b = os.path.join(a.out, "baselines.jsonl")
    fatte_b = {json.loads(l)["scenario"] for l in open(path_b)} if os.path.exists(path_b) else set()
    with open(path_b, "a") as f:
        for s in scenari:
            if s["scenario"] not in fatte_b:
                b = baselines(os.path.join(a.scenari, s["scenario"]), [s["seed_scenario"]], a.K)
                f.write(json.dumps({**s, "auc_knn": b["knn"]["auc"], "ap_knn": b["knn"]["ap"],
                                    "auc_iforest": b["iforest"][0]["auc"], "ap_iforest": b["iforest"][0]["ap"]}) + "\n")
    print(f"baseline pronte per {len(scenari)} scenari", flush=True)

    path = os.path.join(a.out, "griglia.jsonl")
    fatte = set()
    if os.path.exists(path):
        for l in open(path):
            r = json.loads(l)
            fatte.add((r["scenario"], r["L"], r["theta"]))
    tasks = [(s, os.path.join(a.scenari, s["scenario"]), L, t, a.K, a.m)
             for s in scenari for L in GRID_L for t in GRID_THETA
             if (s["scenario"], L, t) not in fatte]
    print(f"{len(tasks)} configurazioni da eseguire", flush=True)
    ex = make_pool(a.workers)
    futures = [ex.submit(task_scenario, t) for t in tasks]
    with open(path, "a") as f:
        try:
            for fut in as_completed(futures, timeout=None if a.max_ore is None
                                    else max(1.0, a.max_ore * 3600 - (time.time() - t_start))):
                r = fut.result()
                f.write(json.dumps(r) + "\n")
                f.flush()
                print(f"{r['scenario']} L={r['L']} theta={r['theta']}: KNRN {r['auc_nnae_knrn']:.3f} "
                      f"Z {r['z']:.4f} ({r['t_ae'] + r['t_nnae']:.0f}s)", flush=True)
        except TimeoutError:
            print(f"Tempo massimo ({a.max_ore} ore) raggiunto: le configurazioni finite sono salvate.", flush=True)
            for proc in list(getattr(ex, "_processes", {}).values()):
                proc.terminate()
            ex.shutdown(wait=False, cancel_futures=True)
            sys.exit(3)
    ex.shutdown()


if __name__ == "__main__":
    main()
