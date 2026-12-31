"""Analisi della prova sul coefficiente di attrazione β (vedi experiments/attrazione.py).

Unisce β = 200 (replica) con β = 50 e 100 e, per ogni dataset e β, riporta:
* AUC con la struttura scelta da Z come nella Tab. 3 della replica (Z medio sui seed);
* AUC con la struttura scelta da Z seed per seed;
* media sulla griglia, struttura migliore, rimpianto di Z e Spearman tra Z e AUC.

Uso: python -I experiments/analizza_attrazione.py results
"""
import json
import os
import sys

import pandas as pd
from scipy.stats import spearmanr

PAPER = {"waveform_noise": 0.923, "cardio": 0.967}


def main(res):
    nuovi = pd.DataFrame([json.loads(l) for l in open(os.path.join(res, "attrazione", "griglia.jsonl"))])
    parti = [nuovi]
    for ds in nuovi.dataset.unique():
        r = pd.DataFrame([json.loads(l) for l in open(os.path.join(res, ds, "griglia.jsonl"))])
        parti.append(r.assign(dataset=ds, beta=200.0)[["dataset", "seed", "L", "theta", "beta",
                                                       "auc_nnae_knrn", "ap_nnae_knrn", "auc_nnae_re", "z"]])
    g = pd.concat(parti, ignore_index=True)
    g = g[g.seed.isin(nuovi.seed.unique())]
    righe = []
    for (ds, beta), x in g.groupby(["dataset", "beta"]):
        media = x.groupby(["L", "theta"])[["z", "auc_nnae_knrn"]].mean()
        scelta = media.z.idxmin()
        per_seed = x.loc[x.groupby("seed").z.idxmin()]
        best = x.loc[x.groupby("seed").auc_nnae_knrn.idxmax()]
        rho = x.groupby("seed").apply(lambda s: spearmanr(s.z, s.auc_nnae_knrn)[0]).mean()
        righe.append({
            "dataset": ds, "β": int(beta), "paper": PAPER.get(ds),
            "Z medio sui seed: struttura": f"{scelta[0]}/{scelta[1]}",
            "AUC (Z medio)": media.auc_nnae_knrn[scelta],
            "AUC (Z per seed)": per_seed.auc_nnae_knrn.mean(),
            "std (Z per seed)": per_seed.auc_nnae_knrn.std(),
            "media griglia": x.auc_nnae_knrn.mean(),
            "peggiore struttura": media.auc_nnae_knrn.min(),
            "migliore (oracolo)": best.auc_nnae_knrn.mean(),
            "rimpianto (Z per seed)": (best.auc_nnae_knrn.values - per_seed.auc_nnae_knrn.values).mean(),
            "ρ(Z, AUC)": rho, "AUC solo RE (media)": x.auc_nnae_re.mean()})
    t = pd.DataFrame(righe)
    tab = {}
    for ds, x in g.groupby("dataset"):
        tab[ds] = x.pivot_table(index=["L", "theta"], columns="beta", values="auc_nnae_knrn").round(3)
    out = ["# Coefficiente di attrazione β (regu1): β = 200 è il valore del codice originale\n",
           t.round(3).to_markdown(index=False) + "\n"]
    for ds, x in tab.items():
        out.append(f"## {ds}: ROC-AUC media sui seed per struttura e β\n")
        out.append(x.to_markdown() + "\n")
    t.to_json(os.path.join(res, "attrazione", "riepilogo.json"), orient="records", force_ascii=False, indent=1)
    txt = "\n".join(out)
    open(os.path.join(res, "attrazione", "riepilogo.md"), "w", encoding="utf-8").write(txt)
    print(txt)


if __name__ == "__main__":
    main(sys.argv[1])
