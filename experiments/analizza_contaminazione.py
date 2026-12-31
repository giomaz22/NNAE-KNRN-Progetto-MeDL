"""Analisi dell'esperimento sulla contaminazione.

Per ogni (dataset, seed, contaminazione) sceglie la struttura in due modi senza etichette:
con Z calcolato sul training (come nel paper) e con Z calcolato sulla validation (dati non
visti dalla rete). Poi riassume, al variare della quota di anomalie nel training:

* ROC-AUC e PR-AUC sul test di tutti i metodi;
* il rimpianto di Z (struttura migliore − struttura scelta) e la correlazione di Spearman
  tra Z e AUC sulla griglia (dovrebbe essere negativa: Z basso = AUC alta);
* quanto bene il metodo trova le anomalie presenti nel training (scenario trasduttivo).

Scrive results/contaminazione/risultati.jsonl (formato della dashboard) e riepilogo.md.
Uso: python -I experiments/analizza_contaminazione.py results/contaminazione
"""
import json
import os
import sys

import pandas as pd
from scipy.stats import spearmanr

METODI = [("kNN", "knn"), ("Isolation Forest", "iforest"), ("AutoEncoder-RE", "ae_re"),
          ("AE+kNN", "ae_knn"), ("NNAE+kNN", "nnae_knn")]


def righe(g, b):
    """Righe in formato dashboard per un (dataset, seed, contaminazione) con griglia completa."""
    zt, zv = g.loc[g.z_train.idxmin()], g.loc[g.z_val.idxmin()]
    best = g.loc[g.auc_nnae_knrn.idxmax()]
    out = []
    for nome, k in METODI:
        src = b if k in ("knn", "iforest") else zt
        out.append({"metodo": nome, "auc": float(src[f"auc_{k}"]), "ap": float(src[f"ap_{k}"])})
    out += [{"metodo": "NNAE+KNRN (Z sul training)", "auc": float(zt.auc_nnae_knrn), "ap": float(zt.ap_nnae_knrn)},
            {"metodo": "NNAE+KNRN (Z sulla validation)", "auc": float(zv.auc_nnae_knrn),
             "ap": float(zv.ap_nnae_knrn)},
            {"metodo": "NNAE+KNRN (media griglia)", "auc": float(g.auc_nnae_knrn.mean()),
             "ap": float(g.ap_nnae_knrn.mean())},
            {"metodo": "NNAE+KNRN (struttura migliore)", "auc": float(best.auc_nnae_knrn),
             "ap": float(best.ap_nnae_knrn)}]
    extra = {"scelta_z_train": f"{int(zt.L)}/{zt.theta}", "scelta_z_val": f"{int(zv.L)}/{zv.theta}",
             "migliore": f"{int(best.L)}/{best.theta}",
             "rimpianto_z_train": float(best.auc_nnae_knrn - zt.auc_nnae_knrn),
             "rimpianto_z_val": float(best.auc_nnae_knrn - zv.auc_nnae_knrn),
             "rho_z_train": float(spearmanr(g.z_train, g.auc_nnae_knrn)[0]),
             "rho_z_val": float(spearmanr(g.z_val, g.auc_nnae_knrn)[0]),
             "z_train_min": float(zt.z_train),
             "auc_train_knrn_z": float(zt.get("auc_train_knrn", float("nan")))}
    return out, extra


def main(d):
    g = pd.DataFrame([json.loads(l) for l in open(os.path.join(d, "griglia.jsonl"))])
    b = pd.DataFrame([json.loads(l) for l in open(os.path.join(d, "baselines.jsonl"))])
    b = b.set_index(["dataset", "seed", "contaminazione"])
    n_strutture = g.groupby(["L", "theta"]).ngroups
    rows = []
    for key, gs in g.groupby(["dataset", "seed", "contaminazione"]):
        if len(gs) < n_strutture:
            continue
        rr, extra = righe(gs.reset_index(drop=True), b.loc[key])
        for r in rr:
            rows.append({**r, **extra, "dataset": key[0], "seed": key[1],
                         "contaminazione": round(100 * key[2], 1)})
    df = pd.DataFrame(rows)
    with open(os.path.join(d, "risultati.jsonl"), "w", encoding="utf-8") as f:
        for r in df.to_dict("records"):
            f.write(json.dumps(r) + "\n")

    out = [f"# Contaminazione del training (protocollo induttivo, {n_strutture} strutture, "
           f"{df.seed.nunique()} seed, test fisso 370 normali + 30 anomalie)\n"]
    ordine = [m for m, _ in METODI] + ["NNAE+KNRN (Z sul training)", "NNAE+KNRN (Z sulla validation)",
                                       "NNAE+KNRN (media griglia)", "NNAE+KNRN (struttura migliore)"]
    for ds, sel in df.groupby("dataset"):
        for metrica, nome in [("auc", "ROC-AUC"), ("ap", "PR-AUC")]:
            t = sel.pivot_table(index="metodo", columns="contaminazione", values=metrica, aggfunc="mean")
            out.append(f"## {ds}: {nome} sul test al variare delle anomalie nel training (%)\n")
            out.append(t.reindex(ordine).round(3).to_markdown() + "\n")
        sd = sel[sel.metodo == "NNAE+KNRN (Z sul training)"].groupby("contaminazione").auc.std()
        out.append("Deviazione standard tra seed (ROC-AUC) di NNAE+KNRN con Z sul training: " +
                   ", ".join(f"{c}%: {v:.3f}" for c, v in sd.items()) + ".\n")
        k = sel[sel.metodo == "kNN"].drop_duplicates(["seed", "contaminazione"])
        t = k.groupby("contaminazione")[["rimpianto_z_train", "rimpianto_z_val", "rho_z_train", "rho_z_val",
                                         "z_train_min", "auc_train_knrn_z"]].mean()
        out.append(f"## {ds}: quanto sceglie bene Z\n")
        out.append(t.round(3).to_markdown() + "\n")
        scelte = pd.crosstab(k.scelta_z_train, k.contaminazione)
        out.append(f"Strutture scelte da Z sul training (numero di seed):\n\n{scelte.to_markdown()}\n")
    txt = "\n".join(out)
    open(os.path.join(d, "riepilogo.md"), "w", encoding="utf-8").write(txt)
    print(txt)


if __name__ == "__main__":
    main(sys.argv[1])
