"""Analisi della variante pesata (experiments/variante.py).

Per ogni dataset confronta, a parità di struttura e seed, le varianti dell'ablation e il
tau scelto senza etichette con Z. Riporta anche la diagnosi sui pesi: i vicini anomali
ricevono davvero un peso più basso dei normali? (AUC del peso come "rilevatore" di vicini
anomali: 0.5 = i pesi non sanno nulla.)

Scrive results/variante/risultati.jsonl (dashboard: asse x = moltiplicatore di tau) e riepilogo.md.
Uso: python -I experiments/analizza_variante.py results/variante
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon


def etichetta(r):
    if r.variante == "errore":
        return f"errore τ×{r.mult_tau:g}"
    return r.variante


def main(d):
    g = pd.DataFrame([json.loads(l) for l in open(os.path.join(d, "griglia.jsonl"))])
    g["nome"] = g.apply(etichetta, axis=1)
    # tau scelto da Z (senza etichette) tra i pesi da errore
    err = g[g.variante == "errore"]
    zsel = err.loc[err.groupby(["dataset", "seed"]).z.idxmin()].assign(nome="errore (τ scelto da Z)")
    tutto = pd.concat([g, zsel])

    # dashboard: una curva per metodo in funzione del moltiplicatore di tau
    rows = []
    for _, r in tutto.iterrows():
        for mult in sorted(err.mult_tau.unique()):
            if r.variante == "errore" and r.nome != "errore (τ scelto da Z)":
                if r.mult_tau != mult:
                    continue
                metodo = "pesi da errore"
            else:
                metodo = r.nome
            rows.append({"dataset": r.dataset, "seed": int(r.seed), "metodo": metodo, "tau": mult,
                         "auc": r.auc_nnae_knrn, "ap": r.ap_nnae_knrn})
    pd.DataFrame(rows).to_json(os.path.join(d, "risultati.jsonl"), orient="records", lines=True, force_ascii=False)

    ordine = ["originale", "uniforme", "permutati"] + \
             [f"errore τ×{m:g}" for m in sorted(err.mult_tau.unique())] + ["errore (τ scelto da Z)"]
    out = ["# Variante con vicini pesati dall'errore di ricostruzione\n",
           "Struttura per seed = quella scelta da Z nella replica. ROC-AUC di NNAE+KNRN, media ± std sui seed.\n"]
    for metrica, nome in [("auc_nnae_knrn", "ROC-AUC"), ("ap_nnae_knrn", "PR-AUC")]:
        m = tutto.groupby(["nome", "dataset"])[metrica].agg(["mean", "std"])
        t = (m["mean"].round(3).astype(str) + " ± " + m["std"].round(3).astype(str)).unstack().reindex(ordine)
        out.append(f"## {nome}\n")
        out.append(t.to_markdown() + "\n")
    # differenza appaiata rispetto all'originale (stesso seed)
    base = g[g.variante == "originale"].set_index(["dataset", "seed"]).auc_nnae_knrn
    out.append("## Differenza rispetto all'originale (stesso seed), media e seed migliorati\n")
    righe = []
    for nome in ordine[1:]:
        sel = tutto[tutto.nome == nome].set_index(["dataset", "seed"]).auc_nnae_knrn
        diff = (sel - base).dropna()
        for ds, dd in diff.groupby(level="dataset"):
            righe.append({"variante": nome, "dataset": ds, "delta medio": round(dd.mean(), 4),
                          "seed migliorati": f"{(dd > 0).sum()}/{len(dd)}"})
    out.append(pd.DataFrame(righe).pivot(index="variante", columns="dataset",
                                         values="delta medio").reindex(ordine[1:]).to_markdown() + "\n")
    out.append(pd.DataFrame(righe).pivot(index="variante", columns="dataset",
                                         values="seed migliorati").reindex(ordine[1:]).to_markdown() + "\n")
    # Wilcoxon su tutte le coppie (dataset, seed) insieme: pochi campioni, va letto con cautela
    for nome in ["errore τ×1", "errore (τ scelto da Z)", "uniforme"]:
        sel = tutto[tutto.nome == nome].set_index(["dataset", "seed"]).auc_nnae_knrn
        diff = (sel - base).dropna()
        if len(diff) >= 6 and np.any(diff != 0):
            p = wilcoxon(diff).pvalue
            out.append(f"Wilcoxon {nome} vs originale su {len(diff)} coppie (dataset, seed): p = {p:.3f}.\n")
    diag = err.groupby(["dataset", "mult_tau"])[["peso_medio", "peso_vicini_normali", "peso_vicini_anomali",
                                                 "auc_peso", "frac_vicini_anomali"]].mean()
    out.append("## Diagnosi dei pesi (vicini anomali penalizzati?)\n")
    out.append(diag.round(3).to_markdown() + "\n")
    scelte = zsel.groupby("dataset").mult_tau.value_counts().unstack(fill_value=0)
    out.append(f"τ scelto da Z (numero di seed per moltiplicatore):\n\n{scelte.to_markdown()}\n")
    txt = "\n".join(out)
    open(os.path.join(d, "riepilogo.md"), "w", encoding="utf-8").write(txt)
    print(txt)


if __name__ == "__main__":
    main(sys.argv[1])
