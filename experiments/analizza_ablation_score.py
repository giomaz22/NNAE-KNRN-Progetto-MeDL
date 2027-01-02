"""Riassume experiments/ablation_score.py: AUC/PR-AUC per variante dello score e sovrapposizione dei vicini.
Uso: python -I experiments/analizza_ablation_score.py results/ablation_score
"""
import json
import os
import sys

import pandas as pd

ORDINE = ["solo k-distance", "solo errore", "KNRN", "somma normalizzata", "somma dei ranghi"]


def main(d):
    raw = [json.loads(l) for l in open(os.path.join(d, "risultati_grezzi.jsonl"))]
    rows = []
    for r in raw:
        for k in ORDINE:
            rows.append({"dataset": r["dataset"], "seed": r["seed"], "metodo": k,
                         "auc": r["auc"][k], "ap": r["ap"][k]})
    df = pd.DataFrame(rows)
    df.to_json(os.path.join(d, "risultati.jsonl"), orient="records", lines=True, force_ascii=False)
    out = ["# Ablation dello score (struttura scelta da Z per seed, stessa rete per tutte le varianti)\n"]
    for m, nome in [("auc", "ROC-AUC"), ("ap", "PR-AUC")]:
        s = df.groupby(["metodo", "dataset"])[m].agg(["mean", "std"])
        t = (s["mean"].round(3).astype(str) + " ± " + s["std"].round(3).astype(str)).unstack().reindex(ORDINE)
        out.append(f"## {nome}\n\n{t.to_markdown()}\n")
    r = pd.DataFrame(raw)
    c = r.groupby("dataset")[["rho_knrn_kd", "rho_knrn_re", "rho_kd_re"]].mean().round(3)
    out.append("## Correlazione di Spearman tra KNRN e le sue parti\n\n" + c.to_markdown() + "\n")
    ov = r.groupby("dataset")[["overlap_ae", "overlap_nnae", "overlap_ae_normali", "overlap_nnae_normali",
                               "overlap_ae_anomali", "overlap_nnae_anomali"]].mean().round(3)
    ov["NNAE meglio (seed)"] = r.assign(m=r.overlap_nnae > r.overlap_ae).groupby("dataset").m.agg(
        lambda x: f"{x.sum()}/{len(x)}")
    out.append("## Sovrapposizione dei 10 vicini (spazio originale vs latente), AE classico e NNAE\n\n"
               + ov.to_markdown() + "\n")
    txt = "\n".join(out)
    open(os.path.join(d, "riepilogo.md"), "w", encoding="utf-8").write(txt)
    print(txt)


if __name__ == "__main__":
    main(sys.argv[1])
