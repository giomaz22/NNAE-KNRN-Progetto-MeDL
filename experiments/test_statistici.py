"""Test di Wilcoxon (signed-rank) tra NNAE+KNRN e le baseline.

Il paper confronta medie su 3 seed senza alcun test. Qui, per ogni esperimento, confrontiamo
NNAE+KNRN (struttura scelta da Z) con ogni baseline su coppie appaiate (stesso dataset, seed,
scenario), test a due code, e correggiamo con Holm-Bonferroni perché i confronti sono più d'uno.

Insiemi di coppie:
* replica: (dataset, seed) su Cardio, USPS, Waveform, STL10 (Fashion-MNIST ha solo i valori
  recuperati dal log, senza baseline per seed: escluso); struttura scelta da Z medio sui seed,
  come nella Tab. 3. Solo 16 coppie, e kNN e' deterministico (un solo valore per dataset): i seed
  dello stesso dataset non sono prove indipendenti, quindi anche qui il p-value e' indicativo;
* dimensionalità: i 108 scenari HAR (anche separati in dinamiche e statiche);
* contaminazione: (seed, contaminazione) per ciascun dataset, 30 coppie. Le coppie con
  contaminazioni diverse dello stesso seed non sono indipendenti (insiemi annidati): il p-value
  è indicativo.

Uso: python -I experiments/test_statistici.py results
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

DINAMICHE = {"WALKING", "WALKING_UPSTAIRS", "WALKING_DOWNSTAIRS"}


def holm(p):
    """Correzione di Holm-Bonferroni (p-value aggiustati)."""
    p = np.asarray(p, float)
    o = np.argsort(p)
    adj = np.empty_like(p)
    cur = 0.0
    for i, j in enumerate(o):
        cur = max(cur, min(1.0, (len(p) - i) * p[j]))
        adj[j] = cur
    return adj


def confronta(df, rif, baseline, insieme):
    """df: una riga per coppia, una colonna per metodo."""
    righe = []
    for b in baseline:
        x = df[[rif, b]].dropna()
        diff = x[rif] - x[b]
        p = wilcoxon(diff).pvalue if np.any(diff != 0) else 1.0
        righe.append({"insieme": insieme, "baseline": b, "n coppie": len(x), "AUC KNRN": x[rif].mean(),
                      "AUC baseline": x[b].mean(), "differenza media": diff.mean(),
                      "KNRN vince": f"{(diff > 0).sum()}/{len(x)}", "p": p})
    t = pd.DataFrame(righe)
    t["p (Holm)"] = holm(t.p)
    t["esito"] = np.where(t["p (Holm)"] < 0.05, np.where(t["differenza media"] > 0, "KNRN meglio", "KNRN peggio"),
                          "nessuna differenza significativa")
    return t


def replica(res):
    rows = []
    for ds in ["cardio", "USPS", "waveform_noise", "STL10"]:
        g = pd.DataFrame([json.loads(l) for l in open(os.path.join(res, ds, "griglia.jsonl"))])
        b = json.load(open(os.path.join(res, ds, "baselines.json")))
        L, th = g.groupby(["L", "theta"]).z.mean().idxmin()
        sel = g[(g.L == L) & (g.theta == th)]
        ifo = {r["seed"]: r["auc"] for r in b["iforest"]}
        for _, r in sel.iterrows():
            rows.append({"dataset": ds, "seed": r.seed, "NNAE+KNRN": r.auc_nnae_knrn, "kNN": b["knn"]["auc"],
                         "Isolation Forest": ifo.get(r.seed), "AutoEncoder-RE": r.auc_ae_re,
                         "AE+kNN": r.auc_ae_knn, "NNAE+kNN": r.auc_nnae_knn})
    return pd.DataFrame(rows)


def dimensionalita(res):
    df = pd.DataFrame([json.loads(l) for l in open(os.path.join(res, "dimensionalita", "risultati.jsonl"))])
    df = df[~df.scenario.isin(["tutte le attività", "attività dinamiche", "attività statiche"])]
    return df.pivot_table(index=["scenario", "seed", "n_feature"], columns="metodo", values="auc").reset_index()


def contaminazione(res):
    df = pd.DataFrame([json.loads(l) for l in open(os.path.join(res, "contaminazione", "risultati.jsonl"))])
    t = df.pivot_table(index=["dataset", "seed", "contaminazione"], columns="metodo", values="auc").reset_index()
    return t.rename(columns={"NNAE+KNRN (Z sul training)": "NNAE+KNRN"})


def main(res):
    base = ["kNN", "Isolation Forest", "AutoEncoder-RE", "AE+kNN", "NNAE+kNN"]
    tabelle = [confronta(replica(res), "NNAE+KNRN", base, "replica (4 dataset × seed)")]
    h = dimensionalita(res)
    tabelle.append(confronta(h, "NNAE+KNRN", base, "HAR, tutti i 108 scenari"))
    tabelle.append(confronta(h[h.scenario.isin(DINAMICHE)], "NNAE+KNRN", base, "HAR, anomalie dinamiche"))
    tabelle.append(confronta(h[~h.scenario.isin(DINAMICHE)], "NNAE+KNRN", base, "HAR, anomalie statiche"))
    c = contaminazione(res)
    for ds in c.dataset.unique():
        tabelle.append(confronta(c[c.dataset == ds], "NNAE+KNRN", base, f"contaminazione, {ds}"))
        tabelle.append(confronta(c[(c.dataset == ds) & (c.contaminazione >= 10)], "NNAE+KNRN", base,
                                 f"contaminazione ≥10%, {ds}"))
    t = pd.concat(tabelle, ignore_index=True)
    out = os.path.join(res, "test_statistici")
    os.makedirs(out, exist_ok=True)
    t.to_json(os.path.join(out, "wilcoxon.json"), orient="records", force_ascii=False, indent=1)
    txt = ("# Test di Wilcoxon: NNAE+KNRN contro le baseline (ROC-AUC, coppie appaiate, due code, Holm)\n\n"
           + t.round(4).to_markdown(index=False) + "\n")
    open(os.path.join(out, "wilcoxon.md"), "w", encoding="utf-8").write(txt)
    print(txt)


if __name__ == "__main__":
    main(sys.argv[1])
