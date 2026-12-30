"""Analisi dell'esperimento sulla dimensionalità (Obiettivo 2).

Per ogni scenario (attività anomala, seed, d) sceglie la struttura con Z, come nella
replica, e raccoglie gli score di tutti i metodi su quella struttura. Poi riassume:

* AUC e PR-AUC medie in funzione del numero di feature d, per ogni metodo;
* il guadagno di NNAE+KNRN su kNN al variare di d: secondo la motivazione del paper
  dovrebbe crescere con d (curse of dimensionality);
* quanto Z sceglie bene (rimpianto rispetto alla struttura migliore) al variare di d.

I risultati sono separati anche per tipo di attività anomala: dinamiche (camminare,
salire, scendere) e statiche (seduto, in piedi, sdraiato). Le statiche formano gruppi
più compatti dei normali, quindi un metodo basato sulle distanze tende a vederle come
normali: è una proprietà del protocollo one-class-vs-rest che va dichiarata.

Scrive results/dimensionalita/risultati.jsonl (formato letto dalla dashboard) e riepilogo.md.
Uso: python -I experiments/analizza_dimensionalita.py results/dimensionalita
"""
import json
import os
import sys

import numpy as np
import pandas as pd

DINAMICHE = {"WALKING", "WALKING_UPSTAIRS", "WALKING_DOWNSTAIRS"}
METODI = [("kNN", "knn"), ("Isolation Forest", "iforest"), ("AutoEncoder-RE", "ae_re"),
          ("AE+kNN", "ae_knn"), ("NNAE+kNN", "nnae_knn"), ("NNAE+KNRN", "nnae_knrn")]


def righe_per_scenario(g, b):
    """Una riga per metodo, con la struttura scelta da Z (Z minimo) per i metodi con rete."""
    zs = g.loc[g.z.idxmin()]
    best = g.loc[g.auc_nnae_knrn.idxmax()]
    out = []
    for nome, k in METODI:
        src = b if k in ("knn", "iforest") else zs
        out.append({"metodo": nome, "auc": float(src[f"auc_{k}"]), "ap": float(src[f"ap_{k}"])})
    out.append({"metodo": "NNAE+KNRN (struttura migliore)", "auc": float(best.auc_nnae_knrn),
                "ap": float(best.ap_nnae_knrn)})
    # media su tutta la griglia: dice com'è il metodo "in generale", senza scegliere nulla
    out.append({"metodo": "NNAE+KNRN (media griglia)", "auc": float(g.auc_nnae_knrn.mean()),
                "ap": float(g.ap_nnae_knrn.mean())})
    extra = {"L_z": int(zs.L), "theta_z": float(zs.theta), "z_min": float(zs.z),
             "rimpianto_z": float(best.auc_nnae_knrn - zs.auc_nnae_knrn)}
    return out, extra


def main(d):
    g = pd.DataFrame([json.loads(l) for l in open(os.path.join(d, "griglia.jsonl"))])
    b = pd.DataFrame([json.loads(l) for l in open(os.path.join(d, "baselines.jsonl"))]).set_index("scenario")
    g["tipo_att"] = np.where(g.attivita.isin(DINAMICHE), "dinamica", "statica")
    n_strutture = g.groupby(["L", "theta"]).ngroups
    completi = g.groupby("scenario").size()
    completi = completi[completi == n_strutture].index
    rows = []
    for sc in completi:
        gs = g[g.scenario == sc]
        meta = gs.iloc[0]
        righe, extra = righe_per_scenario(gs.reset_index(drop=True), b.loc[sc])
        for r in righe:
            rows.append({**r, **extra, "scenario": meta.attivita, "seed": int(meta.seed_scenario),
                         "n_feature": int(meta.n_feature),
                         "tipo": "dinamica" if meta.attivita in DINAMICHE else "statica"})
    df = pd.DataFrame(rows)
    # la dashboard raggruppa per "scenario": aggiungiamo anche le medie su tutte le attività e per tipo
    tutte = pd.concat([df.assign(scenario="tutte le attività"),
                       df.assign(scenario=df.tipo.map({"dinamica": "attività dinamiche",
                                                       "statica": "attività statiche"})), df])
    with open(os.path.join(d, "risultati.jsonl"), "w") as f:
        for r in tutte.to_dict("records"):
            f.write(json.dumps(r) + "\n")

    out = [f"# Dimensionalità su UCI HAR ({len(completi)} scenari completi su "
           f"{b.shape[0]}, griglia {n_strutture} strutture, struttura scelta da Z)\n"]
    for titolo, sel in [("Tutte le attività", df), ("Attività anomale dinamiche", df[df.tipo == "dinamica"]),
                        ("Attività anomale statiche", df[df.tipo == "statica"])]:
        if sel.empty:
            continue
        for metrica, nome in [("auc", "ROC-AUC"), ("ap", "PR-AUC")]:
            t = sel.pivot_table(index="metodo", columns="n_feature", values=metrica, aggfunc="mean")
            t = t.reindex([m for m, _ in METODI] + ["NNAE+KNRN (media griglia)",
                                                    "NNAE+KNRN (struttura migliore)"])
            out.append(f"## {titolo}: {nome} media per numero di feature\n")
            out.append(t.round(3).to_markdown() + "\n")
        p = sel.pivot_table(index=["scenario", "seed", "n_feature"], columns="metodo", values="auc")
        gain = (p["NNAE+KNRN"] - p["kNN"]).groupby(level="n_feature").agg(["mean", "std"])
        rho = pd.Series(gain.index).corr(pd.Series(gain["mean"].values), method="spearman")
        out.append(f"Guadagno NNAE+KNRN − kNN (AUC) per d: " +
                   ", ".join(f"d={k}: {v:+.3f}" for k, v in gain["mean"].items()) +
                   f". Spearman tra d e guadagno medio: {rho:.2f}.\n")
    r = df[df.metodo == "NNAE+KNRN"].groupby("n_feature").agg(
        rimpianto=("rimpianto_z", "mean"), z_min=("z_min", "mean"))
    out.append("## Indicatore Z al variare di d\n")
    out.append(r.round(3).to_markdown() + "\n")
    # Quale struttura sceglie Z? Se al crescere di d sceglie sempre la stessa (la più compressa),
    # il calo di NNAE+KNRN può dipendere dalla scelta e non dal metodo in sé.
    g["struttura"] = g.L.astype(str) + "/" + g.theta.astype(str)
    gc = g[g.scenario.isin(completi)]
    scelte = gc.loc[gc.groupby("scenario").z.idxmin()]
    out.append("## Struttura scelta da Z (numero di scenari su 18 per ogni d)\n")
    out.append(pd.crosstab(scelte.struttura, scelte.n_feature).to_markdown() + "\n")
    out.append("## ROC-AUC media di NNAE+KNRN per struttura (L/θ) e d\n")
    out.append(gc.pivot_table(index="struttura", columns="n_feature", values="auc_nnae_knrn")
               .round(3).to_markdown() + "\n")
    # Diagnosi a posteriori (usa il risultato precedente, quindi NON è un metodo):
    # cosa succede se Z non può scegliere la struttura più compressa 5/0.2 (latente di 3 o 4 unità).
    alt = gc[gc.struttura != "5/0.2"]
    alt = alt.loc[alt.groupby("scenario").z.idxmin()]
    t = pd.DataFrame({"Z": scelte.groupby(["n_feature", "tipo_att"]).auc_nnae_knrn.mean(),
                      "Z senza 5/0.2": alt.groupby(["n_feature", "tipo_att"]).auc_nnae_knrn.mean()}).unstack()
    out.append("## Diagnosi: NNAE+KNRN con Z che esclude la struttura 5/0.2 (solo a posteriori)\n")
    out.append(t.round(3).to_markdown() + "\n")
    t = gc.groupby(["n_feature", "tipo_att"])[["auc_ae_re", "auc_nnae_re"]].mean().unstack()
    out.append("## Errore di ricostruzione come score (media griglia)\n")
    out.append(t.round(3).to_markdown() + "\n")
    sd = scelte.groupby(["attivita", "n_feature"]).auc_nnae_knrn.std().groupby("n_feature").mean()
    out.append("Deviazione standard tra seed di NNAE+KNRN (media sulle attività): " +
               ", ".join(f"d={k}: {v:.3f}" for k, v in sd.items()) + ".\n")
    out.append("## Per attività (ROC-AUC di NNAE+KNRN e di kNN, media sui seed)\n")
    t = df[df.metodo.isin(["kNN", "NNAE+KNRN"])].pivot_table(index=["scenario", "metodo"], columns="n_feature",
                                                             values="auc", aggfunc="mean")
    out.append(t.round(3).to_markdown() + "\n")
    txt = "\n".join(out)
    open(os.path.join(d, "riepilogo.md"), "w", encoding="utf-8").write(txt)
    print(txt)


if __name__ == "__main__":
    main(sys.argv[1])
