"""Riassume i risultati di replica.py: tabella stile Tab. 3 e Tab. 4 del paper.

Uso: python -I experiments/analizza_replica.py results/cardio
"""
import json
import os
import sys

import numpy as np
import pandas as pd

METHODS = ["NN (k=100)", "Isolation Forest", "AutoEncoder-RE", "RAE", "AE+kNN", "NNAE+kNN", "NNAE+KNRN"]
PAPER_ALL = {  # Tab. 3 del paper (ROC-AUC)
    "cardio": [0.949, 0.927, 0.796, 0.838, 0.921, 0.966, 0.967],
    "waveform_noise": [0.854, 0.859, 0.529, 0.540, 0.901, 0.927, 0.923],
    "USPS": [0.967, 0.924, 0.710, 0.834, 0.889, 0.958, 0.984],
    "fashion_mnist": [0.899, 0.900, 0.837, 0.797, 0.904, 0.939, 0.940],
    "STL10": [0.533, 0.617, 0.587, 0.545, 0.655, 0.748, 0.750],
}


def ms(x):
    return f"{np.mean(x):.3f} ± {np.std(x, ddof=1):.3f}" if len(x) > 1 else f"{np.mean(x):.3f}"


def main(d):
    rows = [json.loads(l) for l in open(os.path.join(d, "griglia.jsonl"))]
    df = pd.DataFrame(rows)
    base = json.load(open(os.path.join(d, "baselines.json")))
    seeds = sorted(int(s) for s in df.seed.unique())

    # media sui seed per ogni struttura (come il codice originale, che media 3 ripetizioni)
    g = df.groupby(["L", "theta"]).agg(
        z=("z", "mean"), knrn=("auc_nnae_knrn", "mean"), knrn_sd=("auc_nnae_knrn", "std"),
        nnknn=("auc_nnae_knn", "mean"), aeknn=("auc_ae_knn", "mean"), aere=("auc_ae_re", "mean"),
        ap_knrn=("ap_nnae_knrn", "mean"), t=("t_nnae", "mean")).reset_index()
    g["rank_auc"] = g.knrn.rank(ascending=False, method="min").astype(int)
    g = g.sort_values("z")
    zsel = g.iloc[0]            # struttura con Z medio minimo: e' quella che il metodo userebbe senza etichette
    best = g.sort_values("knrn", ascending=False).iloc[0]   # "oracolo": usa le etichette, solo come riferimento

    sel = df[(df.L == zsel.L) & (df.theta == zsel.theta)]
    out = []
    out.append(f"# Replica su {os.path.basename(d)} ({len(seeds)} seed: {seeds}), K={df.K.iloc[0]}, m={df.m.iloc[0]}\n")
    out.append(f"Struttura scelta da Z (Z medio minimo): L={int(zsel.L)}, theta={zsel.theta}, "
               f"dims={sel.dims.iloc[0]}, Z={zsel.z:.4f}\n")
    out.append("## Confronto con la Tab. 3 del paper (AUC, struttura scelta da Z)\n")
    PAPER = dict(zip(METHODS, PAPER_ALL.get(os.path.basename(os.path.normpath(d)), [np.nan] * 7)))
    out.append("| Metodo | Paper | Nostra replica (media ± dev. std) | AP nostra |")
    out.append("| --- | --- | --- | --- |")
    ifo = [r["auc"] for r in base["iforest"]]
    ifo_ap = [r["ap"] for r in base["iforest"]]
    lines = [
        ("NN (k=100)", [base["knn"]["auc"]], [base["knn"]["ap"]]),
        ("Isolation Forest", ifo, ifo_ap),
        ("AutoEncoder-RE", sel.auc_ae_re, sel.ap_ae_re),
        ("AE+kNN", sel.auc_ae_knn, sel.ap_ae_knn),
        ("NNAE+kNN", sel.auc_nnae_knn, sel.ap_nnae_knn),
        ("NNAE+KNRN", sel.auc_nnae_knrn, sel.ap_nnae_knrn),
    ]
    rae_path = os.path.join(d, "rae.jsonl")
    rae = None
    if os.path.exists(rae_path):
        rae = pd.DataFrame([json.loads(l) for l in open(rae_path)])
        lines.insert(3, ("RAE", rae.auc, rae.ap))
    for name, a, p in lines:
        out.append(f"| {name} | {PAPER[name]:.3f} | {ms(list(a))} | {np.mean(list(p)):.3f} |")
    out.append("")
    if rae is not None:
        out.append("RAE: media su seed e su tutta la griglia di lambda (lambda = c * sqrt(d)), che il paper non specifica.\n")
        out.append("| c | lambda | AUC | AP | quota righe di S non nulle |")
        out.append("| --- | --- | --- | --- | --- |")
        for c, r in rae.groupby("c"):
            out.append(f"| {c} | {r['lambda'].iloc[0]:.3f} | {ms(r.auc)} | {r.ap.mean():.3f} | {r.frac_S_nonzero.mean():.2f} |")
        out.append("")
    out.append("## Indicatore Z (stile Tab. 4)\n")
    out.append(f"- AUC migliore nella griglia: {best.knrn:.3f} (L={int(best.L)}, theta={best.theta})")
    out.append(f"- AUC della struttura scelta da Z: {zsel.knrn:.3f}, posizione {int(zsel.rank_auc)} su {len(g)}")
    rho = pd.Series(g.z.values).corr(pd.Series(g.knrn.values), method="spearman")
    out.append(f"- Correlazione di Spearman tra Z e AUC di KNRN sulle {len(g)} strutture: {rho:.2f}\n")
    out.append("## Tutte le strutture (medie sui seed, ordinate per Z)\n")
    out.append("| L | theta | Z | KNRN AUC | sd | NNAE+kNN | AE+kNN | AE-RE | AP KNRN | rango AUC | t NNAE (s) |")
    out.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for _, r in g.iterrows():
        out.append(f"| {int(r.L)} | {r.theta} | {r.z:.4f} | {r.knrn:.3f} | {r.knrn_sd:.3f} | {r.nnknn:.3f} | "
                   f"{r.aeknn:.3f} | {r.aere:.3f} | {r.ap_knrn:.3f} | {int(r.rank_auc)} | {r.t:.0f} |")
    txt = "\n".join(out)
    open(os.path.join(d, "riepilogo.md"), "w").write(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main(sys.argv[1])
