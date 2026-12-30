"""Analisi dell'indicatore Z su tutti i dataset (stile Tab. 4 del paper, ma più completa).

Per ogni dataset con una griglia completa (16 strutture L x theta) confronta la
struttura scelta da Z con la migliore possibile ("oracolo", che usa le etichette
e quindi in pratica non è disponibile) e misura quanto Z è affidabile:

* AUC scelta / migliore / mediana / peggiore e "rimpianto" = migliore - scelta;
* rango della struttura scelta tra le 16;
* Spearman tra Z e AUC di KNRN: deve essere negativo (Z basso = AUC alta);
* Spearman tra Z e AUC del solo RE di NNAE: Z guarda solo il RE, quindi qui
  ci aspettiamo che funzioni sempre;
* ampiezza relativa di Z sulla griglia e rumore di Z tra seed: se le differenze
  di Z tra strutture sono piccole rispetto al rumore, la scelta è quasi casuale;
* struttura scelta seed per seed (stabilità della scelta).

Uso: python -I experiments/analisi_z.py results   (scrive results/analisi_z.md e .json)
"""
import json
import os
import sys

import numpy as np
import pandas as pd

ORDINE = ["cardio", "waveform_noise", "USPS", "fashion_mnist", "STL10", "waveform_senza_rumore"]


def carica(d):
    for nome in ["griglia.jsonl", "griglia_da_log.jsonl"]:
        f = os.path.join(d, nome)
        if os.path.exists(f):
            return pd.DataFrame([json.loads(l) for l in open(f)])
    return None


def auc_ae_re(d, df):
    """AUC del solo errore di ricostruzione di un AE classico, media sulla griglia: dice se
    su questo dataset gli outlier sono davvero i punti peggio ricostruiti (l'ipotesi di Z)."""
    if "auc_ae_re" in df:
        return float(df.auc_ae_re.mean())
    f = os.path.join(d, "riepilogo.md")   # Fashion-MNIST: griglia ricostruita dal log, senza AE-RE
    for riga in open(f) if os.path.exists(f) else []:
        if riga.startswith("| AutoEncoder-RE"):
            return float(riga.split("|")[3].split()[0])
    return np.nan


def analizza(df):
    g = df.groupby(["L", "theta"]).agg(z=("z", "mean"), z_sd=("z", "std"),
                                       auc=("auc_nnae_knrn", "mean")).reset_index()
    if "auc_nnae_re" in df:
        g["auc_re"] = df.groupby(["L", "theta"]).auc_nnae_re.mean().values
    g["rango"] = g.auc.rank(ascending=False, method="min").astype(int)
    scelta, migliore = g.loc[g.z.idxmin()], g.loc[g.auc.idxmax()]
    per_seed = []
    for s, gs in df.groupby("seed"):
        r = gs.loc[gs.z.idxmin()]
        per_seed.append(f"{int(r.L)}/{r.theta}")
    return {
        "seed": int(df.seed.nunique()), "strutture": len(g),
        "scelta": f"L={int(scelta.L)}, θ={scelta.theta}", "auc_scelta": scelta.auc,
        "migliore": f"L={int(migliore.L)}, θ={migliore.theta}", "auc_migliore": migliore.auc,
        "rimpianto": migliore.auc - scelta.auc, "rango": int(scelta.rango),
        "auc_mediana": g.auc.median(), "auc_peggiore": g.auc.min(),
        "spearman_z_auc": g.z.corr(g.auc, method="spearman"),
        "spearman_z_re": g.z.corr(g.auc_re, method="spearman") if "auc_re" in g else np.nan,
        "z_min": g.z.min(), "ampiezza_rel_z": (g.z.max() - g.z.min()) / g.z.mean(),
        "rumore_z_seed": g.z_sd.mean(),
        "rumore_su_ampiezza": g.z_sd.mean() / (g.z.max() - g.z.min()),
        "scelte_per_seed": per_seed, "n_scelte_diverse": len(set(per_seed)),
    }


def main(base):
    righe = {}
    for d in ORDINE:
        df = carica(os.path.join(base, d))
        if df is not None and df.groupby(["L", "theta"]).ngroups == 16:
            righe[d] = analizza(df)
            righe[d]["auc_ae_re"] = auc_ae_re(os.path.join(base, d), df)
    json.dump(righe, open(os.path.join(base, "analisi_z.json"), "w"), indent=1, default=float)

    out = ["# Analisi dell'indicatore Z su tutti i dataset\n",
           "AUC = ROC-AUC di NNAE+KNRN, media sui seed. \"Migliore\" usa le etichette (oracolo).\n",
           "| Dataset | Seed | Scelta da Z | AUC scelta | Migliore | AUC migliore | Rimpianto | Rango /16 | "
           "Mediana | Peggiore | ρ(Z, AUC KNRN) | ρ(Z, AUC RE) | AUC AE-RE |",
           "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for d, r in righe.items():
        out.append(f"| {d} | {r['seed']} | {r['scelta']} | {r['auc_scelta']:.3f} | {r['migliore']} | "
                   f"{r['auc_migliore']:.3f} | {r['rimpianto']:.3f} | {r['rango']} | {r['auc_mediana']:.3f} | "
                   f"{r['auc_peggiore']:.3f} | {r['spearman_z_auc']:.2f} | {r['spearman_z_re']:.2f} | {r['auc_ae_re']:.3f} |")
    out += ["", "## Quanto Z riesce a distinguere le strutture\n",
            "| Dataset | Z minimo | Ampiezza relativa di Z | Rumore di Z tra seed | Rumore / ampiezza | "
            "Scelta seed per seed (L/θ) |",
            "| --- | --- | --- | --- | --- | --- |"]
    for d, r in righe.items():
        out.append(f"| {d} | {r['z_min']:.3f} | {r['ampiezza_rel_z']:.2f} | {r['rumore_z_seed']:.4f} | "
                   f"{r['rumore_su_ampiezza']:.2f} | {', '.join(r['scelte_per_seed'])} |")
    out += ["", "AUC AE-RE = quanto il solo errore di ricostruzione di un AE classico separa gli outlier "
            "(media sulla griglia; 0.5 = a caso). Z presuppone che sia alta."]
    txt = "\n".join(out) + "\n"
    open(os.path.join(base, "analisi_z.md"), "w", encoding="utf-8").write(txt)
    print(txt)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results")
