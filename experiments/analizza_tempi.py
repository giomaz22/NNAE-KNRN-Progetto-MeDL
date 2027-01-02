"""Quanto costa NNAE rispetto a un autoencoder classico?

Usiamo i tempi gia' salvati dalla replica (campi t_ae, t_neighbors e t_nnae di griglia.jsonl):
per ogni configurazione (struttura, seed) calcoliamo il rapporto t_nnae / t_ae e ne prendiamo la
mediana. Il rapporto e' piu' affidabile dei secondi: AE e NNAE della stessa configurazione girano
uno dopo l'altro nello stesso processo, mentre i secondi dipendono dalla macchina (Cardio, Waveform
e USPS su CPU, STL10 su GPU Kaggle) e dagli altri processi in parallelo.

Fashion-MNIST non c'e': dal log di Kaggle abbiamo recuperato solo il tempo di NNAE, non quello dell'AE.

Uso: python -I experiments/analizza_tempi.py results
"""
import json
import os
import sys

import pandas as pd

DATASETS = ["cardio", "waveform_noise", "USPS", "STL10"]


def main(res):
    righe = []
    for ds in DATASETS:
        g = pd.DataFrame([json.loads(l) for l in open(os.path.join(res, ds, "griglia.jsonl"))])
        rapporto = g.t_nnae / g.t_ae
        righe.append({"dataset": ds, "configurazioni": len(g),
                      "AE (s, mediana)": g.t_ae.median(), "NNAE (s, mediana)": g.t_nnae.median(),
                      "ricerca vicini (s, mediana)": g.t_neighbors.median(),
                      "NNAE/AE (mediana)": rapporto.median(),
                      # meta' centrale delle configurazioni: dice quanto cambia il rapporto con la struttura
                      "NNAE/AE (25%-75%)": f"{rapporto.quantile(0.25):.1f}-{rapporto.quantile(0.75):.1f}"})
    txt = ("# Tempi di addestramento: NNAE contro AE classico\n\n"
           + pd.DataFrame(righe).round(2).to_markdown(index=False) + "\n")
    out = os.path.join(res, "tempi.md")
    with open(out, "w", encoding="utf-8") as f:
        f.write(txt)
    print(txt)


if __name__ == "__main__":
    main(sys.argv[1])
