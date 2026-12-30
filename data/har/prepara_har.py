"""Prepara gli scenari dell'esperimento sulla dimensionalità con UCI HAR.

UCI HAR (Human Activity Recognition Using Smartphones): 10 299 finestre di segnale
di accelerometro e giroscopio, 561 feature, 6 attività. Usiamo i file train.csv e
test.csv dei dataset del corso (stesso formato della versione su Kaggle) e li uniamo:
come nel paper il setting è trasduttivo, quindi non serve la divisione train/test.

HAR non nasce per l'outlier detection, quindi costruiamo gli scenari così
(protocollo one-class-vs-rest):
  * una delle 6 attività fa da classe anomala, le altre 5 sono i normali;
  * per ogni seed si estraggono 2940 normali e 60 anomali (2%), cioè 3000 punti
    come i dataset del paper (Cardio, USPS, STL10 hanno 1700-3000 punti).
    Perché 2% e non 5%: qui gli anomali sono una classe intera, quindi formano un
    gruppo compatto. Con 150 anomali (5%) e k = 100 il k-esimo vicino di un anomalo
    è ancora un anomalo, la sua k-distance è piccola e kNN lo considera normale
    (in una prova con LAYING: AUC di kNN 0.24, peggio del caso). Con 60 anomali,
    meno di k, il k-esimo vicino cade per forza fuori dal gruppo;
  * per ogni seed si estrae un ordine casuale delle 561 feature e si prendono le
    prime d, con d in D_LIST: i sottoinsiemi sono annidati (quello da 50 contiene
    quello da 25), così tra un d e il successivo cambia solo il numero di feature.
Tutto il resto (punti, outlier, scaling) resta uguale al variare di d: è questo che
rende l'esperimento controllato, a differenza del confronto tra dataset del paper.

Ogni scenario viene scritto in data/har_dim/<attivita>_s<seed>_d<d>/ con data.npy e
gt.npy, lo stesso formato degli altri dataset, così gli script della replica si
riusano senza modifiche.

Uso: python -I data/har/prepara_har.py --csv <cartella con train.csv e test.csv>
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

ATTIVITA = ["WALKING", "WALKING_UPSTAIRS", "WALKING_DOWNSTAIRS", "SITTING", "STANDING", "LAYING"]
D_LIST = [10, 25, 50, 100, 200, 561]
N_TOT, QUOTA_ANOMALI = 3000, 0.02
HERE = os.path.dirname(os.path.abspath(__file__))


def carica(csv_dir):
    df = pd.concat([pd.read_csv(os.path.join(csv_dir, f)) for f in ["train.csv", "test.csv"]],
                   ignore_index=True)
    y = df["Activity"].values
    X = df.drop(columns=["subject", "Activity"]).values.astype(np.float32)
    assert X.shape == (10299, 561), X.shape
    # min-max in [0, 1] come i dataset del paper: la sigmoide in uscita produce valori in [0, 1]
    X = (X - X.min(0)) / np.maximum(X.max(0) - X.min(0), 1e-12)
    return X, y


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--csv", required=True)
    p.add_argument("--out", default=os.path.join(os.path.dirname(HERE), "har_dim"))
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    a = p.parse_args()
    X, y = carica(a.csv)
    n_an = int(N_TOT * QUOTA_ANOMALI)
    meta = []
    for seed in a.seeds:
        for att in ATTIVITA:
            rng = np.random.default_rng([seed, ATTIVITA.index(att)])
            idx_norm = rng.choice(np.where(y != att)[0], N_TOT - n_an, replace=False)
            idx_an = rng.choice(np.where(y == att)[0], n_an, replace=False)
            idx = np.concatenate([idx_norm, idx_an])
            gt = np.r_[np.zeros(len(idx_norm)), np.ones(n_an)].astype(np.float32)
            ordine = rng.permutation(X.shape[1])   # ordine casuale delle feature, prefissi annidati
            for d in D_LIST:
                nome = f"{att.lower()}_s{seed}_d{d}"
                out = os.path.join(a.out, nome)
                os.makedirs(out, exist_ok=True)
                np.save(os.path.join(out, "data.npy"), X[np.ix_(idx, ordine[:d])])
                np.save(os.path.join(out, "gt.npy"), gt)
                meta.append({"scenario": nome, "attivita": att, "seed_scenario": seed, "n_feature": d,
                             "n": int(len(idx)), "anomali": n_an})
    json.dump(meta, open(os.path.join(a.out, "scenari.json"), "w"), indent=1)
    print(f"{len(meta)} scenari scritti in {a.out}")


if __name__ == "__main__":
    main()
