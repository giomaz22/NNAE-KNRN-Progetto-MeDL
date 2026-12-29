"""Caricamento dei dataset usati nel progetto.

Ogni dataset sta in data/<nome>/ con due file, nel formato del repository degli autori:
  data.npy  matrice (n, d) gia' scalata in [0, 1]
  gt.npy    etichette (n,), 1 = outlier, 0 = normale
Le etichette NON servono all'addestramento (setting non supervisionato):
si usano solo alla fine per calcolare ROC-AUC e PR-AUC.
"""
import os

import numpy as np

# cartella data/ accanto al pacchetto, cosi' funziona da qualsiasi directory
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")

# i cinque dataset della Tab. 3 del paper, piu' la versione di Waveform senza le 19 feature di rumore
DATASETS = ["cardio", "waveform_noise", "USPS", "fashion_mnist", "STL10", "waveform_senza_rumore"]


def load_dataset(nome: str, data_dir: str = DATA_DIR):
    """Ritorna (X, y) come float32 e int. Solleva un errore chiaro se il dataset manca."""
    cartella = os.path.join(data_dir, nome)
    if not os.path.isdir(cartella):
        raise FileNotFoundError(
            f"{cartella} non esiste: per Fashion-MNIST e STL10 lanciare python -I data/scarica_dataset.py")
    X = np.load(os.path.join(cartella, "data.npy")).astype(np.float32)
    y = np.load(os.path.join(cartella, "gt.npy")).astype(int).ravel()
    assert X.shape[0] == y.shape[0], "dati ed etichette con numero di righe diverso"
    return X, y
