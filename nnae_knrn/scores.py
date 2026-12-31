"""Score di anomalia, indicatore Z e metriche.

Tutti gli score sono "piu' alto = piu' anomalo". Le etichette entrano solo in auc() e ap().
"""
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.neighbors import NearestNeighbors


def knn_score(features: np.ndarray, k: int) -> np.ndarray:
    """kNN 'largest' di PyOD: distanza dal k-esimo vicino, escluso il punto stesso (baseline NN del paper)."""
    from pyod.models.knn import KNN
    clf = KNN(n_neighbors=k)
    clf.fit(features)
    return clf.decision_scores_


def knrn_score(latent: np.ndarray, recon_error: np.ndarray, k: int) -> np.ndarray:
    """KNRN = k-distance nel latente * exp(errore di ricostruzione normalizzato min-max).

    Come krnn_normalization2 del codice originale: la ricerca dei vicini include il punto
    stesso (posto 0), quindi la colonna -1 e' in realta' il (k-1)-esimo vicino vero.
    Il fattore exp(...) sta tra 1 ed e: lo score resta dominato dalla k-distance.
    """
    nbrs = NearestNeighbors(n_neighbors=k, algorithm="ball_tree").fit(latent)
    dist, _ = nbrs.kneighbors(latent)
    kd = dist[:, -1]
    re = recon_error
    factor = np.exp((re - re.min()) / (re.max() - re.min()))
    return kd * factor


def z_indicator(recon_error: np.ndarray) -> float:
    """Indicatore Z del paper per scegliere la struttura senza etichette (si prende il minimo).

    Z = media dell'errore sul 50% dei punti meglio ricostruiti / media sul 5% peggio ricostruito.
    Idea: una buona rete ricostruisce bene la massa dei dati e male una piccola coda.
    """
    n = recon_error.shape[0]
    s = np.sort(recon_error)
    return float(np.mean(s[: int(n * 0.5)]) / np.mean(s[int(n * 0.95):]))


def auc(y: np.ndarray, score: np.ndarray) -> float:
    """ROC-AUC: probabilita' che un outlier abbia score piu' alto di un normale."""
    return float(roc_auc_score(y, score))


def ap(y: np.ndarray, score: np.ndarray) -> float:
    """Average Precision (PR-AUC); per uno score casuale vale la quota di outlier."""
    return float(average_precision_score(y, score))


def neighbor_overlap(original: np.ndarray, latent: np.ndarray, k: int = 10) -> np.ndarray:
    """Per ogni punto: frazione dei suoi k vicini nello spazio originale che restano tra i k vicini nel latente.

    E' una misura numerica di quanto un autoencoder conserva i vicinati: la Fig. 1 del paper lo
    mostra solo con un esempio. 1 = vicinato conservato del tutto, circa k/n = scelto a caso.
    Si escludono i punti stessi (colonna 0 dei vicini).
    """
    idx_o = NearestNeighbors(n_neighbors=k + 1).fit(original).kneighbors(original)[1][:, 1:]
    idx_l = NearestNeighbors(n_neighbors=k + 1).fit(latent).kneighbors(latent)[1][:, 1:]
    return np.array([len(set(a) & set(b)) / k for a, b in zip(idx_o, idx_l)])


# --- Protocollo induttivo (contaminazione): score per punti che la rete non ha visto ---

def knrn_score_induttivo(lat_train: np.ndarray, re_train: np.ndarray, lat_new: np.ndarray,
                         re_new: np.ndarray, k: int) -> np.ndarray:
    """KNRN per punti nuovi. Non c'e' nel paper: l'adattamento e' una nostra scelta.

    - k-distance: distanza dal k-esimo vicino tra i punti di TRAINING nel latente
      (il punto nuovo non fa parte del riferimento, quindi non conta se stesso);
    - errore normalizzato con min e max del TRAINING: un'anomalia mai vista puo' avere errore
      piu' alto del massimo di training, quindi qui il fattore puo' superare e.
    """
    nbrs = NearestNeighbors(n_neighbors=k, algorithm="ball_tree").fit(lat_train)
    kd = nbrs.kneighbors(lat_new)[0][:, -1]
    factor = np.exp((re_new - re_train.min()) / (re_train.max() - re_train.min()))
    return kd * factor


def knn_score_induttivo(train: np.ndarray, new: np.ndarray, k: int) -> np.ndarray:
    """kNN per punti nuovi: distanza dal k-esimo vicino tra i punti di training."""
    return NearestNeighbors(n_neighbors=k).fit(train).kneighbors(new)[0][:, -1]
