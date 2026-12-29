"""Costruzione dei vicini come nn.find_nearest_neighbors2 del codice originale."""
import numpy as np
from sklearn.neighbors import NearestNeighbors


def build_neighbor_tensor(data: np.ndarray, m: int, K: int):
    """Ritorna il tensore (n, 2m+1, d) usato da NNAE e gli indici dei vicini.

    I K vicini sono cercati sui dati stessi, quindi la posizione 0 è il punto
    (o un suo duplicato esatto). Slot 1..m = indici 1..m (attrazione);
    slot m+1..2m = indici K-1, K-2, ..., K-m (repulsione): solo gli m più
    lontani dentro i primi K, non tutti quelli da m a K come nel paper.
    """
    nbrs = NearestNeighbors(n_neighbors=K, algorithm="ball_tree").fit(data)
    _, idx = nbrs.kneighbors(data)
    near = idx[:, : m + 1]
    far = idx[:, [K - 1 - j for j in range(m)]]
    order = np.concatenate([near, far], axis=1)  # (n, 2m+1)
    return data[order].astype(np.float32), order
