"""Baseline RAE: Robust AutoEncoder (Zhou e Paffenroth, KDD 2017), versione per outlier di riga.

E' una delle baseline della Tab. 3 del paper, ma il suo codice NON e' nel repository degli autori:
la implementiamo dall'articolo originale.

Idea: i dati si scompongono in una parte "pulita" e una parte sparsa che contiene le anomalie,

    X = L_D + S,     min  ||L_D - D(E(L_D))||  +  lambda * ||S||_{2,1}

dove ||S||_{2,1} e' la somma delle norme delle righe di S. Penalizzare questa norma spinge
molte righe di S a zero: solo pochi punti vengono "spiegati" come anomalie.

Si risolve alternando due passi:
  1. si addestra l'autoencoder sulla parte pulita L_D = X - S;
  2. si aggiorna S con lo shrinkage per righe (l'operatore prossimale della norma l2,1)
     applicato al residuo X - D(E(L_D)).
Lo score di anomalia di un punto e' la norma della sua riga di S.

Il paper non dice quale lambda abbia usato: per questo la proviamo su una griglia.
Con lambda grande S resta tutta a zero e RAE diventa un autoencoder normale.
"""
import numpy as np
import torch
from torch import nn

from .model import RECON_COEF, TiedAutoencoder, default_device, make_loader, train_stage


def l21_shrink(R: np.ndarray, lam: float) -> np.ndarray:
    """Shrinkage per righe: ogni riga di R si accorcia di lam (in norma); se diventa negativa va a zero.

    E' la soluzione esatta di  min_S  0.5 * ||R - S||^2 + lam * ||S||_{2,1}.
    """
    norms = np.linalg.norm(R, axis=1, keepdims=True)                     # norma di ogni riga
    scale = np.clip(1.0 - lam / np.maximum(norms, 1e-12), 0.0, None)     # fattore in [0, 1)
    return R * scale


def train_rae(data: np.ndarray, dims: list[int], lam: float, seed: int, outer_iters: int = 20,
              inner_epochs: int = 50, learning_rate: float = 0.002, batch_size: int = 128, device=None):
    """Addestra RAE e ritorna (score, quota di righe di S diverse da zero).

    L'autoencoder e' lo stesso dell'AE classico (pesi legati, sigmoide, stessa struttura L e theta):
    cosi' la differenza con AutoEncoder-RE dipende solo dalla scomposizione robusta.
    outer_iters x inner_epochs = 20 x 50 = 1000 epoche in totale.
    """
    device = device or default_device()
    gen = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    model = TiedAutoencoder(dims, gen).to(device)
    criterion = nn.MSELoss()
    X = data.astype(np.float32)
    S = np.zeros_like(X)                          # all'inizio nessun punto e' considerato anomalo

    for _ in range(outer_iters):
        # passo 1: l'autoencoder impara a ricostruire solo la parte pulita
        LD = torch.as_tensor(X - S)
        loader = make_loader(LD, batch_size=batch_size, device=device)
        train_stage(lambda xb: RECON_COEF * criterion(model.decode(model.encode(xb)), xb),
                    list(model.parameters()), loader, inner_epochs, learning_rate, device)
        # passo 2: quello che la rete non riesce a ricostruire finisce in S (solo se e' "abbastanza grande")
        with torch.no_grad():
            recon = model.decode(model.encode(LD.to(device))).cpu().numpy()
        S = l21_shrink(X - recon, lam).astype(np.float32)   # float32 come i pesi della rete

    residual = np.linalg.norm(X - recon, axis=1)
    s_norm = np.linalg.norm(S, axis=1)
    # se molte righe di S sono a zero lo score avrebbe tanti pari merito: il residuo (con un peso
    # piccolissimo) serve solo a ordinare quei punti tra loro
    score = s_norm + 1e-6 * residual
    return score, float(np.mean(s_norm > 0))
