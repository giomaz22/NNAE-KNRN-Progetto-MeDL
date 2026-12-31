"""NNAE (Nearest Neighbor AutoEncoder) in PyTorch.

Riscrittura del codice ufficiale TensorFlow 1 degli autori (model/nnae3.py e model/ae.py,
github.com/CodesandDataL/NNAE-KNRN). Seguiamo il CODICE e non il testo del paper, perche' i
numeri pubblicati vengono da li'. Le differenze rispetto al paper sono:

* pesi legati: il decoder usa la trasposta dei pesi dell'encoder (bias separati);
* sigmoide su tutti i layer, anche sull'ultimo dell'encoder (quindi il latente e' in (0,1));
* i termini di vicinato sono medie dei quadrati delle differenze, non distanze euclidee;
* pretraining greedy layer per layer, poi training globale;
* Adam con lr 0.002, batch da 128 presi in ordine (nessuno shuffle).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.utils.data import BatchSampler, DataLoader, SequentialSampler, TensorDataset

RECON_COEF = 200.0  # alpha: peso della ricostruzione, fisso a 2e2 nel codice originale


def layer_sizes(n_layers: int, compression_rate: float, input_dim: int, min_units: int = 3) -> list[int]:
    """Dimensioni dei layer: d_i = max(int(d * theta^i), 3) per i = 0..L-1.

    Attenzione: L conta anche il layer di input, quindi la rete ha L-1 matrici di pesi.
    Esempio Cardio (d=22), L=3, theta=0.8 -> [22, 17, 14], latente di 14 unita'.
    """
    return [max(int(input_dim * (compression_rate ** i)), min_units) for i in range(n_layers)]


def epochs_for(n_samples: int) -> int:
    """Epoche per ogni fase di addestramento, come get_iteration nel codice originale."""
    if n_samples >= 20000:
        return 80
    if n_samples >= 3000:
        return 200
    return 300


class TiedAutoencoder(nn.Module):
    """Autoencoder fully connected con pesi legati e sigmoide su ogni layer."""

    def __init__(self, dims: list[int], generator: torch.Generator | None = None):
        super().__init__()
        assert len(dims) >= 2
        self.dims = list(dims)
        self.W = nn.ParameterList()       # W[i]: (dims[i], dims[i+1]), condivisa da encoder e decoder
        self.enc_b = nn.ParameterList()   # bias dell'encoder
        self.dec_b = nn.ParameterList()   # bias del decoder, dec_b[i] ha dimensione dims[i]
        for i in range(len(dims) - 1):
            lim = math.sqrt(6.0 / (dims[i] + dims[i + 1]))  # inizializzazione di Glorot uniforme
            self.W.append(nn.Parameter(_uniform((dims[i], dims[i + 1]), -lim, lim, generator)))
            self.enc_b.append(nn.Parameter(_uniform((dims[i + 1],), -0.1, 0.1, generator)))
        for i in range(len(dims) - 1):
            self.dec_b.append(nn.Parameter(_uniform((dims[i],), -0.1, 0.1, generator)))

    @property
    def n_weight_layers(self) -> int:
        return len(self.dims) - 1

    def encode(self, x: torch.Tensor, depth: int | None = None) -> torch.Tensor:
        """Encoder fino alla profondita' `depth` (serve al pretraining, che lavora un layer alla volta)."""
        depth = self.n_weight_layers if depth is None else depth
        for i in range(depth):
            x = torch.sigmoid(x @ self.W[i] + self.enc_b[i])
        return x

    def decode(self, z: torch.Tensor, depth: int | None = None) -> torch.Tensor:
        """Decoder simmetrico: stesse matrici trasposte, percorse al contrario."""
        depth = self.n_weight_layers if depth is None else depth
        for i in reversed(range(depth)):
            z = torch.sigmoid(z @ self.W[i].T + self.dec_b[i])
        return z

    def stage_parameters(self, depth: int) -> list[nn.Parameter]:
        """Parametri allenati nella fase di pretraining che aggiunge il layer `depth`."""
        i = depth - 1
        return [self.W[i], self.enc_b[i], self.dec_b[i]]


def _uniform(shape, low, high, generator):
    return torch.empty(shape).uniform_(low, high, generator=generator)


@dataclass
class TrainConfig:
    learning_rate: float = 0.002
    batch_size: int = 128
    epochs: int | None = None  # None = regola del codice originale (epochs_for)
    regu1: float = 200.0       # beta: attrazione verso i primi m vicini
    regu2: float = 10.0        # gamma: repulsione dagli m vicini piu' lontani tra i primi K
    verbose: bool = False


def nnae_loss(model: TiedAutoencoder, batch: torch.Tensor, m: int, depth: int, regu1: float, regu2: float,
              neighbor_weights: torch.Tensor | None = None):
    """Loss di NNAE su un batch di forma (B, 2m+1, d).

    batch[:, 0]      = il punto
    batch[:, 1:m+1]  = i suoi m vicini piu' vicini            -> attrazione (+beta)
    batch[:, m+1:]   = gli m vicini piu' lontani tra i primi K -> repulsione (-gamma)
    Senza la repulsione la soluzione banale sarebbe mandare tutti i punti nello stesso z.
    neighbor_weights (B, m) serve alla nostra variante: un peso per ogni vicino attratto.
    Con None la loss e' quella originale degli autori.
    Ritorna (loss totale, ricostruzione, attrazione, repulsione).
    """
    B, _, d = batch.shape
    x = batch[:, 0, :]
    z = model.encode(x, depth)
    recon = model.decode(z, depth)
    recon_cost = RECON_COEF * torch.mean((x - recon) ** 2)

    near = model.encode(batch[:, 1:m + 1, :].reshape(-1, d), depth).reshape(B, m, -1)
    far = model.encode(batch[:, m + 1:, :].reshape(-1, d), depth).reshape(B, m, -1)
    sq_near = (z.unsqueeze(1) - near) ** 2               # (B, m, d'): scarti da ogni vicino
    if neighbor_weights is None:
        attract = torch.mean(sq_near)                    # media dei quadrati, come nel codice TF
    else:
        # prima la media sulle coordinate (un valore per vicino), poi il peso di quel vicino.
        # Non dividiamo per la somma dei pesi: pesi piccoli = attrazione piu' debole in totale,
        # per questo nell'ablation serve il controllo con pesi uniformi.
        attract = torch.mean(sq_near.mean(dim=2) * neighbor_weights)
    repel = torch.mean((z.unsqueeze(1) - far) ** 2)
    cost = recon_cost + regu1 * attract - regu2 * repel
    return cost, recon_cost, attract, repel


def default_device() -> torch.device:
    """Scelta del dispositivo come nelle esercitazioni del corso."""
    if hasattr(torch, "accelerator") and torch.accelerator.is_available():
        return torch.accelerator.current_accelerator()
    return torch.device("cpu")


def make_loader(*tensors: torch.Tensor, batch_size: int, device=None) -> DataLoader:
    """DataLoader SENZA shuffle, perche' il codice originale prende i batch in ordine.

    I dati vanno sul dispositivo una sola volta e ogni batch si legge con un unico indice
    di 128 righe (BatchSampler): stessi batch nello stesso ordine, ma molto piu' veloce su GPU.
    """
    if device is not None:
        tensors = [t.to(device) for t in tensors]
    ds = TensorDataset(*tensors)
    sampler = BatchSampler(SequentialSampler(ds), batch_size=batch_size, drop_last=False)
    return DataLoader(ds, sampler=sampler, batch_size=None)


def train_stage(loss_fn, params, loader, epochs, learning_rate, device, desc="", progress=False):
    """Una fase di addestramento. Adam viene ricreato a ogni fase, come nel codice TF.

    Ritorna la history con la loss media per epoca.
    """
    optimizer = torch.optim.Adam(params, lr=learning_rate)
    history = {"loss": []}
    n = len(loader.dataset)
    it = range(epochs)
    if progress:
        from tqdm.auto import tqdm
        it = tqdm(it, desc=desc, leave=False)
    for _ in it:
        epoch_loss = torch.zeros((), device=device)
        for batch in loader:
            batch = [b.to(device) for b in batch]
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(*batch)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.detach() * len(batch[0])
        history["loss"].append(epoch_loss.item() / n)
    return history


def train_nnae(data_nn: np.ndarray, dims: list[int], m: int, cfg: TrainConfig, seed: int,
               neighbor_weights: np.ndarray | None = None, device=None, return_history=False,
               return_model=False):
    """Addestra NNAE come NNAEDimReduction di nnae3.py.

    data_nn: tensore (n, 2m+1, d) costruito da neighbors.build_neighbor_tensor.
    neighbor_weights: (n, m), solo per la variante pesata; None = NNAE originale.
    Fasi: pretraining per depth = 1..L-1 (si allenano solo i pesi del layer nuovo),
    poi training globale su tutti i parametri. Su Cardio con L=3: 3 fasi x 300 epoche.
    Ritorna (latente, errore di ricostruzione per punto[, history per fase][, modello]).
    return_model=True serve al protocollo induttivo della contaminazione: la rete addestrata
    sul training viene poi applicata a punti che non ha mai visto (encode_and_error).
    """
    device = device or default_device()
    gen = torch.Generator().manual_seed(seed)   # stesso seed -> stessi pesi iniziali su ogni macchina
    torch.manual_seed(seed)
    model = TiedAutoencoder(dims, gen).to(device)
    X = torch.as_tensor(data_nn, dtype=torch.float32)
    # nella variante ogni punto si porta dietro i pesi dei suoi vicini, nello stesso ordine dei batch
    tensors = [X] if neighbor_weights is None else [X, torch.as_tensor(neighbor_weights, dtype=torch.float32)]
    loader = make_loader(*tensors, batch_size=cfg.batch_size, device=device)
    epochs = cfg.epochs or epochs_for(X.shape[0])
    L = model.n_weight_layers

    def loss_at(depth):
        def f(xb, wb=None):
            return nnae_loss(model, xb, m, depth, cfg.regu1, cfg.regu2, wb)[0]
        return f

    stages = [(d, model.stage_parameters(d), f"pretraining layer {d}") for d in range(1, L + 1)]
    stages.append((L, list(model.parameters()), "training globale"))
    histories = {}
    for depth, params, tag in stages:
        histories[tag] = train_stage(loss_at(depth), params, loader, epochs, cfg.learning_rate,
                                     device, tag, cfg.verbose)["loss"]

    model.eval()
    with torch.no_grad():
        x = X[:, 0, :].to(device)
        z = model.encode(x)
        re = torch.mean((x - model.decode(z)) ** 2, dim=1)   # errore di ricostruzione per punto
    out = (z.cpu().numpy(), re.cpu().numpy())
    out = out + (histories,) if return_history else out
    return out + (model,) if return_model else out


def encode_and_error(model: TiedAutoencoder, X: np.ndarray):
    """Applica una rete gia' addestrata a punti nuovi: ritorna latente ed errore di ricostruzione.

    Nel paper non serve, perche' si valuta sugli stessi dati dell'addestramento (trasduttivo).
    Noi la usiamo per il test set della contaminazione, che la rete non vede mai.
    """
    dev = next(model.parameters()).device
    with torch.no_grad():
        x = torch.as_tensor(X, dtype=torch.float32, device=dev)
        z = model.encode(x)
        re = torch.mean((x - model.decode(z)) ** 2, dim=1)
    return z.cpu().numpy(), re.cpu().numpy()


def train_ae(data: np.ndarray, dims: list[int], cfg: TrainConfig, seed: int, device=None, return_history=False,
             return_model=False):
    """Autoencoder classico (solo ricostruzione) come AutoEncoderDimReduction di ae.py.

    Serve per le baseline AutoEncoder-RE e AE+kNN. Come nel codice originale il pretraining
    si fa solo per i layer 1..L-2: l'ultimo layer viene allenato soltanto nella fase globale.
    """
    device = device or default_device()
    gen = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    model = TiedAutoencoder(dims, gen).to(device)
    X = torch.as_tensor(data, dtype=torch.float32)
    loader = make_loader(X, batch_size=cfg.batch_size, device=device)
    epochs = cfg.epochs or epochs_for(X.shape[0])
    L = model.n_weight_layers
    criterion = nn.MSELoss()

    def loss_at(depth):
        def f(xb):
            return RECON_COEF * criterion(model.decode(model.encode(xb, depth), depth), xb)
        return f

    histories = {}
    stages = [(d, model.stage_parameters(d), f"pretraining layer {d}") for d in range(1, L)]
    stages.append((L, list(model.parameters()), "training globale"))
    for depth, params, tag in stages:
        histories[tag] = train_stage(loss_at(depth), params, loader, epochs, cfg.learning_rate,
                                     device, tag, cfg.verbose)["loss"]
    model.eval()
    with torch.no_grad():
        Xd = X.to(device)
        z = model.encode(Xd)
        re = torch.mean((Xd - model.decode(z)) ** 2, dim=1)
    out = (z.cpu().numpy(), re.cpu().numpy())
    out = out + (histories,) if return_history else out
    return out + (model,) if return_model else out
