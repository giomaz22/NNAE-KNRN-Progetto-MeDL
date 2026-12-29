"""Verifica che il porting PyTorch coincida con il codice TensorFlow originale.

Carica le classi originali di model/nnae3.py e model/ae.py tramite tf.compat.v1,
imposta gli stessi pesi in entrambe le implementazioni e confronta:
  1. il valore della loss (e dei suoi termini) su tutti i dati;
  2. i pesi dopo alcune epoche di Adam, sia in una fase di pretraining sia nella fase globale;
  3. latente ed errore di ricostruzione finali.

Uso: python -I tests/test_equivalenza_tf.py <cartella model del repo originale> <cartella dataset>
"""
import os
import sys
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import tensorflow.compat.v1 as tf1  # noqa: E402

tf1.disable_v2_behavior()
sys.modules["tensorflow"] = tf1  # il codice originale fa "import tensorflow as tf"

import torch  # noqa: E402

from nnae_knrn.model import RECON_COEF, TiedAutoencoder, layer_sizes, nnae_loss  # noqa: E402
from nnae_knrn.neighbors import build_neighbor_tensor  # noqa: E402


def load_original(model_dir):
    """Importa i moduli originali degli autori (nnae3.py e ae.py) dalla loro cartella model/."""
    sys.path.insert(0, model_dir)
    import nnae3  # noqa: F401
    import ae as ae_orig  # noqa: F401
    return nnae3, ae_orig


def torch_to_tf(sess, tf_model, pt):
    """Copia i pesi PyTorch nel modello TF, cosi' le due reti partono identiche.

    Attenzione all'ordine: nel codice TF i bias del decoder (decoding_b_list) sono salvati al contrario.
    """
    L = pt.n_weight_layers
    for i in range(L):
        sess.run(tf_model.W_list[i].assign(pt.W[i].detach().numpy()))
        sess.run(tf_model.encoding_b_list[i].assign(pt.enc_b[i].detach().numpy()))
        sess.run(tf_model.decoding_b_list[L - 1 - i].assign(pt.dec_b[i].detach().numpy()))


def tf_weights(sess, tf_model, L):
    """Legge i pesi attuali del modello TF nello stesso ordine di quelli PyTorch."""
    W = [sess.run(w) for w in tf_model.W_list]
    eb = [sess.run(b) for b in tf_model.encoding_b_list]
    db = [sess.run(tf_model.decoding_b_list[L - 1 - i]) for i in range(L)]
    return W, eb, db


def max_diff(pt, tfw):
    """Differenza massima, in valore assoluto, tra tutti i pesi e i bias delle due reti."""
    W, eb, db = tfw
    d = 0.0
    for i in range(pt.n_weight_layers):
        d = max(d, np.abs(pt.W[i].detach().numpy() - W[i]).max())
        d = max(d, np.abs(pt.enc_b[i].detach().numpy() - eb[i]).max())
        d = max(d, np.abs(pt.dec_b[i].detach().numpy() - db[i]).max())
    return d


def run_torch_epochs(pt, X, params, depth, m, epochs, regu1, regu2, lr=0.002, bs=128):
    """Qualche epoca di Adam in PyTorch, con gli stessi batch in ordine del codice TF."""
    opt = torch.optim.Adam(params, lr=lr)
    n = X.shape[0]
    for _ in range(epochs):
        for s in range(0, n, bs):
            opt.zero_grad()
            nnae_loss(pt, X[s:s + bs], m, depth, regu1, regu2)[0].backward()
            opt.step()


def main(model_dir, dataset_dir):
    """Confronto su Cardio con L=4, theta=0.8: loss, pesi dopo 5 epoche, latente ed errore finali.

    Le tolleranze (1e-4 sui pesi, 1e-5 sull'errore) assorbono solo l'arrotondamento in float32:
    un errore di implementazione darebbe differenze di ordini di grandezza piu' grandi.
    """
    nnae3, _ = load_original(model_dir)
    data = np.load(os.path.join(dataset_dir, "cardio", "data.npy"))
    m, K, L_layers, theta = 4, 100, 4, 0.8
    regu1, regu2, lr, epochs = 200.0, 10.0, 0.002, 5
    data_nn, _ = build_neighbor_tensor(data, m, K)
    dims = layer_sizes(L_layers, theta, data.shape[1])
    L = len(dims) - 1
    print("dimensioni:", dims)
    Xt = torch.as_tensor(data_nn)
    ok = True

    tmp = tempfile.mkdtemp()
    with tf1.Graph().as_default():
        tf1.set_random_seed(0)
        with tf1.Session() as sess:
            tfm = nnae3.Deep_Autoencoder(sess=sess, input_dim_list=dims, num_neighbours=m, learning_rate=lr)
            tfm.save_path = os.path.join(tmp, "m.ckpt")
            saver = tfm.saver

            # ---- fase di pretraining del primo layer (TF i=2, depth=1) ----
            pt = TiedAutoencoder(dims, torch.Generator().manual_seed(1))
            tfm.pre_nn_constructing(sess=sess, i=2, saver=saver, training_with_regu=True, regu1=regu1, regu2=regu2)
            torch_to_tf(sess, tfm, pt)
            feed = {tfm.input_x: data_nn}
            tf_terms = sess.run([tfm.cost, tfm.recon_cost, tfm.regularization_cost_1, tfm.regularization_cost_2], feed)
            with torch.no_grad():
                c, r, a, rp = nnae_loss(pt, Xt, m, 1, regu1, regu2)
            pt_terms = [float(c), float(r), regu1 * float(a), regu2 * float(rp)]
            print("pretraining, loss TF :", np.round(tf_terms, 6))
            print("pretraining, loss PT :", np.round(pt_terms, 6))
            ok &= np.allclose(tf_terms, pt_terms, rtol=1e-5, atol=1e-6)

            for _ in range(epochs):
                for s in range(0, data_nn.shape[0], 128):
                    sess.run(tfm.train_step, {tfm.input_x: data_nn[s:s + 128]})
            run_torch_epochs(pt, Xt, pt.stage_parameters(1), 1, m, epochs, regu1, regu2, lr)
            d = max_diff(pt, tf_weights(sess, tfm, L))
            print(f"pretraining, max diff pesi dopo {epochs} epoche: {d:.2e}")
            ok &= d < 1e-4

            # ---- fase globale (tutti i parametri) ----
            torch_to_tf(sess, tfm, pt)
            saver.save(sess, tfm.save_path)
            tfm.i = len(dims)
            tfm.global_nn_constructing(sess=sess, saver=saver, training_with_regu=True,
                                       regu1=regu1, regu2=regu2, data=data_nn)
            tf_terms = sess.run([tfm.cost, tfm.recon_cost, tfm.regularization_cost_1, tfm.regularization_cost_2], feed)
            with torch.no_grad():
                c, r, a, rp = nnae_loss(pt, Xt, m, L, regu1, regu2)
            pt_terms = [float(c), float(r), regu1 * float(a), regu2 * float(rp)]
            print("globale, loss TF :", np.round(tf_terms, 6))
            print("globale, loss PT :", np.round(pt_terms, 6))
            ok &= np.allclose(tf_terms, pt_terms, rtol=1e-5, atol=1e-6)

            for _ in range(epochs):
                for s in range(0, data_nn.shape[0], 128):
                    sess.run(tfm.train_step, {tfm.input_x: data_nn[s:s + 128]})
            run_torch_epochs(pt, Xt, list(pt.parameters()), L, m, epochs, regu1, regu2, lr)
            d = max_diff(pt, tf_weights(sess, tfm, L))
            print(f"globale, max diff pesi dopo {epochs} epoche: {d:.2e}")
            ok &= d < 1e-4

            z_tf = sess.run(tfm.hidden, feed)
            re_tf = sess.run(tfm.sample_wise_recon_error, feed)
            with torch.no_grad():
                x = Xt[:, 0]
                z_pt = pt.encode(x)
                re_pt = torch.mean((x - pt.decode(z_pt)) ** 2, 1)
            dz = np.abs(z_tf - z_pt.numpy()).max()
            dre = np.abs(re_tf - re_pt.numpy()).max()
            print(f"latente: max diff {dz:.2e}; errore di ricostruzione: max diff {dre:.2e}")
            ok &= dz < 1e-4 and dre < 1e-5
            assert RECON_COEF == 200.0

    print("ESITO:", "EQUIVALENTE" if ok else "DIFFERENZE TROVATE")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2]))
