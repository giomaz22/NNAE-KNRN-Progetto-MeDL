"""Interfaccia grafica dei risultati del progetto NNAE+KNRN.

Avvio (dalla cartella principale del repository):
    streamlit run app/dashboard.py

Ogni scheda legge i file già salvati in results/ e non rifà nessun esperimento: così i numeri
mostrati sono gli stessi dei riepiloghi. L'unica che calcola qualcosa è "Esplora un modello",
che addestra dal vivo AE e NNAE su un dataset con i parametri scelti.
Ogni scheda è una funzione page_*; in fondo al file il dizionario PAGES le mette in ordine.
"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
RESULTS = os.path.join(ROOT, "results")
DATA = os.path.join(ROOT, "data")

# Tab. 3 del paper (ROC-AUC)
PAPER_TAB3 = pd.DataFrame({
    "Metodo": ["NN (k=100)", "Isolation Forest", "AutoEncoder-RE", "RAE", "AE+kNN", "NNAE+kNN", "NNAE+KNRN"],
    "cardio": [0.949, 0.927, 0.796, 0.838, 0.921, 0.966, 0.967],
    "waveform_noise": [0.854, 0.859, 0.529, 0.540, 0.901, 0.927, 0.923],
    "USPS": [0.967, 0.924, 0.710, 0.834, 0.889, 0.958, 0.984],
    "fashion_mnist": [0.899, 0.900, 0.837, 0.797, 0.904, 0.939, 0.940],
    "STL10": [0.533, 0.617, 0.587, 0.545, 0.655, 0.748, 0.750],
}).set_index("Metodo")

METHOD_COLS = {  # colonna in griglia.jsonl -> nome del metodo
    "ae_re": "AutoEncoder-RE", "ae_knn": "AE+kNN", "nnae_knn": "NNAE+kNN", "nnae_knrn": "NNAE+KNRN",
}
# ---------------------------------------------------------------- stile
CYAN, AMBER, SLATE, MUTED = "#22d3ee", "#f59e0b", "#475569", "#94a3b8"
COLORS = {"Paper": "#64748b", "Nostra replica": CYAN}
CLASS_COLORS = {"normale": SLATE, "anomalo": AMBER}
# Ogni metodo ha sempre lo stesso colore in tutte le schede. Le versioni di KNRN condividono il
# ciano e si distinguono dal tratteggio: cambia solo come si sceglie la struttura, non il metodo.
STILE_METODI = {  # metodo -> (colore, tratteggio)
    "kNN": ("#60a5fa", "solid"), "Isolation Forest": ("#94a3b8", "solid"),
    "AutoEncoder-RE": ("#f472b6", "solid"), "AE+kNN": ("#34d399", "solid"), "NNAE+kNN": ("#a78bfa", "solid"),
    "NNAE+KNRN": (CYAN, "solid"), "NNAE+KNRN (Z sul training)": (CYAN, "solid"),
    "NNAE+KNRN (Z sulla validation)": (CYAN, "dash"), "NNAE+KNRN (media griglia)": (CYAN, "dot"),
    "NNAE+KNRN (struttura migliore)": (AMBER, "dash"),
}

pio.templates["medl"] = go.layout.Template(layout=go.Layout(
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#0f1a2e",
    font=dict(family="IBM Plex Sans, Segoe UI, sans-serif", color="#cbd5e1", size=13),
    colorway=[CYAN, AMBER, "#a78bfa", "#34d399", "#f472b6", "#60a5fa"],
    xaxis=dict(gridcolor="#1e2b44", zerolinecolor="#1e2b44", linecolor="#334155"),
    yaxis=dict(gridcolor="#1e2b44", zerolinecolor="#1e2b44", linecolor="#334155"),
    legend=dict(bgcolor="rgba(0,0,0,0)"),
))
pio.templates.default = "plotly_dark+medl"

st.set_page_config(page_title="NNAE+KNRN · Outlier Detection", layout="wide",
                   initial_sidebar_state="collapsed")
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;600&family=IBM+Plex+Mono:wght@500&display=swap');
html, body, [class*="css"], .stMarkdown, .stDataFrame { font-family: 'IBM Plex Sans', 'Segoe UI', sans-serif; }
[data-testid="stSidebar"], [data-testid="collapsedControl"] { display: none; }
.block-container { padding-top: 1.2rem; max-width: 1400px; }
h1, h2, h3 { font-family: 'IBM Plex Sans', sans-serif; font-weight: 600; letter-spacing: -0.01em; }
h1 { font-size: 1.9rem !important; }
.hero { background: linear-gradient(120deg, #0b1220 0%, #10243f 60%, #0e3a4a 100%);
        border: 1px solid #1e3a5f; border-radius: 10px; padding: 22px 28px; margin-bottom: 14px; }
.hero h1 { margin: 0; color: #f1f5f9; }
.hero .sub { color: #7dd3fc; font-family: 'IBM Plex Mono', monospace; font-size: 0.85rem;
             letter-spacing: 0.08em; text-transform: uppercase; margin-bottom: 6px; }
.hero .meta { color: #94a3b8; margin-top: 6px; font-size: 0.95rem; }
.card { background: #111c30; border: 1px solid #1e2b44; border-left: 3px solid #22d3ee;
        border-radius: 8px; padding: 14px 16px; height: 100%; }
.card b { color: #22d3ee; font-family: 'IBM Plex Mono', monospace; }
.stTabs [data-baseweb="tab-list"] { gap: 4px; border-bottom: 1px solid #1e2b44; }
.stTabs [data-baseweb="tab"] { font-family: 'IBM Plex Mono', monospace; font-size: 0.9rem;
        padding: 8px 16px; background: #0f1a2e; border-radius: 6px 6px 0 0; }
.stTabs [aria-selected="true"] { background: #13283f; color: #22d3ee !important; }
[data-testid="stMetric"] { background: #111c30; border: 1px solid #1e2b44; border-radius: 8px; padding: 10px 14px; }
[data-testid="stMetricValue"] { font-family: 'IBM Plex Mono', monospace; color: #22d3ee; }
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------- caricamento
def leggi_testo(path):
    """Legge un file di testo in UTF-8. Va detto esplicitamente perché su Windows open() usa cp1252;
    errors="replace" evita che un solo carattere sbagliato blocchi tutta la scheda."""
    with open(path, encoding="utf-8", errors="replace") as f:
        return f.read()


def leggi_jsonl(path):
    """File .jsonl (un oggetto JSON per riga) -> DataFrame con una riga per esecuzione."""
    return pd.DataFrame([json.loads(riga) for riga in leggi_testo(path).splitlines() if riga.strip()])


def list_replica_runs():
    """Dataset per cui abbiamo una replica completa (o la griglia ricostruita dal log)."""
    runs = []
    if os.path.isdir(RESULTS):
        for name in sorted(os.listdir(RESULTS)):
            d = os.path.join(RESULTS, name)
            # una replica ha la griglia e le baseline; fashion_mnist ha solo la griglia ricostruita dal log
            if (os.path.exists(os.path.join(d, "griglia.jsonl")) and os.path.exists(os.path.join(d, "baselines.json"))) \
                    or os.path.exists(os.path.join(d, "griglia_da_log.jsonl")):
                runs.append(name)
    return runs


def run_completo(name):
    """Vero se ci sono anche le baseline: Fashion-MNIST no, perché la run Kaggle si è interrotta."""
    return os.path.exists(os.path.join(RESULTS, name, "baselines.json"))


@st.cache_data
def load_run(name):
    """Griglia (una riga per struttura e seed) e baseline di un dataset. In cache: si legge una volta sola."""
    d = os.path.join(RESULTS, name)
    df = leggi_jsonl(os.path.join(d, "griglia.jsonl"))
    base = json.loads(leggi_testo(os.path.join(d, "baselines.json")))
    return df, base


def list_datasets():
    return sorted(n for n in os.listdir(DATA) if os.path.exists(os.path.join(DATA, n, "data.npy")))


def mean_sd(x):
    """Media e deviazione standard campionaria (0 se c'è un solo valore, come per kNN)."""
    x = np.asarray(list(x), dtype=float)
    return x.mean(), (x.std(ddof=1) if len(x) > 1 else 0.0)


def z_selected(df):
    """Struttura scelta senza etichette: Z medio sui seed più basso, come nella Tab. 3 del paper."""
    g = df.groupby(["L", "theta"]).z.mean()
    return g.idxmin()


# ---------------------------------------------------------------- pagine
def page_overview():
    st.markdown('<div class="hero"><div class="sub">Machine e Deep Learning · A.A. 2026/2027 · Gruppo 18</div>'
                '<h1>Outlier Detection con Autoencoder e k-Nearest Neighbors</h1>'
                '<div class="meta">Giovanni Antonio Mazzei · Giuseppe Pio Schipano</div></div>',
                unsafe_allow_html=True)
    runs = [r for r in list_replica_runs() if run_completo(r) and r in PAPER_TAB3.columns]
    if runs:
        st.markdown("**NNAE+KNRN nella replica** (struttura scelta da Z, differenza rispetto alla Tab. 3 del paper)")
        cols = st.columns(len(runs) + 1)
        for c, name in zip(cols, runs):
            dfr, _ = load_run(name)
            Lr, tr = z_selected(dfr)
            v = dfr[(dfr.L == Lr) & (dfr.theta == tr)].auc_nnae_knrn.mean()
            c.metric(name, f"{v:.3f}", f"{v - PAPER_TAB3.loc['NNAE+KNRN', name]:+.3f} vs paper")
        if os.path.exists(os.path.join(RESULTS, "fashion_mnist", "griglia_da_log.jsonl")):
            g = leggi_jsonl(os.path.join(RESULTS, "fashion_mnist", "griglia_da_log.jsonl"))
            Lr, tr = z_selected(g)
            v = g[(g.L == Lr) & (g.theta == tr)].auc_nnae_knrn.mean()
            cols[-1].metric("fashion_mnist", f"{v:.3f}",
                            f"{v - PAPER_TAB3.loc['NNAE+KNRN', 'fashion_mnist']:+.3f} vs paper")
    st.markdown(
        "Paper di riferimento: S.-Z. Liu et al., *Combining KNN with AutoEncoder for Outlier Detection*, "
        "JCST 39(5), 2024 ([DOI](https://doi.org/10.1007/s11390-023-2403-y)).")
    c1, c2, c3 = st.columns(3)
    c1.markdown('<div class="card"><b>NNAE</b><br>Autoencoder con una loss che preserva le vicinanze: '
                'ricostruzione + attrazione dei primi m vicini − repulsione dei vicini lontani.</div>',
                unsafe_allow_html=True)
    c2.markdown('<div class="card"><b>KNRN</b><br>Score = k-distance nello spazio latente × '
                'exp(errore di ricostruzione normalizzato).</div>', unsafe_allow_html=True)
    c3.markdown('<div class="card"><b>Indicatore Z</b><br>Sceglie la struttura (L, θ) senza etichette: '
                'RE medio del 50% migliore / RE medio del 5% peggiore.</div>', unsafe_allow_html=True)
    st.write("")
    st.latex(r"\mathcal{L}=\frac1n\sum_p\Big[\alpha RE(p)+\beta AD(p,N_{1,m})-\gamma AD(p,N_{m,K})\Big]")
    st.latex(r"KNRN(p)=KD_k(E(p))\cdot\exp\!\left(\frac{RE(p)-RE_{\min}}{RE_{\max}-RE_{\min}}\right)")

    st.subheader("Gli esperimenti")
    status = []
    for label, folder, what in [
        ("1. Replica (protocollo del paper)", None, "AUC e AP per metodo, griglia di strutture, indicatore Z"),
        ("2. Dimensionalità (UCI HAR)", "dimensionalita", "AUC al crescere del numero di feature"),
        ("3. Contaminazione del training", "contaminazione", "AUC al crescere della quota di anomalie nel training"),
        ("4. Variante pesata", "variante", "originale vs pesi uniformi vs pesi da errore, effetto di τ"),
        ("5. Coefficiente di attrazione β", "attrazione", "griglia completa con β = 50, 100, 200"),
        ("6. Ablation dello score e vicini", "ablation_score", "quale parte di KNRN conta, vicini conservati"),
        ("7. Test statistici", "test_statistici", "Wilcoxon con correzione di Holm"),
    ]:
        if folder is None:
            runs = list_replica_runs()
            ok, dove = bool(runs), "results/<dataset>/"
        else:
            p = os.path.join(RESULTS, folder)
            ok = os.path.isdir(p) and any(f.endswith((".jsonl", ".json")) for f in os.listdir(p))
            dove = f"results/{folder}/"
        status.append({"Esperimento": label, "Cosa mostra": what,
                       "Stato": "Completato" if ok else "Da eseguire", "Risultati": dove})
    st.dataframe(pd.DataFrame(status), hide_index=True, width="stretch")


def page_replica():
    st.title("Replica dei risultati del paper")
    runs = list_replica_runs()
    if not runs:
        st.info("Nessun risultato. Esegui: `python -I experiments/replica.py --data data/cardio --out results/cardio`")
        return
    name = st.selectbox("Dataset", runs)
    if not run_completo(name):
        page_replica_da_log(name)
        return
    df, base = load_run(name)
    metric = st.radio("Metrica", ["ROC-AUC", "PR-AUC (Average Precision)"], horizontal=True)
    pre = "auc" if metric == "ROC-AUC" else "ap"
    seeds = sorted(int(s) for s in df.seed.unique())
    L_sel, t_sel = z_selected(df)
    sel = df[(df.L == L_sel) & (df.theta == t_sel)]

    st.markdown(f"**{len(seeds)} seed**, K = {df.K.iloc[0]}, m = {df.m.iloc[0]}. "
                f"Struttura scelta da Z: L = {L_sel}, θ = {t_sel}, layer {sel.dims.iloc[0]}.")

    rows = [("NN (k=100)", [base["knn"][pre]]),
            ("Isolation Forest", [r[pre] for r in base["iforest"]])]
    rows += [(lab, sel[f"{pre}_{col}"]) for col, lab in METHOD_COLS.items()]
    rae_path = os.path.join(RESULTS, name, "rae.jsonl")
    rae = leggi_jsonl(rae_path) if os.path.exists(rae_path) else None
    if rae is not None:
        rows.insert(3, ("RAE", rae[pre]))
    tab = []
    for lab, vals in rows:
        m, s = mean_sd(vals)
        paper = PAPER_TAB3.loc[lab, name] if (pre == "auc" and name in PAPER_TAB3.columns) else np.nan
        tab.append({"Metodo": lab, "Nostra replica": m, "sd": s, "Paper": paper})
    tab = pd.DataFrame(tab)

    fig = go.Figure()
    if tab.Paper.notna().any():
        fig.add_bar(name="Paper", x=tab.Metodo, y=tab.Paper, marker_color=COLORS["Paper"])
    fig.add_bar(name="Nostra replica", x=tab.Metodo, y=tab["Nostra replica"],
                error_y=dict(type="data", array=tab.sd), marker_color=COLORS["Nostra replica"])
    lo = max(0.0, np.nanmin(tab[["Paper", "Nostra replica"]].values) - 0.05)
    fig.update_layout(barmode="group", yaxis_title=metric, yaxis_range=[lo, 1], height=420,
                      legend=dict(orientation="h", y=1.1), margin=dict(t=30))
    st.plotly_chart(fig, width="stretch")
    show = tab.copy()
    show["Nostra replica"] = [f"{m:.3f} ± {s:.3f}" for m, s in zip(tab["Nostra replica"], tab.sd)]
    show["Paper"] = show.Paper.map(lambda v: "" if pd.isna(v) else f"{v:.3f}")
    st.dataframe(show.drop(columns="sd"), hide_index=True, width="stretch")
    if rae is not None:
        with st.expander("RAE: dettaglio per valore di λ (il paper non lo specifica; qui media su tutta la griglia)"):
            rg = rae.groupby("c").agg(lam=("lambda", "first"), auc=("auc", "mean"), ap=("ap", "mean"),
                                       S=("frac_S_nonzero", "mean")).reset_index()
            rg.columns = ["c", "λ = c·√d", "ROC-AUC", "PR-AUC", "righe di S non nulle"]
            st.dataframe(rg.round(3), hide_index=True)
            if name == "waveform_noise":
                st.markdown("Su Waveform l'AUC è alta e uguale per ogni λ perché la rete collassa: ricostruisce lo "
                            "stesso punto per tutti e lo score diventa la distanza dalla media dei dati, che da "
                            "sola ha AUC 0.854.")

    st.subheader("Effetto della struttura della rete")
    c1, c2 = st.columns(2)
    method = c1.selectbox("Metodo", list(METHOD_COLS.values()), index=3)
    col = [k for k, v in METHOD_COLS.items() if v == method][0]
    g = df.groupby(["L", "theta"]).agg(val=(f"{pre}_{col}", "mean"), z=("z", "mean")).reset_index()
    heat = g.pivot(index="L", columns="theta", values="val")
    heat.index = [f"L={v}" for v in heat.index]
    heat.columns = [f"θ={v}" for v in heat.columns]
    fig = px.imshow(heat, text_auto=".3f", color_continuous_scale=[[0, "#0f1a2e"], [0.5, "#0e7490"], [1, "#67e8f9"]], aspect="auto",
                    labels=dict(x="rapporto di compressione", y="numero di layer", color=metric))
    fig.update_layout(height=380, margin=dict(t=30))
    c1.plotly_chart(fig, width="stretch")

    is_sel = (g.L == L_sel) & (g.theta == t_sel)
    g["scelta da Z"] = np.where(is_sel, "scelta da Z", "altre strutture")
    g["struttura"] = "L=" + g.L.astype(str) + ", θ=" + g.theta.astype(str)
    fig = px.scatter(g, x="z", y="val", color="scelta da Z", hover_name="struttura",
                     color_discrete_map={"scelta da Z": AMBER, "altre strutture": CYAN},
                     labels={"z": "Indicatore Z (più basso = scelto)", "val": f"{metric} di {method}"})
    fig.update_traces(marker_size=11)
    rho = g.z.corr(g.val, method="spearman")
    fig.update_layout(height=380, margin=dict(t=30), title=f"Spearman ρ = {rho:.2f}")
    c2.plotly_chart(fig, width="stretch")
    rank = int(g.val.rank(ascending=False, method="min")[is_sel].iloc[0])
    st.markdown(f"Z sceglie la struttura in posizione **{rank} su {len(g)}**; "
                f"la migliore vale {g.val.max():.3f}, quella scelta {g[is_sel].val.iloc[0]:.3f}.")

    st.subheader("Variabilità tra seed (struttura scelta da Z)")
    long = sel.melt(id_vars="seed", value_vars=[f"{pre}_{c}" for c in METHOD_COLS],
                    var_name="Metodo", value_name=metric)
    long["Metodo"] = long.Metodo.map({f"{pre}_{c}": v for c, v in METHOD_COLS.items()})
    fig = px.box(long, x="Metodo", y=metric, points="all")
    fig.update_layout(height=360, margin=dict(t=20))
    st.plotly_chart(fig, width="stretch")

    sens_path = os.path.join(RESULTS, name, "sensibilita.jsonl")
    if os.path.exists(sens_path):
        st.subheader("Sensibilità a k e m (Fig. 4 e 5 del paper)")
        sd = leggi_jsonl(sens_path)
        labels = {f"{pre}_knn": "kNN (spazio originale)", f"{pre}_ae_knn": "AE+kNN",
                  f"{pre}_nnae_knn": "NNAE+kNN", f"{pre}_nnae_knrn": "NNAE+KNRN"}
        c1, c2 = st.columns(2)
        for col, param, xlab in [(c1, "k", "k (vicini per lo score e per il vicinato)"),
                                 (c2, "m", "m (vicini attratti e respinti nella loss)")]:
            d = sd[sd.param == param]
            fig = go.Figure()
            for key, lab in labels.items():
                if key in d and d[key].notna().any():
                    g2 = d.groupby("value")[key].agg(["mean", "std"]).reset_index()
                    fig.add_scatter(x=g2["value"], y=g2["mean"], mode="lines+markers", name=lab,
                                    error_y=dict(type="data", array=g2["std"].fillna(0)))
            fig.update_layout(xaxis_title=xlab, yaxis_title=metric, height=380, margin=dict(t=20),
                              legend=dict(orientation="h", y=-0.25))
            col.plotly_chart(fig, width="stretch")

    st.subheader("Tempi")
    t = df.groupby("L")[["t_ae", "t_nnae", "t_neighbors"]].mean().reset_index()
    t.columns = ["L", "AE (s)", "NNAE (s)", "Ricerca vicini (s)"]
    st.dataframe(t.round(2), hide_index=True)


def page_replica_da_log(name):
    """Fashion-MNIST: la run Kaggle è scaduta prima di salvare i file; i numeri sono stati
    ricostruiti dal log (tre decimali) e il riepilogo completo è in results/<name>/riepilogo.md."""
    st.info("Per questo dataset l'esecuzione su Kaggle si è interrotta prima di salvare i file: i risultati "
            "sono stati ricostruiti dal log (tre decimali). Sotto il riepilogo completo e la griglia.")
    md = leggi_testo(os.path.join(RESULTS, name, "riepilogo.md"))
    st.markdown(md.split("\n", 1)[1])
    df = leggi_jsonl(os.path.join(RESULTS, name, "griglia_da_log.jsonl"))
    g = df.groupby(["L", "theta"]).agg(val=("auc_nnae_knrn", "mean"), z=("z", "mean")).reset_index()
    heat = g.pivot(index="L", columns="theta", values="val")
    heat.index = [f"L={v}" for v in heat.index]
    heat.columns = [f"θ={v}" for v in heat.columns]
    fig = px.imshow(heat, text_auto=".3f", aspect="auto",
                    color_continuous_scale=[[0, "#0f1a2e"], [0.5, "#0e7490"], [1, "#67e8f9"]],
                    labels=dict(x="rapporto di compressione", y="numero di layer", color="ROC-AUC NNAE+KNRN"))
    fig.update_layout(height=380, margin=dict(t=30))
    st.plotly_chart(fig, width="stretch")


@st.cache_data(show_spinner=False)
def train_live(dataset, L, theta, K, m, epochs, seed):
    import torch
    from nnae_knrn.model import TrainConfig, layer_sizes, train_ae, train_nnae
    from nnae_knrn.neighbors import build_neighbor_tensor
    from nnae_knrn.scores import knn_score, knrn_score, neighbor_overlap, z_indicator
    torch.set_num_threads(max(1, (os.cpu_count() or 2) - 1))
    X = np.load(os.path.join(DATA, dataset, "data.npy")).astype(np.float32)
    y = np.load(os.path.join(DATA, dataset, "gt.npy")).astype(int)
    dims = layer_sizes(L, theta, X.shape[1])
    cfg = TrainConfig(epochs=epochs)
    t0 = time.time()
    z_ae, re_ae = train_ae(X, dims, cfg, seed)
    data_nn, _ = build_neighbor_tensor(X, m, K)
    z, re = train_nnae(data_nn, dims, m, cfg, seed)
    elapsed = time.time() - t0
    scores = {
        "kNN (spazio originale)": knn_score(X, K),
        "AutoEncoder-RE": re_ae,
        "AE+kNN": knn_score(z_ae, K),
        "NNAE+kNN": knn_score(z, K),
        "NNAE+KNRN": knrn_score(z, re, K),
    }
    overlap = {"AE classico": neighbor_overlap(X, z_ae).mean(), "NNAE": neighbor_overlap(X, z).mean()}
    return dict(X=X, y=y, dims=dims, z=z, z_ae=z_ae, re=re, scores=scores, overlap=overlap,
                zind=z_indicator(re), elapsed=elapsed)


def page_live():
    st.title("Esplora un modello")
    st.markdown("Addestra AE e NNAE con i parametri scelti e guarda spazio latente, score e curve ROC. "
                "Su Cardio serve circa un minuto. Con i valori iniziali (3 layer, θ = 0.8, seed 0) si ritrova il "
                "primo seed della replica: KNRN 0.961.")
    from sklearn.decomposition import PCA
    from sklearn.metrics import precision_recall_curve, roc_auc_score, roc_curve, average_precision_score

    with st.form("params"):
        c = st.columns(6)
        elenco = list_datasets()
        dataset = c[0].selectbox("Dataset", elenco, index=elenco.index("cardio") if "cardio" in elenco else 0)
        L = c[1].selectbox("L (layer)", [3, 5, 7, 9])
        theta = c[2].selectbox("θ", [0.2, 0.4, 0.6, 0.8], index=3)
        K = c[3].number_input("K / k", 10, 300, 100, step=10)
        m = c[4].number_input("m", 1, 10, 4)
        seed = c[5].number_input("seed", 0, 1000, 0)
        epochs = st.slider("Epoche per fase (300 = come nel paper per n < 3000)", 20, 300, 300, step=20)
        go_btn = st.form_submit_button("Addestra")
    if not go_btn and "live" not in st.session_state:
        return
    if go_btn:
        with st.spinner("Addestramento in corso…"):
            st.session_state.live = train_live(dataset, L, theta, int(K), int(m), int(epochs), int(seed))
    r = st.session_state.live
    y = r["y"]
    st.markdown(f"Struttura {r['dims']} · indicatore Z = {r['zind']:.4f} · tempo {r['elapsed']:.0f} s")

    res = pd.DataFrame([{"Metodo": k, "ROC-AUC": roc_auc_score(y, s), "PR-AUC": average_precision_score(y, s)}
                        for k, s in r["scores"].items()])
    st.dataframe(res.round(3), hide_index=True)

    c1, c2 = st.columns(2)
    lab = np.where(y == 1, "anomalo", "normale")
    for col, key, title in [(c1, "z_ae", "Spazio latente AE classico"), (c2, "z", "Spazio latente NNAE")]:
        Z = r[key]
        P = PCA(n_components=2).fit_transform(Z) if Z.shape[1] > 2 else Z
        fig = px.scatter(x=P[:, 0], y=P[:, 1], color=lab, opacity=0.6,
                         color_discrete_map=CLASS_COLORS,
                         labels={"x": "PC1", "y": "PC2", "color": ""}, title=title + " (PCA 2D)")
        fig.update_traces(marker_size=5)
        fig.update_layout(height=400, margin=dict(t=40))
        col.plotly_chart(fig, width="stretch")
    ov = r["overlap"]
    st.markdown(f"**Preservazione delle vicinanze** (frazione dei 10 vicini originali mantenuti nel latente): "
                f"AE classico {ov['AE classico']:.2f}, NNAE {ov['NNAE']:.2f}.")

    c1, c2 = st.columns(2)
    fig = go.Figure()
    fig2 = go.Figure()
    for k, s in r["scores"].items():
        fpr, tpr, _ = roc_curve(y, s)
        linea = dict(color=STILE_METODI.get(k.split(" (")[0], (None,))[0])   # stesso colore delle altre schede
        fig.add_scatter(x=fpr, y=tpr, mode="lines", name=f"{k} ({roc_auc_score(y, s):.3f})", line=linea)
        p, rc, _ = precision_recall_curve(y, s)
        fig2.add_scatter(x=rc, y=p, mode="lines", name=f"{k} ({average_precision_score(y, s):.3f})", line=linea)
    fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dot", color=MUTED), showlegend=False)
    fig.update_layout(title="Curve ROC", xaxis_title="False positive rate", yaxis_title="True positive rate",
                      height=420, margin=dict(t=40))
    fig2.update_layout(title="Curve precision-recall", xaxis_title="Recall", yaxis_title="Precision",
                       height=420, margin=dict(t=40))
    c1.plotly_chart(fig, width="stretch")
    c2.plotly_chart(fig2, width="stretch")

    which = st.selectbox("Distribuzione dello score", list(r["scores"].keys()), index=4)
    fig = px.histogram(x=r["scores"][which], color=lab, nbins=60, barmode="overlay", opacity=0.6,
                       histnorm="probability density",
                       color_discrete_map=CLASS_COLORS,
                       labels={"x": "score", "color": ""})
    fig.update_layout(height=350, margin=dict(t=20))
    st.plotly_chart(fig, width="stretch")


def page_curve(folder, title, descr, x_col, x_label, log_x=False):
    """Scheda comune a dimensionalità, contaminazione e variante: AUC di ogni metodo al variare di x_col.

    I punti sono medie sui seed, le barre la deviazione standard. Tutti gli esperimenti salvano
    risultati.jsonl nello stesso formato, quindi basta cambiare la colonna sull'asse x.
    """
    st.title(title)
    st.markdown(descr)
    p = os.path.join(RESULTS, folder, "risultati.jsonl")
    if not os.path.exists(p):
        st.info(f"Manca `results/{folder}/risultati.jsonl`: i comandi per generarlo sono nel README.")
        return
    df = leggi_jsonl(p)
    metric = st.radio("Metrica", ["auc", "ap"], format_func=lambda v: "ROC-AUC" if v == "auc" else "PR-AUC",
                      horizontal=True, key=folder)
    group = [c for c in ["dataset", "scenario"] if c in df.columns]
    if group:
        opzioni = sorted(df[group[0]].unique())
        primo = opzioni.index("tutte le attività") if "tutte le attività" in opzioni else 0
        pick = st.selectbox("Dataset o attività anomala", opzioni, index=primo, key=folder + "s")
        df = df[df[group[0]] == pick]
    g = df.groupby([x_col, "metodo"])[metric].agg(["mean", "std"]).reset_index()
    fig = go.Figure()
    for meth, d in g.groupby("metodo"):
        colore, tratto = STILE_METODI.get(meth, (None, "solid"))   # None = colore del tema
        fig.add_scatter(x=d[x_col], y=d["mean"], mode="lines+markers", name=meth,
                        line=dict(color=colore, dash=tratto),
                        error_y=dict(type="data", array=d["std"].fillna(0)))
    fig.update_layout(xaxis_title=x_label, yaxis_title="ROC-AUC" if metric == "auc" else "PR-AUC",
                      height=450, margin=dict(t=20))
    if log_x:
        fig.update_xaxes(type="log", tickvals=sorted(df[x_col].unique()))
    st.plotly_chart(fig, width="stretch")
    st.dataframe(g.round(4), hide_index=True)


def page_z():
    st.title("Indicatore Z: quanto sceglie bene la struttura")
    st.markdown("Z sceglie la struttura (L, θ) **senza etichette**: è il rapporto tra l'errore di ricostruzione "
                "medio della metà ben ricostruita e quello del 5% peggiore. Qui lo confrontiamo con la struttura "
                "migliore della griglia, che si conosce solo usando le etichette.")
    p = os.path.join(RESULTS, "analisi_z.json")
    if not os.path.exists(p):
        st.info("Eseguire `python -I experiments/analisi_z.py results`.")
        return
    r = pd.DataFrame(json.loads(leggi_testo(p))).T
    t = pd.DataFrame({"Scelta da Z": r.scelta, "AUC scelta": r.auc_scelta.astype(float).round(3),
                      "Migliore": r.migliore, "AUC migliore": r.auc_migliore.astype(float).round(3),
                      "Rimpianto": r.rimpianto.astype(float).round(3), "Rango /16": r.rango,
                      "ρ(Z, AUC)": r.spearman_z_auc.astype(float).round(2),
                      "Rumore/ampiezza Z": r.rumore_su_ampiezza.astype(float).round(2),
                      "Scelte per seed": [", ".join(v) for v in r.scelte_per_seed]})
    st.dataframe(t, width="stretch")
    st.caption("ρ(Z, AUC) dovrebbe essere negativa (Z basso = AUC alta). Rumore/ampiezza alto = Z non distingue "
               "le strutture meglio della variabilità tra seed.")
    runs = [n for n in list_replica_runs() if n in r.index and run_completo(n)]
    if runs:
        name = st.selectbox("Dataset", runs, key="zds")
        df, _ = load_run(name)
        g = df.groupby(["L", "theta"]).agg(z=("z", "mean"), auc=("auc_nnae_knrn", "mean")).reset_index()
        zs = g.loc[g.z.idxmin()]
        fig = go.Figure()
        fig.add_scatter(x=g.z, y=g.auc, mode="markers+text", text=[f"{int(a)}/{b}" for a, b in zip(g.L, g.theta)],
                        textposition="top center", marker=dict(size=10, color=COLORS["Nostra replica"]), name="strutture")
        fig.add_scatter(x=[zs.z], y=[zs.auc], mode="markers", marker=dict(size=18, symbol="star", color="#f2b134"),
                        name="scelta da Z")
        fig.update_layout(xaxis_title="Z medio (più basso = preferito)", yaxis_title="ROC-AUC NNAE+KNRN",
                          height=450, margin=dict(t=20))
        st.plotly_chart(fig, width="stretch")
    st.subheader("Perché su Waveform Z sbaglia")
    rows = []
    for name in ["waveform_noise", "cardio"]:
        f = os.path.join(RESULTS, name, "diagnosi_z.jsonl")
        if os.path.exists(f):
            d = leggi_jsonl(f)
            d["dataset"] = name
            rows.append(d)
    if rows:
        d = pd.concat(rows).groupby(["dataset", "L", "theta"])[
            ["z", "auc_re", "prec_top5", "auc_kd", "auc_knrn", "rho_kd"]].mean().round(3).reset_index()
        st.dataframe(d.rename(columns={"auc_re": "AUC solo RE", "prec_top5": "outlier nel top 5% RE",
                                       "auc_kd": "AUC k-distance latente", "auc_knrn": "AUC KNRN",
                                       "rho_kd": "ρ(KNRN, k-distance)"}), hide_index=True, width="stretch")
        st.markdown("Su Waveform la struttura scelta da Z (latente di 3 unità) rende l'errore di ricostruzione "
                    "informativo, ed è questo che Z premia; ma distrugge i vicinati nello spazio latente. Lo score "
                    "KNRN dipende quasi solo dalla k-distance (ρ ≈ 0.96), quindi l'AUC scende. Sulla struttura "
                    "migliore il RE non separa nulla (AUC ≈ 0.51) ma i vicini latenti sì (0.944). Su Cardio RE e "
                    "vicini vanno d'accordo e Z funziona.")


def page_dimensionalita():
    page_curve("dimensionalita", "Effetto della dimensionalità",
                "UCI HAR, protocollo one-class-vs-rest: una attività alla volta è l'anomalia (2% dei punti), "
                "le altre cinque sono i normali. Sottoinsiemi annidati e crescenti delle 561 feature.",
                "n_feature", "Numero di feature (scala logaritmica)", log_x=True)
    p = os.path.join(RESULTS, "dimensionalita", "griglia.jsonl")
    if not os.path.exists(p):
        return
    g = leggi_jsonl(p)
    g["struttura"] = g.L.astype(str) + "/" + g.theta.astype(str)
    st.subheader("Perché NNAE+KNRN cala ad alta dimensionalità: la scelta di Z")
    scelte = g.loc[g.groupby("scenario").z.idxmin()]
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Struttura scelta da Z** (scenari su 18)")
        st.dataframe(pd.crosstab(scelte.struttura, scelte.n_feature), width="stretch")
    with c2:
        st.markdown("**ROC-AUC media per struttura**")
        t = g.pivot_table(index="struttura", columns="n_feature", values="auc_nnae_knrn")
        t.columns = [str(c) for c in t.columns]
        fig = px.imshow(t.round(3), text_auto=True, color_continuous_scale="Viridis", aspect="auto",
                        labels=dict(x="numero di feature", y="L/θ", color="AUC"))
        fig.update_layout(height=380, margin=dict(t=10))
        st.plotly_chart(fig, width="stretch")
    st.markdown("A d = 200 e soprattutto a d = 561 Z sceglie quasi sempre 5/0.2, la struttura più compressa "
                "(561 → 112 → 22 → 4 → 3), che a 561 feature è anche la peggiore della griglia (0.492). Le altre "
                "strutture non crollano: è lo stesso meccanismo visto su Waveform, Z premia la compressione.")
    f = os.path.join(RESULTS, "dimensionalita", "dimensione_intrinseca.md")
    if os.path.exists(f):
        st.subheader("Perché kNN non soffre la dimensionalità su HAR")
        st.markdown("Le 561 feature sono statistiche degli stessi segnali, quindi molto ridondanti: ne bastano 34 "
                    "componenti principali per il 90% della varianza. Il contrasto delle distanze (std/media) scende da "
                    "0.54 a 0.41 tra 10 e 50 feature e poi resta costante, mentre su dati gaussiani indipendenti "
                    "continua a calare: su HAR le distanze non si concentrano.")
        md = leggi_testo(f)
        st.markdown(md[md.index("| d |"):])   # solo la tabella


def page_contaminazione():
    page_curve("contaminazione", "Contaminazione del training set",
                "Protocollo induttivo: test fisso (370 normali + 30 anomalie) mai visto dalla rete; training di 600 "
                "punti con una quota crescente di anomalie (0–20%); validation di 100 punti senza etichette, usata "
                "solo per calcolare Z su dati non visti.",
                "contaminazione", "Anomalie nel training (%)")
    p = os.path.join(RESULTS, "contaminazione", "risultati.jsonl")
    if not os.path.exists(p):
        return
    df = leggi_jsonl(p)
    k = df[df.metodo == "kNN"]
    st.subheader("Z sceglie ancora bene la struttura?")
    t = k.groupby(["dataset", "contaminazione"])[["rimpianto_z_train", "rimpianto_z_val", "rho_z_train",
                                                  "rho_z_val"]].mean().round(3).reset_index()
    st.dataframe(t.rename(columns={"rimpianto_z_train": "rimpianto (Z sul training)",
                                   "rimpianto_z_val": "rimpianto (Z sulla validation)",
                                   "rho_z_train": "ρ(Z training, AUC)", "rho_z_val": "ρ(Z validation, AUC)"}),
                 hide_index=True, width="stretch")
    st.caption("Rimpianto = AUC della struttura migliore − AUC della struttura scelta da Z. ρ negativa = Z "
               "ordina bene le strutture; se diventa positiva Z preferisce le strutture peggiori.")


def page_variante():
    page_curve("variante", "Variante con vicini pesati dall'errore di ricostruzione",
                "Ablation sulla struttura scelta da Z: NNAE originale (linea piatta), pesi uniformi con la stessa forza "
                "media, pesi permutati, e pesi w_j = exp(−e_j/τ) al variare di τ (in multipli della mediana degli errori).",
                "tau", "τ / mediana degli errori (scala logaritmica)", log_x=True)
    p = os.path.join(RESULTS, "attrazione", "riepilogo.json")
    if not os.path.exists(p):
        return
    st.subheader("Verifica successiva: il coefficiente di attrazione β")
    st.markdown("Nell'ablation, su Waveform anche pesi uniformi (attrazione dimezzata) danno il guadagno: "
                "abbiamo quindi rifatto l'intera griglia con β = 50 e 100 (il codice originale usa 200).")
    st.dataframe(pd.DataFrame(json.loads(leggi_testo(p))).round(3), hide_index=True, width="stretch")
    g = leggi_jsonl(os.path.join(RESULTS, "attrazione", "griglia.jsonl"))
    ds = st.selectbox("Dataset", sorted(g.dataset.unique()), key="beta_ds")
    rows = [g[g.dataset == ds]]
    f = os.path.join(RESULTS, ds, "griglia.jsonl")
    if os.path.exists(f):
        r = leggi_jsonl(f).assign(beta=200.0)
        rows.append(r[r.seed.isin(g.seed.unique())])
    t = pd.concat(rows).pivot_table(index=["L", "theta"], columns="beta", values="auc_nnae_knrn")
    t.index = [f"{a}/{b}" for a, b in t.index]
    t.columns = [f"β={c:g}" for c in t.columns]
    fig = px.imshow(t.round(3), text_auto=True, color_continuous_scale="Viridis", aspect="auto",
                    labels=dict(x="", y="L/θ", color="AUC"))
    fig.update_layout(height=520, margin=dict(t=10))
    st.plotly_chart(fig, width="stretch")


def page_aggiuntive():
    st.title("Analisi aggiuntive")
    f = os.path.join(RESULTS, "ablation_score", "risultati.jsonl")
    if os.path.exists(f):
        st.subheader("Ablation dello score: quale parte di KNRN fa il lavoro?")
        st.markdown("Stessa rete (struttura scelta da Z per ogni seed), score diversi. KNRN = k-distance × exp(errore). "
                    "Nel seed 4 di Waveform il latente collassa: le k-distance sono tutte zero e il prodotto dà AUC 0.50, "
                    "mentre la somma conserva l'informazione dell'errore.")
        df = leggi_jsonl(f)
        metric = st.radio("Metrica", ["auc", "ap"], horizontal=True, key="abl",
                          format_func=lambda v: "ROC-AUC" if v == "auc" else "PR-AUC")
        g = df.groupby(["dataset", "metodo"])[metric].agg(["mean", "std"]).reset_index()
        fig = px.bar(g, x="dataset", y="mean", color="metodo", barmode="group", error_y="std",
                     labels={"mean": "ROC-AUC" if metric == "auc" else "PR-AUC", "dataset": ""})
        fig.update_layout(height=420, margin=dict(t=20))
        st.plotly_chart(fig, width="stretch")
        md = leggi_testo(os.path.join(RESULTS, "ablation_score", "riepilogo.md"))
        st.markdown(md[md.index("## Correlazione"):].replace("## ", "#### "))
    f = os.path.join(RESULTS, "test_statistici", "wilcoxon.json")
    if os.path.exists(f):
        st.subheader("Test di Wilcoxon: NNAE+KNRN contro le baseline")
        st.caption("Coppie appaiate (stesso dataset, seed, scenario), test a due code, p-value corretti con Holm.")
        t = pd.DataFrame(json.loads(leggi_testo(f)))
        pick = st.selectbox("Esperimento", list(dict.fromkeys(t.insieme)), key="wil")
        st.dataframe(t[t.insieme == pick].drop(columns="insieme").round(4), hide_index=True, width="stretch")
        st.caption("I p-value sono indicativi: i seed dello stesso dataset e i livelli di contaminazione dello stesso "
                   "seed non sono prove indipendenti.")
    f = os.path.join(RESULTS, "tempi.md")
    if os.path.exists(f):
        st.subheader("Tempi: quanto costa NNAE rispetto a un AE classico")
        md = leggi_testo(f)
        st.markdown(md[md.index("| dataset"):])


PAGES = {
    "Panoramica": page_overview,
    "Replica del paper": page_replica,
    "Indicatore Z": page_z,
    "Esplora un modello": page_live,
    "Dimensionalità": page_dimensionalita,
    "Contaminazione": page_contaminazione,
    "Variante pesata": page_variante,
    "Analisi aggiuntive": page_aggiuntive,
}

# st.tabs esegue tutte le pagine a ogni aggiornamento: per questo i file pesanti sono in cache
for tab, page in zip(st.tabs(list(PAGES)), PAGES.values()):
    with tab:
        page()
