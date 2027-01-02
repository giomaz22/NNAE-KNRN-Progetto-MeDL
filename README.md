# Outlier detection con NNAE+KNRN

Progetto di Machine e Deep Learning (a.a. 2026/2027): Giovanni Antonio Mazzei e Giuseppe Pio Schipano.

Replica ed estensione di Liu et al., *Combining KNN with AutoEncoder for Outlier Detection*, Journal of Computer
Science and Technology 39(5), 2024. Codice originale (TensorFlow 1): https://github.com/CodesandDataL/NNAE-KNRN

## Cosa abbiamo fatto

- **Replica** in PyTorch sui cinque dataset del paper: i risultati tornano su quattro, non su Waveform.
- **Indicatore Z**: quando sceglie bene la struttura della rete senza etichette e quando sbaglia.
- **Dimensionalità**: se il vantaggio su kNN cresce con il numero di feature (UCI HAR).
- **Contaminazione**: cosa succede con anomalie nei dati di addestramento.
- **Variante**: vicini pesati con l'errore di ricostruzione, ed effetto del coefficiente β.
- **Analisi aggiuntive**: ablation dello score, test di Wilcoxon, tempi.

## Installazione

```bash
pip install -r requirements.txt
```

## Vedere i risultati

```bash
streamlit run app/dashboard.py
```

## Provare il metodo

```bash
python -I scripts/prova_cardio.py
```

Addestra NNAE su Cardio in circa un minuto. Gli altri esperimenti sono in `experiments/`: il comando per lanciarli
è scritto all'inizio di ogni file.

## Cartelle

| Cartella | Contenuto |
| --- | --- |
| `nnae_knrn/` | modello, vicini, score e baseline RAE |
| `experiments/` | esperimenti e script che ne riassumono i risultati |
| `notebooks/` | replica passo passo e run su GPU |
| `results/` | risultati e tabelle (`riepilogo.md`) |
| `app/` | dashboard |
| `data/` | dataset piccoli e script per scaricare gli altri |
| `tests/` | confronto numerico con il codice originale |
