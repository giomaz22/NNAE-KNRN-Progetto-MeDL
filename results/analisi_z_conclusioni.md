# Replica e indicatore Z: cosa abbiamo trovato

Tabelle complete in `analisi_z.md` (generate da `experiments/analisi_z.py`), riepiloghi per dataset in
`<dataset>/riepilogo.md` e misure punto per punto in `<dataset>/diagnosi_z.jsonl` (generate da
`experiments/diagnosi_z.py`).

## 0. Replica della Tab. 3 (NNAE+KNRN, struttura scelta da Z, K=100, m=4)

| Dataset | Paper | Nostra replica | Seed | Esito |
| --- | --- | --- | --- | --- |
| Cardio | 0.967 | 0.963 ± 0.004 | 5 | replica |
| Waveform_noise | 0.923 | 0.886 ± 0.018 | 5 | non replica |
| USPS | 0.984 | 0.981 ± 0.001 | 3 | replica |
| Fashion-MNIST | 0.940 | 0.940 ± 0.002 | 3 | replica |
| STL10 | 0.750 | 0.731 ± 0.043 | 3 | replica entro la variabilità tra seed |

Su tutti i dataset si conferma il risultato principale del paper: il guadagno viene da NNAE
(per esempio su STL10 si passa da kNN 0.533 e AE+kNN 0.621 a NNAE+kNN 0.726), e l'errore di
ricostruzione da solo è debole (AE-RE e RAE vicini a 0.5 su Waveform e STL10).

## 1. Quanto bene Z sceglie la struttura

| Dataset | AUC scelta da Z | AUC migliore | Rimpianto | ρ(Z, AUC) | AUC AE-RE | Scelta stabile tra seed |
| --- | --- | --- | --- | --- | --- | --- |
| Cardio | 0.963 | 0.968 | 0.006 | −0.76 | 0.806 | sì (5/5) |
| Fashion-MNIST | 0.940 | 0.941 | 0.001 | −0.71 | 0.812 | sì (3/3) |
| USPS | 0.981 | 0.991 | 0.010 | 0.00 | 0.828 | quasi (2/3) |
| Waveform_noise | 0.886 | 0.939 | **0.053** | **+0.82** | **0.537** | **no (4 strutture su 5 seed)** |
| STL10 | 0.731 | 0.893 | **0.163** | **−0.01** | **0.520** | sì, ma sbagliata (θ=0.2 in 3/3) |

"Migliore" usa le etichette (oracolo) e non è ottenibile in pratica. "AUC AE-RE" è la media sulla
griglia dell'AUC del solo errore di ricostruzione di un AE classico (0.5 = a caso).

**Regola che emerge:** Z funziona quando l'errore di ricostruzione distingue davvero gli outlier
(AE-RE ≈ 0.81–0.83: Cardio, Fashion-MNIST, USPS, rimpianto ≤ 0.010). Sbaglia quando non li distingue
(AE-RE ≈ 0.52–0.54: Waveform e STL10). Su STL10 la struttura migliore della griglia arriva a 0.893,
molto sopra lo 0.750 del paper: il limite del metodo su STL10 è la scelta della struttura, non NNAE.

## 2. Perché Z sbaglia (Waveform, confermato su STL10)

**a) Z guarda la cosa sbagliata.** Z guarda solo l'errore di ricostruzione (RE), ma lo score KNRN
dipende quasi solo dalla k-distance nel latente (correlazione di Spearman tra 0.90 e 0.99 tra KNRN e
k-distance). Su Waveform:

| Waveform_noise | Z | AUC solo RE | Outlier nel 5% con RE più alto | AUC k-distance latente | AUC KNRN |
| --- | --- | --- | --- | --- | --- |
| Scelta da Z: L=7, θ=0.2, latente 3 unità | 0.426 | 0.771 | 57% | 0.882 | 0.896 |
| Migliore: L=3, θ=0.4, latente 6 unità | 0.517 | 0.509 | 12.5% (caso: 10%) | 0.944 | 0.938 |

La struttura molto compressa rende il RE informativo, e Z la premia correttamente
(ρ(Z, AUC del RE) = −0.91). Però peggiora i vicinati nel latente, da cui dipende KNRN.
Su STL10 succede lo stesso. Z preferisce le strutture più compresse (θ = 0.2, Z ≈ 0.29), mentre la
migliore è la meno compressa (L=3, θ=0.8, AUC 0.893), che Z mette al 9° posto su 16.

**b) Su Waveform Z è anche rumoroso.** Z varia poco tra le 16 strutture (ampiezza relativa 0.18,
contro 0.43–0.71 sugli altri) e il rumore tra seed è il 25% dell'ampiezza (5–9% sugli altri). La
scelta cambia da seed a seed e su un seed cade su una struttura con AUC 0.50. Questo spiega anche
perché il paper possa aver ottenuto 0.923: con Z così rumoroso, la struttura scelta dipende dalle
ripetizioni. Su STL10 invece Z è stabile ma sistematicamente sbagliato, quindi lì agisce solo (a).

**c) Le 19 feature di rumore di Waveform non sono la causa.** Waveform_noise ha 21 feature
informative e 19 di puro rumore (correlazione con le etichette ≤ 0.045). Togliendole
(`waveform_senza_rumore`) il metodo migliora in generale (mediana della griglia 0.934 contro 0.903,
peggiore 0.900 contro 0.822, rimpianto 0.017 contro 0.053), ma Z resta poco affidabile (ρ = +0.66,
scelta instabile). Il rumore quindi peggiora il metodo, ma il problema di Z resta anche senza.

## 3. Conclusione per la relazione

Z presuppone che gli outlier siano i punti peggio ricostruiti. Quando lo sono (Cardio, USPS,
Fashion-MNIST), la struttura che separa meglio il RE è anche quella buona per KNRN e Z funziona. Su
Waveform, dove gli outlier sono un'altra forma d'onda generata dallo stesso processo, e su STL10, dove
sono immagini naturali di un'altra classe, un AE li ricostruisce come i normali (AE-RE ≈ 0.52). Z
finisce allora per premiare le strutture più compresse, che rendono il RE un po' informativo ma
danneggiano i vicinati da cui dipende lo score. Un criterio senza etichette che tenga conto anche dei
vicinati latenti sarebbe un possibile miglioramento. Un controllo semplice e senza etichette è
guardare quanto è alto Z minimo: è ≈ 0.08–0.15 dove Z funziona e ≈ 0.29–0.43 dove sbaglia.
