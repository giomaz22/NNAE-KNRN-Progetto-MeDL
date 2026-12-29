"""Crea data/waveform_senza_rumore: Waveform senza le 19 feature di puro rumore.

Waveform_noise ha 40 feature: le prime 21 sono le forme d'onda, le ultime 19 rumore
gaussiano. Serve all'analisi di Z (Obiettivo 1) per escludere che sia il rumore a far
sbagliare Z.
Uso: python -I data/crea_waveform_senza_rumore.py
"""
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
X = np.load(os.path.join(HERE, "waveform_noise", "data.npy"))
y = np.load(os.path.join(HERE, "waveform_noise", "gt.npy"))
out = os.path.join(HERE, "waveform_senza_rumore")
os.makedirs(out, exist_ok=True)
np.save(os.path.join(out, "data.npy"), X[:, :21])
np.save(os.path.join(out, "gt.npy"), y)
print("fatto:", X[:, :21].shape)
