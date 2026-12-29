"""Scarica Fashion-MNIST e STL10 preprocessati dal repository degli autori.

Sono troppo grandi per tenerli nel repository (47 MB e 94 MB).
Uso: python -I data/scarica_dataset.py
"""
import os
import urllib.request

BASE = "https://github.com/CodesandDataL/NNAE-KNRN/raw/main/dataset"
HERE = os.path.dirname(os.path.abspath(__file__))

for name in ["fashion_mnist", "STL10"]:
    os.makedirs(os.path.join(HERE, name), exist_ok=True)
    for f in ["data.npy", "gt.npy"]:
        dst = os.path.join(HERE, name, f)
        if not os.path.exists(dst):
            print("scarico", name, f)
            urllib.request.urlretrieve(f"{BASE}/{name}/{f}", dst)
print("fatto")
