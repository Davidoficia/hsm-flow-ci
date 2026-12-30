#!/usr/bin/env python3
"""Baixa o STL-10 (link direto da Stanford, sem login) e extrai N imagens 96x96.

Uso:
    python3 scripts/baixar_stl10.py --n 2000 --out data/stl10

O arquivo binário oficial (stl10_binary.tar.gz, ~2,5 GB) é baixado dentro do CI,
só as primeiras N imagens (train_X.bin) são materializadas como PNGs.
Nenhum dataset é versionado no repo.
"""
import argparse
import io
import os
import tarfile
import urllib.request

import numpy as np
from PIL import Image

URL = "http://ai.stanford.edu/~acoates/stl10/stl10_binary.tar.gz"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--out", default="data/stl10")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    tar_path = "data/stl10_binary.tar.gz"
    if not os.path.exists(tar_path):
        print(f"Baixando {URL} ...")
        urllib.request.urlretrieve(URL, tar_path)
    print(f"tar: {os.path.getsize(tar_path)/1e9:.2f} GB")

    # STL-10 binário: cada imagem = 3*96*96 bytes (canais separados), little-endian.
    with tarfile.open(tar_path, "r:gz") as tar:
        member = tar.getmember("stl10_binary/train_X.bin")
        f = tar.extractfile(member)
        raw = f.read(args.n * 3 * 96 * 96)

    arr = np.frombuffer(raw, dtype=np.uint8).reshape(args.n, 3, 96, 96)
    imgs = np.transpose(arr, (0, 2, 3, 1))  # N H W C
    for i in range(args.n):
        Image.fromarray(imgs[i]).save(os.path.join(args.out, f"img_{i:05d}.png"))
    print(f"OK: {args.n} imagens em {args.out}/")


if __name__ == "__main__":
    main()
