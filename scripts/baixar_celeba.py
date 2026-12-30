#!/usr/bin/env python3
"""Baixa rostos do CelebA (parquet público do HuggingFace, sem login) e
materializa N imagens em PNGs para o treino do HSM-Flow.

Fonte: nielsr/CelebA-faces (espelho público do CelebA alinhado, 202.599 rostos,
178x218). Baixa SÓ o primeiro shard (~442 MB, 67.533 rostos) e para quando
atingir o N pedido — nunca versionar o dataset: ele vive só no runner.

Uso:
    python3 scripts/baixar_celeba.py --n 5200 --out data/celeba
"""
import argparse
import io
import os
import time
import urllib.request

from PIL import Image

URL = ("https://huggingface.co/datasets/nielsr/CelebA-faces/resolve/main/"
       "data/train-00000-of-00003.parquet")
PARQUET = "celeba_shard0.parquet"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=5200)
    ap.add_argument("--out", default="data/celeba")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    t0 = time.perf_counter()
    if not os.path.exists(PARQUET):
        print(f"baixando shard do CelebA (442 MB) de {URL} ...", flush=True)
        urllib.request.urlretrieve(URL, PARQUET)
    dl_s = time.perf_counter() - t0
    mb = os.path.getsize(PARQUET) / (1024 ** 2)
    print(f"parquet pronto: {mb:.0f} MB (download {dl_s:.1f}s)", flush=True)

    import pyarrow.parquet as pq

    pf = pq.ParquetFile(PARQUET)
    print(f"linhas no shard: {pf.metadata.num_rows} | pedindo {args.n}", flush=True)

    n = 0
    t1 = time.perf_counter()
    for batch in pf.iter_batches(batch_size=256):
        col = batch.column("image")
        for i in range(len(col)):
            if n >= args.n:
                break
            d = col[i].as_py()
            b = d["bytes"] if isinstance(d, dict) else d
            im = Image.open(io.BytesIO(b)).convert("RGB")
            im.save(os.path.join(args.out, f"face_{n:05d}.png"))
            n += 1
        if n >= args.n:
            break
    print(f"materializadas {n} imagens em {args.out} ({time.perf_counter()-t1:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
