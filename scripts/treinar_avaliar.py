#!/usr/bin/env python3
"""Treina o HSM-Flow no recorte do STL-10 e avalia super-resolução 32->128.

Uso:
    python3 scripts/treinar_avaliar.py --data data/stl10 --n-train 1800 --n-test 50

Saídas (tudo pequeno, vai como artefato do Actions):
    outputs/modelo.npz            modelo treinado (INT4, ~0,3 MB)
    outputs/preview_sr.png        bicúbico | HSM-Flow | original (2 imagens)
    outputs/preview_gen.png       4 gerações do ruído
    outputs/resultado.md          resumo com os números medidos
"""
import argparse
import glob
import os
import sys
import time

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import HsmFlowGenerator as H  # noqa: E402


def load_png(path, size=128):
    im = Image.open(path).convert("RGB")
    w, h = im.size
    s = min(w, h)
    im = im.crop(((w - s) // 2, (h - s) // 2, (w + s) // 2, (h + s) // 2)).resize(
        (size, size), Image.BICUBIC
    )
    return np.asarray(im, dtype=np.float32) / 255.0


def psnr(a, b):
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return float(10 * np.log10(1.0 / max(mse, 1e-12)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/stl10")
    ap.add_argument("--n-train", type=int, default=1800)
    ap.add_argument("--n-test", type=int, default=50)
    ap.add_argument("--size", type=int, default=128)
    ap.add_argument("--bits", type=int, default=8)
    ap.add_argument("--latent-dim", type=int, default=16)
    ap.add_argument("--out", default="outputs")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    paths = sorted(glob.glob(os.path.join(args.data, "*.png")))
    train_paths = paths[: args.n_train]
    test_paths = paths[args.n_train : args.n_train + args.n_test]
    print(f"treino: {len(train_paths)} | teste: {len(test_paths)}")

    imgs = [load_png(p, args.size) for p in train_paths]
    tags = [["imagem"] for _ in imgs]

    t0 = time.perf_counter()
    model_path = os.path.join(args.out, "modelo.npz")
    H.train_pipeline(
        imgs, tags, model_path,
        target_size=args.size, base_size=32,
        latent_dim=args.latent_dim, bits=args.bits, flip=True,
    )
    train_s = time.perf_counter() - t0

    data = np.load(model_path, allow_pickle=False)
    scales = [int(s) for s in data["scales"]]
    refs = {s: H.NeuroSparseRGBRefiner.from_dict(data, f"ref_{s}") for s in scales[1:]}

    def refine(cur):
        for s in scales[1:]:
            c_up = H.resize_rgb(cur, s)
            X, _, coords = H.extract_halo_rgb(c_up, None, patch=4, halo=2, stride=2)
            cur = H.reconstruct_rgb(c_up, refs[s].predict(X), coords, patch=4)
        return cur

    # --- avaliação: super-resolução 32 -> 128 vs bicúbico (imagens nunca vistas)
    rows = []
    pairs = []
    for p in test_paths:
        fine = load_png(p, args.size)
        cur32 = H.resize_rgb(fine, 32)
        bic = H.resize_rgb(cur32, args.size)
        hsm = refine(cur32)
        rows.append((psnr(bic, fine), psnr(hsm, fine)))
        if len(pairs) < 2:
            pairs.append(np.concatenate([bic, hsm, fine], axis=1))
    arr = np.array(rows)
    mean_bic, mean_hsm = float(arr[:, 0].mean()), float(arr[:, 1].mean())
    print(f"SR bicubico={mean_bic:.3f} dB | HSM={mean_hsm:.3f} dB | delta={mean_hsm-mean_bic:+.3f} dB")

    if pairs:
        sheet = np.concatenate(pairs, axis=0)
        Image.fromarray((np.clip(sheet, 0, 1) * 255).astype(np.uint8)).save(
            os.path.join(args.out, "preview_sr.png")
        )

    # --- gerações do ruído (só p/ inspeção visual)
    gen_dir = os.path.join(args.out, "geradas")
    t0 = time.perf_counter()
    H.generate_images(model_path, gen_dir, count=4, temp=0.90, seed=42)
    gen_ms = (time.perf_counter() - t0) * 1000.0 / 4
    gen_paths = sorted(glob.glob(os.path.join(gen_dir, "*.png")))[:4]
    if gen_paths:
        sheet = Image.new("RGB", (args.size * 4, args.size))
        for i, p in enumerate(gen_paths):
            sheet.paste(Image.open(p).convert("RGB").resize((args.size, args.size)), (i * args.size, 0))
        sheet.save(os.path.join(args.out, "preview_gen.png"))

    size_mb = os.path.getsize(model_path) / (1024 ** 2)
    resumo = f"""# HSM-Flow no CI — resultado medido

- Dataset: STL-10 (recorte dentro do CI; {len(train_paths)} treino / {len(test_paths)} teste, nunca vistas no treino)
- Treino: {train_s:.1f} s | modelo: {size_mb:.3f} MB | tamanho {args.size}px, bits={args.bits}, latent_dim={args.latent_dim}
- Super-resolução 32→128: bicúbico {mean_bic:.3f} dB → HSM-Flow {mean_hsm:.3f} dB (**{mean_hsm-mean_bic:+.3f} dB**)
- Geração do ruído: ~{gen_ms:.0f} ms/imagem

Arquivos: `modelo.npz`, `preview_sr.png` (bicúbico | HSM-Flow | original), `preview_gen.png`.
"""
    with open(os.path.join(args.out, "resultado.md"), "w", encoding="utf-8") as f:
        f.write(resumo)
    print(resumo)


if __name__ == "__main__":
    main()
