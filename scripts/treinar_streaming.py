#!/usr/bin/env python3
"""Treino HSM-Flow em streaming (memória limitada), com o MESMO modelo final do train_pipeline.

Por que existe: train_pipeline acumula Xs/Ys de TODAS as imagens em RAM antes de
fit() — com ~1800 imagens isso passa de 16 GB e o runner é morto (OOM, step cancelado
sem traceback). Aqui cada imagem é processada uma vez por escala e descartada; só as
estatísticas suficientes (somas, Gram, contagens da memória esparsa) ficam em RAM.

Matemática idêntica, só reordenada:
  - Draft (SVD 32x32): média online + covariância (E[x^2]-E[x]^2) -> eigh dá os mesmos
    componentes que o SVD de X centrada (a menos de sinal de autovetor, irrelevante).
  - Refinador por escala: passadas sobre os patches p/ mu/sd -> covariância -> Ridge
    (H'H, H'Y) -> resíduo acumulado por balde (soma/cont). O hash usa sub_proj gerada
    com o mesmo seed (70+i) do original, então os baldes são os mesmos.
  - RewardModel: protótipos por tag (média de z e do descritor) acumulados igual.

Uso:
    python3 scripts/treinar_streaming.py --data data/stl10 --n-train 1800 \
        --n-test 50 --out outputs --latent-dim 16 --bits 8 --size 128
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


def log(msg):
    print(msg, flush=True)


# ---------------------------------------------------------------- draft (SVD)
def fit_draft_stream(paths, size, base_size, latent_dim, flip=True):
    """Média + covariância online dos vetores 32x32; eigh = componentes do SVD."""
    dim = base_size * base_size * 3
    n = 0
    mean = np.zeros(dim, dtype=np.float64)
    # acumula soma e soma de quadrados p/ covariância via E[x x^T] - mu mu^T
    gram = np.zeros((dim, dim), dtype=np.float64)
    for p in paths:
        im = load_png(p, size)
        variants = [im]
        if flip:
            variants.append(im[:, ::-1, :])
        for var in variants:
            x = H.resize_rgb(var, base_size).ravel().astype(np.float64)
            n += 1
            mean += x
            gram += np.outer(x, x)
    mean /= max(n, 1)
    cov = gram / max(n, 1) - np.outer(mean, mean)
    cov = (cov + cov.T) / 2.0
    eigvals, eigvecs = np.linalg.eigh(cov)
    idx = np.argsort(eigvals)[::-1][: min(latent_dim, dim)]
    draft = H.PureNoiseLatentDraft(base_size=base_size, latent_dim=latent_dim)
    draft.mean = mean.astype(np.float32)[None, :]
    draft.basis = eigvecs[:, idx].T.astype(np.float32)  # (k, dim)
    # std latente: sqrt(eigval)  (no original: S/sqrt(N-1) ≈ sqrt(eigval * N/(N-1)))
    draft.std = np.sqrt(np.maximum(eigvals[idx], 0.0)).astype(np.float32)
    return draft


# ------------------------------------------------------------- refinador
def patches_da_imagem(im, s_lo, s_hi, stride):
    c_up = H.resize_rgb(H.resize_rgb(im, s_lo), s_hi)
    fine = H.resize_rgb(im, s_hi)
    X, Y, _ = H.extract_halo_rgb(c_up, fine, patch=4, halo=2, stride=stride)
    return X, Y


def fit_refiner_stream(paths, size, s_lo, s_hi, seed_idx, bits=8, flip=True):
    st = 2 if s_hi <= 64 else 3
    ref = H.NeuroSparseRGBRefiner(
        factor_dim=24, M=8, bits=bits, shrink=6.0, ridge_lam=25.0,
        mem_gain=0.72, seed=70 + seed_idx,
    )

    def iter_patches():
        for p in paths:
            im = load_png(p, size)
            variants = [im]
            if flip:
                variants.append(im[:, ::-1, :])
            for var in variants:
                yield patches_da_imagem(var, s_lo, s_hi, st)

    # passada 1: mu/sd e covariância dos fatores
    n = 0
    sx = None
    sxx = None
    for X, _Y in iter_patches():
        if sx is None:
            sx = np.zeros(X.shape[1], dtype=np.float64)
            sxx = np.zeros((X.shape[1], X.shape[1]), dtype=np.float64)
        n += len(X)
        sx += X.sum(axis=0, dtype=np.float64)
        sxx += X.astype(np.float64).T @ X
    mu = sx / max(n, 1)
    cov = sxx / max(n, 1) - np.outer(mu, mu)
    var = np.maximum(np.diag(cov), 0.0)
    sd = np.sqrt(var) + 1e-5
    # no fit() original: cov de Xn=(X-mu)/sd ; autovalores em Xn dão z_scale
    cov_n = cov / np.outer(sd, sd)
    eigvals, eigvecs = np.linalg.eigh((cov_n + cov_n.T) / 2.0)
    idx = np.argsort(eigvals)[::-1][: min(ref.factor_dim, cov_n.shape[0])]
    ref.mu = mu.astype(np.float32)[None, :]
    ref.sd = sd.astype(np.float32)[None, :]
    ref.W_enc = eigvecs[:, idx].astype(np.float32)
    ref.z_scale = np.sqrt(np.maximum(eigvals[idx], 1e-6)).astype(np.float32)

    def Z_de(X):
        return (((X - ref.mu) / ref.sd) @ ref.W_enc) / ref.z_scale[None, :]

    # passada 2: Ridge fechado (H'H, H'Y)
    d_h = ref.factor_dim * 3
    d_y = None
    HtH = np.zeros((d_h, d_h), dtype=np.float64)
    HtY = None
    for X, Y in iter_patches():
        Hm = ref._lift(Z_de(X)).astype(np.float64)
        if HtY is None:
            HtY = np.zeros((d_h, Y.shape[1]), dtype=np.float64)
        HtH += Hm.T @ Hm
        HtY += Hm.T @ Y
    A = HtH + ref.ridge_lam * np.eye(d_h)
    ref.W_core = np.linalg.solve(A, HtY).astype(np.float32)

    # passada 3: resíduo por balde (memória esparsa)
    rng = np.random.default_rng(ref.seed)
    ref.sub_proj = rng.standard_normal((ref.M, ref.bits, ref.factor_dim)).astype(np.float32)
    ref.sub_proj /= np.linalg.norm(ref.sub_proj, axis=-1, keepdims=True) + 1e-8
    sum_t = None
    cnt = np.zeros((ref.M, ref.K), dtype=np.int64)
    total = 0
    for X, Y in iter_patches():
        Z = Z_de(X)
        R = Y - ref._lift(Z) @ ref.W_core
        if sum_t is None:
            sum_t = np.zeros((ref.M, ref.K, Y.shape[1]), dtype=np.float64)
        keys = ref._hash(Z)
        for m in range(ref.M):
            np.add.at(sum_t[m], keys[:, m], R.astype(np.float64))
            np.add.at(cnt[m], keys[:, m], 1)
        total += len(X)
    ref.cnt = cnt.astype(np.int32)
    tbl = (sum_t / (cnt[..., None].astype(np.float64) + ref.shrink)).astype(np.float32)
    max_abs = np.max(np.abs(tbl), axis=-1, keepdims=True)
    scale = np.where(max_abs > 1e-7, max_abs / 7.0, 1.0).astype(np.float16)
    q_u = (np.clip(np.round(tbl / scale.astype(np.float32)), -7, 7).astype(np.int8) + 8).astype(np.uint8)
    ref.packed = (q_u[..., 0::2] << 4) | (q_u[..., 1::2] & 0x0F)
    ref.scale = scale
    return ref, total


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
    log(f"treino: {len(train_paths)} | teste: {len(test_paths)} | size={args.size} bits={args.bits} latent={args.latent_dim}")

    t0 = time.perf_counter()
    draft = fit_draft_stream(train_paths, args.size, 32, args.latent_dim, flip=True)
    log(f"draft ok ({time.perf_counter()-t0:.1f}s)")

    # RewardModel: mesma matemática do original (protótipo por tag), em streaming
    rm = H.RewardModel(draft)
    z_acc, v_acc = {}, {}
    for p in train_paths:
        im = load_png(p, args.size)
        z = draft.encode(im)[0]
        vis = H.image_descriptor(im)
        for t in {"imagem"}:
            z_acc.setdefault(t, []).append(z)
            v_acc.setdefault(t, []).append(vis)
    for t in z_acc:
        rm.tag_to_z[t] = np.mean(z_acc[t], axis=0).astype(np.float32)
        rm.tag_to_vis[t] = np.mean(v_acc[t], axis=0).astype(np.float32)

    scales = H.build_scales(args.size, base_size=32)
    payload = {"scales": np.array(scales, dtype=np.int32), **draft.to_dict(), **rm.to_dict()}
    total_int4 = 0
    for i in range(len(scales) - 1):
        s_lo, s_hi = scales[i], scales[i + 1]
        t_scale = time.perf_counter()
        ref, npatches = fit_refiner_stream(train_paths, args.size, s_lo, s_hi, i, bits=args.bits, flip=True)
        total_int4 += ref.packed.nbytes + ref.scale.nbytes + ref.cnt.nbytes
        payload.update(ref.to_dict(f"ref_{s_hi}"))
        log(f"  [Treino] Escala {s_lo}->{s_hi}: {npatches} patches | baldes={ref.M * ref.K} | {time.perf_counter()-t_scale:.1f}s")

    model_path = os.path.join(args.out, "modelo.npz")
    np.savez_compressed(model_path, **payload)
    train_s = time.perf_counter() - t0
    log(f"Modelo salvo: {model_path} ({os.path.getsize(model_path)/(1024**2):.3f} MB) | treino total {train_s:.1f}s | INT4 bruto {total_int4/(1024**2):.3f} MB")

    # ---------------- avaliação: SR 32->128 vs bicúbico (nunca vistas)
    data = np.load(model_path, allow_pickle=False)
    refs = {s: H.NeuroSparseRGBRefiner.from_dict(data, f"ref_{s}") for s in scales[1:]}

    def refine(cur):
        for s in scales[1:]:
            c_up = H.resize_rgb(cur, s)
            X, _, coords = H.extract_halo_rgb(c_up, None, patch=4, halo=2, stride=2)
            cur = H.reconstruct_rgb(c_up, refs[s].predict(X), coords, patch=4)
        return cur

    rows, pairs = [], []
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
    log(f"SR bicubico={mean_bic:.3f} dB | HSM={mean_hsm:.3f} dB | delta={mean_hsm-mean_bic:+.3f} dB")

    if pairs:
        sheet = np.concatenate(pairs, axis=0)
        Image.fromarray((np.clip(sheet, 0, 1) * 255).astype(np.uint8)).save(
            os.path.join(args.out, "preview_sr.png")
        )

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
- Treino (streaming, memória limitada): {train_s:.1f} s | modelo: {size_mb:.3f} MB | tamanho {args.size}px, bits={args.bits}, latent_dim={args.latent_dim}
- Super-resolução 32→128: bicúbico {mean_bic:.3f} dB → HSM-Flow {mean_hsm:.3f} dB (**{mean_hsm-mean_bic:+.3f} dB**)
- Geração do ruído: ~{gen_ms:.0f} ms/imagem

Arquivos: `modelo.npz`, `preview_sr.png` (bicúbico | HSM-Flow | original), `preview_gen.png`.
"""
    with open(os.path.join(args.out, "resultado.md"), "w", encoding="utf-8") as f:
        f.write(resumo)
    log(resumo)


if __name__ == "__main__":
    main()
