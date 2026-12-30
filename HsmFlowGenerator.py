#!/usr/bin/env python3
"""
HSM-Flow Neuro-Esparso + RewardModel + GuideModel (CPU-native, sem GPU, sem backprop, INT4).

Requisitos:
    pip install numpy pillow

Exemplos de uso:
    # 1) Treinar com uma pasta de imagens (usa nomes de subpastas/arquivos como tags se --tags_json não for passado)
    python3 hsm_flow_generator.py train --data_dir ./minhas_imagens --out_model modelo.npz --size 128 --bits 8 --flip

    # 2) Treinar cortando uma imagem em grade (ex.: 4x5 = 20 imagens) com arquivo opcional de tags JSON
    python3 hsm_flow_generator.py train-grid --grid_image grade.jpg --rows 4 --cols 5 --tags_json tags.json --out_model modelo.npz --size 128 --flip

    # 3) Gerar imagens GUIADAS por prompt (RewardModel + GuideModel em ~1.5 ms na CPU)
    python3 hsm_flow_generator.py generate --model modelo.npz --prompt "por do sol vermelho no lago" --out_dir ./saidas --count 4 --candidates 6 --guidance 0.80

    # 4) Gerar imagens SEM prompt (ruído puro)
    python3 hsm_flow_generator.py generate --model modelo.npz --out_dir ./saidas --count 4 --temp 0.90
"""

import os
import re
import json
import time
import glob
import argparse
import numpy as np
from PIL import Image


def resize_rgb(arr, size):
    im = Image.fromarray((np.clip(arr, 0.0, 1.0) * 255.0).astype(np.uint8))
    return np.asarray(im.resize((size, size), Image.BICUBIC), dtype=np.float32) / 255.0


def tokenize_text(text):
    """Normaliza texto simples em português (minúsculas, sem acentos)."""
    t = text.lower()
    for a, b in [
        ("á", "a"), ("à", "a"), ("ã", "a"), ("â", "a"),
        ("é", "e"), ("ê", "e"), ("í", "i"),
        ("ó", "o"), ("ô", "o"), ("õ", "o"),
        ("ú", "u"), ("ç", "c"),
    ]:
        t = t.replace(a, b)
    return [tok for tok in re.split(r"[^a-z0-9]+", t) if len(tok) >= 3]


def image_descriptor(img):
    """Descritor visual compacto (cor céu/horizonte/água + brilho/contraste) para o RewardModel."""
    H = img.shape[0]
    top = img[: max(H // 3, 1)].mean(axis=(0, 1))
    mid = img[H // 3 : max(2 * H // 3, 1)].mean(axis=(0, 1))
    bot = img[max(2 * H // 3, 1) :].mean(axis=(0, 1))
    lum = np.array([img.mean(), img.std()], dtype=np.float32)
    return np.concatenate([top, mid, bot, lum]).astype(np.float32)


def load_folder_images(data_dir, target_size=128, max_images=0, tags_json=None):
    exts = ("*.png", "*.jpg", "*.jpeg", "*.webp", "*.bmp")
    paths = []
    for ext in exts:
        paths.extend(glob.glob(os.path.join(data_dir, ext)))
        paths.extend(glob.glob(os.path.join(data_dir, "**", ext), recursive=True))
    paths = sorted(set(paths))
    if max_images > 0:
        paths = paths[:max_images]
    if not paths:
        raise FileNotFoundError(f"Nenhuma imagem encontrada em: {data_dir}")

    custom_tags = None
    if tags_json and os.path.exists(tags_json):
        with open(tags_json, "r", encoding="utf-8") as f:
            custom_tags = json.load(f)

    imgs, tags_list = [], []
    for idx, p in enumerate(paths):
        im = Image.open(p).convert("RGB")
        w, h = im.size
        side = min(w, h)
        left, top = (w - side) // 2, (h - side) // 2
        sq = im.crop((left, top, left + side, top + side)).resize((target_size, target_size), Image.BICUBIC)
        imgs.append(np.asarray(sq, dtype=np.float32) / 255.0)

        if isinstance(custom_tags, list) and idx < len(custom_tags):
            tags_list.append([tok for t in custom_tags[idx] for tok in tokenize_text(t)])
        elif isinstance(custom_tags, dict) and os.path.basename(p) in custom_tags:
            tags_list.append([tok for t in custom_tags[os.path.basename(p)] for tok in tokenize_text(t)])
        else:
            rel = os.path.relpath(p, data_dir)
            base_no_ext = os.path.splitext(rel)[0]
            tags_list.append(tokenize_text(base_no_ext))
    return imgs, tags_list


def slice_grid_image(grid_path, rows=4, cols=5, target_size=128, inset=0.04, tags_json=None):
    im = Image.open(grid_path).convert("RGB")
    arr = np.asarray(im)
    H, W, _ = arr.shape
    ch, cw = H / rows, W / cols
    imgs = []
    for r in range(rows):
        for c in range(cols):
            y0, y1 = int(r * ch + ch * inset), int((r + 1) * ch - ch * inset)
            x0, x1 = int(c * cw + cw * inset), int((c + 1) * cw - cw * inset)
            tile = Image.fromarray(arr[y0:y1, x0:x1]).resize((target_size, target_size), Image.BICUBIC)
            imgs.append(np.asarray(tile, dtype=np.float32) / 255.0)

    tags_list = [[] for _ in imgs]
    if tags_json and os.path.exists(tags_json):
        with open(tags_json, "r", encoding="utf-8") as f:
            raw_tags = json.load(f)
        if isinstance(raw_tags, list):
            for i in range(min(len(imgs), len(raw_tags))):
                tags_list[i] = [tok for t in raw_tags[i] for tok in tokenize_text(t)]
    return imgs, tags_list


def extract_halo_rgb(coarse_up, fine_img=None, patch=4, halo=2, stride=2):
    """Extrai contexto de vizinhança (Halo 8x8 -> residual 4x4) invariante a (x, y)."""
    H, W, _ = coarse_up.shape
    ctx = patch + 2 * halo
    pad_c = np.pad(coarse_up, ((halo, halo), (halo, halo), (0, 0)), mode="reflect")
    feats, targets, coords = [], [], []
    for y in range(0, H - patch + 1, stride):
        for x in range(0, W - patch + 1, stride):
            cp = pad_c[y:y + ctx, x:x + ctx, :]
            c_mean = cp.mean(axis=(0, 1), keepdims=True)
            gray = cp.mean(axis=-1)
            gx = np.diff(gray, axis=1)
            gy = np.diff(gray, axis=0)
            stats = np.array([
                gx.mean(), gy.mean(),
                np.abs(gx).mean(), np.abs(gy).mean(),
                gray.std(),
            ], dtype=np.float32)
            feats.append(np.concatenate([(cp - c_mean).ravel(), stats]))
            if fine_img is not None:
                res = fine_img[y:y + patch, x:x + patch, :] - coarse_up[y:y + patch, x:x + patch, :]
                targets.append(res.ravel().astype(np.float32))
            coords.append((y, x))
    return np.stack(feats), (np.stack(targets) if fine_img is not None else None), coords


def reconstruct_rgb(coarse_up, residuals, coords, patch=4):
    H, W, C = coarse_up.shape
    acc = np.zeros((H, W, C), dtype=np.float32)
    w = np.zeros((H, W, 1), dtype=np.float32)
    win1d = np.hanning(patch + 2)[1:-1].astype(np.float32)
    win = (win1d[:, None] * win1d[None, :])[..., None]
    for r, (y, x) in zip(residuals, coords):
        acc[y:y + patch, x:x + patch, :] += r.reshape(patch, patch, C) * win
        w[y:y + patch, x:x + patch, :] += win
    return np.clip(coarse_up + acc / np.maximum(w, 1e-6), 0.0, 1.0)


class PureNoiseLatentDraft:
    """Estágio 0: espaço latente global (SVD) para gerar esboços 32x32 do ruído."""

    def __init__(self, base_size=32, latent_dim=16):
        self.base_size = base_size
        self.latent_dim = latent_dim

    def fit(self, imgs, flip=True):
        samples = []
        for im in imgs:
            s = resize_rgb(im, self.base_size)
            samples.append(s.ravel())
            if flip:
                samples.append(s[:, ::-1, :].ravel())
        X = np.stack(samples, axis=0).astype(np.float64)
        self.mean = X.mean(axis=0, keepdims=True).astype(np.float32)
        _, S, Vt = np.linalg.svd(X - self.mean, full_matrices=False)
        k = min(self.latent_dim, len(S))
        self.basis = Vt[:k].astype(np.float32)
        self.std = (S[:k] / np.sqrt(max(len(X) - 1, 1))).astype(np.float32)

    def encode(self, img):
        s = resize_rgb(img, self.base_size).ravel()[None, :]
        return ((s - self.mean) @ self.basis.T) / self.std[None, :]

    def decode(self, z):
        flat = self.mean + (z * self.std[None, :]) @ self.basis
        return np.clip(flat.reshape(len(z), self.base_size, self.base_size, 3), 0.0, 1.0)

    def sample(self, count, temp=0.90, seed=42):
        rng = np.random.default_rng(seed)
        z = rng.standard_normal((count, len(self.std))).astype(np.float32) * temp
        return self.decode(z)

    def to_dict(self):
        return {
            "draft_base_size": np.array(self.base_size, dtype=np.int32),
            "draft_mean": self.mean,
            "draft_basis": self.basis,
            "draft_std": self.std,
        }

    @classmethod
    def from_dict(cls, d):
        obj = cls(base_size=int(d["draft_base_size"]), latent_dim=len(d["draft_std"]))
        obj.mean = d["draft_mean"]
        obj.basis = d["draft_basis"]
        obj.std = d["draft_std"]
        return obj


class RewardModel:
    """
    RewardModel leve na CPU:
    - Armazena vetores protótipo (latente z + descritor visual céu/horizonte/água)
      para cada tag do dataset.
    - Avalia o alinhamento Prompt <-> Imagem em escala 0–100.
    """

    def __init__(self, latent_space):
        self.ls = latent_space
        self.tag_to_z = {}
        self.tag_to_vis = {}

    def fit(self, imgs, tags_list):
        z_acc, v_acc = {}, {}
        for im, tags in zip(imgs, tags_list):
            if not tags:
                continue
            z = self.ls.encode(im)[0]
            vis = image_descriptor(im)
            for t in set(tags):
                z_acc.setdefault(t, []).append(z)
                v_acc.setdefault(t, []).append(vis)
        for t in z_acc:
            self.tag_to_z[t] = np.mean(z_acc[t], axis=0).astype(np.float32)
            self.tag_to_vis[t] = np.mean(v_acc[t], axis=0).astype(np.float32)

    def prompt_target(self, prompt):
        toks = tokenize_text(prompt)
        matched = [t for t in toks if t in self.tag_to_z]
        if not matched:
            return None, None, []
        z_tgt = np.mean([self.tag_to_z[t] for t in matched], axis=0).astype(np.float32)
        v_tgt = np.mean([self.tag_to_vis[t] for t in matched], axis=0).astype(np.float32)
        return z_tgt, v_tgt, matched

    def score(self, img, prompt):
        z_tgt, v_tgt, matched = self.prompt_target(prompt)
        if z_tgt is None:
            return 0.0, []
        v_img = image_descriptor(img)
        dist_vis = float(np.sqrt(np.mean((v_img - v_tgt) ** 2)))
        vis_sim = float(np.exp(-dist_vis * 6.5))
        z_img = self.ls.encode(img)[0]
        cos_z = float(np.dot(z_img, z_tgt) / (np.linalg.norm(z_img) * np.linalg.norm(z_tgt) + 1e-8))
        cos_01 = 0.5 * (cos_z + 1.0)
        return round(100.0 * (0.60 * vis_sim + 0.40 * cos_01), 1), matched

    def to_dict(self):
        tags = sorted(self.tag_to_z.keys())
        if not tags:
            return {"rm_tags": np.array([], dtype="<U32")}
        return {
            "rm_tags": np.array(tags, dtype=str),
            "rm_z": np.stack([self.tag_to_z[t] for t in tags], axis=0).astype(np.float32),
            "rm_vis": np.stack([self.tag_to_vis[t] for t in tags], axis=0).astype(np.float32),
        }

    @classmethod
    def from_dict(cls, d, latent_space):
        rm = cls(latent_space)
        if "rm_tags" in d and len(d["rm_tags"]) > 0:
            for i, t in enumerate(d["rm_tags"]):
                key = str(t)
                rm.tag_to_z[key] = d["rm_z"][i]
                rm.tag_to_vis[key] = d["rm_vis"][i]
        return rm


class GuideModel:
    """
    GuideModel (alinhamento em tempo de inferência sem GPU):
    - Empurra o ruído latente z na direção do protótipo do prompt.
    - Seleciona o melhor entre K candidatos (Best-of-K) usando o RewardModel.
    """

    def __init__(self, latent_space, reward_model):
        self.ls = latent_space
        self.rm = reward_model

    def sample_guided(self, prompt, count=4, guidance=0.80, noise_scale=0.58, candidates=6, seed=42):
        rng = np.random.default_rng(seed)
        z_tgt, _, matched = self.rm.prompt_target(prompt)
        if z_tgt is None:
            return self.ls.sample(count, temp=0.90, seed=seed), [], []

        drafts, scores = [], []
        max_norm = np.sqrt(len(self.ls.std)) * 1.15
        for _ in range(count):
            best_sc, best_img = -1.0, None
            for _ in range(max(1, candidates)):
                z_eps = rng.standard_normal((1, len(self.ls.std))).astype(np.float32) * noise_scale
                z_g = (1.0 - guidance) * z_eps + guidance * z_tgt[None, :]
                norm = np.linalg.norm(z_g)
                if norm > max_norm:
                    z_g = z_g * (max_norm / norm)
                cand = self.ls.decode(z_g)[0]
                sc, _ = self.rm.score(cand, prompt)
                if sc > best_sc:
                    best_sc, best_img = sc, cand
            drafts.append(best_img)
            scores.append(best_sc)
        return np.stack(drafts, axis=0), scores, matched


class NeuroSparseRGBRefiner:
    """Núcleo contínuo compartilhado + Memória esparsa indexada pelos fatores e quantizada em INT4."""

    def __init__(self, factor_dim=24, M=8, bits=8, shrink=6.0, ridge_lam=25.0, mem_gain=0.72, seed=42):
        self.factor_dim, self.M, self.bits, self.K = factor_dim, M, bits, 1 << bits
        self.shrink, self.ridge_lam, self.mem_gain, self.seed = shrink, ridge_lam, mem_gain, seed
        self.bw = (1 << np.arange(bits, dtype=np.int32))

    @staticmethod
    def _lift(Z):
        return np.concatenate([Z, np.abs(Z), np.tanh(Z)], axis=1)

    def _hash(self, Z):
        proj = np.einsum("nf,mbf->nmb", Z, self.sub_proj)
        return np.sum((proj >= 0).astype(np.int32) * self.bw[None, None, :], axis=-1)

    def fit(self, X, Y):
        self.mu = X.mean(axis=0, keepdims=True).astype(np.float32)
        self.sd = (X.std(axis=0, keepdims=True) + 1e-5).astype(np.float32)
        Xn = (X - self.mu) / self.sd

        cov = (Xn.T @ Xn) / max(len(Xn), 1)
        eigvals, eigvecs = np.linalg.eigh(cov.astype(np.float64))
        idx = np.argsort(eigvals)[::-1][:min(self.factor_dim, X.shape[1])]
        self.W_enc = eigvecs[:, idx].astype(np.float32)
        self.z_scale = np.sqrt(np.maximum(eigvals[idx], 1e-6)).astype(np.float32)
        Z = (Xn @ self.W_enc) / self.z_scale[None, :]

        H = self._lift(Z)
        A = H.T @ H + self.ridge_lam * np.eye(H.shape[1], dtype=np.float32)
        self.W_core = np.linalg.solve(A, H.T @ Y).astype(np.float32)
        R = Y - H @ self.W_core

        rng = np.random.default_rng(self.seed)
        self.sub_proj = rng.standard_normal((self.M, self.bits, Z.shape[1])).astype(np.float32)
        self.sub_proj /= np.linalg.norm(self.sub_proj, axis=-1, keepdims=True) + 1e-8
        keys = self._hash(Z)

        sum_t = np.zeros((self.M, self.K, Y.shape[1]), dtype=np.float32)
        cnt = np.zeros((self.M, self.K), dtype=np.int32)
        for m in range(self.M):
            np.add.at(sum_t[m], keys[:, m], R)
            np.add.at(cnt[m], keys[:, m], 1)
        self.cnt = cnt
        tbl = sum_t / (cnt[..., None].astype(np.float32) + self.shrink)

        max_abs = np.max(np.abs(tbl), axis=-1, keepdims=True)
        scale = np.where(max_abs > 1e-7, max_abs / 7.0, 1.0).astype(np.float16)
        q_u = (np.clip(np.round(tbl / scale.astype(np.float32)), -7, 7).astype(np.int8) + 8).astype(np.uint8)
        self.packed = (q_u[..., 0::2] << 4) | (q_u[..., 1::2] & 0x0F)
        self.scale = scale

    def predict(self, X):
        Z = ((X - self.mu) / self.sd @ self.W_enc) / self.z_scale[None, :]
        Y_core = self._lift(Z) @ self.W_core
        keys = self._hash(Z)

        acc = np.zeros_like(Y_core)
        wt = np.zeros((len(X), 1), dtype=np.float32)
        for m in range(self.M):
            b = keys[:, m]
            p = self.packed[m, b]
            hi = ((p >> 4).astype(np.int8) - 8).astype(np.float32)
            lo = ((p & 0x0F).astype(np.int8) - 8).astype(np.float32)
            dec = np.empty((len(b), hi.shape[-1] * 2), dtype=np.float32)
            dec[..., 0::2], dec[..., 1::2] = hi, lo
            dec *= self.scale[m, b].astype(np.float32)
            w = np.log1p(self.cnt[m, b].astype(np.float32))[:, None]
            acc += dec * w
            wt += w
        return Y_core + self.mem_gain * (acc / np.maximum(wt, 1e-6))

    def to_dict(self, prefix):
        return {
            f"{prefix}_mu": self.mu,
            f"{prefix}_sd": self.sd,
            f"{prefix}_W_enc": self.W_enc,
            f"{prefix}_z_scale": self.z_scale,
            f"{prefix}_W_core": self.W_core,
            f"{prefix}_sub_proj": self.sub_proj,
            f"{prefix}_packed": self.packed,
            f"{prefix}_scale": self.scale,
            f"{prefix}_cnt": self.cnt,
            f"{prefix}_meta": np.array([self.M, self.bits, self.mem_gain], dtype=np.float32),
        }

    @classmethod
    def from_dict(cls, d, prefix):
        meta = d[f"{prefix}_meta"]
        obj = cls(M=int(meta[0]), bits=int(meta[1]), mem_gain=float(meta[2]))
        obj.mu = d[f"{prefix}_mu"]
        obj.sd = d[f"{prefix}_sd"]
        obj.W_enc = d[f"{prefix}_W_enc"]
        obj.z_scale = d[f"{prefix}_z_scale"]
        obj.W_core = d[f"{prefix}_W_core"]
        obj.sub_proj = d[f"{prefix}_sub_proj"]
        obj.packed = d[f"{prefix}_packed"]
        obj.scale = d[f"{prefix}_scale"]
        obj.cnt = d[f"{prefix}_cnt"]
        obj.factor_dim = obj.W_enc.shape[1]
        return obj


def build_scales(target_size, base_size=32):
    scales = [base_size]
    while scales[-1] < target_size:
        scales.append(min(scales[-1] * 2, target_size))
    return scales


def train_pipeline(imgs, tags_list, out_model, target_size=128, base_size=32, latent_dim=16, bits=8, flip=True):
    scales = build_scales(target_size, base_size=base_size)
    t0 = time.perf_counter()

    draft = PureNoiseLatentDraft(base_size=base_size, latent_dim=latent_dim)
    draft.fit(imgs, flip=flip)

    rm = RewardModel(draft)
    rm.fit(imgs, tags_list)

    payload = {
        "scales": np.array(scales, dtype=np.int32),
        **draft.to_dict(),
        **rm.to_dict(),
    }

    total_int4_bytes = 0
    for i in range(len(scales) - 1):
        s_lo, s_hi = scales[i], scales[i + 1]
        Xs, Ys = [], []
        st = 2 if s_hi <= 64 else 3
        for im in imgs:
            variants = (im, im[:, ::-1, :]) if flip else (im,)
            for var in variants:
                c_up = resize_rgb(resize_rgb(var, s_lo), s_hi)
                fine = resize_rgb(var, s_hi)
                X, Y, _ = extract_halo_rgb(c_up, fine, patch=4, halo=2, stride=st)
                Xs.append(X); Ys.append(Y)
        ref = NeuroSparseRGBRefiner(factor_dim=24, M=8, bits=bits, shrink=6.0, ridge_lam=25.0, mem_gain=0.72, seed=70 + i)
        ref.fit(np.concatenate(Xs), np.concatenate(Ys))
        total_int4_bytes += ref.packed.nbytes + ref.scale.nbytes + ref.cnt.nbytes
        payload.update(ref.to_dict(f"ref_{s_hi}"))
        print(f"  [Treino] Escala {s_lo}->{s_hi}: {sum(len(x) for x in Xs)} patches | baldes={ref.M * ref.K}")

    np.savez_compressed(out_model, **payload)
    dt = time.perf_counter() - t0
    file_mb = os.path.getsize(out_model) / (1024 ** 2)
    print(
        f"\nModelo salvo em: {out_model} ({file_mb:.3f} MB compactado)\n"
        f"Imagens: {len(imgs)} | Tags no RewardModel: {len(rm.tag_to_z)} | Escalas: {scales}\n"
        f"Memória INT4 bruta: {total_int4_bytes / (1024 ** 2):.3f} MB | Tempo treino CPU: {dt:.2f} s"
    )


def generate_images(model_path, out_dir, prompt="", count=4, temp=0.90, guidance=0.80, noise_scale=0.58, candidates=6, seed=42):
    os.makedirs(out_dir, exist_ok=True)
    data = np.load(model_path, allow_pickle=False)
    scales = [int(s) for s in data["scales"]]
    draft = PureNoiseLatentDraft.from_dict(data)
    rm = RewardModel.from_dict(data, draft)
    gm = GuideModel(draft, rm)
    refiners = {s_hi: NeuroSparseRGBRefiner.from_dict(data, f"ref_{s_hi}") for s_hi in scales[1:]}

    t0 = time.perf_counter()
    if prompt.strip():
        t_g = time.perf_counter()
        drafts, draft_scores, matched = gm.sample_guided(
            prompt, count=count, guidance=guidance, noise_scale=noise_scale, candidates=candidates, seed=seed
        )
        guide_ms = (time.perf_counter() - t_g) * 1000.0
        if matched:
            print(f"[GuideModel] Prompt: '{prompt}' | Tags reconhecidas: {matched} | Tempo guia: {guide_ms:.2f} ms")
        else:
            print(f"[GuideModel] Nenhuma tag conhecida em '{prompt}' — gerando do ruído puro.")
    else:
        drafts = draft.sample(count, temp=temp, seed=seed)
        matched = []

    final_scores = []
    for k in range(count):
        cur = drafts[k]
        for s_hi in scales[1:]:
            c_up = resize_rgb(cur, s_hi)
            X, _, coords = extract_halo_rgb(c_up, None, patch=4, halo=2, stride=2)
            cur = reconstruct_rgb(c_up, refiners[s_hi].predict(X), coords, patch=4)
        out_path = os.path.join(out_dir, f"hsm_gen_{k + 1:03d}.png")
        Image.fromarray((np.clip(cur, 0.0, 1.0) * 255.0).astype(np.uint8)).save(out_path)
        if matched:
            sc, _ = rm.score(cur, prompt)
            final_scores.append(sc)

    total_ms = (time.perf_counter() - t0) * 1000.0
    print(f"Geradas {count} imagens em: {out_dir} ({total_ms / count:.1f} ms/img | {1000.0 * count / total_ms:.2f} img/s)")
    if final_scores:
        print(f"[RewardModel] Notas finais (0–100): {final_scores} | Média: {np.mean(final_scores):.1f}")


def main():
    parser = argparse.ArgumentParser(description="HSM-Flow Neuro-Esparso + RewardModel + GuideModel (CPU)")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_tr = sub.add_parser("train", help="Treina com pasta de imagens")
    p_tr.add_argument("--data_dir", required=True)
    p_tr.add_argument("--tags_json", default=None, help="JSON opcional com lista ou dict de tags por imagem")
    p_tr.add_argument("--out_model", default="hsm_flow_int4.npz")
    p_tr.add_argument("--size", type=int, default=128)
    p_tr.add_argument("--base_size", type=int, default=32)
    p_tr.add_argument("--latent_dim", type=int, default=16)
    p_tr.add_argument("--bits", type=int, default=8)
    p_tr.add_argument("--max_images", type=int, default=0)
    p_tr.add_argument("--flip", action="store_true")

    p_gr = sub.add_parser("train-grid", help="Treina cortando uma imagem em grade (ex.: 4x5)")
    p_gr.add_argument("--grid_image", required=True)
    p_gr.add_argument("--rows", type=int, default=4)
    p_gr.add_argument("--cols", type=int, default=5)
    p_gr.add_argument("--tags_json", default=None, help="JSON opcional com lista de listas de tags por célula")
    p_gr.add_argument("--out_model", default="hsm_flow_grid_int4.npz")
    p_gr.add_argument("--size", type=int, default=128)
    p_gr.add_argument("--base_size", type=int, default=32)
    p_gr.add_argument("--latent_dim", type=int, default=14)
    p_gr.add_argument("--bits", type=int, default=8)
    p_gr.add_argument("--flip", action="store_true")

    p_gn = sub.add_parser("generate", help="Gera imagens novas (guiadas por prompt ou ruído puro)")
    p_gn.add_argument("--model", required=True)
    p_gn.add_argument("--prompt", default="", help="Pedido de contexto opcional para o GuideModel + RewardModel")
    p_gn.add_argument("--out_dir", default="./geradas")
    p_gn.add_argument("--count", type=int, default=4)
    p_gn.add_argument("--temp", type=float, default=0.90)
    p_gn.add_argument("--guidance", type=float, default=0.80)
    p_gn.add_argument("--noise_scale", type=float, default=0.58)
    p_gn.add_argument("--candidates", type=int, default=6)
    p_gn.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()
    if args.cmd == "train":
        imgs, tags = load_folder_images(args.data_dir, args.size, args.max_images, args.tags_json)
        train_pipeline(imgs, tags, args.out_model, args.size, args.base_size, args.latent_dim, args.bits, args.flip)
    elif args.cmd == "train-grid":
        imgs, tags = slice_grid_image(args.grid_image, args.rows, args.cols, args.size, tags_json=args.tags_json)
        train_pipeline(imgs, tags, args.out_model, args.size, args.base_size, args.latent_dim, args.bits, args.flip)
    elif args.cmd == "generate":
        generate_images(args.model, args.out_dir, args.prompt, args.count, args.temp, args.guidance, args.noise_scale, args.candidates, args.seed)


if __name__ == "__main__":
    main()