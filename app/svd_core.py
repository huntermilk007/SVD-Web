"""Truncated-SVD implementation adapted from NguyenDuong-data/SVD/svd_compress.py.
Source: https://github.com/NguyenDuong-data/SVD
Keeps per-channel numpy.linalg.svd, rank-k reconstruction, and original metric definitions.
"""
from __future__ import annotations

import numpy as np


def compute_svd(image: np.ndarray):
    """Compute economy SVD once per channel; image is float64 grayscale or RGB."""
    channels = [image] if image.ndim == 2 else [image[:, :, c] for c in range(3)]
    return [np.linalg.svd(ch, full_matrices=False) for ch in channels]


def reconstruct(image: np.ndarray, decompositions: list, k: int):
    """Original repository reconstruction formula (U[:, :k] * S[:k]) @ Vt[:k, :]."""
    max_k = min(image.shape[:2])
    if not 1 <= k <= max_k:
        raise ValueError(f"k must be between 1 and {max_k}")
    rec_channels = []
    energies = []
    for U, S, Vt in decompositions:
        rec = (U[:, :k] * S[:k]) @ Vt[:k, :]
        rec_channels.append(np.clip(rec, 0, 255))
        denom = np.sum(S ** 2)
        energies.append(float(np.sum(S[:k] ** 2) / denom * 100) if denom > 0 else 100.0)
    reconstructed = rec_channels[0] if image.ndim == 2 else np.stack(rec_channels, axis=-1)
    m, n = image.shape[:2]
    c = 1 if image.ndim == 2 else 3
    orig_params = m * n * c
    comp_params = k * (m + n + 1) * c
    mse = float(np.mean((image - reconstructed) ** 2))
    psnr = float('inf') if mse == 0 else float(10 * np.log10(255 ** 2 / mse))
    orig_norm = np.linalg.norm(image)
    relative_error = float(np.linalg.norm(image - reconstructed) / orig_norm * 100) if orig_norm else 0.0
    metrics = {
        "k": k,
        "width": n,
        "height": m,
        "channels": c,
        "original_parameters": orig_params,
        "compressed_parameters": comp_params,
        "compression_ratio": float(orig_params / comp_params),
        "space_saving_pct": float((1 - comp_params / orig_params) * 100),
        "energy_pct": float(np.mean(energies)),
        "mse": mse,
        "psnr_db": psnr if np.isfinite(psnr) else None,
        "relative_frobenius_error_pct": relative_error,
    }
    return np.rint(reconstructed).astype(np.uint8), metrics


def get_singular_values(decompositions: list):
    return [d[1].tolist() for d in decompositions]
