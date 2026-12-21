"""Same-architecture LoRA weight merging: Linear Soup, TIES, and Polar Whitening (Iso-C).

Operates on LoRA factor matrices `(A_i, B_i)` where effective delta weight is
`DeltaW_i = scale_i * (B_i @ A_i)` with `B_i: (out, r)` and `A_i: (r, in)`.
Also provides Grassmann principal-angle subspace diagnostics matching TaskQA's
spectral forensics pipeline.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np


def compute_delta_weight(
    lora_a: np.ndarray,
    lora_b: np.ndarray,
    alpha: float,
    rank: int,
    use_rslora: bool = False,
) -> np.ndarray:
    scale = alpha / math.sqrt(rank) if use_rslora else alpha / float(rank)
    return (lora_b.astype(np.float64) @ lora_a.astype(np.float64)) * scale


def factorize_delta_to_lora(
    delta_w: np.ndarray,
    out_rank: int,
    out_alpha: float | None = None,
    use_rslora: bool = False,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Truncated SVD factorization of `delta_w` into `(lora_A, lora_B)` with exact scaling."""
    u, s, vt = np.linalg.svd(delta_w.astype(np.float64), full_matrices=False)
    r = min(out_rank, len(s))
    u_r = u[:, :r]
    s_r = s[:r]
    vt_r = vt[:r, :]

    alpha = float(out_alpha) if out_alpha is not None else float(r)
    scale = alpha / math.sqrt(r) if use_rslora else alpha / float(r)
    s_eff = s_r / max(scale, 1e-12)
    sqrt_s = np.sqrt(np.maximum(s_eff, 0.0))

    lora_b = u_r * sqrt_s[None, :]
    lora_a = sqrt_s[:, None] * vt_r

    total_energy = float(np.sum(s * s))
    kept_energy = float(np.sum(s_r * s_r))
    stats = {
        "out_rank": float(r),
        "retained_energy": round(kept_energy / total_energy, 6) if total_energy > 0 else 1.0,
        "top_sv": round(float(s_r[0]), 6) if r > 0 else 0.0,
        "min_sv": round(float(s_r[-1]), 6) if r > 0 else 0.0,
    }
    return lora_a.astype(np.float32), lora_b.astype(np.float32), stats


def factorize_lowrank_sum_to_lora(
    lora_as: Sequence[np.ndarray],
    lora_bs: Sequence[np.ndarray],
    alphas: Sequence[float],
    ranks: Sequence[int],
    use_rsloras: Sequence[bool],
    out_rank: int,
    out_alpha: float | None = None,
    out_use_rslora: bool = False,
    weights: Sequence[float] | None = None,
    iso_c: bool = False,
    norm_preserve: bool = False,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Exact QR-SVD factorization of a weighted sum of LoRA deltas without forming dense (out, in) matrices.

    Computes the exact SVD of `DeltaW = sum_i w_i * scale_i * (B_i @ A_i) = B_cat @ A_cat`
    in O((d_out + d_in) * R^2 + R^3) time where R = sum(r_i), which is >1000x faster than
    dense SVD on 32B-scale layers while being mathematically identical up to float64 precision.
    """
    n_adapters = len(lora_as)
    w = np.asarray(weights if weights is not None else [1.0] * n_adapters, dtype=np.float64)
    w = w / np.sum(w)

    b_blocks: list[np.ndarray] = []
    a_blocks: list[np.ndarray] = []
    for a_i, b_i, alpha_i, rank_i, rslora_i, wi in zip(lora_as, lora_bs, alphas, ranks, use_rsloras, w):
        scale_i = float(alpha_i) / math.sqrt(rank_i) if rslora_i else float(alpha_i) / float(rank_i)
        b_blocks.append(b_i.astype(np.float64) * (wi * scale_i))
        a_blocks.append(a_i.astype(np.float64))

    b_cat = np.concatenate(b_blocks, axis=1)  # (d_out, R)
    a_cat = np.concatenate(a_blocks, axis=0)  # (R, d_in)

    q_b, r_b = np.linalg.qr(b_cat, mode="reduced")  # q_b: (d_out, m), r_b: (m, R)
    q_a, r_a = np.linalg.qr(a_cat.T, mode="reduced")  # q_a: (d_in, n), r_a: (n, R)

    core = r_b @ r_a.T  # (m, n), tiny (e.g. 64 x 64)
    u_m, s, vt_m = np.linalg.svd(core, full_matrices=False)

    r = min(out_rank, len(s))
    u_r = q_b @ u_m[:, :r]
    vt_r = vt_m[:r, :] @ q_a.T
    s_r = s[:r].copy()

    diag: dict[str, float] = {}
    if iso_c:
        nz = s > 1e-9
        max_r = int(np.sum(nz))
        if r > 0 and max_r > 0:
            cond_before = float(s_r[0] / max(s_r[-1], 1e-12))
            target_sv = float(np.sqrt(np.mean(s_r * s_r))) if norm_preserve else float(np.mean(s_r))
            s_r = np.full(r, target_sv, dtype=np.float64)
            diag = {
                "effective_rank": float(r),
                "condition_before": round(cond_before, 4),
                "condition_after": 1.0,
                "target_sv": round(target_sv, 6),
            }
        else:
            diag = {"effective_rank": 0.0, "condition_before": 0.0, "condition_after": 1.0}

    alpha = float(out_alpha) if out_alpha is not None else float(r)
    scale_out = alpha / math.sqrt(r) if out_use_rslora else alpha / float(r)
    s_eff = s_r / max(scale_out, 1e-12)
    sqrt_s = np.sqrt(np.maximum(s_eff, 0.0))

    lora_b = u_r * sqrt_s[None, :]
    lora_a = sqrt_s[:, None] * vt_r

    if iso_c:
        retained_energy = 1.0
    else:
        total_energy = float(np.sum(s * s))
        kept_energy = float(np.sum(s_r * s_r))
        retained_energy = round(kept_energy / total_energy, 6) if total_energy > 0 else 1.0

    stats = {
        **diag,
        "out_rank": float(r),
        "retained_energy": retained_energy,
        "top_sv": round(float(s_r[0]), 6) if r > 0 else 0.0,
        "min_sv": round(float(s_r[-1]), 6) if r > 0 else 0.0,
    }
    return lora_a.astype(np.float32), lora_b.astype(np.float32), stats


def merge_deltas_linear(deltas: Sequence[np.ndarray], weights: Sequence[float] | None = None) -> np.ndarray:
    w = np.asarray(weights if weights is not None else [1.0] * len(deltas), dtype=np.float64)
    w = w / np.sum(w)
    out = np.zeros_like(deltas[0], dtype=np.float64)
    for d, wi in zip(deltas, w):
        out += wi * d.astype(np.float64)
    return out


def merge_deltas_ties(
    deltas: Sequence[np.ndarray],
    weights: Sequence[float] | None = None,
    density: float = 0.5,
) -> np.ndarray:
    """TIES merging: trim small magnitudes, elect consensus sign, disjoint weighted mean."""
    if not (0.0 < density <= 1.0):
        raise ValueError("density must be in (0, 1].")
    w = np.asarray(weights if weights is not None else [1.0] * len(deltas), dtype=np.float64)
    w = w / np.sum(w)

    trimmed: list[np.ndarray] = []
    for d in deltas:
        arr = d.astype(np.float64)
        if density < 1.0:
            thresh = np.quantile(np.abs(arr), 1.0 - density)
            arr = np.where(np.abs(arr) >= thresh, arr, 0.0)
        trimmed.append(arr)

    weighted_sum = sum(wi * arr for wi, arr in zip(w, trimmed))
    elected_sign = np.sign(weighted_sum)

    num = np.zeros_like(weighted_sum)
    den = np.zeros_like(weighted_sum)
    for wi, arr in zip(w, trimmed):
        agree = (np.sign(arr) == elected_sign) & (arr != 0.0)
        num += np.where(agree, wi * arr, 0.0)
        den += np.where(agree, wi, 0.0)

    return np.where(den > 0.0, num / np.maximum(den, 1e-12), 0.0)


def merge_deltas_iso_c(
    deltas: Sequence[np.ndarray],
    weights: Sequence[float] | None = None,
    out_rank: int | None = None,
    norm_preserve: bool = False,
) -> tuple[np.ndarray, dict[str, float]]:
    """Rank-Union Polar Whitening (Iso-C): equalizes singular values of the merged delta subspace."""
    merged = merge_deltas_linear(deltas, weights=weights)
    u, s, vt = np.linalg.svd(merged, full_matrices=False)
    nz = s > 1e-9
    max_r = int(np.sum(nz))
    r = min(out_rank or max_r, len(s))
    if r == 0:
        return merged, {"effective_rank": 0.0, "condition_before": 0.0, "condition_after": 1.0}

    s_r = s[:r]
    cond_before = float(s_r[0] / max(s_r[-1], 1e-12))
    if norm_preserve:
        target_sv = float(np.sqrt(np.mean(s_r * s_r)))
    else:
        target_sv = float(np.mean(s_r))

    s_iso = np.full(r, target_sv, dtype=np.float64)
    whitened = (u[:, :r] * s_iso[None, :]) @ vt[:r, :]
    diag = {
        "effective_rank": float(r),
        "condition_before": round(cond_before, 4),
        "condition_after": 1.0,
        "target_sv": round(target_sv, 6),
    }
    return whitened, diag


def grassmann_subspace_similarity(delta_a: np.ndarray, delta_b: np.ndarray, rank: int = 16) -> float:
    """Mean squared cosine of principal angles between left singular subspaces (in [0, 1])."""
    ua, _, _ = np.linalg.svd(delta_a.astype(np.float64), full_matrices=False)
    ub, _, _ = np.linalg.svd(delta_b.astype(np.float64), full_matrices=False)
    r = min(rank, ua.shape[1], ub.shape[1])
    if r == 0:
        return 0.0
    cosines = np.linalg.svd(ua[:, :r].T @ ub[:, :r], compute_uv=False)
    cosines = np.clip(cosines, 0.0, 1.0)
    return round(float(np.mean(cosines * cosines)), 6)


def merge_peft_adapters_on_disk(
    adapter_dirs: Sequence[Path],
    out_dir: Path,
    method: str = "iso_c",
    weights: Sequence[float] | None = None,
    out_rank: int | None = None,
    density: float = 0.5,
    norm_preserve: bool = False,
) -> dict[str, Any]:
    """Merge multiple same-architecture PEFT safetensors adapters into one PEFT adapter directory."""
    import torch
    from safetensors.torch import load_file, save_file

    if len(adapter_dirs) < 2:
        raise ValueError("At least two adapters are required for merging.")

    configs = [json.loads((Path(d) / "adapter_config.json").read_text(encoding="utf-8")) for d in adapter_dirs]
    state_dicts = [load_file(str(Path(d) / "adapter_model.safetensors")) for d in adapter_dirs]

    a_keys = sorted(k for k in state_dicts[0] if k.endswith(".lora_A.weight"))
    if not a_keys:
        raise ValueError("No `.lora_A.weight` keys found in adapter_model.safetensors.")

    base_cfg = dict(configs[0])
    in_r = int(base_cfg["r"])
    target_r = int(out_rank or (in_r * len(adapter_dirs) if method == "iso_c" else in_r))
    target_alpha = float(base_cfg.get("lora_alpha", target_r)) * (target_r / float(in_r))
    use_rslora = bool(base_cfg.get("use_rslora", False))

    merged_sd: dict[str, Any] = {}
    layer_diags: list[dict[str, float]] = []

    if method not in ("linear", "ties", "iso_c"):
        raise ValueError(f"Unknown merge method {method!r}. Expected 'linear', 'ties', or 'iso_c'.")

    alphas = [float(cfg.get("lora_alpha", cfg["r"])) for cfg in configs]
    ranks = [int(cfg["r"]) for cfg in configs]
    use_rsloras = [bool(cfg.get("use_rslora", False)) for cfg in configs]

    for idx, a_key in enumerate(a_keys, start=1):
        b_key = a_key.replace(".lora_A.weight", ".lora_B.weight")
        if method in ("linear", "iso_c"):
            lora_as = [sd[a_key].float().cpu().numpy() for sd in state_dicts]
            lora_bs = [sd[b_key].float().cpu().numpy() for sd in state_dicts]
            a_out, b_out, f_stats = factorize_lowrank_sum_to_lora(
                lora_as=lora_as,
                lora_bs=lora_bs,
                alphas=alphas,
                ranks=ranks,
                use_rsloras=use_rsloras,
                out_rank=target_r,
                out_alpha=target_alpha,
                out_use_rslora=use_rslora,
                weights=weights,
                iso_c=(method == "iso_c"),
                norm_preserve=norm_preserve,
            )
            layer_diags.append(f_stats)
        else:
            deltas = []
            for sd, alpha_i, rank_i, rslora_i in zip(state_dicts, alphas, ranks, use_rsloras):
                d_w = compute_delta_weight(
                    sd[a_key].float().cpu().numpy(),
                    sd[b_key].float().cpu().numpy(),
                    alpha=alpha_i,
                    rank=rank_i,
                    use_rslora=rslora_i,
                )
                deltas.append(d_w)
            m_delta = merge_deltas_ties(deltas, weights=weights, density=density)
            a_out, b_out, f_stats = factorize_delta_to_lora(
                m_delta, out_rank=target_r, out_alpha=target_alpha, use_rslora=use_rslora
            )
            layer_diags.append({"density": density, **f_stats})

        merged_sd[a_key] = torch.from_numpy(a_out)
        merged_sd[b_key] = torch.from_numpy(b_out)
        if idx % 100 == 0 or idx == len(a_keys):
            print(f"[merging] {method} merged {idx}/{len(a_keys)} layers", flush=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    out_cfg = dict(base_cfg)
    out_cfg["r"] = target_r
    out_cfg["lora_alpha"] = target_alpha
    (out_dir / "adapter_config.json").write_text(
        json.dumps(out_cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    save_file(merged_sd, str(out_dir / "adapter_model.safetensors"))

    report = {
        "method": method,
        "n_adapters": len(adapter_dirs),
        "sources": [str(d) for d in adapter_dirs],
        "weights": list(weights) if weights is not None else [1.0] * len(adapter_dirs),
        "out_rank": target_r,
        "out_alpha": target_alpha,
        "n_layers_merged": len(a_keys),
        "mean_retained_energy": round(
            float(np.mean([d["retained_energy"] for d in layer_diags])), 6
        ),
    }
    (out_dir / "merge_manifest.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return report
