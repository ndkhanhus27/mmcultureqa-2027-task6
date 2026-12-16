"""Gate 2 Paired Bootstrap 95% CI comparator between Anchor and Candidate runs."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np


def _load_csv_by_id(run_dir: Path) -> dict[str, dict[str, Any]]:
    csv_path = run_dir / "per_sample_scores.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"Missing {csv_path}")
    out: dict[str, dict[str, Any]] = {}
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            out[str(row["id"]).strip()] = row
    return out


def paired_bootstrap_ci(
    anchor_vals: np.ndarray,
    cand_vals: np.ndarray,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, float]:
    if len(anchor_vals) != len(cand_vals) or len(anchor_vals) == 0:
        raise ValueError("Anchor and candidate arrays must be non-empty and equal length.")
    diff = cand_vals - anchor_vals
    obs_delta = float(np.mean(diff))
    rng = np.random.default_rng(seed)
    n = len(diff)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = diff[idx].mean(axis=1)
    ci_low, ci_high = np.percentile(boot_means, [2.5, 97.5])
    p_value = float(np.mean(boot_means <= 0.0))
    return {
        "anchor_mean": round(float(np.mean(anchor_vals)), 6),
        "candidate_mean": round(float(np.mean(cand_vals)), 6),
        "delta": round(obs_delta, 6),
        "ci_low": round(float(ci_low), 6),
        "ci_high": round(float(ci_high), 6),
        "p_value": round(p_value, 6),
    }


def compare_runs(
    anchor_dir: Path,
    candidate_dir: Path,
    n_boot: int = 2000,
    seed: int = 42,
    harm_threshold: float = 0.02,
    top_regressions: int = 15,
) -> dict[str, Any]:
    a_map = _load_csv_by_id(anchor_dir)
    c_map = _load_csv_by_id(candidate_dir)

    common_ids = sorted(set(a_map) & set(c_map))
    if not common_ids:
        raise ValueError("No overlapping IDs between anchor and candidate runs.")
    if len(common_ids) != len(a_map) or len(common_ids) != len(c_map):
        raise ValueError(
            f"ID mismatch: anchor={len(a_map)}, candidate={len(c_map)}, overlap={len(common_ids)}. "
            "Paired comparison requires identical ID sets."
        )

    a_f1 = np.array([float(a_map[i]["BERTScore-F1"]) for i in common_ids], dtype=np.float64)
    c_f1 = np.array([float(c_map[i]["BERTScore-F1"]) for i in common_ids], dtype=np.float64)
    a_p = np.array([float(a_map[i]["BERTScore-P"]) for i in common_ids], dtype=np.float64)
    c_p = np.array([float(c_map[i]["BERTScore-P"]) for i in common_ids], dtype=np.float64)
    a_r = np.array([float(a_map[i]["BERTScore-R"]) for i in common_ids], dtype=np.float64)
    c_r = np.array([float(c_map[i]["BERTScore-R"]) for i in common_ids], dtype=np.float64)

    f1_stats = paired_bootstrap_ci(a_f1, c_f1, n_boot=n_boot, seed=seed)
    p_stats = paired_bootstrap_ci(a_p, c_p, n_boot=n_boot, seed=seed)
    r_stats = paired_bootstrap_ci(a_r, c_r, n_boot=n_boot, seed=seed)

    deltas = c_f1 - a_f1
    n_gain = int(np.sum(deltas > 1e-6))
    n_loss = int(np.sum(deltas < -1e-6))
    n_tie = int(len(deltas) - n_gain - n_loss)
    n_harm = int(np.sum(deltas < -harm_threshold))
    harm_rate = round(n_harm / len(deltas), 6)

    cand_cov = float(np.mean([1.0 if str(c_map[i].get("prediction", "")).strip() else 0.0 for i in common_ids]))
    gate2_pass = bool(f1_stats["ci_low"] > 0.0 and cand_cov >= 1.0)

    # Per-country delta breakdown
    by_country: dict[str, list[float]] = {}
    for idx_i, rid in enumerate(common_ids):
        country = str(a_map[rid].get("country", "?"))
        by_country.setdefault(country, []).append(float(deltas[idx_i]))
    country_deltas = {c: round(float(np.mean(v)), 6) for c, v in sorted(by_country.items())}

    reg_order = np.argsort(deltas)[:top_regressions]
    regressions = [
        {
            "id": common_ids[int(k)],
            "delta_f1": round(float(deltas[int(k)]), 6),
            "anchor_f1": round(float(a_f1[int(k)]), 6),
            "candidate_f1": round(float(c_f1[int(k)]), 6),
            "question": a_map[common_ids[int(k)]].get("question", ""),
            "reference": a_map[common_ids[int(k)]].get("reference", ""),
            "anchor_pred": a_map[common_ids[int(k)]].get("prediction", ""),
            "candidate_pred": c_map[common_ids[int(k)]].get("prediction", ""),
        }
        for k in reg_order
        if deltas[int(k)] < 0
    ]

    return {
        "anchor_dir": str(anchor_dir),
        "candidate_dir": str(candidate_dir),
        "n_items": len(common_ids),
        "n_boot": n_boot,
        "seed": seed,
        "candidate_coverage": round(cand_cov, 6),
        "gate2_pass": gate2_pass,
        "BERTScore-F1": f1_stats,
        "BERTScore-P": p_stats,
        "BERTScore-R": r_stats,
        "n_gain": n_gain,
        "n_loss": n_loss,
        "n_tie": n_tie,
        "harm_threshold": harm_threshold,
        "n_harm": n_harm,
        "harm_rate": harm_rate,
        "delta_by_country": country_deltas,
        "top_regressions": regressions,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Gate 2 Paired Bootstrap 95% CI comparison")
    parser.add_argument("anchor", type=Path, help="Anchor run directory")
    parser.add_argument("candidate", type=Path, help="Candidate run directory")
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--harm-threshold", type=float, default=0.02)
    parser.add_argument("--out", type=Path, default=None, help="Optional JSON output path")
    args = parser.parse_args()

    res = compare_runs(
        args.anchor,
        args.candidate,
        n_boot=args.n_boot,
        seed=args.seed,
        harm_threshold=args.harm_threshold,
    )
    f1 = res["BERTScore-F1"]
    verdict = "PASS Gate 2" if res["gate2_pass"] else "FAIL Gate 2"
    print(f"=== Paired Comparison ({res['n_items']} matched IDs) -> {verdict} ===")
    print(
        f"BERTScore-F1: {f1['anchor_mean']:.6f} -> {f1['candidate_mean']:.6f} "
        f"(Delta {f1['delta']:+.6f}, 95% CI [{f1['ci_low']:+.6f}, {f1['ci_high']:+.6f}], p={f1['p_value']:.4f})"
    )
    print(
        f"BERTScore-P : Delta {res['BERTScore-P']['delta']:+.6f} | "
        f"BERTScore-R: Delta {res['BERTScore-R']['delta']:+.6f}"
    )
    print(
        f"Win/Loss/Tie: +{res['n_gain']} / -{res['n_loss']} / ={res['n_tie']} | "
        f"Harm (drop > {res['harm_threshold']}): {res['n_harm']} ({res['harm_rate']*100:.2f}%) | "
        f"Coverage: {res['candidate_coverage']:.4f}"
    )
    if res["top_regressions"]:
        print("\nTop Regressions:")
        for r in res["top_regressions"][:10]:
            print(
                f"  id={r['id']} delta={r['delta_f1']:+.4f} "
                f"({r['anchor_f1']:.4f} -> {r['candidate_f1']:.4f}) Q={r['question'][:70]}"
            )
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
