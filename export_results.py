"""Export posterior summaries from a Bayesian run to CSVs and website JSON."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import arviz as az
import numpy as np
import torch

from vl_predictor.validation import GRADE_MAPPING

GRADE_LABELS = {v: k for k, v in GRADE_MAPPING.items()}

FONT_TO_V = {
    "4A": 0.0, "4B": 0.0, "4C": 0.0,
    "5A": 1.0, "5B": 1.0, "5C": 2.0,
    "6A": 3.0, "6A+": 3.5, "6B": 4.0, "6B+": 4.5, "6C": 5.0, "6C+": 5.5,
    "7A": 6.0, "7A+": 7.0, "7B": 8.0, "7B+": 8.5, "7C": 9.0, "7C+": 10.0,
    "8A": 11.0, "8A+": 12.0, "8B": 13.0, "8B+": 14.0, "8C": 15.0, "8C+": 16.0,
    "9A": 17.0,
}


def grade_label(n: float) -> str:
    idx = int(round(n))
    return GRADE_LABELS.get(idx, f"{n:.1f}")


def fit_inverse_linear(y_grade: np.ndarray, d_mean: np.ndarray, weights: np.ndarray) -> tuple[float, float]:
    """Fit structural line d = a * grade + b and return (a, b) so grade = (d - b) / a."""
    w = weights / weights.sum()
    X = np.column_stack([y_grade, np.ones_like(y_grade)])
    sw = np.sqrt(w)
    a, b = np.linalg.lstsq(X * sw[:, None], d_mean * sw, rcond=None)[0]
    return float(a), float(b)


def export_results(
    posterior_path: Path,
    dataset_path: Path,
    boulders_path: Path,
    predicted_csv: Path | None = None,
    residuals_csv: Path | None = None,
    json_out: Path | None = None,
) -> dict:
    data = torch.load(dataset_path, weights_only=True)
    idx_to_boulder = {v: k for k, v in data["boulder_to_idx"].items()}

    idata = az.from_netcdf(posterior_path)
    d_flat = idata.posterior["d"].stack(sample=("chain", "draw")).values
    pi_flat = idata.posterior["pi"].stack(sample=("chain", "draw")).values
    d_mean = d_flat.mean(axis=-1)
    d_std = d_flat.std(axis=-1)
    pi_mean = pi_flat.mean(axis=-1)
    pi_std = pi_flat.std(axis=-1)
    del d_flat, pi_flat, idata

    bid_meta = {}
    with open(boulders_path) as f:
        for line in f:
            b = json.loads(line)
            bid_meta[b["boulder_id"]] = b

    entries = []
    for i in range(len(d_mean)):
        bid = idx_to_boulder.get(i)
        if bid is None:
            continue
        meta = bid_meta.get(bid)
        if meta is None:
            continue
        grade = meta.get("grade_community", "")
        grade_num = GRADE_MAPPING.get(grade)
        if grade_num is None:
            continue
        entries.append({
            "bid": bid,
            "name": meta.get("boulder_name", f"boulder_{bid}"),
            "crag": meta.get("crag_name", "?"),
            "grade": grade,
            "grade_num": grade_num,
            "v_grade": FONT_TO_V.get(grade),
            "elo": float(d_mean[i]),
            "elo_std": float(d_std[i]),
            "pop": float(pi_mean[i]),
            "pop_std": float(pi_std[i]),
            "ascents": int(meta.get("ascent_count", 0)),
        })

    # Fit inverse linear calibration onto both numeric Font grade and V-scale
    gn_arr = np.array([e["grade_num"] for e in entries], dtype=float)
    elo_arr = np.array([e["elo"] for e in entries], dtype=float)
    asc_arr = np.clip(np.array([e["ascents"] for e in entries], dtype=float), 1.0, None)

    a_gn, b_gn = fit_inverse_linear(gn_arr, elo_arr, asc_arr)

    v_entries = [e for e in entries if e["v_grade"] is not None]
    a_v, b_v = fit_inverse_linear(
        np.array([e["v_grade"] for e in v_entries], dtype=float),
        np.array([e["elo"] for e in v_entries], dtype=float),
        np.clip(np.array([e["ascents"] for e in v_entries], dtype=float), 1.0, None),
    )

    # Per-grade medians for residuals
    by_grade = defaultdict(list)
    for e in entries:
        by_grade[e["grade_num"]].append(e["elo"])
    grade_median = {g: float(np.median(vals)) for g, vals in by_grade.items()}

    # Sort deterministically by (crag, name, bid)
    entries.sort(key=lambda e: (e["crag"].lower(), e["name"].lower(), e["bid"]))

    Z = 1.96
    if predicted_csv is not None:
        predicted_csv.parent.mkdir(parents=True, exist_ok=True)
        with open(predicted_csv, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                "name", "ascents", "grade", "popularity", "popularity_std",
                "elo", "elo_std", "inferred_grade",
                "inferred_grade_lower", "inferred_grade_upper",
                "inferred_grade_str", "delta",
            ])
            for e in entries:
                pred = (e["elo"] - b_gn) / a_gn
                pred_std = abs(e["elo_std"] / a_gn)
                lo = pred - Z * pred_std
                hi = pred + Z * pred_std
                delta = e["grade_num"] - pred
                writer.writerow([
                    e["name"], e["ascents"], e["grade"],
                    f"{e['pop']:.4f}", f"{e['pop_std']:.4f}",
                    f"{e['elo']:.4f}", f"{e['elo_std']:.4f}",
                    f"{pred:.3f}", f"{lo:.3f}", f"{hi:.3f}",
                    grade_label(pred), f"{delta:+.3f}",
                ])
        print(f"Wrote {len(entries):,} rows to {predicted_csv}")

    if residuals_csv is not None:
        residuals_csv.parent.mkdir(parents=True, exist_ok=True)
        with open(residuals_csv, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                "name", "crag", "grade", "grade_num", "elo", "elo_std",
                "popularity", "popularity_std", "ascent_count", "residual_median",
            ])
            for e in entries:
                res = e["elo"] - grade_median[e["grade_num"]]
                writer.writerow([
                    e["name"], e["crag"], e["grade"], e["grade_num"],
                    f"{e['elo']:.4f}", f"{e['elo_std']:.4f}",
                    f"{e['pop']:.4f}", f"{e['pop_std']:.4f}",
                    e["ascents"], f"{res:+.4f}",
                ])
        print(f"Wrote {len(entries):,} rows to {residuals_csv}")

    if json_out is not None:
        json_out.parent.mkdir(parents=True, exist_ok=True)
        payload = []
        for e in entries:
            elo = e["elo"]
            es = e["elo_std"]
            # Residual vs community V-grade (converted into latent d-space via a_v * V + b_v),
            # falling back to the Font linear expectation for sub-V0 grades (< 4A).
            if e["v_grade"] is not None:
                target_elo = a_v * e["v_grade"] + b_v
            else:
                target_elo = a_gn * e["grade_num"] + b_gn
            res = elo - target_elo
            z_score = res / es if es > 0 else 0.0
            payload.append({
                "n": e["name"],
                "c": e["crag"],
                "g": e["grade"],
                "gn": e["grade_num"],
                "e": round(elo, 3),
                "es": round(es, 3),
                "lo": round(elo - Z * es, 3),
                "hi": round(elo + Z * es, 3),
                "p": round(e["pop"], 2),
                "a": e["ascents"],
                "r": round(res, 3),
                "z": round(z_score, 2),
            })
        with open(json_out, "w") as f:
            json.dump(payload, f, separators=(", ", ": "))
        print(f"Wrote {len(payload):,} boulders to {json_out} ({json_out.stat().st_size / 1e6:.2f} MB)")

    # Print quick sanity checks: top 5 hardest by lower CI & top 5 sandbags by z
    by_lo = sorted(entries, key=lambda e: e["elo"] - Z * e["elo_std"], reverse=True)[:5]
    print("\nTop 5 hardest by lower 95% CI:")
    for e in by_lo:
        v_pred = (e["elo"] - b_v) / a_v
        v_lo = (e["elo"] - Z * e["elo_std"] - b_v) / a_v
        print(f"  {e['name']} ({e['crag']}, {e['grade']}, a={e['ascents']}): V{v_pred:.1f} (low V{v_lo:.1f})")

    print(f"\nFont calibration: grade = (d - ({b_gn:.4f})) / {a_gn:.4f}")
    print(f"V calibration:    V     = (d - ({b_v:.4f})) / {a_v:.4f}  => (d + {-b_v:.4f}) / {a_v:.4f}")
    return {
        "n_boulders": len(entries),
        "font_a": a_gn,
        "font_b": b_gn,
        "v_a": a_v,
        "v_b": b_v,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export Bayesian posterior to CSVs and website JSON")
    parser.add_argument("--posterior", required=True, type=Path)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--boulders", default=Path("data/boulders.jsonl"), type=Path)
    parser.add_argument("--predicted-csv", default=Path("boulders_predicted_bayesian.csv"), type=Path)
    parser.add_argument("--residuals-csv", default=Path("boulders_median_residuals.csv"), type=Path)
    parser.add_argument("--json-out", default=None, type=Path)
    args = parser.parse_args()

    export_results(
        posterior_path=args.posterior,
        dataset_path=args.dataset,
        boulders_path=args.boulders,
        predicted_csv=args.predicted_csv,
        residuals_csv=args.residuals_csv,
        json_out=args.json_out,
    )
