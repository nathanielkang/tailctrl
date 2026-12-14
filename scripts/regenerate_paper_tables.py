"""Regenerate printed summary lines from paper_results/*.csv."""
from __future__ import annotations

import argparse
import csv
import statistics as st
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "paper_results"


def mean_sd(vals: list[float]) -> tuple[float, float]:
    return sum(vals) / len(vals), st.stdev(vals)


def load_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def section_controlled() -> None:
    rows = load_rows(RESULTS / "controlled_outer_loop_macros.csv")
    by_arm: dict[str, list[float]] = defaultdict(list)
    for r in rows:
        by_arm[r["arm"]].append(float(r["TailMAE"]))
    print("=== Controlled outer-loop macros (TailMAE) ===")
    for arm, vals in by_arm.items():
        mu, sd = mean_sd(vals)
        seeds = ", ".join(f"{v:.3f}" for v in vals)
        print(f"{arm}: {seeds} | mean={mu:.3f} ± {sd:.3f}")

    draws = load_rows(RESULTS / "controlled_outer_loop_seed42_three_draws.csv")
    by_arm_d: dict[str, list[float]] = defaultdict(list)
    for r in draws:
        by_arm_d[r["arm"]].append(float(r["TailMAE"]))
    print("=== Controlled three draws on seed-42 split ===")
    for arm, vals in by_arm_d.items():
        mu, sd = mean_sd(vals)
        print(f"{arm}: {', '.join(f'{v:.3f}' for v in vals)} | mean={mu:.3f} ± {sd:.3f}")

    per = load_rows(RESULTS / "controlled_outer_loop_seed42_per_dataset.csv")
    wins = sum(1 for r in per if float(r["TailCtrlLearned_TailMAE"]) < float(r["FrozenMatched_TailMAE"]))
    print(f"=== Seed-42 per-dataset: learned lower on {wins}/{len(per)} ===")


def section_external() -> None:
    rows = load_rows(RESULTS / "external_baselines_redraw_macros.csv")
    by_m: dict[str, list[float]] = defaultdict(list)
    for r in rows:
        by_m[r["method"]].append(float(r["TailMAE"]))
    print("=== External / ablation redraw macros (TailMAE) ===")
    order = [
        "CatBoost",
        "LightGBM",
        "TailCtrl",
        "XGBoost",
        "ConR",
        "PRIME",
        "Fixed Floor",
        "ERM",
        "Random Policy",
    ]
    for m in order:
        vals = by_m[m]
        mu, sd = mean_sd(vals)
        print(f"{m}: {', '.join(f'{v:.3f}' for v in vals)} | mean={mu:.3f} ± {sd:.3f}")


def section_primary() -> None:
    rows = load_rows(RESULTS / "primary_suite_redraw_macros.csv")
    by_m: dict[str, list[float]] = defaultdict(list)
    for r in rows:
        by_m[r["method"]].append(float(r["TailMAE"]))
    print("=== Primary suite five-redraw macros ===")
    for m, vals in by_m.items():
        mu, sd = mean_sd(vals)
        print(f"{m}: {', '.join(f'{v:.3f}' for v in vals)} | mean={mu:.3f} ± {sd:.3f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    if not RESULTS.exists():
        raise SystemExit(f"missing {RESULTS}")
    section_controlled()
    print()
    section_external()
    print()
    section_primary()


if __name__ == "__main__":
    main()
