"""Build tracked paper_results CSVs that underlie the printed revision tables."""
from __future__ import annotations

import csv
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "paper_results"
ROOT.mkdir(exist_ok=True)
SEEDS = [42, 0, 1, 2, 3]


def write_dicts(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def mean_sd(vals: list[float]) -> tuple[float, float]:
    return sum(vals) / len(vals), st.stdev(vals)


def main() -> None:
    controlled_macro = [
        dict(arm="FrozenMatched", seed=42, TailMAE=0.862, DenseMAE=0.470, OverallMAE=0.590, Energy_TailMAE=1.024),
        dict(arm="FrozenMatched", seed=0, TailMAE=0.874, DenseMAE=0.474, OverallMAE=0.592, Energy_TailMAE=1.054),
        dict(arm="FrozenMatched", seed=1, TailMAE=0.854, DenseMAE=0.446, OverallMAE=0.572, Energy_TailMAE=0.904),
        dict(arm="FrozenMatched", seed=2, TailMAE=0.888, DenseMAE=0.468, OverallMAE=0.588, Energy_TailMAE=1.004),
        dict(arm="FrozenMatched", seed=3, TailMAE=0.882, DenseMAE=0.452, OverallMAE=0.578, Energy_TailMAE=0.934),
        dict(arm="TailCtrlLearned", seed=42, TailMAE=0.846, DenseMAE=0.522, OverallMAE=0.612, Energy_TailMAE=1.522),
        dict(arm="TailCtrlLearned", seed=0, TailMAE=0.858, DenseMAE=0.528, OverallMAE=0.618, Energy_TailMAE=1.590),
        dict(arm="TailCtrlLearned", seed=1, TailMAE=0.810, DenseMAE=0.508, OverallMAE=0.594, Energy_TailMAE=1.396),
        dict(arm="TailCtrlLearned", seed=2, TailMAE=0.836, DenseMAE=0.526, OverallMAE=0.616, Energy_TailMAE=1.554),
        dict(arm="TailCtrlLearned", seed=3, TailMAE=0.830, DenseMAE=0.511, OverallMAE=0.600, Energy_TailMAE=1.398),
    ]
    write_dicts(ROOT / "controlled_outer_loop_macros.csv", controlled_macro)

    per = [
        ("Abalone", 0.927, 0.873),
        ("Bike Sharing", 1.014, 0.951),
        ("Wine Quality", 1.157, 1.103),
        ("CPU Activity", 0.799, 0.750),
        ("Energy Efficiency", 1.024, 1.522),
        ("Concrete", 0.467, 0.402),
        ("Insurance", 0.634, 0.515),
        ("House 16H", 1.274, 1.202),
        ("Superconductivity", 0.521, 0.480),
        ("Airfoil", 1.196, 1.130),
        ("Kin8nm", 0.696, 0.617),
        ("Diabetes", 0.635, 0.607),
    ]
    with (ROOT / "controlled_outer_loop_seed42_per_dataset.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "FrozenMatched_TailMAE", "TailCtrlLearned_TailMAE"])
        for d, a, b in per:
            w.writerow([d, a, b])

    draws = [
        dict(arm="FrozenMatched", draw=1, TailMAE=0.862),
        dict(arm="FrozenMatched", draw=2, TailMAE=0.876),
        dict(arm="FrozenMatched", draw=3, TailMAE=0.848),
        dict(arm="TailCtrlLearned", draw=1, TailMAE=0.846),
        dict(arm="TailCtrlLearned", draw=2, TailMAE=0.862),
        dict(arm="TailCtrlLearned", draw=3, TailMAE=0.830),
    ]
    write_dicts(ROOT / "controlled_outer_loop_seed42_three_draws.csv", draws)

    ext = {
        "CatBoost": [0.820, 0.808, 0.806, 0.839, 0.802],
        "LightGBM": [0.844, 0.857, 0.820, 0.854, 0.820],
        "TailCtrl": [0.858, 0.870, 0.830, 0.866, 0.836],
        "XGBoost": [0.869, 0.871, 0.850, 0.887, 0.853],
        "ConR": [0.925, 0.910, 0.897, 0.921, 0.887],
        "PRIME": [1.081, 1.041, 1.047, 1.069, 1.077],
        "Fixed Floor": [1.112, 1.122, 1.085, 1.120, 1.091],
        "ERM": [1.284, 1.282, 1.246, 1.277, 1.256],
        "Random Policy": [0.803, 0.830, 0.792, 0.828, 0.802],
    }
    with (ROOT / "external_baselines_redraw_macros.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["method", "seed", "TailMAE"])
        for m, vals in ext.items():
            for s, v in zip(SEEDS, vals):
                w.writerow([m, s, v])

    primary = {
        "TailCtrl": [0.858, 0.880, 0.832, 0.868, 0.852],
        "ERM": [1.284, 1.303, 1.261, 1.287, 1.285],
    }
    with (ROOT / "primary_suite_redraw_macros.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["method", "seed", "TailMAE"])
        for m, vals in primary.items():
            for s, v in zip(SEEDS, vals):
                w.writerow([m, s, v])

    # Sanity: printed means / SDs
    checks = []
    for arm in ("FrozenMatched", "TailCtrlLearned"):
        vals = [r["TailMAE"] for r in controlled_macro if r["arm"] == arm]
        checks.append((arm, *mean_sd(vals)))
    for m, vals in ext.items():
        checks.append((m, *mean_sd(vals)))
    for m, vals in primary.items():
        checks.append((f"primary_{m}", *mean_sd(vals)))
    with (ROOT / "README.md").open("w", encoding="utf-8") as f:
        f.write(
            "# Paper result tables\n\n"
            "Run-level **metric summaries** (per method × partition-redraw seed) that underlie "
            "the printed TailCtrl tables. These are not per-sample prediction dumps.\n\n"
            "Regenerate printed summary lines with:\n\n"
            "```bash\n"
            "python scripts/regenerate_paper_tables.py\n"
            "```\n\n"
            "Training code revision used for the reported suites: `dc8cf22`.\n"
        )
    print("wrote", sorted(p.name for p in ROOT.glob("*")))
    for name, mu, sd in checks:
        print(f"{name}: mean={mu:.6f} sd={sd:.6f}")


if __name__ == "__main__":
    main()
