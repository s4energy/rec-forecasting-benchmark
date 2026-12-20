"""Per community, does a foundation model beat the best trained model?

Reads the per-community MAE ratios against the control (`<scores_dir>/<target>/<sample>/breakdown/
per_community_roster.csv` of `evaluate_benchmark.py`, one lead window, both tiers). The reference arms are left out;
every other arm that is not a foundation model counts as trained. Per community the best trained model is the trained
arm with the lowest ratio. Writes into --output_dir:

- `fm_vs_best_trained_per_community.csv`: per target, tier and community the ratio of every foundation model, the
  best and worst foundation model, the best trained model and its arm, and `margin` = best foundation model / best
  trained model (below 1: a foundation model is better);
- `fm_vs_best_trained_summary.csv`: per target and tier the number of communities where the best foundation model
  beats the best trained model, where every foundation model beats it, where each single foundation model beats it,
  and the community with the largest margin.

    PYTHONPATH=src python src/scripts/evaluation/count_fm_vs_best_trained_per_community.py \
        --scores_dir <scores_dir> --output_dir <dir>
"""

import argparse
import pathlib
import sys

import pandas as pd

TARGETS = ("consumption", "generation")
FOUNDATION_MODELS = ("chronos2", "tirex2", "timestral_209m")
REFERENCE_ARMS = ("seasonal_naive_168", "climatology_7d")


def compare_per_community(table: pd.DataFrame, foundation_models=FOUNDATION_MODELS,
                          reference_arms=REFERENCE_ARMS) -> pd.DataFrame:
    """One row per (target, tier, community_id) of a per-community roster restricted to one lead window. The trained
    arms are taken per target, since the two targets have different rosters (SARIMAX runs for consumption only)."""
    rows = []
    for (target, tier), part in table.groupby(["target", "tier"]):
        trained_arms = sorted(set(part.arm) - set(foundation_models) - set(reference_arms))
        missing = [arm for arm in foundation_models if arm not in set(part.arm)]
        if missing or not trained_arms:
            raise ValueError(f"{target} {tier}: foundation models missing {missing} or no trained arm in the table")
        wide = part.pivot(index="community_id", columns="arm", values="ratio")
        if wide[trained_arms + list(foundation_models)].isna().any().any():
            raise ValueError(f"{target} {tier}: a community lacks the ratio of an arm")
        frame = wide[list(foundation_models)].copy()
        frame["best_fm"] = wide[list(foundation_models)].min(axis=1)
        frame["worst_fm"] = wide[list(foundation_models)].max(axis=1)
        frame["best_trained"] = wide[trained_arms].min(axis=1)
        frame["best_trained_arm"] = wide[trained_arms].idxmin(axis=1)
        frame["margin"] = frame.best_fm / frame.best_trained
        frame.insert(0, "tier", tier)
        frame.insert(0, "target", target)
        rows.append(frame.reset_index())
    return pd.concat(rows, ignore_index=True)


def summarise(per_community: pd.DataFrame, foundation_models=FOUNDATION_MODELS) -> pd.DataFrame:
    """Counts per (target, tier) out of `n_communities`, and the community with the largest margin, where the best
    foundation model comes closest to the best trained model or falls furthest behind it"""
    rows = []
    for (target, tier), part in per_community.groupby(["target", "tier"]):
        closest = part.loc[part.margin.idxmax()]
        row = dict(target=target, tier=tier, n_communities=len(part),
                   best_fm_beats_best_trained=int((part.best_fm < part.best_trained).sum()),
                   every_fm_beats_best_trained=int((part.worst_fm < part.best_trained).sum()))
        row.update({f"{model}_beats_best_trained": int((part[model] < part.best_trained).sum())
                    for model in foundation_models})
        row.update(largest_margin_community_id=int(closest.community_id), largest_margin=float(closest.margin),
                   largest_margin_best_trained_arm=closest.best_trained_arm,
                   best_trained_arm_counts=str(part.best_trained_arm.value_counts().to_dict()))
        rows.append(row)
    return pd.DataFrame(rows)


def main(argv=None) -> int:
    """Reads both targets' per-community rosters and writes the per-community and summary tables."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--scores_dir", required=True, help="evaluator output with <target>/<sample>/ below")
    parser.add_argument("--sample", default="common_origins",
                        help="sample subdirectory below <scores_dir>/<target>/, the evaluate_benchmark.py output")
    parser.add_argument("--lead_window", default="24-72h", help="lead window of the ratios (lead hours 24-71)")
    parser.add_argument("--output_dir", required=True, help="directory of the output tables")
    arguments = parser.parse_args(argv)
    scores_dir, out_dir = pathlib.Path(arguments.scores_dir), pathlib.Path(arguments.output_dir)
    tables = [pd.read_csv(scores_dir / target / arguments.sample / "breakdown" / "per_community_roster.csv",
                          dtype={"lead_day": str}) for target in TARGETS]
    table = pd.concat(tables, ignore_index=True)
    per_community = compare_per_community(table[table.lead_day == arguments.lead_window])
    summary = summarise(per_community)
    out_dir.mkdir(parents=True, exist_ok=True)
    per_community.to_csv(out_dir / "fm_vs_best_trained_per_community.csv", index=False)
    summary.to_csv(out_dir / "fm_vs_best_trained_summary.csv", index=False)
    print(summary.drop(columns="best_trained_arm_counts").to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
