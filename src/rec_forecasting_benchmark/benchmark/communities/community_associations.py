"""Rank associations between community properties and per-community benchmark results.

Associations over communities, months and sky class (Spearman).

Descriptive only: a Spearman coefficient over the communities says whether an ordering is visible, not why. The
per-community measures are read from the scored breakdowns (`breakdown/per_community_roster.csv`,
`breakdown/per_community_weather_cost.csv`), the properties from the community table; nothing is re-scored.
Holm adjustment runs over all coefficients of one call, so a property that only stands out unadjusted is visible as
such.
"""

import numpy as np
import pandas as pd
from scipy import stats

MEASURE_COLUMNS = ["community_id", "target", "measure", "value"]
ASSOCIATION_COLUMNS = ["target", "measure", "property", "n_communities", "spearman_rho", "p_value", "p_value_holm"]


def roster_measures(per_community_roster: pd.DataFrame, tier: str, lead_day: str, arms: list[str]) -> pd.DataFrame:
    """MAE ratio to the control per community, one measure `ratio:<arm>` per arm"""
    selected = per_community_roster[(per_community_roster.tier == tier)
                                    & (per_community_roster.lead_day.astype(str) == lead_day)
                                    & per_community_roster.arm.isin(arms)]
    missing = sorted(set(arms) - set(selected.arm))
    if missing:
        raise KeyError(f"arms {missing} have no rows for tier {tier}, lead day {lead_day}")
    return selected.assign(measure="ratio:" + selected.arm, value=selected.ratio)[MEASURE_COLUMNS]


def advantage_over_best_trained(per_community_roster: pd.DataFrame, tier: str, lead_day: str, foundation_arm: str,
                                trained_arms: list[str]) -> pd.DataFrame:
    """MAE of `foundation_arm` over the MAE of the trained arm with the lowest MAE in the same community and target"""
    selected = per_community_roster[(per_community_roster.tier == tier)
                                    & (per_community_roster.lead_day.astype(str) == lead_day)]
    foundation = selected[selected.arm == foundation_arm].set_index(["community_id", "target"]).mae
    trained = selected[selected.arm.isin(trained_arms)]
    counts = trained.groupby(["community_id", "target"]).arm.nunique()
    if (counts != len(trained_arms)).any():
        raise ValueError(f"not every community has all trained arms {trained_arms}")
    best_trained = trained.groupby(["community_id", "target"]).mae.min()
    ratio = (foundation / best_trained).dropna().rename("value").reset_index()
    if ratio.empty:
        raise KeyError(f"no community has both {foundation_arm} and the trained arms")
    return ratio.assign(measure=f"advantage:{foundation_arm}")[MEASURE_COLUMNS]


def weather_cost_measures(per_community_weather_cost: pd.DataFrame, lead_day: str, arms: list[str]) -> pd.DataFrame:
    """MAE with forecast weather over MAE with analysis weather per community, one measure per arm"""
    selected = per_community_weather_cost[(per_community_weather_cost.lead_day.astype(str) == lead_day)
                                          & per_community_weather_cost.arm.isin(arms)]
    missing = sorted(set(arms) - set(selected.arm))
    if missing:
        raise KeyError(f"arms {missing} have no weather-cost rows for lead day {lead_day}")
    return selected.assign(measure="weather_cost:" + selected.arm, value=selected.ratio)[MEASURE_COLUMNS]


def holm_adjust(p_values: np.ndarray) -> np.ndarray:
    """Holm step-down adjusted p-values, monotone in the order of the raw p-values, capped at 1"""
    p_values = np.asarray(p_values, dtype=float)
    order = np.argsort(p_values)
    count = len(p_values)
    adjusted_sorted = np.maximum.accumulate((count - np.arange(count)) * p_values[order])
    adjusted = np.empty(count)
    adjusted[order] = np.minimum(adjusted_sorted, 1.0)
    return adjusted


def rank_associations(measures: pd.DataFrame, properties: pd.DataFrame, property_columns: list[str]) -> pd.DataFrame:
    """Spearman coefficient of every (target, measure) against every property over the communities"""
    unknown = sorted(set(measures.community_id) - set(properties.community_id))
    if unknown:
        raise KeyError(f"communities {unknown} are not in the property table")
    merged = measures.merge(properties[["community_id", *property_columns]], on="community_id")
    rows = []
    for (target, measure), group in merged.groupby(["target", "measure"], sort=True):
        for property_name in property_columns:
            pairs = group[["value", property_name]].dropna()
            result = stats.spearmanr(pairs.value, pairs[property_name])
            rows.append(dict(target=target, measure=measure, property=property_name, n_communities=len(pairs),
                             spearman_rho=float(result.statistic), p_value=float(result.pvalue)))
    table = pd.DataFrame(rows)
    table["p_value_holm"] = holm_adjust(table.p_value.to_numpy())
    return table[ASSOCIATION_COLUMNS]
