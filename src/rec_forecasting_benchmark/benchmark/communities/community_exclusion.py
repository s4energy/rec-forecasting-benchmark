"""Headline results without selected communities.

Re-aggregates the scored per-community breakdowns (`breakdown/per_community_roster.csv`,
`breakdown/per_community_weather_cost.csv`) over the remaining communities; nothing is re-scored. The aggregate is the
geometric mean of the per-community MAE ratios; with no community excluded it reproduces the scored
`roster_by_tier_and_lead.csv`. Point estimates only, descriptive.
"""

import numpy as np
import pandas as pd

GEOMEAN_COLUMNS = ["target", "arm", "n_communities", "geomean_ratio", "n_below_one"]
ADVANTAGE_COLUMNS = ["target", "foundation_arm", "n_communities", "n_lower_than_best_trained"]


def _without(table: pd.DataFrame, excluded_community_ids: list[int]) -> pd.DataFrame:
    return table[~table.community_id.isin(excluded_community_ids)]


def _geomean_by_arm(selected: pd.DataFrame) -> pd.DataFrame:
    grouped = selected.groupby(["target", "arm"]).ratio
    return pd.DataFrame({"n_communities": grouped.size(),
                         "geomean_ratio": grouped.apply(lambda ratios: float(np.exp(np.log(ratios).mean()))),
                         "n_below_one": grouped.apply(lambda ratios: int((ratios < 1).sum()))}
                        ).reset_index()[GEOMEAN_COLUMNS]


def roster_geomean_without(per_community_roster: pd.DataFrame, tier: str, lead_day: str,
                           excluded_community_ids: list[int]) -> pd.DataFrame:
    """Geometric mean over the remaining communities of the MAE ratio to the control, per target and arm"""
    selected = per_community_roster[(per_community_roster.tier == tier)
                                    & (per_community_roster.lead_day.astype(str) == lead_day)]
    if selected.empty:
        raise KeyError(f"no rows for tier {tier}, lead day {lead_day}")
    return _geomean_by_arm(_without(selected, excluded_community_ids))


def weather_cost_geomean_without(per_community_weather_cost: pd.DataFrame, lead_day: str,
                                 excluded_community_ids: list[int]) -> pd.DataFrame:
    """Geometric mean over the remaining communities of the forecast-over-analysis MAE ratio, per target and arm"""
    selected = per_community_weather_cost[per_community_weather_cost.lead_day.astype(str) == lead_day]
    if selected.empty:
        raise KeyError(f"no rows for lead day {lead_day}")
    return _geomean_by_arm(_without(selected, excluded_community_ids))


def foundation_lower_than_best_trained(per_community_roster: pd.DataFrame, tier: str, lead_day: str,
                                       foundation_arms: list[str], trained_arms: list[str],
                                       excluded_community_ids: list[int]) -> pd.DataFrame:
    """Per foundation model: in how many remaining communities its MAE is below the lowest MAE of the trained arms"""
    selected = _without(per_community_roster[(per_community_roster.tier == tier)
                                             & (per_community_roster.lead_day.astype(str) == lead_day)],
                        excluded_community_ids)
    missing = sorted(set(foundation_arms + trained_arms) - set(selected.arm))
    if missing:
        raise ValueError(f"arms {missing} have no rows for tier {tier}, lead day {lead_day}")
    trained = selected[selected.arm.isin(trained_arms)]
    best_trained = trained.groupby(["community_id", "target"]).mae.min().rename("best_mae")
    rows = []
    for (target, arm), group in selected[selected.arm.isin(foundation_arms)].groupby(["target", "arm"]):
        joined = group.join(best_trained, on=["community_id", "target"])
        rows.append({"target": target, "foundation_arm": arm, "n_communities": len(joined),
                     "n_lower_than_best_trained": int((joined.mae < joined.best_mae).sum())})
    return pd.DataFrame(rows, columns=ADVANTAGE_COLUMNS)
