"""Seasonal and hourly balance of consumption and feed-in per community.

Reads the hourly community targets (`data_loading.load_community_hourly`: four quarter hours or null) and describes,
per meteorological season (DJF, MAM, JJA, SON) and Europe/Vienna hour of day, which of the two parts is larger and
which one varies more. Net balance = generation - consumption, so a positive value is a surplus of the community.
Only hours where both parts exist enter. Descriptive only: no forecast is read, nothing is scored.
"""

import pandas as pd

LOCAL_TIMEZONE = "Europe/Vienna"
SEASON_BY_MONTH = {12: "DJF", 1: "DJF", 2: "DJF", 3: "MAM", 4: "MAM", 5: "MAM",
                   6: "JJA", 7: "JJA", 8: "JJA", 9: "SON", 10: "SON", 11: "SON"}
SEASON_ORDER = ("DJF", "MAM", "JJA", "SON")
PROFILE_COLUMNS = ["season", "local_hour", "n_hours", "mean_consumption_kwh", "mean_generation_kwh", "mean_net_kwh",
                   "share_hours_with_surplus", "std_consumption_kwh", "std_generation_kwh"]
SUMMARY_COLUMNS = ["season", "n_hours", "n_days", "consumption_kwh_per_day", "generation_kwh_per_day",
                   "generation_to_consumption_energy_ratio", "share_hours_with_surplus",
                   "n_profile_hours_with_surplus", "first_profile_hour_with_surplus",
                   "last_profile_hour_with_surplus", "peak_surplus_local_hour", "peak_mean_net_kwh",
                   "std_generation_to_std_consumption"]


def restrict_to_local_window(hourly: pd.DataFrame, start_local: str, end_local: str) -> pd.DataFrame:
    """Rows whose UTC stamp falls in [start_local 00:00, end_local + 1 day 00:00) Europe/Vienna, with local time"""
    local_time = pd.to_datetime(hourly["time"], utc=True).dt.tz_convert(LOCAL_TIMEZONE)
    start = pd.Timestamp(start_local, tz=LOCAL_TIMEZONE)
    end = pd.Timestamp(end_local, tz=LOCAL_TIMEZONE) + pd.Timedelta(days=1)
    restricted = hourly.assign(local_time=local_time)
    return restricted[(restricted.local_time >= start) & (restricted.local_time < end)].reset_index(drop=True)


def label_hours(hourly: pd.DataFrame) -> pd.DataFrame:
    """Keep hours where both parts exist; add season, local hour, local date and net = generation - consumption"""
    if "local_time" not in hourly:
        hourly = hourly.assign(local_time=pd.to_datetime(hourly["time"], utc=True).dt.tz_convert(LOCAL_TIMEZONE))
    both = hourly.dropna(subset=["consumption", "generation"]).copy()
    both["season"] = both.local_time.dt.month.map(SEASON_BY_MONTH)
    both["local_hour"] = both.local_time.dt.hour
    both["local_date"] = both.local_time.dt.date
    both["net"] = both.generation - both.consumption
    return both


def balance_profile(labelled: pd.DataFrame) -> pd.DataFrame:
    """One row per (season, local hour): means, surplus share and standard deviation of both parts"""
    grouped = labelled.groupby(["season", "local_hour"])
    profile = pd.DataFrame({
        "n_hours": grouped.size(),
        "mean_consumption_kwh": grouped.consumption.mean(),
        "mean_generation_kwh": grouped.generation.mean(),
        "mean_net_kwh": grouped.net.mean(),
        "share_hours_with_surplus": grouped.net.apply(lambda net: float((net > 0).mean())),
        "std_consumption_kwh": grouped.consumption.std(ddof=1),
        "std_generation_kwh": grouped.generation.std(ddof=1),
    }).reset_index()
    profile["season"] = pd.Categorical(profile.season, categories=SEASON_ORDER, ordered=True)
    return profile.sort_values(["season", "local_hour"]).reset_index(drop=True)[PROFILE_COLUMNS]


def balance_summary(labelled: pd.DataFrame, profile: pd.DataFrame) -> pd.DataFrame:
    """One row per season: energy per day of both parts, surplus hours of the mean profile, and which part varies more
    (mean over profile hours of std generation / mean over profile hours of std consumption)"""
    rows = []
    for season in SEASON_ORDER:
        hours = labelled[labelled.season == season]
        season_profile = profile[profile.season == season]
        if hours.empty:
            continue
        n_days = hours.local_date.nunique()
        surplus_hours = season_profile[season_profile.mean_net_kwh > 0].local_hour
        peak = season_profile.loc[season_profile.mean_net_kwh.idxmax()]
        consumption_total = hours.consumption.sum()
        consumption_spread = season_profile.std_consumption_kwh.mean()
        rows.append(dict(
            season=season, n_hours=len(hours), n_days=n_days,
            consumption_kwh_per_day=consumption_total / n_days,
            generation_kwh_per_day=hours.generation.sum() / n_days,
            generation_to_consumption_energy_ratio=(hours.generation.sum() / consumption_total
                                                    if consumption_total > 0 else float("nan")),
            share_hours_with_surplus=float((hours.net > 0).mean()),
            n_profile_hours_with_surplus=int(len(surplus_hours)),
            first_profile_hour_with_surplus=int(surplus_hours.min()) if len(surplus_hours) else pd.NA,
            last_profile_hour_with_surplus=int(surplus_hours.max()) if len(surplus_hours) else pd.NA,
            peak_surplus_local_hour=int(peak.local_hour), peak_mean_net_kwh=float(peak.mean_net_kwh),
            std_generation_to_std_consumption=(season_profile.std_generation_kwh.mean() / consumption_spread
                                               if consumption_spread > 0 else float("nan")),
        ))
    return pd.DataFrame(rows, columns=SUMMARY_COLUMNS)


def cross_community_summary(summaries: pd.DataFrame) -> pd.DataFrame:
    """Per season over communities: how many have any surplus hour in the mean profile, median energy ratio, median
    surplus-hour count, how many have generation varying more than consumption, and the median variability ratio"""
    grouped = summaries.groupby("season", observed=True)
    table = pd.DataFrame({
        "n_communities": grouped.community_id.nunique(),
        "n_with_profile_surplus_hour": grouped.n_profile_hours_with_surplus.apply(lambda counts: int((counts > 0).sum())),
        "median_profile_hours_with_surplus": grouped.n_profile_hours_with_surplus.median(),
        "median_generation_to_consumption_energy_ratio": grouped.generation_to_consumption_energy_ratio.median(),
        "n_generation_varies_more": grouped.std_generation_to_std_consumption.apply(
            lambda ratios: int((ratios > 1).sum())),
        "median_std_generation_to_std_consumption": grouped.std_generation_to_std_consumption.median(),
    }).reset_index()
    table["season"] = pd.Categorical(table.season, categories=SEASON_ORDER, ordered=True)
    return table.sort_values("season").reset_index(drop=True)
