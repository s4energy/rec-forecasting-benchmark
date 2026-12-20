"""The hour-of-day and sky-class split of the 24-71 h error on synthetic predictions."""

import math

import numpy as np
import pandas as pd
import pytest

from rec_forecasting_benchmark.benchmark.scoring import error_strata

LOCAL_TIMEZONE = "Europe/Vienna"


def prediction_rows(arm_scale: dict[str, float], community_ids=(1, 2, 3), days: int = 9) -> pd.DataFrame:
    """Prepared rows of one origin per day; each arm's error is its scale times a fixed positive error"""
    rows = []
    for community_id in community_ids:
        for day in range(days):
            origin = pd.Timestamp("2025-06-01", tz=LOCAL_TIMEZONE) + pd.Timedelta(days=day)
            time = pd.date_range(origin, periods=72, freq="h").tz_convert("UTC")
            truth = np.full(72, 10.0)
            for arm, scale in arm_scale.items():
                rows.append(pd.DataFrame(dict(
                    community_id=community_id, target="consumption", arm=arm, tier="analysis", time=time,
                    lead_hour=np.arange(72), lead_day=np.arange(72) // 24 + 1, truth=truth,
                    prediction=truth + scale * (1.0 + community_id))))
    return pd.concat(rows, ignore_index=True)


def test_lead_hours_24_to_71_only():
    rows = error_strata.lead_days_two_and_three(prediction_rows({"a": 1.0}, community_ids=(1,), days=1))
    assert rows.lead_hour.min() == 24 and rows.lead_hour.max() == 71


def test_daily_clear_sky_index_is_the_ratio_of_sums_and_drops_incomplete_days():
    time = pd.date_range("2025-06-01", periods=72, freq="h", tz=LOCAL_TIMEZONE).tz_convert("UTC")
    clear_sky = pd.Series(np.clip(np.sin(np.arange(72) % 24 / 24 * 2 * np.pi - np.pi / 2), 0, None) * 800,
                          index=time)
    irradiance = clear_sky * np.repeat([1.0, 0.5, 0.2], 24)
    irradiance.iloc[60] = np.nan
    index = error_strata.daily_clear_sky_index(irradiance, clear_sky, LOCAL_TIMEZONE)
    assert list(index.index.astype(str)) == ["2025-06-01", "2025-06-02"]
    assert index.to_numpy() == pytest.approx([1.0, 0.5])


def test_sky_classes_are_terciles_per_community():
    daily = pd.DataFrame(dict(community_id=[1] * 6 + [2] * 6, local_date=list(range(6)) * 2,
                              clear_sky_index=[0.1, 0.2, 0.5, 0.6, 0.9, 1.0, 0.0, 0.05, 0.1, 0.15, 0.2, 0.25]))
    classes = error_strata.sky_classes(daily)
    expected = ["overcast", "overcast", "mixed", "mixed", "clear", "clear"]
    assert classes[error_strata.SKY_STRATUM].tolist() == expected * 2


def test_constant_error_ratio_is_recovered_in_every_hour_stratum():
    rows = error_strata.lead_days_two_and_three(prediction_rows({"arm": 0.5, "reference": 1.0}))
    rows = rows.assign(local_hour=error_strata.local_hour(rows.time))
    errors = error_strata.stratum_errors(rows, error_strata.HOUR_STRATUM)
    assert errors.groupby(["arm", "community_id"]).error_share.sum().to_numpy() == pytest.approx(1.0)
    table = error_strata.stratum_contrasts(errors, {1: "a", 2: "b", 3: "c"}, [("arm", "reference")])
    assert len(table) == 24
    assert table.ratio.to_numpy() == pytest.approx(0.5)
    assert (table.n_same_sign == 3).all()
    assert table.reference_error_share.to_numpy() == pytest.approx(1 / 24)


def test_stratum_with_zero_reference_error_drops_the_community_and_says_so():
    rows = error_strata.lead_days_two_and_three(prediction_rows({"arm": 0.5, "reference": 1.0}))
    rows = rows.assign(local_hour=error_strata.local_hour(rows.time))
    night = (rows.local_hour == 2) & (rows.community_id == 1)
    rows.loc[night, "prediction"] = rows.loc[night, "truth"]
    errors = error_strata.stratum_errors(rows, error_strata.HOUR_STRATUM)
    table = error_strata.stratum_contrasts(errors, {1: "a", 2: "b", 3: "c"}, [("arm", "reference")])
    night_row = table[table.stratum == 2].iloc[0]
    assert night_row.n_communities == 2 and night_row.n_without_positive_mae == 1
    assert math.isclose(night_row.ratio, 0.5)


def test_hourly_normalised_mae_divides_each_hour_by_the_all_hours_level():
    rows = []
    for community_id, level in ((1, 100.0), (2, 1000.0)):
        for arm in ("timestral_209m", "seasonal_naive_168"):
            rows.append(dict(community_id=community_id, target="generation", arm=arm, tier="aifs", stratum="24-71",
                             stratum_kind="all_hours", mean_truth=level, mae=level / 4))
            for hour, mae_share in ((0, 0.0), (12, 0.5)):
                rows.append(dict(community_id=community_id, target="generation", arm=arm, tier="aifs",
                                 stratum=str(hour), stratum_kind="local_hour", mean_truth=999.0, mae=level * mae_share))
    summary = error_strata.hourly_normalised_mae(pd.DataFrame(rows), "aifs", ["timestral_209m"])
    assert set(summary.arm) == {"timestral_209m"}
    noon = summary[summary.hour == 12].iloc[0]
    assert noon["median"] == pytest.approx(50.0) and noon.n_communities == 2
    assert summary[summary.hour == 0].iloc[0]["median"] == 0.0
