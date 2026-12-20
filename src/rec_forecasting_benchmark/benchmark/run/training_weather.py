"""Training-history weather from the forecast tier.

An arm with `training_weather: {source: forecast_tier, lead_day: k}` is fitted on the forecast it
would have been served, not on the INCA analysis: for lead day k, the weather of hour t comes from
the issue whose **local issue date** is `local_date(t) - (k - 2)` days. Lead day 2 is the issue of t's
own local day, lead day 3 the issue of the day before. The tier files hold 50 hourly rows per issue;
for the issue at 03:00 local on D0, the rows dated D0 are lead day 2, the rows dated D0 + 1 lead day 3.

Leakage is excluded in local calendar dates, never in a fixed number of hours: the origin's own issue
is 03:00 local on D0, and every issue that enters its training weather must have a local
issue date of D0 - 2 days or earlier. Across a DST change the gap is 47 h or 49 h instead of 48 h, so
a fixed hour gap would either reject valid history or admit a day that is too new.
"""

import numpy as np
import pandas as pd

SUPPORTED_LEAD_DAYS = (2, 3)
TRAINING_ISSUE_COLUMN = "training_issue_time"
MINIMUM_ISSUE_AGE_DAYS = 2
HOURLY = pd.Timedelta(hours=1)


class TrainingWeatherLeak(AssertionError):
    """A training-history issue is newer than the origin's own issue allows. Never retried, never an
    origin recorded failed: the cell stops, because every later origin would be suspect as well."""


def local_dates(times, timezone: str) -> pd.DatetimeIndex:
    """Local calendar dates (midnight, tz-naive) of UTC timestamps"""
    index = pd.DatetimeIndex(times)
    if index.tz is None:
        index = index.tz_localize("UTC")
    return index.tz_convert(timezone).tz_localize(None).normalize()


def forecast_training_weather(frames: dict[pd.Timestamp, pd.DataFrame], lead_day: int, timezone: str,
                              weather_columns: list[str]) -> pd.DataFrame:
    """The hourly series W_k of one community: UTC `time` index, the weather columns and the issue each
    hour was taken from. `frames` is the tier's `{issue_time: frame indexed by UTC time}`."""
    if lead_day not in SUPPORTED_LEAD_DAYS:
        raise ValueError(f"lead_day {lead_day!r} is not one of {SUPPORTED_LEAD_DAYS}")
    offset = pd.Timedelta(days=lead_day - 2)
    pieces = []
    for issue, frame in frames.items():
        issue = pd.Timestamp(issue)
        issue_date = local_dates([issue], timezone)[0]
        selected = frame.loc[local_dates(frame.index, timezone) - issue_date == offset, weather_columns]
        if selected.empty:
            continue
        selected = selected.assign(**{TRAINING_ISSUE_COLUMN: issue.tz_convert("UTC")})
        pieces.append(selected)
    if not pieces:
        raise ValueError(f"no issue of the tier holds a row of lead day {lead_day}")
    series = pd.concat(pieces).sort_index()
    series.index = pd.DatetimeIndex(series.index, name="time")
    duplicated = series.index[series.index.duplicated()]
    if len(duplicated):
        raise ValueError(f"lead day {lead_day}: {len(duplicated)} hours occur in more than one issue, "
                         f"first {duplicated[0]}")
    return series


def assert_causal(issue_times, origin_issue: pd.Timestamp, timezone: str,
                  minimum_age_days: int = MINIMUM_ISSUE_AGE_DAYS) -> None:
    """Every issue that entered the training weather has a local issue date at least `minimum_age_days`
    before the local date of the origin's own issue. NaT entries are ignored here; the
    caller refuses non-finite weather on its own."""
    issues = pd.DatetimeIndex(np.asarray(issue_times)).dropna()
    if len(issues) == 0:
        return
    newest = issues.max()
    newest_date = local_dates([newest], timezone)[0]
    origin_issue_date = local_dates([origin_issue], timezone)[0]
    if newest_date > origin_issue_date - pd.Timedelta(days=minimum_age_days):
        raise TrainingWeatherLeak(
            f"training weather uses the issue of {newest} (local date {newest_date.date()}), but the "
            f"origin's issue {origin_issue} (local date {origin_issue_date.date()}) allows local dates "
            f"up to {(origin_issue_date - pd.Timedelta(days=minimum_age_days)).date()}")
