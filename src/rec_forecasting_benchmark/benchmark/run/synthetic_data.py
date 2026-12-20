"""Synthetic benchmark inputs in the layout of the real ones: community series, analysis weather, a forecast tier.

The public repository ships no measured energy data. This module writes files with the layout the
loaders read (`docs/data_schema.md`), so the pipeline, the tests and a smoke run can execute end to
end. Every parameter below is hand-chosen to look plausible for a small energy community in a
temperate climate; none is estimated from measured data, and the numbers carry no information
about any real community.

What the generator models, per community:

- **consumption**: members x a per-member load with a daily and a weekly profile (local time), a
  seasonal level, a heating and a small cooling term on the site temperature, day-level and
  quarter-hour noise, minus the part of the members' own PV output they use behind the meter;
- **generation**: feed-in surplus of the members' PV, a clear-sky curve x the site's clearness index
  x installed capacity, zero at night; optionally a small constant night component (run-of-river,
  biogas) for communities listed in `night_generation_codes`;
- **night-producing generation share**: the night component's part of the community's generation, the
  per-community input of the generation stratum (`docs/data_schema.md`, section Night-producing generation
  share); zero without one;
- **metering_points**: a step function that only grows (members joining), capacity grows with it;
- **missing quarter hours**: absent rows, one complete hour plus single quarter hours in distinct
  hours, so the hourly sum with `min_count=4` has null hours to handle.

Weather is shared by a regional driver plus a site perturbation. The analysis is hourly `temp`
(deg C) and `grad` (W/m^2), the state at t. The forecast tier is the analysis at the valid time plus
an error that is autocorrelated over lead time and grows with it; radiation errors act on the
clearness index, so forecast radiation is zero whenever the analysis clear-sky irradiance is.

The solar geometry uses a nominal mid-latitude and the standard meridian of the local time zone,
not the site coordinates: the coordinates written to `sites.csv` are placeholders.
"""

import dataclasses
import hashlib
import json
import pathlib

import numpy as np
import pandas as pd

GENERATOR_VERSION = "synthetic-v1"
LOCAL_TIMEZONE = "Europe/Vienna"
QUARTER_HOUR = pd.Timedelta(minutes=15)
QUARTER_HOURS_PER_HOUR = 4

TIME_COLUMN = "time"
CONSUMPTION_COLUMN = "consumption_kwh"
GENERATION_COLUMN = "generation_kwh"
METERING_POINTS_COLUMN = "metering_points"
NIGHT_COMPONENT_COLUMN = "night_component_kwh"
COMMUNITY_COLUMNS = [TIME_COLUMN, CONSUMPTION_COLUMN, GENERATION_COLUMN, METERING_POINTS_COLUMN]
NIGHT_PRODUCING_SHARE_COLUMNS = ["community_id", "night_producing_generation_share"]
SITE_COLUMNS = ["community_code", "latitude", "longitude"]
ANALYSIS_WEATHER_COLUMNS = [TIME_COLUMN, "grad", "temp", "lat", "lon"]
FORECAST_TIER_COLUMNS = [TIME_COLUMN, "issue_time", "run_time", "lead_hours", "temp", "grad"]

COMMUNITIES_DIRECTORY = "communities"
ANALYSIS_WEATHER_DIRECTORY = "inca"
FORECAST_TIER_DIRECTORY = "aifs_tier"
SITES_FILE = "sites.csv"
NIGHT_PRODUCING_SHARE_FILE = "night_producing_generation_share.csv"
MANIFEST_FILE = "synthetic_manifest.json"
COMMUNITY_FILE_PATTERN = "community_{code}.parquet"
ANALYSIS_WEATHER_FILE_PATTERN = "inca_{lat:.4f}_{lon:.4f}.parquet"
FORECAST_TIER_FILE_PATTERN = "{tier}_tier_{lat:.4f}_{lon:.4f}.parquet"

DEFAULT_START = "2024-01-01"
DEFAULT_END = "2026-01-31"
DEFAULT_SEED = 1
DEFAULT_N_COMMUNITIES = 3
DEFAULT_MISSING_QUARTER_HOURS = 8
DEFAULT_NIGHT_GENERATION_CODES = ("S03",)
DEFAULT_FORECAST_TIER = "aifs"

FORECAST_ISSUE_LOCAL_HOUR = 3
FORECAST_RUN_HOUR_UTC = 12
FORECAST_FIRST_LEAD_HOUR = 10
FORECAST_N_LEADS = 50

REFERENCE_SOLAR_LATITUDE_DEG = 50.0
STANDARD_MERIDIAN_OFFSET_HOURS = 1.0
MIN_CLEARNESS_INDEX = 0.03
PV_PERFORMANCE_RATIO = 0.82
PV_TEMPERATURE_COEFFICIENT_PER_KELVIN = 0.004
MAX_OWN_USE_SHARE_OF_LOAD = 0.6
ENERGY_DECIMALS = 3
SHARE_DECIMALS = 6


@dataclasses.dataclass(frozen=True)
class CommunityParameters:
    code: str
    latitude: float
    longitude: float
    initial_metering_points: int
    joining_times: tuple
    joining_counts: tuple
    load_kwh_per_member_quarter_hour: float
    heating_sensitivity_per_kelvin: float
    generator_share: float
    kwp_per_generator: float
    own_use_share: float
    night_generation_kwh_per_quarter_hour: float


@dataclasses.dataclass
class SyntheticDataset:
    sites: pd.DataFrame
    communities: dict
    analysis_weather: dict
    forecast_tier: dict
    dropped_quarter_hours: dict
    parameters: dict
    arguments: dict
    night_producing_shares: pd.DataFrame


def community_codes(n_communities: int) -> list[str]:
    """Community codes `S01`, `S02`, ... for `n_communities` communities."""
    return [f"S{position + 1:02d}" for position in range(n_communities)]


def placeholder_coordinate(position: int) -> tuple[float, float]:
    """Obviously fictitious coordinates on the equator, one degree of longitude apart"""
    return 0.0, float(position)


def local_day_span(start: str, end: str, frequency: str, timezone: str = LOCAL_TIMEZONE) -> pd.DatetimeIndex:
    """UTC timestamps from local midnight of `start` to the last interval of the local day `end`"""
    first = pd.Timestamp(start).tz_localize(timezone).tz_convert("UTC")
    stop = (pd.Timestamp(end) + pd.Timedelta(days=1)).tz_localize(timezone).tz_convert("UTC")
    return pd.date_range(first, stop, freq=frequency, inclusive="left")


def clear_sky_irradiance(times_utc: pd.DatetimeIndex) -> np.ndarray:
    """Haurwitz clear-sky global horizontal irradiance in W/m^2 at the nominal reference latitude"""
    day_of_year = times_utc.dayofyear.to_numpy()
    solar_hours = (times_utc.hour + times_utc.minute / 60.0).to_numpy() + STANDARD_MERIDIAN_OFFSET_HOURS
    declination = np.deg2rad(23.44) * np.sin(2.0 * np.pi * (284.0 + day_of_year) / 365.0)
    hour_angle = np.deg2rad(15.0 * (solar_hours - 12.0))
    latitude = np.deg2rad(REFERENCE_SOLAR_LATITUDE_DEG)
    cos_zenith = (np.sin(latitude) * np.sin(declination)
                  + np.cos(latitude) * np.cos(declination) * np.cos(hour_angle))
    safe_cos_zenith = np.maximum(cos_zenith, 1e-3)
    return np.where(cos_zenith > 0.0, 1098.0 * cos_zenith * np.exp(-0.057 / safe_cos_zenith), 0.0)


def autoregressive_series(rng: np.random.Generator, length: int, persistence: float,
                          stationary_sd: float) -> np.ndarray:
    """AR(1) series of `length` values with lag-1 coefficient `persistence` and stationary standard
    deviation `stationary_sd`, started from its stationary distribution."""
    innovations = rng.normal(0.0, stationary_sd * np.sqrt(1.0 - persistence ** 2), size=length)
    values = np.empty(length)
    values[0] = rng.normal(0.0, stationary_sd)
    for position in range(1, length):
        values[position] = persistence * values[position - 1] + innovations[position]
    return values


def local_day_positions(times_utc: pd.DatetimeIndex, timezone: str = LOCAL_TIMEZONE) -> tuple[np.ndarray, np.ndarray]:
    """Index of each timestamp's local calendar day, and the day of year of every such day"""
    local_days = times_utc.tz_convert(timezone).tz_localize(None).normalize()
    unique_days, positions = np.unique(local_days.to_numpy(), return_inverse=True)
    return positions, pd.DatetimeIndex(unique_days).dayofyear.to_numpy()


def regional_weather_drivers(hours_utc: pd.DatetimeIndex, rng: np.random.Generator) -> pd.DataFrame:
    """Weather signal shared by all sites: daily and hourly clearness, a synoptic temperature anomaly"""
    day_positions, day_of_year_per_day = local_day_positions(hours_utc)
    seasonal_clearness = 0.52 + 0.13 * np.cos(2.0 * np.pi * (day_of_year_per_day - 172) / 365.25)
    latent = np.log(seasonal_clearness / (1.0 - seasonal_clearness))
    daily_clearness = 1.0 / (1.0 + np.exp(-(latent + autoregressive_series(rng, len(latent), 0.55, 1.1))))
    hourly_noise = autoregressive_series(rng, len(hours_utc), 0.8, 0.10)
    return pd.DataFrame({
        TIME_COLUMN: hours_utc,
        "daily_clearness": daily_clearness[day_positions],
        "clearness_index": np.clip(daily_clearness[day_positions] + hourly_noise, MIN_CLEARNESS_INDEX, 1.0),
        "temperature_anomaly": autoregressive_series(rng, len(hours_utc), 0.99, 3.2),
    })


def site_analysis_weather(drivers: pd.DataFrame, latitude: float, longitude: float,
                          rng: np.random.Generator) -> pd.DataFrame:
    """Hourly analysis weather of one site, plus the internal `clear_sky_irradiance` and `clearness_index`"""
    times = pd.DatetimeIndex(drivers[TIME_COLUMN])
    day_of_year = times.dayofyear.to_numpy()
    solar_hours = (times.hour.to_numpy() + STANDARD_MERIDIAN_OFFSET_HOURS) % 24
    clearness = np.clip(drivers["clearness_index"].to_numpy() + autoregressive_series(rng, len(times), 0.7, 0.05),
                        MIN_CLEARNESS_INDEX, 1.0)
    clear_sky = clear_sky_irradiance(times)
    site_offset = rng.uniform(-1.0, 1.0)
    diurnal_amplitude = 2.5 + 5.0 * drivers["daily_clearness"].to_numpy()
    temperature = (9.5 + site_offset - 10.5 * np.cos(2.0 * np.pi * (day_of_year - 20) / 365.25)
                   + diurnal_amplitude * np.cos(2.0 * np.pi * (solar_hours - 15.0) / 24.0)
                   + drivers["temperature_anomaly"].to_numpy()
                   + autoregressive_series(rng, len(times), 0.9, 0.6))
    return pd.DataFrame({
        TIME_COLUMN: times,
        "grad": np.round(clear_sky * clearness, 1),
        "temp": np.round(temperature, 2),
        "lat": latitude,
        "lon": longitude,
        "clear_sky_irradiance": clear_sky,
        "clearness_index": clearness,
    })


def draw_community_parameters(code: str, latitude: float, longitude: float, quarter_hours: pd.DatetimeIndex,
                              rng: np.random.Generator, night_generation: bool) -> CommunityParameters:
    """Random hand-chosen parameters of one synthetic community: initial meter count, joining steps, load per
    member, heating sensitivity, generator share and size, own-use share and, with `night_generation`, a
    constant night generation component."""
    initial = int(rng.integers(20, 150))
    n_steps = int(rng.integers(3, 7))
    step_positions = np.sort(rng.choice(np.arange(QUARTER_HOURS_PER_HOUR * 24, len(quarter_hours)),
                                        size=n_steps, replace=False))
    members, counts = initial, []
    for _ in range(n_steps):
        added = max(1, int(round(members * rng.uniform(0.02, 0.12))))
        counts.append(added)
        members += added
    return CommunityParameters(
        code=code, latitude=latitude, longitude=longitude, initial_metering_points=initial,
        joining_times=tuple(quarter_hours[step_positions]), joining_counts=tuple(counts),
        load_kwh_per_member_quarter_hour=float(rng.uniform(0.08, 0.13)),
        heating_sensitivity_per_kelvin=float(rng.uniform(0.006, 0.018)),
        generator_share=float(rng.uniform(0.2, 0.45)),
        kwp_per_generator=float(rng.uniform(5.0, 9.0)),
        own_use_share=float(rng.uniform(0.25, 0.4)),
        night_generation_kwh_per_quarter_hour=float(rng.uniform(0.75, 1.5)) if night_generation else 0.0,
    )


def metering_points_series(parameters: CommunityParameters, quarter_hours: pd.DatetimeIndex) -> np.ndarray:
    """Meter count per quarter hour: the initial count plus every joining step at or before it."""
    counts = np.full(len(quarter_hours), parameters.initial_metering_points, dtype=np.int64)
    for joining_time, added in zip(parameters.joining_times, parameters.joining_counts):
        counts[quarter_hours >= joining_time] += added
    return counts


def gaussian_bump(hours: np.ndarray, centre: float, width: float) -> np.ndarray:
    """Unnormalised Gaussian bump of the hour of day around `centre` with standard deviation `width`."""
    return np.exp(-0.5 * ((hours - centre) / width) ** 2)


def daily_load_profile(local_hours: np.ndarray, weekend: np.ndarray) -> np.ndarray:
    """Relative load by local hour of day, scaled to mean one over a weekday"""
    def weekday_shape(hours):
        return (0.55 + 0.35 * gaussian_bump(hours, 7.0, 1.0) + 0.25 * gaussian_bump(hours, 12.5, 1.5)
                + 0.70 * gaussian_bump(hours, 19.0, 2.0))

    def weekend_shape(hours):
        return (0.60 + 0.20 * gaussian_bump(hours, 9.0, 1.5) + 0.40 * gaussian_bump(hours, 12.5, 2.0)
                + 0.65 * gaussian_bump(hours, 19.0, 2.2))

    scale = weekday_shape(np.arange(96) / 4.0).mean()
    return np.where(weekend, weekend_shape(local_hours), weekday_shape(local_hours)) / scale


def interpolate_hourly(hourly_times: pd.DatetimeIndex, values: np.ndarray,
                       quarter_hours: pd.DatetimeIndex) -> np.ndarray:
    """Linear interpolation of an hourly series onto quarter-hour timestamps."""
    return np.interp(quarter_hours.asi8, hourly_times.asi8, values)


def community_quarter_hours(parameters: CommunityParameters, quarter_hours: pd.DatetimeIndex,
                            weather: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Gap free quarter-hourly series of one community in the public column names, plus the internal
    `night_component_kwh`, the part of `generation_kwh` that the night-producing generators supply"""
    hourly_times = pd.DatetimeIndex(weather[TIME_COLUMN])
    temperature = interpolate_hourly(hourly_times, weather["temp"].to_numpy(), quarter_hours)
    clearness = interpolate_hourly(hourly_times, weather["clearness_index"].to_numpy(), quarter_hours)
    irradiance = clear_sky_irradiance(quarter_hours) * clearness

    local = quarter_hours.tz_convert(LOCAL_TIMEZONE)
    local_hours = (local.hour + local.minute / 60.0).to_numpy()
    weekend = np.asarray(local.dayofweek >= 5)
    day_of_year = local.dayofyear.to_numpy()
    day_positions, _ = local_day_positions(quarter_hours)
    members = metering_points_series(parameters, quarter_hours)

    seasonal_level = 1.0 + 0.15 * np.cos(2.0 * np.pi * (day_of_year - 15) / 365.25)
    temperature_level = (1.0 + parameters.heating_sensitivity_per_kelvin * np.maximum(0.0, 15.0 - temperature)
                         + 0.01 * np.maximum(0.0, temperature - 24.0))
    day_noise = np.exp(autoregressive_series(rng, day_positions.max() + 1, 0.5, 0.06))[day_positions]
    quarter_hour_noise = np.exp(rng.normal(0.0, 0.05 + 0.25 / np.sqrt(members)))
    gross_load = (members * parameters.load_kwh_per_member_quarter_hour
                  * daily_load_profile(local_hours, weekend) * seasonal_level * temperature_level
                  * day_noise * quarter_hour_noise)

    capacity_kwp = np.round(members * parameters.generator_share) * parameters.kwp_per_generator
    module_excess_kelvin = np.maximum(0.0, temperature + irradiance / 40.0 - 25.0)
    pv_kwh = (capacity_kwp * irradiance / 1000.0 * PV_PERFORMANCE_RATIO * 0.25
              * (1.0 - PV_TEMPERATURE_COEFFICIENT_PER_KELVIN * module_excess_kelvin))
    own_use = np.minimum(parameters.own_use_share * pv_kwh, MAX_OWN_USE_SHARE_OF_LOAD * gross_load)
    generation = (pv_kwh - own_use) * np.exp(rng.normal(0.0, 0.04, size=len(quarter_hours)))
    night_component = np.zeros(len(quarter_hours))
    if parameters.night_generation_kwh_per_quarter_hour > 0.0:
        night_seasonal = 1.0 + 0.25 * np.sin(2.0 * np.pi * (day_of_year - 100) / 365.25)
        night_component = (parameters.night_generation_kwh_per_quarter_hour * night_seasonal
                           * np.exp(rng.normal(0.0, 0.1, size=len(quarter_hours))))
        generation = generation + night_component

    return pd.DataFrame({
        TIME_COLUMN: quarter_hours,
        CONSUMPTION_COLUMN: np.round(gross_load - own_use, ENERGY_DECIMALS),
        GENERATION_COLUMN: np.round(np.maximum(generation, 0.0), ENERGY_DECIMALS),
        METERING_POINTS_COLUMN: members,
        NIGHT_COMPONENT_COLUMN: night_component,
    })


def night_producing_generation_share(frame: pd.DataFrame) -> float:
    """Share of the community's generation supplied by its night-producing generators, over the rows kept"""
    total = frame[GENERATION_COLUMN].sum()
    if total <= 0.0:
        return 0.0
    return round(float(np.clip(frame[NIGHT_COMPONENT_COLUMN].sum() / total, 0.0, 1.0)), SHARE_DECIMALS)


def drop_quarter_hours(frame: pd.DataFrame, n_missing: int, rng: np.random.Generator) -> tuple[pd.DataFrame, pd.DatetimeIndex]:
    """Removes `n_missing` rows: with four or more one complete hour, the rest single quarter hours in
    distinct hours. The first and last hour are never touched, so the span of the series is kept."""
    if n_missing <= 0:
        return frame.reset_index(drop=True), pd.DatetimeIndex([], tz="UTC")
    times = pd.DatetimeIndex(frame[TIME_COLUMN])
    hours = times.floor("h")
    eligible_hours = hours.unique()[1:-1]
    n_full_hours = 1 if n_missing >= QUARTER_HOURS_PER_HOUR else 0
    n_singles = n_missing - QUARTER_HOURS_PER_HOUR * n_full_hours
    if n_full_hours + n_singles > len(eligible_hours):
        raise ValueError(f"{n_missing} missing quarter hours do not fit into {len(eligible_hours)} eligible hours")
    chosen_hours = eligible_hours[np.sort(rng.choice(len(eligible_hours), size=n_full_hours + n_singles,
                                                     replace=False))]
    dropped = []
    for position, hour in enumerate(chosen_hours):
        quarters = times[hours == hour]
        if position < n_full_hours:
            dropped.extend(quarters)
        else:
            dropped.append(quarters[rng.integers(0, len(quarters))])
    dropped = pd.DatetimeIndex(sorted(dropped))
    return frame[~times.isin(dropped)].reset_index(drop=True), dropped


def forecast_issue_times(hours_utc: pd.DatetimeIndex, issue_local_hour: int = FORECAST_ISSUE_LOCAL_HOUR,
                         timezone: str = LOCAL_TIMEZONE) -> pd.DatetimeIndex:
    """Issue times in UTC: `issue_local_hour` local time on every local date the hours cover."""
    # localised from the naive local date, so the issue stays at the same local hour across DST changes
    local_dates = hours_utc.tz_convert(timezone).tz_localize(None).normalize().unique()
    return (local_dates + pd.Timedelta(hours=issue_local_hour)).tz_localize(timezone).tz_convert("UTC")


def site_forecast_tier(weather: pd.DataFrame, rng: np.random.Generator,
                       issue_local_hour: int = FORECAST_ISSUE_LOCAL_HOUR,
                       run_hour_utc: int = FORECAST_RUN_HOUR_UTC, first_lead_hour: int = FORECAST_FIRST_LEAD_HOUR,
                       n_leads: int = FORECAST_N_LEADS) -> pd.DataFrame:
    """Forecast frames of one site, long format keyed by `issue_time`.

    Each issue is a run at `run_hour_utc` on the UTC day before the issue, with hourly leads
    `first_lead_hour` to `first_lead_hour + n_leads - 1` from the run; an issue whose valid times are
    not all inside the analysis is not written. Values are the analysis plus a lead-dependent error.
    """
    analysis_times = pd.DatetimeIndex(weather[TIME_COLUMN])
    issues = forecast_issue_times(analysis_times, issue_local_hour)
    runs = issues.floor("D") - pd.Timedelta(days=1) + pd.Timedelta(hours=run_hour_utc)
    lead_hours = np.arange(first_lead_hour, first_lead_hour + n_leads, dtype=float)
    valid = runs.asi8[:, None] + (lead_hours * 3600 * 1e9).astype(np.int64)[None, :]
    positions = analysis_times.get_indexer(pd.DatetimeIndex(valid.ravel(), tz="UTC")).reshape(valid.shape)
    complete = (positions >= 0).all(axis=1)
    issues, runs, valid, positions = issues[complete], runs[complete], valid[complete], positions[complete]

    shape = positions.shape
    persistence = 0.9

    def lead_correlated_errors():
        errors = np.empty(shape)
        errors[:, 0] = rng.normal(0.0, 1.0, size=shape[0])
        innovations = rng.normal(0.0, np.sqrt(1.0 - persistence ** 2), size=shape)
        for lead in range(1, shape[1]):
            errors[:, lead] = persistence * errors[:, lead - 1] + innovations[:, lead]
        return errors

    temperature_error = lead_correlated_errors() * (0.5 + 0.025 * lead_hours)[None, :]
    clearness_error = lead_correlated_errors() * (0.10 + 0.002 * lead_hours)[None, :]
    temperature = weather["temp"].to_numpy()[positions] + temperature_error
    clearness = np.clip(weather["clearness_index"].to_numpy()[positions] + clearness_error, MIN_CLEARNESS_INDEX, 1.0)
    radiation = weather["clear_sky_irradiance"].to_numpy()[positions] * clearness

    return pd.DataFrame({
        TIME_COLUMN: pd.DatetimeIndex(valid.ravel(), tz="UTC"),
        "issue_time": issues.repeat(shape[1]),
        "run_time": runs.repeat(shape[1]),
        "lead_hours": np.tile(lead_hours, shape[0]),
        "temp": np.round(temperature.ravel(), 2),
        "grad": np.round(radiation.ravel(), 1),
    })


def generate_synthetic_dataset(n_communities: int = DEFAULT_N_COMMUNITIES, start: str = DEFAULT_START,
                               end: str = DEFAULT_END, seed: int = DEFAULT_SEED,
                               missing_quarter_hours: int = DEFAULT_MISSING_QUARTER_HOURS,
                               night_generation_codes=DEFAULT_NIGHT_GENERATION_CODES,
                               forecast_tier: str = DEFAULT_FORECAST_TIER) -> SyntheticDataset:
    """All inputs of a benchmark run, deterministic in `seed`.

    The community with code `S<kk>` draws from its own child stream of `seed`, so its series do not change when
    `n_communities` changes.
    """
    if n_communities < 1:
        raise ValueError("n_communities must be at least 1")
    if pd.Timestamp(end) < pd.Timestamp(start):
        raise ValueError(f"end {end} lies before start {start}")
    quarter_hours = local_day_span(start, end, "15min")
    hours = local_day_span(start, end, "h")
    regional_seed, community_seed = np.random.SeedSequence(seed).spawn(2)
    drivers = regional_weather_drivers(hours, np.random.default_rng(regional_seed))

    sites, communities, analysis, tiers, dropped, parameters, shares = [], {}, {}, {}, {}, {}, []
    community_streams = community_seed.spawn(n_communities)
    for position, code in enumerate(community_codes(n_communities)):
        weather_rng, parameter_rng, series_rng, missing_rng, tier_rng = (
            np.random.default_rng(stream) for stream in community_streams[position].spawn(5))
        latitude, longitude = placeholder_coordinate(position)
        sites.append({"community_code": code, "latitude": latitude, "longitude": longitude})
        weather = site_analysis_weather(drivers, latitude, longitude, weather_rng)
        parameters[code] = draw_community_parameters(code, latitude, longitude, quarter_hours, parameter_rng,
                                                     night_generation=code in set(night_generation_codes))
        series = community_quarter_hours(parameters[code], quarter_hours, weather, series_rng)
        kept, dropped[code] = drop_quarter_hours(series, missing_quarter_hours, missing_rng)
        communities[code] = kept[COMMUNITY_COLUMNS]
        shares.append({"community_id": position + 1,
                       "night_producing_generation_share": night_producing_generation_share(kept)})
        analysis[(latitude, longitude)] = weather[ANALYSIS_WEATHER_COLUMNS].reset_index(drop=True)
        tiers[(latitude, longitude)] = site_forecast_tier(weather, tier_rng)

    arguments = dict(n_communities=n_communities, start=str(start), end=str(end), seed=int(seed),
                     missing_quarter_hours=int(missing_quarter_hours),
                     night_generation_codes=sorted(set(night_generation_codes)), forecast_tier=forecast_tier)
    return SyntheticDataset(sites=pd.DataFrame(sites, columns=SITE_COLUMNS), communities=communities,
                            analysis_weather=analysis, forecast_tier=tiers, dropped_quarter_hours=dropped,
                            parameters=parameters, arguments=arguments,
                            night_producing_shares=pd.DataFrame(shares, columns=NIGHT_PRODUCING_SHARE_COLUMNS))


def file_sha256(path: pathlib.Path) -> str:
    """SHA-256 hex digest of a file's bytes."""
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


def write_synthetic_dataset(dataset: SyntheticDataset, out_dir) -> dict:
    """Writes the public layout under `out_dir` and a manifest with arguments, row counts and hashes"""
    out_dir = pathlib.Path(out_dir)
    for directory in (COMMUNITIES_DIRECTORY, ANALYSIS_WEATHER_DIRECTORY, FORECAST_TIER_DIRECTORY):
        (out_dir / directory).mkdir(parents=True, exist_ok=True)
    written = {}
    for code, frame in dataset.communities.items():
        path = out_dir / COMMUNITIES_DIRECTORY / COMMUNITY_FILE_PATTERN.format(code=code)
        frame[COMMUNITY_COLUMNS].to_parquet(path, index=False, compression="zstd")
        written[path] = len(frame)
    for (latitude, longitude), frame in dataset.analysis_weather.items():
        path = out_dir / ANALYSIS_WEATHER_DIRECTORY / ANALYSIS_WEATHER_FILE_PATTERN.format(lat=latitude, lon=longitude)
        frame[ANALYSIS_WEATHER_COLUMNS].to_parquet(path, index=False, compression="zstd")
        written[path] = len(frame)
    tier = dataset.arguments["forecast_tier"]
    for (latitude, longitude), frame in dataset.forecast_tier.items():
        path = out_dir / FORECAST_TIER_DIRECTORY / FORECAST_TIER_FILE_PATTERN.format(tier=tier, lat=latitude,
                                                                                    lon=longitude)
        frame[FORECAST_TIER_COLUMNS].to_parquet(path, index=False, compression="zstd")
        written[path] = len(frame)
    sites_path = out_dir / SITES_FILE
    dataset.sites.to_csv(sites_path, index=False)
    written[sites_path] = len(dataset.sites)
    shares_path = out_dir / NIGHT_PRODUCING_SHARE_FILE
    dataset.night_producing_shares.to_csv(shares_path, index=False)
    written[shares_path] = len(dataset.night_producing_shares)

    manifest = {
        "generator": "rec_forecasting_benchmark.benchmark.run.synthetic_data",
        "generator_version": GENERATOR_VERSION,
        "arguments": dataset.arguments,
        "missing_quarter_hours": {code: [str(time) for time in times]
                                  for code, times in dataset.dropped_quarter_hours.items()},
        "files": {str(path.relative_to(out_dir)): {"rows": rows, "sha256": file_sha256(path)}
                  for path, rows in sorted(written.items())},
    }
    (out_dir / MANIFEST_FILE).write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest
