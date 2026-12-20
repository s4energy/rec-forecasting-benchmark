"""Radiation of every NWP product as a mean flux (W m-2) over (previous step, step], stamped at the interval end.

ECMWF (`ssrd`, IFS/AIFS/ENS) accumulates J m-2 from the start of the run: flux = Δssrd / Δt[s].
NOAA (`DSWRF`, GFS/GEFS) stores the mean flux over a window that restarts every 6 h (`r-s hour ave`, r the last
reset): the energy since the reset is mean × (s − r) × 3600 s, so the flux over (p, s] is the difference of the
energies since the same reset divided by (s − p) × 3600, or the stored mean itself when the reset is at p.

Both reduce to one rule on `energy_since_reset(s)` and `reset(s)`; a step whose reset lies after the previous step
(a gap in the steps) gets no value rather than a guess. Values are not clipped: packing noise can give small
negative night fluxes, which are counted, not hidden.
"""

import re

import numpy as np
import pandas as pd

AVERAGE_WINDOW = re.compile(r"^(\d+)-(\d+) hour ave")
GROUP_KEYS = ["init_utc", "site", "sampling", "member"]


def reset_and_energy(frame: pd.DataFrame, family: str) -> tuple[np.ndarray, np.ndarray]:
    """Per row: hour of the last reset and energy since it (J m-2)"""
    lead = frame["lead_h"].to_numpy(dtype=float)
    value = frame["value"].to_numpy(dtype=float)
    if family == "ecmwf":
        return np.zeros_like(lead), value
    if family == "noaa":
        windows = frame["step_range"].str.extract(AVERAGE_WINDOW)
        if windows.isna().any().any():
            bad = frame.loc[windows.isna().any(axis=1), "step_range"].unique()[:5]
            raise ValueError(f"NOAA radiation without an 'r-s hour ave' window: {list(bad)}")
        reset = windows[0].astype(float).to_numpy()
        end = windows[1].astype(float).to_numpy()
        if not np.array_equal(end, lead):
            raise ValueError("NOAA window end differs from the lead")
        return reset, value * (lead - reset) * 3600.0
    raise ValueError(f"unknown family {family}")


def interval_mean_flux(frame: pd.DataFrame, family: str) -> pd.DataFrame:
    """Raw `ghi` rows of one product -> one row per step with the mean flux in `value` (W m-2) over
    (lead − window_h, lead] and the window length in `window_h`"""
    radiation = frame[frame["var"] == "ghi"].copy()
    radiation["member"] = radiation["member"].astype("Int16").fillna(-1)
    radiation = radiation.sort_values([*GROUP_KEYS, "lead_h"], ignore_index=True)
    radiation["reset_h"], radiation["energy"] = reset_and_energy(radiation, family)
    grouped = radiation.groupby(GROUP_KEYS, sort=False)
    previous_lead = grouped["lead_h"].shift(1)
    previous_energy = grouped["energy"].shift(1)
    previous_reset = grouped["reset_h"].shift(1)
    first = previous_lead.isna()
    previous_lead = previous_lead.where(~first, 0.0)
    previous_energy = previous_energy.where(~first, 0.0)
    previous_reset = previous_reset.where(~first, 0.0)
    lead = radiation["lead_h"].astype(float)
    same_reset = radiation["reset_h"] == previous_reset
    reset_at_previous = radiation["reset_h"] == previous_lead
    energy = np.where(same_reset, radiation["energy"] - previous_energy,
                      np.where(reset_at_previous, radiation["energy"], np.nan))
    window = lead - previous_lead
    radiation["window_h"] = window
    radiation["value"] = energy / (window * 3600.0)
    radiation = radiation[lead > 0].copy()
    radiation["units"] = "W m-2"
    radiation["member"] = radiation["member"].replace(-1, pd.NA).astype("Int16")
    return radiation.drop(columns=["reset_h", "energy"]).reset_index(drop=True)


def temperature_celsius(frame: pd.DataFrame) -> pd.DataFrame:
    """The `t2m` rows converted from K to degree Celsius, as instantaneous values (`window_h` 0); raises ValueError
    on another unit."""
    temperature = frame[frame["var"] == "t2m"].copy()
    if not (temperature["units"] == "K").all():
        raise ValueError(f"t2m units {temperature['units'].unique()}")
    temperature["value"] = temperature["value"] - 273.15
    temperature["units"] = "degC"
    temperature["window_h"] = 0.0
    return temperature
