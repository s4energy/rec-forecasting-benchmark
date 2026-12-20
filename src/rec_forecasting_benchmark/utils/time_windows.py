"""Timestamp coercion that does not depend on what the caller happens to hold.

`pd.Timestamp(value, tz="UTC")` raises when `value` already carries a timezone - and that is
exactly the value a caller holds after reading a time off a UTC-indexed frame, or after a helper
one level up has already normalised it. The failure stays hidden until the one call path that
passes an aware timestamp is exercised. Every function that accepts "a point in time" from a caller
goes through here.
"""

import pandas as pd


def as_utc(value) -> pd.Timestamp:
    """A UTC timestamp from a string, a naive timestamp or an already tz-aware one"""
    stamp = pd.Timestamp(value)
    return stamp.tz_localize("UTC") if stamp.tzinfo is None else stamp.tz_convert("UTC")


